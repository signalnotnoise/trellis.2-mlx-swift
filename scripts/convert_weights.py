#!/usr/bin/env python3
"""Convert upstream TRELLIS.2 checkpoints into a TRELLIS2Runtime bundle.

The bundle layout written here is the compatibility contract decoded by
``Sources/TRELLIS2Runtime/PipelineManifest.swift`` (``BundleManifest``):

    <output>/
        manifest.json        # formatVersion (1 full, 2 quantized), package, models[]
        normalization.json   # shape_slat / tex_slat mean+std from pipeline.json
        pipeline.json        # verbatim copy of the upstream pipeline.json
        weights/
            <upstream stem>.safetensors   # one file per checkpoint

Supports:
- Sparse-structure decoder conversion (OIDHW -> ODHWI, mixed FP16/FP32).
  This FLiTo dense-conv decoder is never quantized.
- Flow transformer validation (BF16 pass-through) and pure-NumPy affine Q4/Q8
  quantization for the 5 flow checkpoints (compatible with MLX QuantizedLinear).
- Sparse U-Net decoder (shape/texture) validation, FP16 pass-through, and
  affine Q4/Q8 quantization of conv kernels + MLP/to_subdiv linears
  (``sparse_unet_decoder`` scope; from_latent and output_layer stay FP16).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FORMAT_VERSION = 1
QUANTIZED_FORMAT_VERSION = 2
PACKAGE_NAME = "TRELLIS2"
QUANTIZATION_SCOPE_FLOW = "transformer_blocks"
QUANTIZATION_SCOPE_DECODER = "sparse_unet_decoder"
SUPPORTED_QUANT_BITS = (4, 8)
SUPPORTED_GROUP_SIZES = (32, 64, 128)
SUPPORTED_QUANT_MODES = ("affine",)

# The eight checkpoints of a TRELLIS.2-4B bundle, in upstream
# ``model_names_to_load`` order. ``sparse_structure_decoder`` is the one
# checkpoint that does NOT come from TRELLIS.2-4B: upstream pipeline.json
# points it at microsoft/TRELLIS-image-large.
CHECKPOINTS: List[Dict[str, str]] = [
    {
        "key": "sparse_structure_flow_model",
        "source_repository": "microsoft/TRELLIS.2-4B",
        "source_stem": "ss_flow_img_dit_1_3B_64_bf16",
        "dtype": "bfloat16",
    },
    {
        "key": "sparse_structure_decoder",
        "source_repository": "microsoft/TRELLIS-image-large",
        "source_stem": "ss_dec_conv3d_16l8_fp16",
        "storage": "float16+float32",
        "dtype": "float16",
    },
    {
        "key": "shape_slat_flow_model_512",
        "source_repository": "microsoft/TRELLIS.2-4B",
        "source_stem": "slat_flow_img2shape_dit_1_3B_512_bf16",
        "dtype": "bfloat16",
    },
    {
        "key": "shape_slat_flow_model_1024",
        "source_repository": "microsoft/TRELLIS.2-4B",
        "source_stem": "slat_flow_img2shape_dit_1_3B_1024_bf16",
        "dtype": "bfloat16",
    },
    {
        "key": "shape_slat_decoder",
        "source_repository": "microsoft/TRELLIS.2-4B",
        "source_stem": "shape_dec_next_dc_f16c32_fp16",
        "dtype": "float16",
    },
    {
        "key": "tex_slat_flow_model_512",
        "source_repository": "microsoft/TRELLIS.2-4B",
        "source_stem": "slat_flow_imgshape2tex_dit_1_3B_512_bf16",
        "dtype": "bfloat16",
    },
    {
        "key": "tex_slat_flow_model_1024",
        "source_repository": "microsoft/TRELLIS.2-4B",
        "source_stem": "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
        "dtype": "bfloat16",
    },
    {
        "key": "tex_slat_decoder",
        "source_repository": "microsoft/TRELLIS.2-4B",
        "source_stem": "tex_dec_next_dc_f16c32_fp16",
        "dtype": "float16",
    },
]

FLOW_CHECKPOINT_KEYS = (
    "sparse_structure_flow_model",
    "shape_slat_flow_model_512",
    "shape_slat_flow_model_1024",
    "tex_slat_flow_model_512",
    "tex_slat_flow_model_1024",
)

SPARSE_UNET_DECODER_KEYS = (
    "shape_slat_decoder",
    "tex_slat_decoder",
)

CLI_KEY_FLAGS: Dict[str, str] = {
    "sparse_structure_flow_model": "--ss-flow",
    "sparse_structure_decoder": "--ss-decoder",
    "shape_slat_flow_model_512": "--shape-flow-512",
    "shape_slat_flow_model_1024": "--shape-flow-1024",
    "shape_slat_decoder": "--shape-decoder",
    "tex_slat_flow_model_512": "--tex-flow-512",
    "tex_slat_flow_model_1024": "--tex-flow-1024",
    "tex_slat_decoder": "--tex-decoder",
}

_SAFETENSORS_DTYPE_SIZES: Dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "U32": 4,
    "I32": 4,
}

_QUANTIZABLE_FLOW_WEIGHT_RE = re.compile(
    r"^blocks\.\d+\.("
    r"self_attn\.to_qkv|self_attn\.to_out|"
    r"cross_attn\.to_q|cross_attn\.to_kv|cross_attn\.to_out|"
    r"mlp\.mlp\.0|mlp\.mlp\.2"
    r")\.weight$"
)

_FLOW_GLOBAL_TENSORS = frozenset({
    "input_layer.weight",
    "input_layer.bias",
    "out_layer.weight",
    "out_layer.bias",
    "t_embedder.mlp.0.weight",
    "t_embedder.mlp.0.bias",
    "t_embedder.mlp.2.weight",
    "t_embedder.mlp.2.bias",
    "adaLN_modulation.1.weight",
    "adaLN_modulation.1.bias",
})

_FLOW_BLOCK_SUFFIXES = frozenset({
    "self_attn.to_qkv.weight",
    "self_attn.to_qkv.bias",
    "self_attn.to_out.weight",
    "self_attn.to_out.bias",
    "cross_attn.to_q.weight",
    "cross_attn.to_q.bias",
    "cross_attn.to_kv.weight",
    "cross_attn.to_kv.bias",
    "cross_attn.to_out.weight",
    "cross_attn.to_out.bias",
    "mlp.mlp.0.weight",
    "mlp.mlp.0.bias",
    "mlp.mlp.2.weight",
    "mlp.mlp.2.bias",
    "self_attn.q_rms_norm.gamma",
    "self_attn.k_rms_norm.gamma",
    "cross_attn.q_rms_norm.gamma",
    "cross_attn.k_rms_norm.gamma",
    "norm2.weight",
    "norm2.bias",
    "modulation",
})

_FLOW_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")


def validate_quantization_spec(quantization: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Validates and normalizes a quantization spec dict (`bits`, `groupSize`, `mode`)."""
    if quantization is None:
        return None
    if not isinstance(quantization, dict):
        raise ValueError("quantization spec must be a dict")
    bits = quantization.get("bits")
    group_size = quantization.get("groupSize", 64)
    mode = quantization.get("mode", "affine")
    if isinstance(bits, bool) or bits not in SUPPORTED_QUANT_BITS:
        raise ValueError(f"quantization bits must be in {SUPPORTED_QUANT_BITS}, got {bits!r}")
    if isinstance(group_size, bool) or group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"quantization groupSize must be in {SUPPORTED_GROUP_SIZES}, got {group_size!r}"
        )
    if mode not in SUPPORTED_QUANT_MODES:
        raise ValueError(f"quantization mode must be in {SUPPORTED_QUANT_MODES}, got {mode!r}")
    return {"bits": int(bits), "groupSize": int(group_size), "mode": str(mode)}


def is_quantizable_flow_weight(name: str) -> bool:
    """True when `name` is one of the 7 Linear projection weights in a flow block."""
    return bool(_QUANTIZABLE_FLOW_WEIGHT_RE.match(name))


_QUANTIZABLE_DECODER_CONV_RE = re.compile(
    r"^blocks\.\d+\.\d+\.(conv|conv1|conv2)\.weight$"
)
_QUANTIZABLE_DECODER_LINEAR_RE = re.compile(
    r"^blocks\.\d+\.\d+\.(mlp\.0|mlp\.2|to_subdiv)\.weight$"
)


def is_quantizable_decoder_conv_weight(name: str) -> bool:
    """True for sparse U-Net decoder SparseConv3d kernels (``conv``/``conv1``/``conv2``)."""
    return bool(_QUANTIZABLE_DECODER_CONV_RE.match(name))


def is_quantizable_decoder_linear_weight(name: str) -> bool:
    """True for sparse U-Net decoder MLP / ``to_subdiv`` Linear weights.

    ``from_latent.weight`` (32 input channels) and ``output_layer.weight``
    (projected in FP32 by the runtime) deliberately stay FP16.
    """
    return bool(_QUANTIZABLE_DECODER_LINEAR_RE.match(name))


def is_quantizable_decoder_weight(name: str) -> bool:
    """True when `name` is quantized under the ``sparse_unet_decoder`` scope."""
    return is_quantizable_decoder_conv_weight(name) or is_quantizable_decoder_linear_weight(name)


def is_valid_flow_tensor_name(name: str) -> bool:
    """True when `name` matches an upstream TRELLIS.2 flow transformer parameter."""
    if name in _FLOW_GLOBAL_TENSORS:
        return True
    match = _FLOW_BLOCK_RE.match(name)
    return bool(match and match.group(2) in _FLOW_BLOCK_SUFFIXES)


def bundle_file_for(stem: str) -> str:
    """Bundle-relative file for a checkpoint stem."""
    return f"weights/{stem}.safetensors"


def checkpoint_for_key(key: str) -> Dict[str, str]:
    """Returns the mapping entry for a pipeline model key."""
    for entry in CHECKPOINTS:
        if entry["key"] == key:
            return entry
    raise KeyError(f"unknown checkpoint key: {key}")


def load_pipeline_config(path: Path) -> Dict[str, Any]:
    """Loads an upstream ``pipeline.json`` file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_normalization(pipeline: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts the shape/tex SLat normalization blocks from pipeline args.

    Returns ``{"shape_slat": {"mean": [...], "std": [...]},
    "tex_slat": {...}}`` with the exact upstream vectors (32 channels each).
    """
    args = pipeline["args"]
    out = {}
    for swift_name, upstream_name in (
        ("shape_slat", "shape_slat_normalization"),
        ("tex_slat", "tex_slat_normalization"),
    ):
        block = args[upstream_name]
        mean, std = block["mean"], block["std"]
        if len(mean) != 32 or len(std) != 32:
            raise ValueError(
                f"{upstream_name} must have 32 mean and 32 std values, "
                f"got {len(mean)} and {len(std)}"
            )
        out[swift_name] = {"mean": list(mean), "std": list(std)}
    return out


def build_manifest(
    pipeline: Optional[Dict[str, Any]] = None,
    *,
    quantization: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds the bundle ``manifest.json`` document.

    Emits format version 1 when ``quantization`` is ``None`` and format version 2
    (with top-level and per-flow/sparse-U-Net-decoder ``quantization`` entries)
    otherwise. The sparse-structure (FLiTo) decoder never carries one.
    The ``models`` entries match Swift ``BundleModelEntry`` field-for-field.
    """
    spec = validate_quantization_spec(quantization)
    models = []
    for entry in CHECKPOINTS:
        item: Dict[str, Any] = {
            "key": entry["key"],
            "file": bundle_file_for(entry["source_stem"]),
            "sourceRepository": entry["source_repository"],
            "sourceStem": entry["source_stem"],
        }
        if spec is not None and entry["key"] in FLOW_CHECKPOINT_KEYS + SPARSE_UNET_DECODER_KEYS:
            item["quantization"] = dict(spec)
        models.append(item)

    manifest: Dict[str, Any] = {
        "formatVersion": FORMAT_VERSION if spec is None else QUANTIZED_FORMAT_VERSION,
        "package": PACKAGE_NAME,
        "models": models,
    }
    if spec is not None:
        manifest["quantization"] = dict(spec)
    if pipeline is not None:
        manifest["sourcePipeline"] = pipeline.get("name", "Trellis2ImageTo3DPipeline")
        manifest["defaultPipelineType"] = pipeline["args"].get(
            "default_pipeline_type", "1024_cascade"
        )
    return manifest


def read_safetensors_header(path: Path) -> Dict[str, Any]:
    """Reads the JSON header of a safetensors file (stdlib only).

    Returns the parsed header dict, whose keys are tensor names mapping to
    ``{"dtype": ..., "shape": [...], "data_offsets": [start, end]}`` plus an
    optional ``__metadata__`` entry.
    """
    with open(path, "rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError(f"{path}: too small to be a safetensors file")
        (header_length,) = struct.unpack("<Q", raw_length)
        if header_length > 100_000_000:
            raise ValueError(f"{path}: oversized safetensors header")
        header = handle.read(header_length)
        if len(header) != header_length:
            raise ValueError(f"{path}: truncated safetensors header")
    return json.loads(header.decode("utf-8"))


def read_safetensors_raw(
    path: Path,
) -> Tuple[Dict[str, Tuple[str, List[int], bytes]], Dict[str, str]]:
    """Reads raw tensor payloads and string metadata from a safetensors file."""
    with open(path, "rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError(f"{path}: too small to be a safetensors file")
        (header_length,) = struct.unpack("<Q", raw_length)
        if header_length > 100_000_000:
            raise ValueError(f"{path}: oversized safetensors header")
        header_bytes = handle.read(header_length)
        if len(header_bytes) != header_length:
            raise ValueError(f"{path}: truncated safetensors header")
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"{path}: safetensors header must be a JSON object")

        raw_meta = header.pop("__metadata__", {})
        metadata: Dict[str, str] = {}
        if isinstance(raw_meta, dict):
            for k, v in raw_meta.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise ValueError(f"{path}: safetensors __metadata__ entries must be strings")
                metadata[k] = v
        elif raw_meta is not None:
            raise ValueError(f"{path}: safetensors __metadata__ must be a JSON object")

        payload = handle.read()

    payload_size = len(payload)
    tensors: Dict[str, Tuple[str, List[int], bytes]] = {}
    for name, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"{path}: invalid entry for tensor '{name}'")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if dtype not in _SAFETENSORS_DTYPE_SIZES:
            raise ValueError(f"{path}: unsupported dtype {dtype!r} for tensor '{name}'")
        if (
            not isinstance(shape, list)
            or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape)
        ):
            raise ValueError(f"{path}: invalid shape {shape!r} for tensor '{name}'")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
        ):
            raise ValueError(f"{path}: invalid data_offsets for tensor '{name}'")
        start, end = offsets
        expected_bytes = math.prod(shape) * _SAFETENSORS_DTYPE_SIZES[dtype]
        if start < 0 or end < start or end > payload_size or (end - start) != expected_bytes:
            raise ValueError(
                f"{path}: invalid byte range [{start}, {end}) for tensor '{name}' "
                f"(expected {expected_bytes} bytes)"
            )
        tensors[name] = (dtype, list(shape), payload[start:end])
    return tensors, metadata


def write_safetensors_raw(
    tensors: Dict[str, Tuple[str, List[int], bytes]],
    destination: Path,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Writes raw safetensors tensors deterministically and replaces `destination` atomically."""
    if not tensors:
        raise ValueError("cannot write an empty safetensors file")

    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    offset = 0
    sorted_names = sorted(tensors.keys())
    for name in sorted_names:
        dtype, shape, raw = tensors[name]
        if dtype not in _SAFETENSORS_DTYPE_SIZES:
            raise ValueError(f"unsupported dtype {dtype!r} for tensor '{name}'")
        expected_bytes = math.prod(shape) * _SAFETENSORS_DTYPE_SIZES[dtype]
        if len(raw) != expected_bytes:
            raise ValueError(
                f"byte length mismatch for tensor '{name}': got {len(raw)}, expected {expected_bytes}"
            )
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + expected_bytes],
        }
        offset += expected_bytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        output = Path(tmp) / "checkpoint.safetensors"
        with open(output, "wb") as handle:
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)
            for name in sorted_names:
                handle.write(tensors[name][2])
        output.replace(destination)


def _bf16_u16_to_f32(u16: Any) -> Any:
    import numpy as np

    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_to_bf16_u16(f32: Any) -> Any:
    import numpy as np

    u = np.asarray(f32, dtype=np.float32).view(np.uint32)
    rounding = ((u >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u + rounding) >> np.uint32(16)).astype(np.uint16)


def _affine_quantize_f32_matrix(
    w: Any,
    *,
    group_size: int,
    bits: int,
    encode_scale: Any,
    decode_scale: Any,
) -> Tuple[Any, Any, Any]:
    """Affine quantization core shared by the BF16 and FP16 entry points.

    ``encode_scale`` rounds an F32 scale/bias array to its storage encoding and
    ``decode_scale`` maps that encoding back to F32, so the integer codes are
    always computed from the exact values the runtime will dequantize with.
    Returns ``(packed uint32, scales, biases)`` in MLX ``QuantizedLinear``
    storage (LSB-first packing, ``w ≈ q * scale + bias``).
    """
    import numpy as np

    if bits not in SUPPORTED_QUANT_BITS:
        raise ValueError(f"unsupported bits {bits}; expected one of {SUPPORTED_QUANT_BITS}")
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"unsupported group_size {group_size}; expected one of {SUPPORTED_GROUP_SIZES}"
        )
    if w.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape={w.shape}")
    out_dim, in_dim = w.shape
    if out_dim <= 0 or in_dim <= 0:
        raise ValueError(f"matrix dimensions must be positive, got {w.shape}")
    if in_dim % group_size != 0 or (in_dim * bits) % 32 != 0:
        raise ValueError(
            f"matrix shape {w.shape} is not divisible for q{bits}g{group_size}"
        )
    if not np.isfinite(w).all():
        raise ValueError("cannot quantize matrix containing nonfinite values")

    grouped = w.reshape(out_dim, in_dim // group_size, group_size)
    w_min = grouped.min(axis=-1, keepdims=True)
    w_max = grouped.max(axis=-1, keepdims=True)
    n_bins = np.float32((1 << bits) - 1)
    span = w_max - w_min
    scale = np.where(span == 0, np.float32(1.0), span / n_bins)

    s_enc = encode_scale(scale)
    b_enc = encode_scale(w_min)
    s_f32 = decode_scale(s_enc)
    b_f32 = decode_scale(b_enc)
    if not (np.isfinite(s_f32).all() and np.isfinite(b_f32).all()):
        raise ValueError("quantization scale or bias overflowed its storage dtype")

    safe_s = np.where(s_f32 == 0, np.float32(1.0), s_f32)
    q = np.clip(np.rint((grouped - b_f32) / safe_s), 0, int(n_bins)).astype(np.uint32)

    per_u32 = 32 // bits
    q_flat = q.reshape(out_dim, in_dim // per_u32, per_u32)
    packed = np.zeros((out_dim, in_dim // per_u32), dtype=np.uint32)
    for slot in range(per_u32):
        packed |= q_flat[:, :, slot] << np.uint32(slot * bits)
    return packed, s_enc.squeeze(-1), b_enc.squeeze(-1)


def quantize_bf16_matrix(
    u16: Any,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> Tuple[Any, Any, Any]:
    """Pure-NumPy MLX-compatible affine quantization for a BF16 2D weight matrix.

    Matches MLX ``QuantizedLinear`` storage:
    - ``packed``: ``uint32`` ``[out_dim, in_dim * bits // 32]`` (LSB-first packing)
    - ``scales``: BF16 ``uint16`` ``[out_dim, in_dim // group_size]``
    - ``biases``: BF16 ``uint16`` ``[out_dim, in_dim // group_size]``
    so dequantization satisfies ``w ≈ q * scale + bias``.
    """
    import numpy as np

    if u16.ndim != 2 or u16.dtype != np.uint16:
        raise ValueError(f"expected 2D uint16 BF16 matrix, got shape={u16.shape} dtype={u16.dtype}")
    return _affine_quantize_f32_matrix(
        _bf16_u16_to_f32(u16),
        group_size=group_size,
        bits=bits,
        encode_scale=_f32_to_bf16_u16,
        decode_scale=_bf16_u16_to_f32,
    )


def quantize_fp16_matrix(
    f16: Any,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> Tuple[Any, Any, Any]:
    """Pure-NumPy MLX-compatible affine quantization for an FP16 2D weight matrix.

    Same packed layout as ``quantize_bf16_matrix``, but ``scales`` and
    ``biases`` are stored as native FP16 to match the sparse U-Net decoder's
    FP16 tensor dtype.
    """
    import numpy as np

    if f16.ndim != 2 or f16.dtype != np.float16:
        raise ValueError(f"expected 2D float16 matrix, got shape={f16.shape} dtype={f16.dtype}")
    return _affine_quantize_f32_matrix(
        f16.astype(np.float32),
        group_size=group_size,
        bits=bits,
        encode_scale=lambda x: np.asarray(x, dtype=np.float16),
        decode_scale=lambda x: x.astype(np.float32),
    )


def quantize_fp16_conv_kernel(
    f16: Any,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> Tuple[Any, Any, Any]:
    """Quantizes a FlexGEMM ``[Co, 3, 3, 3, Ci]`` FP16 sparse conv kernel.

    The kernel is flattened in ``(kernelIndex, outChannel)`` row order to
    ``[27 * Co, Ci]`` and affine-quantized along ``Ci``, matching the Swift
    ``SparseConv3d`` quantized layout.
    """
    import numpy as np

    if f16.ndim != 5 or f16.dtype != np.float16 or list(f16.shape[1:4]) != [3, 3, 3]:
        raise ValueError(
            f"expected float16 conv kernel [Co, 3, 3, 3, Ci], got shape={f16.shape} dtype={f16.dtype}"
        )
    out_channels, _, _, _, in_channels = f16.shape
    matrix = (
        f16.reshape(out_channels, 27, in_channels)
        .transpose(1, 0, 2)
        .reshape(27 * out_channels, in_channels)
    )
    return quantize_fp16_matrix(
        np.ascontiguousarray(matrix), group_size=group_size, bits=bits
    )


def _convert_flow_checkpoint(
    source: Path,
    destination: Path,
    quantization: Optional[Dict[str, Any]],
) -> None:
    import numpy as np

    tensors, _ = read_safetensors_raw(source)
    if not tensors:
        raise ValueError("empty flow checkpoint")

    out: Dict[str, Tuple[str, List[int], bytes]] = {}
    for name in sorted(tensors.keys()):
        if not is_valid_flow_tensor_name(name):
            raise ValueError(f"unexpected flow parameter: {name}")
        dtype, shape, raw = tensors[name]
        if dtype != "BF16":
            raise ValueError(f"expected BF16 flow tensor '{name}', got {dtype}")
        u16 = np.frombuffer(raw, dtype="<u2")
        if not u16.size or not np.isfinite(_bf16_u16_to_f32(u16)).all():
            raise ValueError(f"empty or nonfinite flow tensor: {name}")
        if quantization is not None and is_quantizable_flow_weight(name):
            if len(shape) != 2:
                raise ValueError(f"expected 2D flow weight '{name}', got shape {shape}")
            matrix = u16.reshape(shape)
            packed, scales, biases = quantize_bf16_matrix(
                matrix,
                group_size=quantization["groupSize"],
                bits=quantization["bits"],
            )
            prefix = name[:-len(".weight")]
            out[name] = ("U32", list(packed.shape), np.ascontiguousarray(packed, dtype="<u4").tobytes())
            out[f"{prefix}.scales"] = (
                "BF16",
                list(scales.shape),
                np.ascontiguousarray(scales, dtype="<u2").tobytes(),
            )
            out[f"{prefix}.biases"] = (
                "BF16",
                list(biases.shape),
                np.ascontiguousarray(biases, dtype="<u2").tobytes(),
            )
        else:
            out[name] = (dtype, shape, raw)

    if quantization is not None:
        metadata = {
            "format": "mlx",
            "quantization_mode": quantization["mode"],
            "quantization_bits": str(quantization["bits"]),
            "quantization_group_size": str(quantization["groupSize"]),
            "quantization_scope": QUANTIZATION_SCOPE_FLOW,
        }
    else:
        metadata = {"format": "mlx"}
    write_safetensors_raw(out, destination, metadata=metadata)


def _convert_sparse_unet_decoder(
    source: Path,
    destination: Path,
    quantization: Optional[Dict[str, Any]],
) -> None:
    import numpy as np

    tensors, _ = read_safetensors_raw(source)
    if not tensors:
        raise ValueError("empty sparse U-Net decoder checkpoint")

    out: Dict[str, Tuple[str, List[int], bytes]] = {}
    for name in sorted(tensors.keys()):
        dtype, shape, raw = tensors[name]
        if not name.startswith(("from_latent.", "output_layer.", "blocks.")):
            raise ValueError(f"unexpected sparse U-Net decoder parameter: {name}")
        if dtype != "F16":
            raise ValueError(f"expected F16 sparse U-Net decoder tensor '{name}', got {dtype}")
        arr = np.frombuffer(raw, dtype="<f2")
        if not arr.size or not np.isfinite(arr).all():
            raise ValueError(f"empty or nonfinite sparse U-Net decoder tensor: {name}")
        if quantization is not None and is_quantizable_decoder_weight(name):
            if is_quantizable_decoder_conv_weight(name):
                if len(shape) != 5:
                    raise ValueError(f"expected 5D conv weight '{name}', got shape {shape}")
                packed, scales, biases = quantize_fp16_conv_kernel(
                    arr.reshape(shape),
                    group_size=quantization["groupSize"],
                    bits=quantization["bits"],
                )
            else:
                if len(shape) != 2:
                    raise ValueError(f"expected 2D linear weight '{name}', got shape {shape}")
                packed, scales, biases = quantize_fp16_matrix(
                    arr.reshape(shape),
                    group_size=quantization["groupSize"],
                    bits=quantization["bits"],
                )
            prefix = name[:-len(".weight")]
            out[name] = ("U32", list(packed.shape), np.ascontiguousarray(packed, dtype="<u4").tobytes())
            out[f"{prefix}.scales"] = (
                "F16",
                list(scales.shape),
                np.ascontiguousarray(scales, dtype="<f2").tobytes(),
            )
            out[f"{prefix}.biases"] = (
                "F16",
                list(biases.shape),
                np.ascontiguousarray(biases, dtype="<f2").tobytes(),
            )
        else:
            out[name] = (dtype, shape, raw)

    if quantization is not None:
        metadata = {
            "format": "mlx",
            "quantization_mode": quantization["mode"],
            "quantization_bits": str(quantization["bits"]),
            "quantization_group_size": str(quantization["groupSize"]),
            "quantization_scope": QUANTIZATION_SCOPE_DECODER,
        }
    else:
        metadata = {"format": "mlx"}
    write_safetensors_raw(out, destination, metadata=metadata)


def convert_checkpoint_file(
    source: Path,
    destination: Path,
    *,
    key: str = "",
    quantization: Optional[Dict[str, Any]] = None,
) -> None:
    """Validate/convert one checkpoint, replacing `destination` only on success.

    Model identity comes from the bundle mapping, never a guessed source name.
    The Swift loaders verify full architecture keys, shapes, and dtypes.
    """
    spec = validate_quantization_spec(quantization)
    if key in FLOW_CHECKPOINT_KEYS:
        if source.resolve() == destination.resolve():
            raise ValueError("source and destination must differ")
        _convert_flow_checkpoint(source, destination, spec)
        return
    if key in SPARSE_UNET_DECODER_KEYS:
        if source.resolve() == destination.resolve():
            raise ValueError("source and destination must differ")
        _convert_sparse_unet_decoder(source, destination, spec)
        return
    if key != "sparse_structure_decoder":
        raise NotImplementedError(f"unsupported checkpoint: {key or 'unspecified'}")
    if spec is not None:
        raise ValueError("sparse_structure_decoder quantization is not supported")
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination must differ")

    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file

    converted = {}
    with safe_open(source, framework="numpy") as tensors:
        for raw in tensors.keys():
            name = raw
            for prefix in ("ss_decoder.", "decoder."):
                if name.startswith(prefix):
                    name = name[len(prefix):]
                    break
            if name.startswith("out_layer.0."):
                name = "out_norm." + name[len("out_layer.0."):]
            elif name.startswith("out_layer.2."):
                name = "out_conv." + name[len("out_layer.2."):]
            if name in converted:
                raise ValueError(f"duplicate decoder parameter: {name}")
            if not name.startswith(("input_layer.", "middle_block.", "blocks.", "out_norm.", "out_conv.")):
                raise ValueError(f"unexpected decoder parameter: {raw}")
            tensor = tensors.get_tensor(raw)
            if tensor.dtype not in (np.float16, np.float32) or tensor.ndim not in (1, 5):
                raise ValueError(f"unsupported decoder tensor: {raw}")
            if tensor.ndim == 5:
                tensor = tensor.transpose(0, 2, 3, 4, 1)
            # Upstream keeps the input/output projections and normalization
            # in FP32. Only convolutions inside the torso use FP16.
            full_precision = (name.startswith(("input_layer.", "out_norm.", "out_conv."))
                              or ".norm1." in name or ".norm2." in name)
            with np.errstate(over="ignore"):
                tensor = np.ascontiguousarray(tensor, dtype=np.float32 if full_precision else np.float16)
            if not tensor.size or not np.isfinite(tensor).all():
                raise ValueError(f"empty or nonfinite decoder tensor: {raw}")
            converted[name] = tensor

    if not converted:
        raise ValueError("empty decoder checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        output = Path(tmp) / "decoder.safetensors"
        save_file(converted, output, metadata={"format": "mlx"})
        output.replace(destination)


def write_bundle(
    output_dir: Path,
    pipeline: Dict[str, Any],
    pipeline_source: Optional[Path] = None,
    checkpoint_files: Optional[Dict[str, Path]] = None,
    *,
    quantization: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Writes manifest.json, normalization.json, pipeline.json, and optional weights.

    ``checkpoint_files`` maps a checkpoint key to a local source file. When
    ``quantization`` is provided, writes a formatVersion 2 manifest and passes
    the quantization spec to flow and sparse U-Net decoder checkpoints only
    (the sparse-structure FLiTo decoder is never quantized).
    """
    spec = validate_quantization_spec(quantization)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "weights").mkdir(exist_ok=True)

    manifest = build_manifest(pipeline, quantization=spec)
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1)
        handle.write("\n")

    normalization = extract_normalization(pipeline)
    with open(output_dir / "normalization.json", "w", encoding="utf-8") as handle:
        json.dump(normalization, handle, indent=1)
        handle.write("\n")

    if pipeline_source is not None:
        with open(pipeline_source, "r", encoding="utf-8") as handle:
            pipeline_text = handle.read()
        (output_dir / "pipeline.json").write_text(pipeline_text, encoding="utf-8")

    for key, source in (checkpoint_files or {}).items():
        entry = checkpoint_for_key(key)
        per_model_quant = spec if key in FLOW_CHECKPOINT_KEYS + SPARSE_UNET_DECODER_KEYS else None
        convert_checkpoint_file(
            source,
            output_dir / bundle_file_for(entry["source_stem"]),
            key=key,
            quantization=per_model_quant,
        )

    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-json", type=Path,
                        help="Path to upstream microsoft/TRELLIS.2-4B pipeline.json")
    parser.add_argument("--output", type=Path,
                        help="Bundle output directory")
    for key, flag in CLI_KEY_FLAGS.items():
        parser.add_argument(flag, type=Path, dest=key,
                            help=f"Local upstream safetensors for {key}")
    parser.add_argument("--quantize", type=int, choices=SUPPORTED_QUANT_BITS,
                        help="Affine quantization bit width (4 or 8) for flow and sparse U-Net decoder checkpoints")
    parser.add_argument("--group-size", type=int, choices=SUPPORTED_GROUP_SIZES, default=64,
                        help="Affine quantization group size (default 64)")
    parser.add_argument("--quantize-flow", nargs=2, metavar=("SRC", "DST"), type=Path,
                        help="Quantize a single flow safetensors checkpoint (requires --key and --quantize)")
    parser.add_argument("--quantize-decoder", nargs=2, metavar=("SRC", "DST"), type=Path,
                        help="Quantize a single sparse U-Net decoder checkpoint (requires --key and --quantize)")
    parser.add_argument("--key", choices=FLOW_CHECKPOINT_KEYS + SPARSE_UNET_DECODER_KEYS,
                        help="Checkpoint key for --quantize-flow / --quantize-decoder")
    parser.add_argument("--list-mapping", action="store_true",
                        help="Print the checkpoint mapping table and exit")
    args = parser.parse_args(argv)

    if args.list_mapping:
        for entry in CHECKPOINTS:
            print(f"{entry['key']}\t{entry['source_repository']}\t"
                  f"{entry['source_stem']}\t{entry.get('storage', entry['dtype'])}\t"
                  f"{bundle_file_for(entry['source_stem'])}")
        return 0

    quantization = (
        {"bits": args.quantize, "groupSize": args.group_size, "mode": "affine"}
        if args.quantize is not None
        else None
    )

    if args.quantize_flow is not None and args.quantize_decoder is not None:
        parser.error("--quantize-flow and --quantize-decoder are mutually exclusive")

    if args.quantize_flow is not None:
        if args.key not in FLOW_CHECKPOINT_KEYS or quantization is None:
            parser.error("--quantize-flow requires a flow --key and --quantize")
        src, dst = args.quantize_flow
        convert_checkpoint_file(src, dst, key=args.key, quantization=quantization)
        print(f"Wrote quantized {args.key} (q{quantization['bits']}g{quantization['groupSize']}) to {dst}")
        return 0

    if args.quantize_decoder is not None:
        if args.key not in SPARSE_UNET_DECODER_KEYS or quantization is None:
            parser.error("--quantize-decoder requires a sparse U-Net decoder --key and --quantize")
        src, dst = args.quantize_decoder
        convert_checkpoint_file(src, dst, key=args.key, quantization=quantization)
        print(f"Wrote quantized {args.key} (q{quantization['bits']}g{quantization['groupSize']}) to {dst}")
        return 0

    if args.pipeline_json is None or args.output is None:
        parser.error("--pipeline-json and --output are required unless --list-mapping, --quantize-flow, or --quantize-decoder is given")

    pipeline = load_pipeline_config(args.pipeline_json)
    files = {
        key: path
        for key in CLI_KEY_FLAGS
        if (path := getattr(args, key)) is not None
    }
    manifest = write_bundle(
        args.output,
        pipeline,
        pipeline_source=args.pipeline_json,
        checkpoint_files=files,
        quantization=quantization,
    )
    print(f"Wrote {args.output}: {len(files)} converted, {len(manifest['models'])} declared (formatVersion {manifest['formatVersion']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
