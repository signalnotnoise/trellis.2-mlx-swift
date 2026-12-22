#!/usr/bin/env python3
"""Convert upstream TRELLIS.2 checkpoints into a TRELLIS2Runtime bundle.

The bundle layout written here is the compatibility contract decoded by
``Sources/TRELLIS2Runtime/PipelineManifest.swift`` (``BundleManifest``):

    <output>/
        manifest.json        # formatVersion, package, models[]
        normalization.json   # shape_slat / tex_slat mean+std from pipeline.json
        pipeline.json        # verbatim copy of the upstream pipeline.json
        weights/
            <upstream stem>.safetensors   # one file per checkpoint

M1 supports local sparse-structure decoder conversion via --ss-decoder.
Other payloads remain unsupported. Swift verifies exact model keys and shapes.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

FORMAT_VERSION = 1
PACKAGE_NAME = "TRELLIS2"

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


def build_manifest(pipeline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Builds the bundle ``manifest.json`` document.

    The ``models`` entries match Swift ``BundleModelEntry`` field-for-field
    (``key``, ``file``, ``sourceRepository``, ``sourceStem``).
    """
    models = [
        {
            "key": entry["key"],
            "file": bundle_file_for(entry["source_stem"]),
            "sourceRepository": entry["source_repository"],
            "sourceStem": entry["source_stem"],
        }
        for entry in CHECKPOINTS
    ]
    manifest: Dict[str, Any] = {
        "formatVersion": FORMAT_VERSION,
        "package": PACKAGE_NAME,
        "models": models,
    }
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


def convert_checkpoint_file(source: Path, destination: Path, *, key: str = "") -> None:
    """Write a channel-last mixed-precision decoder checkpoint, replacing only on success.

    Model identity comes from the bundle mapping, never a guessed source name.
    The Swift decoder checks the full architecture when loading the result.
    """
    if key != "sparse_structure_decoder":
        raise NotImplementedError(f"unsupported checkpoint: {key or 'unspecified'}")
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
) -> Dict[str, Any]:
    """Writes manifest.json, normalization.json and pipeline.json.

    ``checkpoint_files`` maps a checkpoint key to a local source file. When
    a source is supplied, :func:`convert_checkpoint_file` is invoked.
    When no source is supplied, the weights
    file is simply absent and the Swift bundle check will report it missing.
    Returns the manifest dict that was written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "weights").mkdir(exist_ok=True)

    manifest = build_manifest(pipeline)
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
        convert_checkpoint_file(source, output_dir / bundle_file_for(entry["source_stem"]), key=key)

    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-json", type=Path,
                        help="Path to upstream microsoft/TRELLIS.2-4B pipeline.json")
    parser.add_argument("--output", type=Path,
                        help="Bundle output directory")
    parser.add_argument("--ss-decoder", type=Path, help="Local upstream sparse decoder safetensors")
    parser.add_argument("--list-mapping", action="store_true",
                        help="Print the checkpoint mapping table and exit")
    args = parser.parse_args(argv)

    if args.list_mapping:
        for entry in CHECKPOINTS:
            print(f"{entry['key']}\t{entry['source_repository']}\t"
                  f"{entry['source_stem']}\t{entry.get('storage', entry['dtype'])}\t"
                  f"{bundle_file_for(entry['source_stem'])}")
        return 0

    if args.pipeline_json is None or args.output is None:
        parser.error("--pipeline-json and --output are required unless --list-mapping is given")

    pipeline = load_pipeline_config(args.pipeline_json)
    files = {"sparse_structure_decoder": args.ss_decoder} if args.ss_decoder else {}
    manifest = write_bundle(args.output, pipeline, pipeline_source=args.pipeline_json,
                            checkpoint_files=files)
    print(f"Wrote {args.output}: {len(files)} converted, {len(manifest['models'])} declared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
