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

M0 scope: the checkpoint *mapping table* and the manifest / normalization
writing are real and unit-tested. Actually rewriting tensor payloads is
stubbed behind :func:`convert_checkpoint_file`, which reads the source
safetensors header for real and then raises ``NotImplementedError`` —
tensor transcoding (key remapping, dtype casts, sparse layout changes)
lands with the M1 model code, where it can be verified against it.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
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
    optional ``__metadata__`` entry. This part is real; payload transcoding
    is the stubbed part (see :func:`convert_checkpoint_file`).
    """
    with open(path, "rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError(f"{path}: too small to be a safetensors file")
        (header_length,) = struct.unpack("<Q", raw_length)
        header = handle.read(header_length)
        if len(header) != header_length:
            raise ValueError(f"{path}: truncated safetensors header")
    return json.loads(header.decode("utf-8"))


def convert_checkpoint_file(source: Path, destination: Path) -> None:
    """Converts one upstream checkpoint into bundle safetensors form.

    M0 stub: validates that the source is a readable safetensors file, then
    raises. Tensor payload conversion lands in M1 with the sparse-structure
    model it feeds.
    """
    read_safetensors_header(source)  # real validation of the input
    raise NotImplementedError(
        "tensor payload conversion is not implemented in M0; "
        f"refusing to copy {source} to {destination} unverified"
    )


def write_bundle(
    output_dir: Path,
    pipeline: Dict[str, Any],
    pipeline_source: Optional[Path] = None,
    checkpoint_files: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Writes manifest.json, normalization.json and pipeline.json.

    ``checkpoint_files`` maps a checkpoint key to a local source file. When
    a source is supplied, :func:`convert_checkpoint_file` is invoked (and
    currently raises ``NotImplementedError``); when it is not, the weights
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
        convert_checkpoint_file(source, output_dir / bundle_file_for(entry["source_stem"]))

    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-json", type=Path,
                        help="Path to upstream microsoft/TRELLIS.2-4B pipeline.json")
    parser.add_argument("--output", type=Path,
                        help="Bundle output directory")
    parser.add_argument("--list-mapping", action="store_true",
                        help="Print the checkpoint mapping table and exit")
    args = parser.parse_args(argv)

    if args.list_mapping:
        for entry in CHECKPOINTS:
            print(f"{entry['key']}\t{entry['source_repository']}\t"
                  f"{entry['source_stem']}\t{entry['dtype']}\t"
                  f"{bundle_file_for(entry['source_stem'])}")
        return 0

    if args.pipeline_json is None or args.output is None:
        parser.error("--pipeline-json and --output are required unless --list-mapping is given")

    pipeline = load_pipeline_config(args.pipeline_json)
    manifest = write_bundle(args.output, pipeline, pipeline_source=args.pipeline_json)
    print(f"Wrote bundle skeleton to {args.output} "
          f"({len(manifest['models'])} checkpoints declared; "
          "weights conversion is an M1 stub — see module docstring)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
