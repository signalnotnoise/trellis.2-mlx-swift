#!/usr/bin/env python3
"""Unit tests for scripts/convert_weights.py (stdlib + numpy only)."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import convert_weights as cw  # noqa: E402

FIXTURE_PIPELINE = (
    Path(__file__).resolve().parent.parent
    / "Tests" / "TRELLIS2RuntimeTests" / "Fixtures" / "pipeline.json"
)


def load_fixture_pipeline():
    with open(FIXTURE_PIPELINE, "r", encoding="utf-8") as handle:
        return json.load(handle)


class MappingTableTests(unittest.TestCase):
    def test_eight_checkpoints_with_unique_keys_stems_and_files(self):
        self.assertEqual(len(cw.CHECKPOINTS), 8)
        self.assertEqual(len({e["key"] for e in cw.CHECKPOINTS}), 8)
        self.assertEqual(len({e["source_stem"] for e in cw.CHECKPOINTS}), 8)
        files = [cw.bundle_file_for(e["source_stem"]) for e in cw.CHECKPOINTS]
        self.assertEqual(len(set(files)), 8)
        for name in files:
            self.assertTrue(name.startswith("weights/"))
            self.assertTrue(name.endswith(".safetensors"))

    def test_mapping_matches_upstream_pipeline_models(self):
        pipeline = load_fixture_pipeline()
        upstream = pipeline["args"]["models"]
        self.assertEqual(set(upstream.keys()), {e["key"] for e in cw.CHECKPOINTS})
        for key, upstream_path in upstream.items():
            entry = cw.checkpoint_for_key(key)
            self.assertTrue(
                upstream_path.endswith(entry["source_stem"]),
                f"{key}: upstream {upstream_path} should end with {entry['source_stem']}",
            )

    def test_ss_decoder_comes_from_trellis_image_large(self):
        entry = cw.checkpoint_for_key("sparse_structure_decoder")
        self.assertEqual(entry["source_repository"], "microsoft/TRELLIS-image-large")
        self.assertEqual(entry["source_stem"], "ss_dec_conv3d_16l8_fp16")
        for other in cw.CHECKPOINTS:
            if other["key"] != "sparse_structure_decoder":
                self.assertEqual(other["source_repository"], "microsoft/TRELLIS.2-4B")

    def test_dtypes_match_upstream_precision(self):
        for entry in cw.CHECKPOINTS:
            expected = "float16" if entry["source_stem"].endswith("fp16") else "bfloat16"
            self.assertEqual(entry["dtype"], expected, entry["key"])


class ManifestTests(unittest.TestCase):
    def test_manifest_shape_matches_swift_bundle_manifest(self):
        manifest = cw.build_manifest(load_fixture_pipeline())
        self.assertEqual(manifest["formatVersion"], 1)
        self.assertEqual(manifest["package"], "TRELLIS2")
        self.assertEqual(manifest["defaultPipelineType"], "1024_cascade")
        self.assertEqual(len(manifest["models"]), 8)
        for model in manifest["models"]:
            self.assertEqual(
                set(model.keys()),
                {"key", "file", "sourceRepository", "sourceStem"},
            )
            self.assertEqual(model["file"], cw.bundle_file_for(model["sourceStem"]))

    def test_normalization_extraction_is_exact(self):
        pipeline = load_fixture_pipeline()
        normalization = cw.extract_normalization(pipeline)
        args = pipeline["args"]
        np.testing.assert_allclose(
            normalization["shape_slat"]["mean"], args["shape_slat_normalization"]["mean"]
        )
        np.testing.assert_allclose(
            normalization["shape_slat"]["std"], args["shape_slat_normalization"]["std"]
        )
        np.testing.assert_allclose(
            normalization["tex_slat"]["mean"], args["tex_slat_normalization"]["mean"]
        )
        np.testing.assert_allclose(
            normalization["tex_slat"]["std"], args["tex_slat_normalization"]["std"]
        )
        self.assertEqual(len(normalization["shape_slat"]["mean"]), 32)
        self.assertEqual(len(normalization["tex_slat"]["std"]), 32)

    def test_write_bundle_writes_manifest_normalization_and_pipeline(self):
        pipeline = load_fixture_pipeline()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            manifest = cw.write_bundle(out, pipeline, pipeline_source=FIXTURE_PIPELINE)
            written_manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(written_manifest["models"], manifest["models"])
            written_norm = json.loads((out / "normalization.json").read_text())
            self.assertEqual(written_norm, cw.extract_normalization(pipeline))
            written_pipeline = json.loads((out / "pipeline.json").read_text())
            self.assertEqual(written_pipeline, pipeline)
            self.assertTrue((out / "weights").is_dir())


class SafetensorsHeaderTests(unittest.TestCase):
    def _write_synthetic_safetensors(self, path: Path) -> dict:
        header = {
            "weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
            "__metadata__": {"format": "pt"},
        }
        header_bytes = json.dumps(header).encode("utf-8")
        payload = np.zeros((2, 2), dtype=np.float32).tobytes()
        path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)
        return header

    def test_read_safetensors_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.safetensors"
            expected = self._write_synthetic_safetensors(path)
            header = cw.read_safetensors_header(path)
            self.assertEqual(header["weight"]["shape"], [2, 2])
            self.assertEqual(header["weight"]["dtype"], expected["weight"]["dtype"])

    def test_convert_checkpoint_file_is_an_honest_stub(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "synthetic.safetensors"
            self._write_synthetic_safetensors(source)
            with self.assertRaises(NotImplementedError):
                cw.convert_checkpoint_file(source, Path(tmp) / "out.safetensors")


if __name__ == "__main__":
    unittest.main()
