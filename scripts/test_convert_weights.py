#!/usr/bin/env python3
"""Unit tests for scripts/convert_weights.py (numpy + safetensors)."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load_file, save_file

sys.path.insert(0, os.path.dirname(__file__))
import compare_conditioner as conditioner  # noqa: E402
import compare_sparse_flow as flow  # noqa: E402
import compare_sparse_decoder as diagnostic  # noqa: E402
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
        self.assertEqual(entry["storage"], "float16+float32")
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

    def test_unspecified_checkpoint_still_refuses_unverified_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "synthetic.safetensors"
            self._write_synthetic_safetensors(source)
            with self.assertRaises(NotImplementedError):
                cw.convert_checkpoint_file(source, Path(tmp) / "out.safetensors")


class DecoderConversionTests(unittest.TestCase):
    def test_decoder_bundle_layout_dtype_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.safetensors"
            kernel = np.arange(48, dtype=np.float32).reshape(2, 3, 2, 2, 2)
            bias = np.array([1, -2], dtype=np.float16)
            kernel.flat[0] = 1.0001
            save_file({"ss_decoder.input_layer.weight": kernel,
                       "blocks.0.conv1.weight": kernel,
                       "blocks.0.norm1.weight": bias,
                       "decoder.out_layer.0.bias": bias,
                       "out_layer.2.weight": kernel}, source)
            output = Path(tmp) / "bundle"
            key = "sparse_structure_decoder"
            cw.write_bundle(output, load_fixture_pipeline(), FIXTURE_PIPELINE, {key: source})
            converted = load_file(output / cw.bundle_file_for(cw.checkpoint_for_key(key)["source_stem"]))
            self.assertEqual(set(converted), {"input_layer.weight", "out_norm.bias", "out_conv.weight",
                                              "blocks.0.conv1.weight", "blocks.0.norm1.weight"})
            for name in ("input_layer.weight", "out_conv.weight"):
                self.assertEqual(converted[name].dtype, np.float32)
                np.testing.assert_array_equal(converted[name], kernel.transpose(0, 2, 3, 4, 1))
            self.assertEqual(converted["blocks.0.norm1.weight"].dtype, np.float32)
            self.assertEqual(converted["blocks.0.conv1.weight"].dtype, np.float16)
            np.testing.assert_array_equal(converted["blocks.0.conv1.weight"],
                                          kernel.transpose(0, 2, 3, 4, 1).astype(np.float16))
            np.testing.assert_array_equal(converted["out_norm.bias"], bias)

    def test_conversion_failure_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.safetensors"
            output = Path(tmp) / "output.safetensors"
            output.write_bytes(b"original")
            for tensors in [
                {"blocks.0.conv1.bias": np.array([1e9], dtype=np.float32)},
                {"input_layer.weight": np.zeros((2, 2), dtype=np.float32)},
                {"out_layer.0.bias": np.zeros(2, dtype=np.float32),
                 "out_norm.bias": np.ones(2, dtype=np.float32)},
                {"unknown": np.zeros(2, dtype=np.float32)},
            ]:
                save_file(tensors, source)
                with self.assertRaises(ValueError):
                    cw.convert_checkpoint_file(source, output, key="sparse_structure_decoder")
                self.assertEqual(output.read_bytes(), b"original")
            with self.assertRaises(NotImplementedError):
                cw.convert_checkpoint_file(source, output, key="unknown_model")
            with self.assertRaises(ValueError):
                cw.convert_checkpoint_file(
                    source, output, key="sparse_structure_decoder",
                    quantization={"bits": 4, "groupSize": 64, "mode": "affine"},
                )
            self.assertEqual(output.read_bytes(), b"original")


class QuantizationAndFlowTests(unittest.TestCase):
    def _bf16_u16(self, arr: np.ndarray) -> np.ndarray:
        return cw._f32_to_bf16_u16(np.asarray(arr, dtype=np.float32))

    def test_quantize_bf16_matrix_shapes_and_edge_cases(self):
        rng = np.random.RandomState(7)
        mat = self._bf16_u16(rng.randn(16, 128) * 0.5)
        mat[0, :64] = 0
        mat[1, :64] = self._bf16_u16(np.full(64, 0.25, dtype=np.float32))
        for bits in (4, 8):
            for group_size in (32, 64, 128):
                packed, scales, biases = cw.quantize_bf16_matrix(mat, group_size=group_size, bits=bits)
                self.assertEqual(packed.dtype, np.uint32)
                self.assertEqual(packed.shape, (16, 128 * bits // 32))
                self.assertEqual(scales.dtype, np.uint16)
                self.assertEqual(scales.shape, (16, 128 // group_size))
                self.assertEqual(biases.dtype, np.uint16)
                self.assertEqual(biases.shape, (16, 128 // group_size))

        # Rejection checks
        for bad_mat, kwargs in (
            (np.zeros((4, 16), dtype=np.uint16), {"group_size": 64, "bits": 4}),
            (np.zeros((4, 64), dtype=np.float32), {"group_size": 64, "bits": 4}),
            (self._bf16_u16(np.full((4, 64), np.nan)), {"group_size": 64, "bits": 4}),
            (np.zeros((4, 64), dtype=np.uint16), {"group_size": 64, "bits": 3}),
            (np.zeros((4, 64), dtype=np.uint16), {"group_size": 16, "bits": 4}),
        ):
            with self.assertRaises(ValueError):
                cw.quantize_bf16_matrix(bad_mat, **kwargs)

    def test_raw_safetensors_roundtrip_bf16_and_u32(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.safetensors"
            u16 = self._bf16_u16(np.array([[1.0, -2.0], [0.5, 0.25]], dtype=np.float32))
            u32 = np.array([[0x01020304, 0xAABBCCDD]], dtype="<u4")
            tensors = {
                "a.bf16": ("BF16", [2, 2], u16.astype("<u2").tobytes()),
                "b.u32": ("U32", [1, 2], u32.tobytes()),
            }
            cw.write_safetensors_raw(tensors, path, metadata={"format": "mlx"})
            loaded, meta = cw.read_safetensors_raw(path)
            self.assertEqual(meta, {"format": "mlx"})
            self.assertEqual(loaded, tensors)

    def test_flow_conversion_and_quantization_preserves_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "flow.safetensors"
            dst = Path(tmp) / "out.safetensors"
            rng = np.random.RandomState(42)
            raw_tensors = {
                "input_layer.weight": ("BF16", [64, 8], self._bf16_u16(rng.randn(64, 8)).tobytes()),
                "blocks.0.self_attn.to_qkv.weight": ("BF16", [192, 64], self._bf16_u16(rng.randn(192, 64)).tobytes()),
                "blocks.0.self_attn.to_qkv.bias": ("BF16", [192], self._bf16_u16(rng.randn(192)).tobytes()),
                "blocks.0.norm2.weight": ("BF16", [64], self._bf16_u16(np.ones(64)).tobytes()),
            }
            cw.write_safetensors_raw(raw_tensors, src)

            # Unquantized pass-through
            cw.convert_checkpoint_file(src, dst, key="sparse_structure_flow_model")
            loaded, meta = cw.read_safetensors_raw(dst)
            self.assertEqual(meta, {"format": "mlx"})
            self.assertEqual(set(loaded.keys()), set(raw_tensors.keys()))

            # Q4 & Q8 quantization
            for bits in (4, 8):
                spec = {"bits": bits, "groupSize": 64, "mode": "affine"}
                cw.convert_checkpoint_file(src, dst, key="sparse_structure_flow_model", quantization=spec)
                qloaded, qmeta = cw.read_safetensors_raw(dst)
                self.assertEqual(qmeta, {
                    "format": "mlx",
                    "quantization_mode": "affine",
                    "quantization_bits": str(bits),
                    "quantization_group_size": "64",
                    "quantization_scope": "transformer_blocks",
                })
                self.assertEqual(qloaded["blocks.0.self_attn.to_qkv.weight"][0], "U32")
                self.assertEqual(qloaded["blocks.0.self_attn.to_qkv.scales"][0], "BF16")
                self.assertEqual(qloaded["blocks.0.self_attn.to_qkv.biases"][0], "BF16")
                self.assertEqual(qloaded["input_layer.weight"][0], "BF16")
                self.assertEqual(qloaded["blocks.0.self_attn.to_qkv.bias"][0], "BF16")

            # Failure preserves existing destination
            dst.write_bytes(b"sentinel")
            bad = dict(raw_tensors)
            bad["unexpected.weight"] = ("BF16", [2], self._bf16_u16(np.zeros(2)).tobytes())
            cw.write_safetensors_raw(bad, src)
            with self.assertRaises(ValueError):
                cw.convert_checkpoint_file(src, dst, key="sparse_structure_flow_model")
            self.assertEqual(dst.read_bytes(), b"sentinel")

            bad_dtype = dict(raw_tensors)
            bad_dtype["input_layer.weight"] = ("F32", [64, 8], np.zeros((64, 8), dtype="<f4").tobytes())
            cw.write_safetensors_raw(bad_dtype, src)
            with self.assertRaises(ValueError):
                cw.convert_checkpoint_file(src, dst, key="sparse_structure_flow_model")
            self.assertEqual(dst.read_bytes(), b"sentinel")

    def test_sparse_unet_decoder_passthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "shape_dec.safetensors"
            dst = Path(tmp) / "out.safetensors"
            raw_tensors = {
                "from_latent.weight": ("F16", [8, 4], np.zeros((8, 4), dtype="<f2").tobytes()),
                "output_layer.bias": ("F16", [7], np.ones(7, dtype="<f2").tobytes()),
            }
            cw.write_safetensors_raw(raw_tensors, src)
            cw.convert_checkpoint_file(src, dst, key="shape_slat_decoder")
            loaded, meta = cw.read_safetensors_raw(dst)
            self.assertEqual(meta, {"format": "mlx"})
            self.assertEqual(loaded, raw_tensors)

            # A quantized conversion of only excluded tensors keeps the payload
            # identical but records the decoder quantization header.
            cw.convert_checkpoint_file(
                src, dst, key="tex_slat_decoder",
                quantization={"bits": 4, "groupSize": 64, "mode": "affine"},
            )
            qloaded, qmeta = cw.read_safetensors_raw(dst)
            self.assertEqual(qloaded, raw_tensors)
            self.assertEqual(qmeta["quantization_scope"], "sparse_unet_decoder")

    def test_sparse_unet_decoder_quantization(self):
        rng = np.random.RandomState(11)
        def f16(shape):
            return (rng.randn(*shape) * 0.25).astype("<f2")
        raw_tensors = {
            "from_latent.weight": ("F16", [64, 32], f16((64, 32)).tobytes()),
            "from_latent.bias": ("F16", [64], f16((64,)).tobytes()),
            "output_layer.weight": ("F16", [7, 64], f16((7, 64)).tobytes()),
            "blocks.0.0.conv.weight": ("F16", [64, 3, 3, 3, 64], f16((64, 3, 3, 3, 64)).tobytes()),
            "blocks.0.0.conv.bias": ("F16", [64], f16((64,)).tobytes()),
            "blocks.0.0.mlp.0.weight": ("F16", [256, 64], f16((256, 64)).tobytes()),
            "blocks.0.0.mlp.2.weight": ("F16", [64, 256], f16((64, 256)).tobytes()),
            "blocks.0.0.norm.weight": ("F16", [64], f16((64,)).tobytes()),
            "blocks.0.1.conv1.weight": ("F16", [512, 3, 3, 3, 64], f16((512, 3, 3, 3, 64)).tobytes()),
            "blocks.0.1.conv2.weight": ("F16", [64, 3, 3, 3, 64], f16((64, 3, 3, 3, 64)).tobytes()),
            "blocks.0.1.to_subdiv.weight": ("F16", [8, 64], f16((8, 64)).tobytes()),
        }
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "shape_dec.safetensors"
            dst = Path(tmp) / "out.safetensors"
            cw.write_safetensors_raw(raw_tensors, src)
            for bits in (4, 8):
                spec = {"bits": bits, "groupSize": 64, "mode": "affine"}
                cw.convert_checkpoint_file(src, dst, key="shape_slat_decoder", quantization=spec)
                loaded, meta = cw.read_safetensors_raw(dst)
                self.assertEqual(meta, {
                    "format": "mlx",
                    "quantization_mode": "affine",
                    "quantization_bits": str(bits),
                    "quantization_group_size": "64",
                    "quantization_scope": "sparse_unet_decoder",
                })
                # Conv kernels flatten to [27 * Co, Ci * bits // 32] packed U32 + FP16 scales/biases.
                self.assertEqual(loaded["blocks.0.0.conv.weight"][:2], ("U32", [27 * 64, 64 * bits // 32]))
                self.assertEqual(loaded["blocks.0.0.conv.scales"][:2], ("F16", [27 * 64, 1]))
                self.assertEqual(loaded["blocks.0.0.conv.biases"][:2], ("F16", [27 * 64, 1]))
                self.assertEqual(loaded["blocks.0.1.conv1.weight"][:2], ("U32", [27 * 512, 64 * bits // 32]))
                self.assertEqual(loaded["blocks.0.0.mlp.0.weight"][:2], ("U32", [256, 64 * bits // 32]))
                self.assertEqual(loaded["blocks.0.0.mlp.2.scales"][:2], ("F16", [64, 4]))
                self.assertEqual(loaded["blocks.0.1.to_subdiv.weight"][:2], ("U32", [8, 64 * bits // 32]))
                # Excluded tensors stay byte-identical FP16.
                for name in ("from_latent.weight", "output_layer.weight",
                             "blocks.0.0.conv.bias", "blocks.0.0.norm.weight"):
                    self.assertEqual(loaded[name], raw_tensors[name])

            # Non-divisible conv input channels fail and preserve the destination.
            dst.write_bytes(b"sentinel")
            bad = dict(raw_tensors)
            bad["blocks.0.0.conv.weight"] = ("F16", [64, 3, 3, 3, 48], f16((64, 3, 3, 3, 48)).tobytes())
            cw.write_safetensors_raw(bad, src)
            with self.assertRaises(ValueError):
                cw.convert_checkpoint_file(
                    src, dst, key="shape_slat_decoder",
                    quantization={"bits": 4, "groupSize": 64, "mode": "affine"},
                )
            self.assertEqual(dst.read_bytes(), b"sentinel")

    def test_quantize_fp16_matrix_and_conv_kernel_shapes(self):
        rng = np.random.RandomState(3)
        mat = (rng.randn(16, 128) * 0.5).astype(np.float16)
        for bits in (4, 8):
            packed, scales, biases = cw.quantize_fp16_matrix(mat, group_size=64, bits=bits)
            self.assertEqual(packed.dtype, np.uint32)
            self.assertEqual(packed.shape, (16, 128 * bits // 32))
            self.assertEqual(scales.dtype, np.float16)
            self.assertEqual(scales.shape, (16, 2))
            self.assertEqual(biases.dtype, np.float16)
        kernel = (rng.randn(8, 3, 3, 3, 64) * 0.5).astype(np.float16)
        packed, scales, biases = cw.quantize_fp16_conv_kernel(kernel, group_size=64, bits=8)
        self.assertEqual(packed.shape, (27 * 8, 16))
        self.assertEqual(scales.shape, (27 * 8, 1))
        with self.assertRaises(ValueError):
            cw.quantize_fp16_matrix(np.zeros((4, 48), dtype=np.float16), group_size=64, bits=4)
        with self.assertRaises(ValueError):
            cw.quantize_fp16_conv_kernel(np.zeros((8, 3, 3, 64), dtype=np.float16))

    def test_numpy_fp16_quantization_matches_mlx_quantized_matmul(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed (expected on Ubuntu CI)")

        rng = np.random.RandomState(5)
        co, ci = 16, 128
        kernel = (rng.randn(co, 3, 3, 3, ci) * 0.25).astype(np.float16)
        x = (rng.randn(4, ci) * 0.5).astype(np.float16)
        offset = 13
        w_offset = kernel.reshape(co, 27, ci)[:, offset, :].astype(np.float32)
        y_ref = x.astype(np.float32) @ w_offset.T
        ref_rms = float(np.sqrt(np.mean(y_ref ** 2)))

        for bits, max_rel in ((8, 0.05), (4, 0.15)):
            packed, scales, biases = cw.quantize_fp16_conv_kernel(kernel, group_size=64, bits=bits)
            rows = slice(offset * co, (offset + 1) * co)
            y_q = np.array(mx.quantized_matmul(
                mx.array(x), mx.array(packed[rows]),
                scales=mx.array(scales[rows]), biases=mx.array(biases[rows]),
                transpose=True, group_size=64, bits=bits, mode="affine",
            ).astype(mx.float32))
            rel_rmse = float(np.sqrt(np.mean((y_ref - y_q) ** 2))) / ref_rms
            self.assertLess(rel_rmse, max_rel)

    def test_manifest_v1_vs_v2_and_cli_quantize_flow(self):
        pipeline = load_fixture_pipeline()
        v1 = cw.build_manifest(pipeline)
        self.assertEqual(v1["formatVersion"], 1)
        self.assertNotIn("quantization", v1)
        self.assertTrue(all("quantization" not in m for m in v1["models"]))

        spec = {"bits": 4, "groupSize": 64, "mode": "affine"}
        v2 = cw.build_manifest(pipeline, quantization=spec)
        self.assertEqual(v2["formatVersion"], 2)
        self.assertEqual(v2["quantization"], spec)
        quantized_keys = [m["key"] for m in v2["models"] if "quantization" in m]
        expected_quantized = [
            entry["key"]
            for entry in cw.CHECKPOINTS
            if entry["key"] in cw.FLOW_CHECKPOINT_KEYS + cw.SPARSE_UNET_DECODER_KEYS
        ]
        self.assertEqual(quantized_keys, expected_quantized)
        self.assertNotIn("sparse_structure_decoder", quantized_keys)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "flow.safetensors"
            dst = Path(tmp) / "flow-q8.safetensors"
            cw.write_safetensors_raw({
                "blocks.0.mlp.mlp.0.weight": ("BF16", [16, 64], self._bf16_u16(np.ones((16, 64))).tobytes()),
            }, src)
            rc = cw.main([
                "--quantize-flow", str(src), str(dst),
                "--key", "shape_slat_flow_model_512",
                "--quantize", "8", "--group-size", "64",
            ])
            self.assertEqual(rc, 0)
            loaded, meta = cw.read_safetensors_raw(dst)
            self.assertEqual(meta["quantization_bits"], "8")
            self.assertEqual(loaded["blocks.0.mlp.mlp.0.weight"][0], "U32")

            dec_src = Path(tmp) / "dec.safetensors"
            dec_dst = Path(tmp) / "dec-q4.safetensors"
            cw.write_safetensors_raw({
                "blocks.0.0.conv.weight": ("F16", [64, 3, 3, 3, 64], np.ones((64, 3, 3, 3, 64), dtype="<f2").tobytes()),
            }, dec_src)
            rc = cw.main([
                "--quantize-decoder", str(dec_src), str(dec_dst),
                "--key", "tex_slat_decoder",
                "--quantize", "4", "--group-size", "64",
            ])
            self.assertEqual(rc, 0)
            dloaded, dmeta = cw.read_safetensors_raw(dec_dst)
            self.assertEqual(dmeta["quantization_scope"], "sparse_unet_decoder")
            self.assertEqual(dloaded["blocks.0.0.conv.weight"][:2], ("U32", [27 * 64, 8]))

    def test_numpy_quantization_matches_mlx_quantized_matmul(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed (expected on Ubuntu CI)")

        rng = np.random.RandomState(123)
        w_f32 = (rng.randn(64, 128) * 0.25).astype(np.float32)
        w_u16 = self._bf16_u16(w_f32)
        w_mx = mx.array(cw._bf16_u16_to_f32(w_u16)).astype(mx.bfloat16)
        x_mx = mx.array(rng.randn(4, 128).astype(np.float32)).astype(mx.bfloat16)
        y_ref = np.array((x_mx @ w_mx.T).astype(mx.float32))
        ref_rms = float(np.sqrt(np.mean(y_ref ** 2)))

        for bits, max_rel in ((8, 0.05), (4, 0.15)):
            packed, s_u16, b_u16 = cw.quantize_bf16_matrix(w_u16, group_size=64, bits=bits)
            s_mx = mx.array(cw._bf16_u16_to_f32(s_u16)).astype(mx.bfloat16)
            b_mx = mx.array(cw._bf16_u16_to_f32(b_u16)).astype(mx.bfloat16)
            y_q = np.array(mx.quantized_matmul(
                x_mx, mx.array(packed), scales=s_mx, biases=b_mx,
                transpose=True, group_size=64, bits=bits, mode="affine",
            ).astype(mx.float32))
            rel_rmse = float(np.sqrt(np.mean((y_ref - y_q) ** 2))) / ref_rms
            self.assertLess(rel_rmse, max_rel)


class ConditionerMetricTests(unittest.TestCase):
    def test_trace_requires_normalized_pixel_and_feature_layouts(self):
        tokens = np.zeros((1, 1029, 1024), dtype=np.float32)
        pixels = np.zeros((1, 512, 512, 3), dtype=np.float32)
        trace = {"conditioning": tokens, "pixels": pixels}
        conditioner.validate(trace)
        for invalid in ({"conditioning": tokens}, dict(trace, noise=tokens),
                        dict(trace, pixels=pixels.transpose(0, 3, 1, 2)),
                        dict(trace, conditioning=tokens.astype(np.float16)),
                        dict(trace, conditioning=tokens[:, 5:])):
            with self.assertRaises(ValueError):
                conditioner.validate(invalid)
        pixels.flat[0] = np.nan
        with self.assertRaises(ValueError):
            conditioner.validate(trace)

    def test_token_metrics_reject_broadcasting_and_nonfinite_values(self):
        tokens = np.ones((1, 5, 8), dtype=np.float32)
        self.assertEqual(conditioner.compare(tokens, tokens * 3), {"rmse": 2, "max_abs": 2})
        for invalid in (tokens[:, :1], tokens * np.nan):
            with self.assertRaises(ValueError):
                conditioner.compare(tokens, invalid)


class SparseFlowMetricTests(unittest.TestCase):
    def test_reproducible_normalized_inputs(self):
        first = flow.inputs(42)
        second = flow.inputs(42)
        self.assertEqual(first["noise"].shape, (1, 16, 16, 16, 8))
        tokens = first["conditioning"]
        self.assertEqual(tokens.shape, (1, 1029, 1024))
        for key in ("conditioning", "noise"):
            self.assertEqual(first[key].dtype, np.float32)
            np.testing.assert_array_equal(first[key], second[key])
        np.testing.assert_allclose(tokens.mean(axis=-1), 0, atol=1e-6)
        np.testing.assert_allclose(tokens.std(axis=-1), 1, atol=1e-5)

    def test_zero_conditioning_preserves_seeded_noise(self):
        baseline = flow.inputs(42)
        blank = flow.inputs(42, zero_conditioning=True)
        np.testing.assert_array_equal(blank["noise"], baseline["noise"])
        np.testing.assert_array_equal(blank["conditioning"], np.zeros_like(baseline["conditioning"]))

    def test_trajectory_preserves_step_order_and_validates_intermediate_states(self):
        states = np.ones((12, *flow.SHAPE), dtype=np.float32)
        actual = states.copy()
        actual[2] *= 3
        steps = flow.trajectory_metrics(states, actual)
        self.assertEqual([row["step"] for row in steps], list(range(1, 13)))
        self.assertEqual([row["rmse"] for row in steps], [0, 0, 2] + [0] * 9)
        actual[2] = np.nan
        for invalid in (actual, states[:-1], states.astype(np.float16)):
            with self.assertRaises(ValueError):
                flow.trajectory_metrics(states, invalid)

    def test_replay_keeps_independent_latents_and_reports_local_errors(self):
        mlx = np.ones((12, *flow.SHAPE), dtype=np.float32)
        independent = mlx * 4
        replay = mlx * 2

        def sample(command, **kwargs):
            self.assertEqual(command[1], "--trace-sparse")
            save_file({"states": mlx}, command[-1])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            argv = ["compare_sparse_flow.py", "--cli", "cli", "--source", "flow.safetensors",
                    "--replay-mlx", "--output", str(root)]
            with patch.object(sys, "argv", argv), patch.object(flow.subprocess, "run", sample), \
                    patch.object(flow, "reference", side_effect=[independent, replay]) as predict, \
                    patch("builtins.print") as output:
                flow.main()
            np.testing.assert_array_equal(predict.call_args.kwargs["replay"], mlx)
            report = json.loads(output.call_args.args[0])
            self.assertEqual(report["rmse"], 3)
            self.assertEqual([row["local_rmse"] for row in report["steps"]], [1] * 12)
            for name, states in (("mlx", mlx), ("torch", independent)):
                latent = load_file(root / f"{name}.safetensors")["latent"]
                np.testing.assert_array_equal(latent, states[-1])
            np.testing.assert_array_equal(load_file(root / "torch-replay.safetensors")["states"], replay)

    def test_paired_trace_replays_each_build_from_its_own_states(self):
        current, old = Path("current").resolve(), Path("old").resolve()
        states = np.ones((12, *flow.SHAPE), dtype=np.float32)
        traces = {current: states * 2, old: states * 5}
        decoded = []

        def invoke(command, **kwargs):
            cli, operation, _, data, output = command
            if operation == "--trace-sparse":
                save_file({"states": traces[cli]}, output)
                return
            self.assertEqual((cli, operation), (current, "--decode-sparse"))
            decoded.append(data.stem)
            latent = load_file(data)["latent"]
            save_file({"logits": latent}, output)

        def compare(expected, observed):
            return {"difference": float((observed["logits"] - expected).mean())}

        argv = ["compare_sparse_flow.py", "--source", "flow.safetensors", "--cli", "current",
                "--baseline-cli", "old", "--trace-baseline", "--replay-mlx", "--decoder", "decoder.safetensors"]
        with patch.object(sys, "argv", argv), patch.object(flow.subprocess, "run", invoke), \
                patch.object(flow, "convert_checkpoint_file"), patch.object(flow, "compare_grids", compare), \
                patch.object(flow, "reference", side_effect=[states, states * 3, states * 7]) as predict, \
                patch("builtins.print") as output:
            flow.main()
        self.assertEqual(predict.call_count, 3)
        for call, cli in zip(predict.call_args_list[1:], (current, old)):
            np.testing.assert_array_equal(call.kwargs["replay"], traces[cli])
        report = json.loads(output.call_args.args[0])
        self.assertEqual(report["steps"][-1]["local_rmse"], 1)
        self.assertEqual(report["baseline"]["steps"][-1]["local_rmse"], 2)
        self.assertEqual(report["steps"][-1]["propagated_rmse"], 2)
        self.assertEqual(report["baseline"]["steps"][-1]["propagated_rmse"], 6)
        self.assertEqual(set(decoded), {"mlx", "torch", "baseline", "replay", "baseline-replay"})
        grids = report["shared_mlx_decoder"]
        self.assertEqual(grids["difference"], 1)
        self.assertEqual(grids["baseline"]["difference"], 4)
        self.assertEqual(grids["last_step_replay"]["difference"], -1)
        self.assertEqual(grids["baseline"]["last_step_replay"]["difference"], -2)

    def test_direct_coordinates_require_exact_grid_layout_and_order(self):
        rows = np.array([[0, 1, 2, 3], [0, 1, 2, 4]], dtype=np.int32)
        empty = np.empty((0, 4), dtype=np.int32)
        staged = {"coords_32": rows, "coords_64": empty}
        self.assertEqual(flow.verify_coordinates({"coords_32": rows}, staged),
                         {"grid": "coords_32", "matched_rows": 2})
        self.assertEqual(flow.verify_coordinates({"coords_64": empty}, staged)["matched_rows"], 0)
        for bad in (staged, {}, {"coords_16": rows}, {"coords_32": rows[::-1]},
                    {"coords_32": rows.astype(np.float32)}, {"coords_64": empty.ravel()}):
            with self.assertRaises(ValueError):
                flow.verify_coordinates(bad, staged)

    def test_baseline_reuses_inputs_reference_and_current_decoder(self):
        current, old = Path("current").resolve(), Path("old").resolve()
        samples = []
        decodes = []
        reference = np.ones(flow.SHAPE, dtype=np.float32)

        def invoke(command, **kwargs):
            cli, operation, checkpoint, data, output = command
            if operation == "--sample-sparse":
                samples.append((cli, checkpoint, data))
                save_file({"latent": reference * (2 if cli == current else 4)}, output)
                return
            self.assertEqual(operation, "--decode-sparse")
            decodes.append((cli, checkpoint))
            occupied = data.stem != "baseline"
            logits = np.zeros((1, 64, 64, 64, 1), dtype=np.float32)
            logits.flat[0] = int(occupied)
            coords = np.zeros((int(occupied), 4), dtype=np.int32)
            save_file({"logits": logits, "coords_32": coords, "coords_64": coords.copy()}, output)

        argv = ["compare_sparse_flow.py", "--source", "flow.safetensors", "--cli", "current",
                "--baseline-cli", "old", "--decoder", "decoder.safetensors", "--zero-conditioning"]
        with patch.object(sys, "argv", argv), patch.object(flow.subprocess, "run", invoke), \
                patch.object(flow, "convert_checkpoint_file") as convert, \
                patch.object(flow, "reference", return_value=reference) as predict, \
                patch("builtins.print") as output:
            flow.main()
        predict.assert_called_once()
        convert.assert_called_once()
        self.assertEqual([entry[0] for entry in samples], [current, old])
        self.assertEqual(samples[0][1:], samples[1][1:])
        self.assertEqual(decodes, [(current, convert.call_args.args[1])] * 3)
        report = json.loads(output.call_args.args[0])
        self.assertEqual(report["rmse"], 1)
        self.assertEqual(report["baseline"]["rmse"], 3)
        grids = report["shared_mlx_decoder"]
        self.assertEqual(grids["64"]["iou"], 1)
        self.assertEqual(grids["baseline"]["64"]["iou"], 0)

    def test_fp32_reference_flag_forwarded_and_validated(self):
        states = np.ones((12, *flow.SHAPE), dtype=np.float32)

        def sample(command, **kwargs):
            key = "states" if command[1] == "--trace-sparse" else "latent"
            value = states if key == "states" else states[-1]
            save_file({key: value}, command[-1])

        base_argv = ["compare_sparse_flow.py", "--cli", "cli", "--source", "flow.safetensors"]
        with patch.object(sys, "argv", base_argv), patch.object(flow.subprocess, "run", sample), \
                patch.object(flow, "reference", return_value=states[-1]) as predict, \
                patch("builtins.print") as output:
            flow.main()
        predict.assert_called_once()
        self.assertFalse(predict.call_args.kwargs["fp32"])
        self.assertEqual(json.loads(output.call_args.args[0])["reference_dtype"], "bfloat16")

        fp32_argv = [*base_argv, "--fp32-reference", "--replay-mlx"]
        with patch.object(sys, "argv", fp32_argv), patch.object(flow.subprocess, "run", sample), \
                patch.object(flow, "reference", side_effect=[states, states]) as predict, \
                patch("builtins.print") as output:
            flow.main()
        self.assertEqual(predict.call_count, 2)
        for call in predict.call_args_list:
            self.assertTrue(call.kwargs["fp32"])
        self.assertEqual(json.loads(output.call_args.args[0])["reference_dtype"], "float32")

        for bad in (["--fp32-reference", "--blocks-from", "/tmp/x"],
                    ["--fp32-reference", "--resume-from", "/tmp/x", "--resume-after", "1"]):
            with patch.object(sys, "argv", [*base_argv, *bad]), \
                    patch("sys.stderr"), self.assertRaises(SystemExit):
                flow.main()

    def test_restart_uses_post_step_state_and_original_tokens(self):
        states = np.zeros((12, *flow.SHAPE), dtype=np.float32)
        states[8] = 9
        states[-1] = 12
        tokens = np.ones((1, 2, 1024), dtype=np.float32)

        def invoke(command, **kwargs):
            self.assertEqual(command[1], "--sample-sparse")
            self.assertEqual(command[-2:], ["--resume-after", "9"])
            batch = load_file(command[3])
            np.testing.assert_array_equal(batch["noise"], states[8])
            np.testing.assert_array_equal(batch["conditioning"], tokens)
            save_file({"latent": states[-1]}, command[4])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file({"conditioning": tokens, "noise": states[0]}, root / "inputs.safetensors")
            save_file({"states": states}, root / "torch-trace.safetensors")
            argv = ["compare_sparse_flow.py", "--cli", "cli", "--source", "flow.safetensors",
                    "--resume-from", tmp, "--resume-after", "9"]
            with patch.object(sys, "argv", argv), patch.object(flow.subprocess, "run", invoke), \
                    patch.object(flow, "reference") as predict, patch("builtins.print") as output:
                flow.main()
            predict.assert_not_called()
            report = json.loads(output.call_args.args[0])
            self.assertEqual(report["completed_by_torch"], 9)
            self.assertEqual(report["rmse"], 0)

    def test_block_probe_uses_step_eleven_and_preserves_conditioning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = flow.inputs(42)
            states = np.zeros((12, *flow.SHAPE), dtype=np.float32)
            states[-2] = 11
            save_file(batch, root / "inputs.safetensors")
            trace = root / "mlx-trace.safetensors"
            save_file({"states": states}, trace)
            probe = flow.block_inputs(root)
            np.testing.assert_array_equal(probe["noise"], states[-2])
            np.testing.assert_array_equal(probe["conditioning"], batch["conditioning"])
            save_file({"states": states[:-1]}, trace)
            with self.assertRaises(ValueError):
                flow.block_inputs(root)

    def test_block_metrics_use_mlx_rms_and_reject_invalid_values(self):
        a = np.ones((1, 2, 3), dtype=np.float32)
        self.assertEqual(flow.block_metrics(a, 2 * a), {"rmse": 1, "relative_rmse": 0.5})
        self.assertIsNone(flow.block_metrics(a, a * 0)["relative_rmse"])
        for bad in (a.ravel(), a * np.nan):
            with self.assertRaises(ValueError):
                flow.block_metrics(bad, a)

    def test_metrics_distinguish_scale_direction_and_invalid_data(self):
        a = np.ones(flow.SHAPE, dtype=np.float32)
        report = flow.metrics(a, -2 * a)
        self.assertEqual(report["rmse"], 3)
        self.assertEqual(report["max_abs"], 3)
        self.assertAlmostEqual(report["cosine"], -1)
        self.assertIsNone(flow.metrics(a, a * 0)["cosine"])
        for bad in (a.ravel(), a.astype(np.float16), a * np.nan):
            with self.assertRaises(ValueError):
                flow.metrics(a, bad)


class DecoderMetricTests(unittest.TestCase):
    def test_empty_union_and_pooling(self):
        expected = np.zeros((1, 64, 64, 64, 1), dtype=np.float32)
        actual = expected.copy()
        empty = np.empty((0, 4), dtype=np.int32)
        data = {"logits": actual, "coords_32": empty, "coords_64": empty}
        report = diagnostic.compare(expected, data)
        self.assertIsNone(report["64"]["iou"])
        self.assertEqual(report["rmse"], 0)
        actual[0, 1, 1, 1, 0] = 1
        expected[0, 0, 0, 0, 0] = 1
        with self.assertRaises(ValueError):
            diagnostic.compare(expected, data)
        data["coords_32"] = np.array([[0, 0, 0, 0]], dtype=np.int32)
        data["coords_64"] = np.array([[0, 1, 1, 1]], dtype=np.int32)
        report = diagnostic.compare(expected, data)
        self.assertEqual(report["64"]["disagreements"], 2)
        self.assertEqual(report["64"]["iou"], 0)
        self.assertEqual(report["32"]["iou"], 1)
        self.assertEqual(report["max_abs"], 1)


if __name__ == "__main__":
    unittest.main()
