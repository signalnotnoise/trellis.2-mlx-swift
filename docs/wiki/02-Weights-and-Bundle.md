# 02 — Weights and Bundle

## The 8 checkpoints

| Key | Source repo | Stem | Dtype |
| --- | --- | --- | --- |
| sparse_structure_flow_model | microsoft/TRELLIS.2-4B | ss_flow_img_dit_1_3B_64_bf16 | bfloat16 |
| sparse_structure_decoder | microsoft/TRELLIS-image-large | ss_dec_conv3d_16l8_fp16 | float16 |
| shape_slat_flow_model_512 | microsoft/TRELLIS.2-4B | slat_flow_img2shape_dit_1_3B_512_bf16 | bfloat16 |
| shape_slat_flow_model_1024 | microsoft/TRELLIS.2-4B | slat_flow_img2shape_dit_1_3B_1024_bf16 | bfloat16 |
| shape_slat_decoder | microsoft/TRELLIS.2-4B | shape_dec_next_dc_f16c32_fp16 | float16 |
| tex_slat_flow_model_512 | microsoft/TRELLIS.2-4B | slat_flow_imgshape2tex_dit_1_3B_512_bf16 | bfloat16 |
| tex_slat_flow_model_1024 | microsoft/TRELLIS.2-4B | slat_flow_imgshape2tex_dit_1_3B_1024_bf16 | bfloat16 |
| tex_slat_decoder | microsoft/TRELLIS.2-4B | tex_dec_next_dc_f16c32_fp16 | float16 |

This table is the single mapping implemented by
`scripts/convert_weights.py` (`CHECKPOINTS`) and mirrored by
`BundleManifest.requiredModels` in Swift. The Python tests assert the
two agree with upstream `pipeline.json`.

## Bundle layout (compatibility contract, formatVersion 1)

```
bundle/
  manifest.json        # {formatVersion, package, models[{key, file, sourceRepository, sourceStem}]}
  normalization.json   # {shape_slat: {mean, std}, tex_slat: {mean, std}}
  pipeline.json        # verbatim upstream copy
  weights/<stem>.safetensors
```

`TRELLIS2CLI --check-bundle <dir>` and `BundleManifest.check` validate
the TRELLIS2 v1 identity, unique keys, canonical checkpoint metadata
and eight regular files within the bundle. Missing entries are reported in
upstream order. M0 checks neither the tensor contents nor the two JSON
sidecars. Separately, PipelineManifest.decode checks sampler settings
and 32 finite means and positive scales per normalization block. Weights are never committed to this repo.

## Conversion status

M0: the mapping table, manifest writing, normalization extraction, and
safetensors header reading are real and tested. Tensor payload
conversion is stubbed behind `convert_checkpoint_file`, which validates
the source header and raises `NotImplementedError`. Payload conversion
lands in M1 alongside the first model that consumes it, and every load
then verifies with `[.shapeMismatch, .noUnusedKeys, .allModelKeysSet]`
(see `docs/CODING-STANDARDS.md` §4).

## Licenses

TRELLIS.2 weights are MIT (Microsoft). DINOv3 and RMBG-2.0 are **not**
part of the 8-checkpoint bundle and keep their own licenses — see
`NOTICE`. Quantized bundles are M4 work.
