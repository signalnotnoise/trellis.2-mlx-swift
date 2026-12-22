# 03 — Build, CI, and Testing

## The xcodebuild rule

Never `swift build` / `swift test`: they omit MLX's `default.metallib`
and the GPU stream fails to initialise. Always:

```bash
./run_tests.sh
./run_tests.sh --provider
xcodebuild build -scheme TRELLIS2CLI -destination 'platform=macOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme TRELLIS2-Package -destination 'platform=macOS' -skipPackagePluginValidation -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

## CI

`.github/workflows/ci.yml` has two jobs:

- **macos** — GitHub-hosted `macos-26`, Xcode 26.5 selected explicitly,
  Metal toolchain ensured, `xcodebuild build` for `TRELLIS2CLI` and
  `xcodebuild test` for the `TRELLIS2-Package` and `TRELLIS2Integration` schemes.
  The provider suite registers with a real MLX3DSession, uses temporary
  empty checkpoints and checks request errors and synthetic geometry.
  Only the integration package resolves MLX3DRuntime. Both use FLiToRuntime.
- **docs** — Ubuntu: installs numpy and safetensors and runs
  `python3 -m unittest scripts/test_convert_weights.py`.

CI is the compiler of record. (The M0 scaffold was authored on a Linux
VM with no Swift toolchain; the Swift suite is unverified until the
first CI run or a Studio build.)

## Tests

Swift (`Tests/TRELLIS2RuntimeTests/`), all deterministic — no network,
no weights, no live model:

- `TRELLIS2ConfigurationTests` — exact sampler presets, pipeline-type
  raw values and sparse-structure resolutions, normalization vectors
  against `Fixtures/normalization.json`, normalize/denormalize round trip.
- `SparseTensorTests` — canonical sort, dedup keeping the first feature
  row, ordering.
- `FlowEulerSamplerTests` — schedule endpoints/monotonicity, the
  `rescale_t` warp against the upstream formula, guidance-interval
  inclusivity, the Euler update.
- `PipelineManifestTests` — decoding `Fixtures/pipeline.json` (a copy
  of upstream), decoded presets == Swift presets, required checkpoint
  stems, bundle check on missing/complete/incomplete bundles, and the
  honest `generate()` stub error.

- `MLXFlowEulerSamplerTests` — two-batch NumPy reference, interval and
  time scaling, negative-only guidance, bad shape and nonfinite output.
- `ConditioningImageTests` — alpha threshold, bounded callback input,
  normalization and a transparent image through three reduced checkpoints.
  A constant decoder bias checks grid extraction, not learned geometry.
- `DINOv3ConditionerTests` — independent synthetic key layout, invalid
  tensors, class/register order, patch rotation and final normalization.
- `SparseStructureFlowModelTests` — expand the global and first-block
  shapes from the [original header](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors)
  across 30 blocks. Verify 640 parameter paths, XYZ rotations, rejection
  of incompatible weights and a two-step synthetic BF16 flow against a
  NumPy reference with a root mean square error limit of 0.06.
- `SparseStructureStageTests` — mixed and legacy FP16 decoder load and forward,
  invalid weights, axis order, threshold and pooling.

Python (`scripts/test_convert_weights.py`): mapping-table integrity,
agreement with upstream `pipeline.json`, manifest shape, exact
normalization extraction, bundle writing, safetensors header reading,
decoder layout conversion, failed-write preservation and unsupported keys.

## Manual decoder comparison

Run separately from CI using a local original checkpoint, the Xcode-built
CLI and a Python environment with PyTorch, safetensors and NumPy.

```bash
python3 scripts/compare_sparse_decoder.py --cli /path/to/TRELLIS2CLI \
  --source /path/to/ss_dec_conv3d_16l8_fp16.safetensors --seed 42 --scale 2
```

Pass `--latent latent.safetensors` to use a saved sampler output instead
of noise. Temporary conversion and output files are removed on exit.
The CPU reference follows the [TRELLIS decoder](https://github.com/microsoft/TRELLIS/blob/main/trellis/models/sparse_structure_vae.py)
in channel-first order. CPU convolutions accumulate in FP32 and round
to the input dtype at each layer. MLX uses the converted mixed-precision
checkpoint. The script checks exported coordinates against the MLX
logits, then reports logit errors and occupied-set intersection over union
(IoU) against PyTorch. Empty unions report null. No parity cutoff is imposed.

Local run on Apple M3 Max, Xcode 27.0 beta, PyTorch 2.11.0, 2026-12-22.
The [original file](https://huggingface.co/microsoft/TRELLIS-image-large/blob/25e0d31ffbebe4b5a97464dd851910efc3002d96/ckpts/ss_dec_conv3d_16l8_fp16.safetensors)
matched SHA-256 `1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a`.
Seed 42 at scale 1 yielded two empty grids. Scale 2 exercised positive
and negative logits. These inputs are synthetic and do not establish
real-image quality or equivalence to upstream CUDA kernels.

| Seed | Logit RMSE | Max absolute error | 32³ differences | 32³ IoU | 64³ differences | 64³ IoU |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.05085 | 0.58348 | 0 | 1.000000 | 8 | 0.999381 |
| 43 | 0.05063 | 0.50043 | 4 | 0.998906 | 10 | 0.999231 |
| 44 | 0.04946 | 0.45797 | 1 | 0.999680 | 9 | 0.999157 |
