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
