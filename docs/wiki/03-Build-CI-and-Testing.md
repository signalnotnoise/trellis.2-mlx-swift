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

`.github/workflows/ci.yml` has two default GitHub-hosted jobs plus one
optional self-hosted Mac Studio job (matching the HybridMetal / SpatialRig
dual-lane pattern):

- **macos** — GitHub-hosted `macos-26`, Xcode 26.5 selected explicitly,
  Metal toolchain ensured, `xcodebuild build` for `TRELLIS2CLI` and
  `xcodebuild test` for the `TRELLIS2-Package` scheme, plus
  `./run_tests.sh --provider` for the `TRELLIS2Integration-Package`
  scheme. The provider suite registers with a real MLX3DSession, uses
  temporary empty checkpoints and checks request errors and synthetic
  geometry. Since D34 the root package itself declares the
  `TRELLIS2Provider` product and resolves MLX3DRuntime; the nested
  `Integrations/MLX3D` package is a tests-only harness. Both use
  FLiToRuntime.
- **docs** — Ubuntu: installs numpy and safetensors and runs
  `python3 -m unittest scripts/test_convert_weights.py`.
- **self-hosted** — optional `[self-hosted, macOS, mac-studio]` lane
  running under `environment: mac-studio`. It executes the same
  `TRELLIS2CLI` build, `TRELLIS2-Package` test, and
  `TRELLIS2Integration-Package` provider test via `xcodebuild`, with
  per-run scratch isolation (`derived`, `provider-derived`,
  `source-packages`, `provider-source-packages`, `package-cache`,
  `tmp`, `module-cache`) managed by `.github/scripts/ci-workspace.sh`
  under `.trellis2-ci/${TRELLIS2_RUN_SCOPE}`. Cleanup runs `if: always()`
  and removes the scratch directory plus checkout-local `.build`,
  `.swiftpm`, `Package.resolved`, and `Integrations/MLX3D/Package.resolved`.
  To activate it, register a repo-level runner labeled
  `[self-hosted, macOS, mac-studio]` on
  `signalnotnoise/trellis.2-mlx-swift`, configure required-reviewer and
  branch-policy protection on the `mac-studio` GitHub Environment, and
  set repository variable `ENABLE_STUDIO_CI=true`. Fork PRs and
  `dependabot[bot]` PRs are excluded and `pull_request_target` is never
  used.

CI is the compiler of record. Local Xcode runs also exercise Metal.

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
  stems, bundle check on missing/complete/incomplete bundles, bundle
  formatVersion 2 quantization validation (v1 with quantization fields
  and invalid v2 specs rejected, quantized v2 bundle accepted), and
  `generate()` validation errors (unreadable image data, missing
  external DINOv3 checkpoint).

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
- `SLatFlowModelTests` — upstream `shape-slat-flow-shapes.json` 640-tensor
  match (plus 64ch texture layout), sparse 3D RoPE equivalence against the
  dense 16³ grid and arbitrary coordinates, reduced 4-step shape SLat
  sampling against an independent PyTorch reference (`ddof = 0`),
  `concatConditioning` for texture flow dimensions, and strict weight/input
  rejection.
- `ShapeSLatStageTests` — float32 `denormalize`/`normalize` round-trip,
  1024² DINOv3 conditioning and size validation, end-to-end reduced image
  to shape SLat at 512² and 1024², end-to-end `generateMesh` across
  `512`, `1024`, `1024_cascade`, and `1536_cascade` (including token-budget
  step-down, determinism, and `ShapePipelineCheckpoints` bundle lookup),
  `ShapeSLatStage.decode`, and `ShapeSLatDiagnostics` sample/decode
  round-trips plus non-canonical/duplicate/batch-nonzero coordinate rejection.
- `SparseConv3dTests` — submanifold 3×3×3 sparse convolution against an
  exact dense 3D reference (FP16 and FP32 accumulation), empty neighbor
  handling, `SparseChannel2Spatial(2)` bit ordering and feature gather,
  and invalid/empty subdivision mask rejection.
- `FlexiDualGridDecoderTests` — `shape-decoder-shapes.json` expansion to
  292 shape / 284 texture tensor keys, reduced shape decoder parity
  against an independent PyTorch reference (exact 14 coordinates and
  `[14, 7]` FP32 output), dual-grid post-processing, `decodeMesh()`
  equivalence, `upsample()` early stop, texture `guideSubdivisions`
  consumption, cascade coordinate quantization and token-budget
  step-down, and strict weight/input validation.
- `DualGridMeshExtractorTests` — exact 9-voxel / 12-triangle match
  against upstream `o_voxel.convert.flexible_dual_grid_to_mesh`,
  normal-alignment fallback (`splitWeights: nil`), empty input,
  undirected-incidence manifold hole filling (closing small holes,
  preserving large holes, ignoring mixed-winding interior edges), and
  input validation.
- `SparseVoxelSamplerTests` — exact `nearest` and `trilinear` parity
  against `FlexGEMM` `grid_sample.cu` (center, midpoint, partial
  renormalization, boundary `floor(q - 0.5)`, unoccupied zeros),
  `MeshWithVoxel.queryVertexAttributes()`, and input validation.
- `TextureSLatStageTests` — `tex-slat-flow-shapes.json` 640-tensor
  match, 64-channel `concatConditioning` sensitivity and normalization,
  guided PBR decoding (`raw * 0.5 + 0.5`) into `MeshWithVoxel`,
  end-to-end 8-checkpoint `generate` across `512`, `1024`,
  `1024_cascade`, and `1536_cascade` (including token-budget step-down,
  determinism, and `PipelineCheckpoints` bundle lookup), and
  `TextureSLatDiagnostics` sample/decode round-trips and validation.
- `GLBExporterTests` — glTF 2.0 binary header/chunk alignment,
  deterministic `.vertexColors` export (Y-up transform, unit normals,
  IEC sRGB→linear `COLOR_0`, mean metallic/roughness factors),
  `.bakedTextures` PNG atlas decoding (`baseColorTexture` and
  `metallicRoughnessTexture` channel packing, `alphaMode: "MASK"`),
  invalid input rejection, and end-to-end `TRELLIS2Runtime` 8-checkpoint
  bundle `generate(imageData:)` + `exportGLB` round-trip.
- `QuantizedFlowTests` — single `QuantizedLinear` parity against its
  dequantized dense weights (< 1% relative RMSE), production 30-block
  quantized parameter count (1060), quantized vs BF16 sampling parity
  for sparse/shape/texture flows (relative RMSE, Q8 < Q4), BF16↔Q4
  reload on one instance, strict rejection of partial metadata, wrong
  packed/scale dtypes, missing `.biases`, stray `.scales`, and
  non-divisible widths, and an end-to-end Q4 bundle-v2 `generate`.
- `QuantizedDecoderTests` — production quantized parameter counts
  (shape 292→508, texture 284→492), single `SparseConv3d` parity
  against its dequantized kernels (< 1% relative RMSE, pinning the
  `(kernelIndex, outChannel)` flattening), guided texture decode
  parity vs FP16 and vs dequantized weights (Q8 < Q4) with FP16
  reload on one instance, end-to-end guided PBR decode through Q8
  shape+texture decoders, quantized `upsample()`, and strict
  rejection (wrong/partial scope metadata, FP32 promotion, wrong
  packed/scale dtypes, missing `.biases`, stray `.scales`,
  non-divisible channels, cross-scope flow rejection).

Python (`scripts/test_convert_weights.py`): mapping-table integrity,
agreement with upstream `pipeline.json`, manifest shape, exact
normalization extraction, bundle writing, safetensors header reading,
decoder layout conversion, failed-write preservation and unsupported keys.
M4 adds pure-NumPy Q4/Q8 quantization checks for BF16 flows and FP16
sparse U-Net decoders (including parity against MLX `quantized_matmul`
when MLX is installed, skipped on Ubuntu CI — the FP16 check pins the
conv-kernel flattening against a dense offset matmul), raw
BF16/`uint32` safetensors round-trips, manifest v1-vs-v2 rules
(7 of 8 entries quantized, never the sparse-structure decoder), and
`--quantize-flow` / `--quantize-decoder` CLI coverage.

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

## Manual flow comparison

Use PyTorch with MPS and BF16 support, NumPy, safetensors and the
Xcode-built CLI. The [original flow checkpoint](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/af44b45f2e35a493886929c6d786e563ec68364d/ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors)
matched SHA-256 `ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6`.

```bash
python3 scripts/compare_sparse_flow.py --cli /path/to/TRELLIS2CLI \
  --source /path/to/ss_flow_img_dit_1_3B_64_bf16.safetensors \
  --decoder /path/to/ss_dec_conv3d_16l8_fp16.safetensors \
  --seed 42 --output /tmp/trellis-flow-run
```

The CLI and a PyTorch implementation of the [sparse transformer](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/models/sparse_structure_flow.py)
run the 12-step preset from identical FP32 noise and 1,029 normalized
synthetic tokens. Replace `--seed` with `--inputs FILE` to replay a saved
input. The optional `--output` directory must be new. Omit it for temporary
storage. With `--decoder`, the same MLX decoder processes both latents
to isolate sampler differences. Empty unions have undefined IoU.
The script reports measurements without a pass threshold.

Local runs on M3 Max with Xcode 27.0 beta, MLX Swift 0.33.1 and PyTorch
2.11.0 on 2026-12-22 used seed 42. For the second run, add `--zero-conditioning`
and choose a new output directory. This keeps the noise fixed and sets
both conditioning branches to zero.

| Tokens | Latent RMSE | Max absolute error | Cosine | 32³ differences | 32³ IoU | 64³ differences | 64³ IoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 0.02263 | 1.44876 | 0.90888 | 0 | undefined | 0 | undefined |
| Zero | 0.07244 | 2.26315 | 0.97713 | 98 | 0.92687 | 619 | 0.89997 |

Random tokens yielded empty grids on both backends. With zero tokens,
the MLX sampler yielded 6,017 occupied voxels at 64³ and PyTorch yielded
5,740. As a separate control, passing the same zero-conditioned MLX
latent to the CPU and MLX decoders gave one disagreement at each
resolution (IoU 0.99924 at 32³ and 0.99983 at 64³). The larger difference
arises when sampling independently. Its cause remains open. Neither
experiment measures real-image quality.

### Sparse flow traces and replay

Add `--trace` to the manual flow comparison to report RMSE, maximum
absolute error and cosine similarity for each completed Euler step.
Use `--replay-mlx` to include tracing and a second PyTorch pass. For example,

```bash
python3 scripts/compare_sparse_flow.py --cli /path/to/TRELLIS2CLI \
  --source /path/to/ss_flow_img_dit_1_3B_64_bf16.safetensors \
  --seed 42 --zero-conditioning --replay-mlx --output /tmp/trellis-replay
```

The output directory contains `mlx-trace.safetensors` and
`torch-trace.safetensors` for the independent trajectories. The additional
`torch-replay.safetensors` stores the outputs of 12 individual updates
from the same starting states as MLX. Each file contains one FP32
`states` tensor. Step 1 starts with shared noise. Step 2 starts replay
from MLX step 1, and so on. The JSON field `local_rmse` measures the
difference after that one update. The ordinary `rmse` includes the
effects of earlier steps. These errors do not add linearly.

With `--decoder`, the shared decoder also processes `replay.safetensors`,
the final PyTorch update from MLX step 11. The report keeps this comparison
under `shared_mlx_decoder.last_step_replay`.

Selected results from the production checkpoint with zero tokens and
seed 42 on the same M3 Max. Both MLX traces were identical and their
last slice exactly matched the earlier untraced latent.

| Step | Independent RMSE | Same-input RMSE |
| --- | --- | --- |
| 1 | 0.000115 | 0.000115 |
| 9 | 0.002242 | 0.000620 |
| 10 | 0.007599 | 0.001014 |
| 11 | 0.026045 | 0.001649 |
| 12 | 0.072442 | 0.004000 |

Starting the final step from the same MLX state reduced disagreements
from 619 to 21 at 64³ (IoU 0.996515) and from 98 to 1 at 32³
(IoU 0.999242). Earlier state differences strongly affect this sample.
The experiment does not identify the responsible kernel or establish
image-conditioned parity.

### Final-step block replay

Use a saved directory from a `--trace` run. The script reads its
`inputs.safetensors` and `mlx-trace.safetensors`. Keep them together
from the same run. It uses step 11 as input to the final positive
prediction, with the original conditioning.

```bash
python3 scripts/compare_sparse_flow.py --cli /path/to/TRELLIS2CLI \
  --source /path/to/ss_flow_img_dit_1_3B_64_bf16.safetensors \
  --blocks-from /tmp/trellis-replay
```

For each mode, the script divides the RMSE of each PyTorch output by
the RMS of the corresponding MLX output. A zero denominator gives null.
Each block starts from its matching MLX input within that mode. The FP32
control promotes the same BF16 source weights in both frameworks. It
tests sensitivity to arithmetic precision. It cannot recover lost bits.

On the saved seed 42 zero-token trajectory, the original BF16 input
projection and shared modulation matched exactly. Block 0 had the largest
relative RMSE (0.009353). Its isolated self-attention, cross-attention
and feed-forward residuals measured 0.000112, 0 and 0.009352 respectively.
In the FP32 control, all 30 block errors were below 0.0000004.

Promoting only the GELU calculation reduced block 0 relative RMSE to
0.000915 on the same saved state. Across the 30 blocks, 17 improved
and the median fell from 0.001058 to 0.000920. For the complete 12-step
run from the same noise and zero tokens, the updated MLX sampler was
compared with the original saved PyTorch trajectory and shared decoder.

| GELU arithmetic | Latent RMSE | 32³ differences | 32³ IoU | 64³ differences | 64³ IoU |
| --- | --- | --- | --- | --- | --- |
| BF16 | 0.072442 | 98 | 0.926866 | 619 | 0.899968 |
| FP32 then BF16 | 0.024601 | 29 | 0.977467 | 177 | 0.969877 |

These are single-seed synthetic measurements. The earlier trajectory
tables describe the pre-promotion baseline. Use a newly sampled trace
to investigate the current trajectory.

### Compare two sampler builds

Pass a second Xcode-built CLI via `--baseline-cli` to compare earlier
sampling behavior against the same reference. Both executables must
support `--sample-sparse`. Use separate build directories so the two
paths still refer to different executables.

```bash
for seed in 42 43 44; do
  python3 scripts/compare_sparse_flow.py \
    --cli /path/to/current/TRELLIS2CLI --baseline-cli /path/to/previous/TRELLIS2CLI \
    --source /path/to/ss_flow_img_dit_1_3B_64_bf16.safetensors \
    --decoder /path/to/ss_dec_conv3d_16l8_fp16.safetensors \
    --zero-conditioning --seed "$seed" --output "/tmp/trellis-pair-$seed"
done
```

Each run generates one noise and conditioning file and runs one independent
PyTorch trajectory. By default the baseline only samples the final
latent, even when tracing the current build. The report adds `baseline` for latent metrics
and `shared_mlx_decoder.baseline` for the optional grid metrics. The
current CLI decodes all latents using a single converted checkpoint.

Local comparison on M3 Max with PyTorch MPS 2.11.0 and zero conditioning.
The baseline is the BF16 GELU sampler and the current build promotes GELU
to FP32. Seed 42 was used to select the change. Seeds 43 and 44 compare
`476dc47` and `8de98b2` with MLX Swift 0.33.1 and FLiTo 0.1.1.
Both builds received identical arrays for each seed.

| Seed | Baseline RMSE | Current RMSE | Baseline 32³ IoU | Current 32³ IoU | Baseline 64³ IoU | Current 64³ IoU |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.072442 | 0.024601 | 0.926866 | 0.977467 | 0.899968 | 0.969877 |
| 43 | 0.082741 | 0.075452 | 0.942025 | 0.949442 | 0.922673 | 0.932275 |
| 44 | 0.019130 | 0.020973 | 0.986952 | 0.974813 | 0.974359 | 0.964748 |

At 64³, disagreements fell from 1,061 to 930 on seed 43 and rose from
115 to 158 on seed 44. The unweighted mean IoU for the two new seeds
was 94.85% for both builds. The seed 42 improvement did not consistently
generalize. Synthetic zero tokens do not exercise real image guidance.

### Replay both sampler builds

Add `--trace-baseline --replay-mlx` to the two-build command above.
Both CLIs must support `--trace-sparse`. The baseline writes
`baseline-trace.safetensors`, `baseline-torch-replay.safetensors` and
`baseline-replay.safetensors` alongside the current build's files.
Compare `steps` with `baseline.steps`. When decoding, each build has
its own `last_step_replay` inside its grid report.

For each step, three comparisons distinguish the effects of the incoming
state and the update itself.

- `rmse` compares independent MLX and PyTorch trajectories.
- `local_rmse` compares MLX and PyTorch updates from the same MLX state.
- `propagated_rmse` compares two PyTorch updates, one from the MLX state
  and one from the independent PyTorch state.

The underlying differences are vectors. Their RMS magnitudes cannot be
added to recover the total error.

Seed 44 with zero conditioning reproduced the earlier final latents exactly
for both CLIs and PyTorch. The current build had lower local RMSE on all
12 steps and lower independent RMSE through step 11. At step 12, even
PyTorch produced a larger deviation when starting from the current
build's state than when starting from the baseline's state.

| Build | Step 11 RMSE | Step 12 local RMSE | Step 12 propagated RMSE | Step 12 RMSE | 64³ replay differences |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.004759 | 0.003683 | 0.018765 | 0.019130 | 15 |
| Current | 0.003239 | 0.002781 | 0.020938 | 0.020973 | 17 |

The last column compares each build with its own final PyTorch replay
through the shared MLX decoder. Independent trajectories disagreed on
115 and 158 voxels respectively. A smaller incoming RMSE can still lead
to a larger final error. Each build follows its own path, so these local
errors do not compare both kernels at a common state after step one.

## Manual image conditioning

Use a locally authorized DINOv3 ViT-L/16 snapshot with `config.json`
beside `model.safetensors`. Supply an upright transparent cutout. The
CLI reads the first frame and does not run background removal. The
commands below use new output files. Keep image-derived files private.

```bash
TRELLIS2CLI --trace-condition model.safetensors cutout.png features.safetensors
python3 scripts/compare_conditioner.py --source model.safetensors --trace features.safetensors
TRELLIS2CLI --condition-sparse model.safetensors cutout.png inputs.safetensors
python3 scripts/compare_sparse_flow.py --cli "$(command -v TRELLIS2CLI)" \
  --source ss_flow_img_dit_1_3B_64_bf16.safetensors --inputs inputs.safetensors \
  --decoder ss_dec_conv3d_16l8_fp16.safetensors
```

The CPU comparison uses Transformers 4.57.1, PyTorch 2.11.0, NumPy
and safetensors. It loads the local state dictionary strictly, then
replaces the learned final norm with TRELLIS's non-affine LayerNorm.
Both encoders consume the same Swift-normalized pixels. The flow
comparison uses the same Swift tokens and noise for both samplers.
This separates encoder and sampling errors. It does not test independent
image preprocessing or establish mesh quality.

Local M3 Max run on 2026-12-22 with
[Meta's checkpoint](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/ea8dc2863c51be0a264bab82070e3e8836b02d51).
The SHA-256 matched `dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179`.
The two TripoSR example cutouts and the checkpoint stay outside this repo.

| Image | SHA-256 | All-token RMSE | Maximum absolute error |
| --- | --- | --- | --- |
| chair.png | `2503c12a74419d91a4c6c9f1affc48fee6e2b8b9091956ca6211e91ada57b5bf` | 0.000001798 | 0.00006437 |
| robot.png | `092ee61f1729ac9ed516c8d031d071f44dfa6e79f6ece04f32c988721b2b657a` | 0.000002177 | 0.00008011 |

The two chair exports contained identical conditioning values. With
MLX seed 42, the 12-step BF16 samplers produced latent RMSE 0.019150
and cosine similarity 0.998949. The shared MLX decoder produced 2,334
and 10,324 occupied voxels from the MLX sample at 32³ and 64³.

| Chair comparison | 32³ differences | 32³ IoU | 64³ differences | 64³ IoU |
| --- | --- | --- | --- | --- |
| Independent samplers, shared MLX decoder | 3 | 0.998716 | 43 | 0.995842 |
| Shared MLX latent, CPU and MLX decoders | 1 | 0.999572 | 1 | 0.999903 |

### Direct coordinate export

To check the public image-to-coordinate API against separate stage calls,
use identical original weights, image and seed. The direct command needs
the converted decoder. The comparison script accepts the original decoder
and converts it in temporary storage.

```bash
TRELLIS2CLI --sparse-coordinates model.safetensors flow.safetensors decoder.safetensors \
  cutout.png coords.safetensors --seed 43 --pipeline 1024
TRELLIS2CLI --condition-sparse model.safetensors cutout.png inputs.safetensors --seed 43
python3 scripts/compare_sparse_flow.py --cli "$(command -v TRELLIS2CLI)" \
  --source flow.safetensors --inputs inputs.safetensors \
  --decoder ss_dec_conv3d_16l8_fp16.safetensors --verify-coordinates coords.safetensors
```

The check requires one Int32 coordinate matrix and compares every row in
order against the staged MLX grid. It fails on any difference. The JSON
field `shared_mlx_decoder.direct` reports the matching grid and row count.
The separate IoU measurements compare independent MLX and PyTorch sampling
through the same MLX decoder.

On the same M3 Max and original checkpoints, the direct chair export
(default pipeline, seed 42) matched all 2,334 staged 32³ rows in order.
The direct robot export (1024 pipeline, seed 43) matched all 17,764
staged 64³ rows. Robot conditioning tensors were identical across seeds
and the noise tensors differed.

| Robot seed | Latent RMSE | 32³ differences | 32³ IoU | 64³ differences | 64³ IoU |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.038134 | 19 | 0.996136 | 270 | 0.989010 |
| 43 | 0.356588 | 1,146 | 0.744368 | 6,523 | 0.687266 |

The independent CPU decoder on each MLX latent matched the 32³ grid
exactly. At 64³ it differed by one voxel on seed 42 and none on seed 43.
The seed 43 discrepancy is visible in the sampled latents before decoding.
These two trials do not establish the cause or general image quality.

### Finish a saved PyTorch trajectory in MLX

Use the original flow checkpoint, original decoder and a directory
containing `inputs.safetensors` and `torch-trace.safetensors` from the
same `--trace` or `--replay-mlx` comparison. For example, to let PyTorch
perform nine updates and MLX perform the last three,

```bash
python3 scripts/compare_sparse_flow.py --cli /path/to/TRELLIS2CLI \
  --source flow.safetensors --decoder ss_dec_conv3d_16l8_fp16.safetensors \
  --resume-from /tmp/robot-trace --resume-after 9
```

The script takes the ninth saved state (array index 8), preserves the
original tokens, and compares the resumed final latent with the saved
PyTorch final state. Supplying `--decoder` also compares both grids with
the same MLX decoder. Each restart measures the combined effect of the
remaining steps. It cannot isolate the error of one intermediate update.

On the same robot cutout at seed 43, run the comparison above for
direct coordinate export with `--replay-mlx --output /tmp/robot-trace`
added to the Python command. Use a fresh output directory. In the local
run, both independent final latents matched their earlier values exactly.
All 17,764 MLX coordinates matched the direct export. Restarting from
MLX's own step 9 state also reproduced the uninterrupted latent exactly.

| Step | Independent RMSE | Local RMSE | Propagated RMSE |
| --- | --- | --- | --- |
| 1 | 0.000193 | 0.000193 | 0 |
| 4 | 0.001111 | 0.000395 | 0.000990 |
| 7 | 0.023585 | 0.001188 | 0.023463 |
| 10 | 0.145474 | 0.006319 | 0.145359 |
| 12 | 0.356588 | 0.004722 | 0.356711 |

When PyTorch and MLX both started the last update from MLX step 11,
the shared decoder returned 34 differing voxels at 64³ (IoU 0.998087).
For the separate restart experiment below, the reference is always the
uninterrupted PyTorch trajectory. MLX runs all steps after the handoff.

| PyTorch steps | MLX steps | Final RMSE | 32³ IoU | 64³ differences | 64³ IoU |
| --- | --- | --- | --- | --- | --- |
| 0 | 12 | 0.356588 | 0.744368 | 6,523 | 0.687266 |
| 1 | 11 | 0.282788 | 0.851008 | 4,154 | 0.788708 |
| 4 | 8 | 0.042399 | 0.990442 | 285 | 0.983801 |
| 6 | 6 | 0.051296 | 0.991716 | 339 | 0.980732 |
| 9 | 3 | 0.012696 | 0.998181 | 66 | 0.996221 |

The final geometry is sensitive to small early changes on this input.
The step 4 handoff outperformed step 6 at 64³, so the measurements
do not establish a single failure step. They do motivate comparing
the conditioned and blank velocity predictions in the first four steps.

### Root cause of the robot seed 43 discrepancy

**There is no bug in Swift MLX** (`SparseStructureFlowModel.swift` or
`MLXFlowEulerSampler.swift`). Every layer matches upstream
`microsoft/TRELLIS.2` (`sparse_structure_flow.py`, `modulated.py`,
`attention/modules.py`, `rope.py`, and `flow_euler.py`). On `robot43`
with real DINOv3 tokens in `--trace-blocks-fp32`, all 30 blocks match
PyTorch to `2.5e-8`–`4.8e-7` relative RMSE. Per-operation BF16 linear
(`addMM`), AdaLN modulation `a * (1 + b) + c`, and gated residuals
`x + gate * y` match PyTorch MPS bit-for-bit (`0.0%` differing
elements), and MLX BF16 scaled dot-product attention matches exact
FP32→BF16 to `4.6e-5`–`7.0e-5` relative RMSE (`0.04%`–`0.06%`
1-ULP boundary ties).

Two separate effects caused the large gap (`68.73%` 64³ IoU) and the
visible difference on the robot's head:

1. **A PyTorch MPS BF16 GELU bug in `scripts/compare_sparse_flow.py`.**
   Commit `8de98b2` updated Swift MLX to compute the tanh-GELU
   activation in FP32 and round once back to BF16 (matching PyTorch CPU
   and CUDA), but `scripts/compare_sparse_flow.py` still called
   `F.gelu(h, approximate="tanh")` directly on BF16 tensors on PyTorch
   MPS. Testing `F.gelu(x_bf16, approximate="tanh")` directly against
   exact FP32→BF16 showed:
   - PyTorch CPU BF16: `0.00%` wrong elements (`rel_rmse = 0.0`, exact;
     matches CUDA semantics).
   - Swift MLX (`geluApproximate(x.float32).bfloat16`):
     `rel_rmse = 2.59e-7` (`1.81%` 1-ULP boundary ties).
   - PyTorch MPS BF16 (pre-fix): **`29.96%` wrong elements**
     (`rel_rmse = 4.55e-4`, roughly 1,750× worse than MLX) because MPS
     evaluates the polynomial with low-precision intermediates.

   Promoting `F.gelu` to FP32 in `compare_sparse_flow.py` cut isolated
   per-block relative RMSE against Swift MLX by **14.2×** on
   `block_0_ff` (`8.80e-4` → `6.21e-5`), **9.9×** on `block_1`,
   **11.4×** on `block_2`, and **3.3×** median across all 30 blocks
   (`9.98e-4` → `3.06e-4`). On `robot43`, agreement between Swift MLX
   and PyTorch MPS BF16 rose from **68.73% to 79.50%** at 64³
   (32³: **74.44% to 83.78%**).

2. **What the FP32 gold standard proves about the robot's head.**
   Promoting the same 640 BF16 checkpoint weights to FP32 inside
   PyTorch (`--fp32-reference`) provides a high-precision reference
   using the exact same noise and DINOv3 tokens. Swift MLX BF16 is
   **much closer to ground truth** than PyTorch MPS BF16:

| Comparison (`robot43`) | Final latent RMSE | 32³ IoU | 64³ IoU |
| --- | ---: | ---: | ---: |
| Swift MLX BF16 vs PyTorch FP32 (gold standard) | 0.2107 | 88.25% | 85.63% |
| PyTorch MPS BF16 (FP32 GELU) vs PyTorch FP32 | 0.3144 | 77.22% | 73.37% |
| PyTorch MPS BF16 (pre-fix) vs PyTorch FP32 | 0.3842 | 69.60% | 64.41% |
| Swift MLX BF16 vs PyTorch MPS BF16 (FP32 GELU) | 0.2679 | 83.78% | 79.50% |
| Swift MLX BF16 vs PyTorch MPS BF16 (pre-fix) | 0.3566 | 74.44% | 68.73% |

   In the side-by-side voxel renders, the curved structure visible on
   the MLX robot's head was **not** an MLX artifact. Of the **3,429**
   voxels present in Swift MLX but missing in the pre-fix PyTorch MPS
   BF16 run, **81.8% (2,804)** are present in the FP32 gold standard —
   and in the upper/head slices (`z ≥ 40`), **85.2% (1,908 / 2,239)**
   are in FP32. Conversely, only **6.7% (208 / 3,094)** of the pre-fix
   PyTorch-MPS-only voxels exist in FP32. The low-precision PyTorch MPS
   BF16 GELU drifted away from the true shape.

3. **Why `robot43` is ~85.6% vs FP32 while `chair42` (99.58%) and
   `robot42` (98.90%) are ~99%.** Seed 43 sits near a sensitive region
   of the 12-step Flow-Euler trajectory under `guidance_strength = 7.5`.
   Adding a tiny `5e-4` RMSE Gaussian perturbation — the same size as
   one step of BF16-vs-FP32 rounding (`5.15e-4` at step 1) — to
   `robot43`'s initial noise and running **pure PyTorch FP32 against
   pure PyTorch FP32** amplifies **378×** over 12 steps to `0.1888`
   final latent RMSE and **88.29%** 64³ IoU (2,159 disagreements).
   Swift MLX BF16 (`0.2107` RMSE, **85.63%** IoU) sits right at the
   expected BF16 precision floor for this seed.

To run the FP32 gold-standard comparison directly:

```bash
python3 scripts/compare_sparse_flow.py --cli /path/to/TRELLIS2CLI \
  --source flow.safetensors --inputs inputs.safetensors \
  --decoder ss_dec_conv3d_16l8_fp16.safetensors --fp32-reference
```

The JSON report records `"reference_dtype": "float32"` (or `"bfloat16"`
by default). `--fp32-reference` cannot be combined with `--blocks-from`
or `--resume-from`.
