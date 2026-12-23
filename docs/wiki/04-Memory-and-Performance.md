# 04 — Memory and Performance

One local Debug CLI run on an Apple M3 Max using the converted production
decoder and seed 42 at scale 2 took 0.26 seconds wall time. macOS
`/usr/bin/time -l` reported a peak process footprint of 956,613,832 bytes.
This includes loading, decoding and writing both grids. It is a single
warm-cache observation, not a full-pipeline or GPU-only measurement.

## Why this model is heavy

TRELLIS.2-4B is a ~4B-parameter model. Three flow transformers at
1536 model channels × 30 blocks run per generation, plus two VAE
decoders, the DINOv3 ViT-L conditioner, and a sparse voxel grid whose
token count grows with resolution (upstream caps it at
`max_num_tokens` 49152 by default). At bf16/fp16 the upstream
checkpoints alone are multiple GB; that size is the reason
quantization is a first-class milestone (M4) rather than an
afterthought — Alex's stated goal for this port is quantized weights
that are not as big and run well on MLX.

## Image-to-coordinate path

The image path holds a bounded RGBA raster and uses float32 for DINOv3.
Each stage owns a local model. Evaluating features and sampled latents
before loading the next stage lets MLX release the previous model.
The combined path keeps both intermediates in MLX arrays.

## Standalone decoder

Each decode loads the mixed-precision decoder once for that call. The shared FLiTo
layer normalization uses float32 internally. Occupancy thresholding and
pooling run in float32 before bulk host readback. Python conversion holds
the converted decoder arrays in memory until safetensors serialization.

## Sparse flow transformer

The production model has 2,584,359,952 bytes of BF16 tensor payload.
Lazy zero placeholders supply expected shapes. Each sampling call loads
one model and builds one set of XYZ rotary tables for all steps. The
standalone API returns host floats so the flow can be released before
decoder loading. Peak memory with real weights is measured below under
"Production measurement: sparse-structure flow".

The direct coordinate command keeps features and latents on the device
between model calls. It writes only the selected grid and skips intermediate
safetensors. The staged commands remain useful for replay and validation.

One local Debug CLI invocation on an M3 Max took 43.12 seconds for the
production BF16 checkpoint and 1,029 synthetic tokens (seed 42). This
wall time includes process startup, weight loading, all 12 steps and
latent export. It excludes conditioning, decoding and the PyTorch run.

## Dense flow sampler

Schedule values are computed on demand. State and velocities accumulate
in float32. Each step evaluates the new state and discards its history.
Only guided steps require two model predictions. The optional
`--trace-sparse` command retains 12 evaluated FP32 states (1.5 MiB of
tensor payload) and stacks them for export. Normal sampling and the image
pipeline install no observer. Replay adds a second PyTorch sampling pass. Paired replay adds
one more pass for the baseline. For all-zero conditioning the reference
reuses the positive prediction for the identical negative branch and
still evaluates the full guidance expression in FP32.

The expanded GELU activation has 4096 × 8192 elements. Its FP32
representation is 128 MiB before rounding back to BF16. Actual peak
memory depends on kernel fusion and allocation reuse.

A diagnostic restart loads the flow checkpoint once per invocation and
runs only the remaining updates. It retains no earlier states in Swift.
The Python comparison reads a saved CPU trace and needs no new PyTorch
inference for these runs.

Block tracing is a separate manual diagnostic. The 33 exported hidden
states occupy 792 MiB per file before modulation, velocity and metadata.
Allow space for two traces and temporary serialization buffers. FP32
mode doubles the model parameter payload. The script runs one mode
at a time and removes temporary files unless `--output` is supplied.

## Sparse U-Net VAE decoders

`SparseConv3d` avoids allocating a 27× `im2col` matrix by gathering
active neighbor rows per offset with `take`, multiplying in the loaded
tensor dtype (FP16 in production), and accumulating cross-offset sums in
FP32 via `at[].add`. `SparseUnetVaeDecoder` loads original FP16
`FlexGEMM` weights directly without conversion, evaluates after each
block and checks `Task.checkCancellation()`, and computes all layer
norms and the final output projection in FP32. `ShapeSLatStage.generateMesh`
applies call-local `low_vram` scoping across every stage (DINOv3 loads
once to emit 512² and optional 1024² tokens; sparse flow, sparse
decoder, LR SLat flow, upsampling shape decoder, HR SLat flow, and final
mesh decoder each evaluate and release before the next checkpoint loads).
`DualGridMeshExtractor` runs in pure Swift after a single bulk host
readback, and `SparseUnetVaeDecoder.upsample` exits as soon as
`upsampleTimes` stages finish. `TextureSLatStage.generate` extends the
same call-local scoping: the texture flow model releases before the
shape decoder loads, and the shape decoder releases before the texture
decoder consumes its `guideSubdivisions`. `SparseVoxelSampler` runs in
pure Swift with zero GPU allocation. `GLBExporter` runs on the host
using CoreGraphics/ImageIO with zero GPU allocation; `.vertexColors`
avoids vertex duplication, while `.bakedTextures(textureSize:)` queries
one triangle cell (`cellPx²` points) at a time to bound host memory.
Peak memory on full production shape/texture decoders remains unmeasured.

## Standing rules for M1+

- Keep activations for a stage only as long as the stage needs them;
  release stage outputs before the next stage's flow loop (upstream's
  `low_vram` mode is the reference behaviour).
- Accumulate sampler state in float32 (see
  `docs/CODING-STANDARDS.md` §3) even when model weights are bf16/fp16;
  memory saved by keeping the *state* in half precision is not worth
  the numerical risk.
- Sparse work must stay sparse: never densify the O-Voxel grid at
  output resolution (1024³ dense is not a plan). `SparseTensor`
  canonical coordinates exist so stage code can rely on sorted,
  duplicate-free input.
- Measure before optimizing: report peak memory and wall time per
  stage from real runs on Apple Silicon, and record them here in the
  same commit that changes performance-relevant code.

## M4 quantization notes

Flow and sparse U-Net decoder quantization have landed; the FLiTo
sparse-structure decoder is the one checkpoint class that is never
quantized. Plainly: the five BF16 flow transformers can ship as affine
Q4 or Q8 (`QuantizationSpec.q4` / `.q8`, group size 64 by default),
which cuts the quantized projection payload to roughly one quarter
(Q4) or one half (Q8) of BF16 plus per-group scales and biases. Only
the seven in-block linear projections are packed, so flow norms,
biases, embeddings, and boundary layers stay BF16. The two FP16
sparse U-Net decoders (M4.2, scope `sparse_unet_decoder`) pack every
`SparseConv3d` kernel — flattened `(kernelIndex, outChannel)` and
applied per offset through `quantizedMM` at runtime, so resident
memory falls just as it does for flows — plus their MLP/`to_subdiv`
linears, while decoder norms, biases, `from_latent`, and the
FP32-projected `output_layer` stay FP16. The scheme is recorded
twice: per checkpoint in the safetensors header (`quantization_*`
keys with its scope) and in bundle `formatVersion: 2` manifest
metadata. The Swift loaders swap modules between full-precision and
quantized forms to match the file given, so the same model instance
can load full-precision and quantized checkpoints back to back, and
v1 bundles are unaffected. Decoder accuracy evidence is
synthetic/reduced only (single-conv dequantized parity under 1%
relative RMSE; see `QuantizedDecoderTests`): no production decoder
checkpoint has been downloaded, quantized, or measured yet, so no
decoder size, speed, or mesh-quality numbers are claimed here.

Accuracy evidence on synthetic/reduced weights: a single
`QuantizedLinear` matches a dense layer holding its dequantized weights
to under 1% relative RMSE, and full reduced flow models in Q8 track
their BF16 counterparts an order of magnitude more closely than Q4, as
expected.

### Production measurement: sparse-structure flow (2026-12-23)

One full-weight checkpoint has now been measured: the production
`ss_flow_img_dit_1_3B_64_bf16` (2,584,426,920 bytes), quantized locally
with `scripts/convert_weights.py --quantize-flow` to Q8
(1,390,077,264 bytes, 53.8% of BF16) and Q4 (753,066,640 bytes, 29.1%),
then sampled with the Debug `TRELLIS2CLI --sample-sparse` on the saved
M1 chair inputs (1,029 real DINOv3 tokens + seeded noise, 12 steps) and
decoded with the production sparse decoder. One warm-cache run each on
an M3 Max (36 GB); `/usr/bin/time -l` process peaks; treat as single
observations, not benchmark suites.

| Weights | Wall time | Peak footprint | Max RSS | Latent rel. RMSE vs BF16 | Occupancy IoU @64³ |
| --- | --- | --- | --- | --- | --- |
| BF16 | 80.40 s | 5,100,752,160 B | 2,670,002,176 B | — | — (10,324 cells) |
| Q8 g64 | 54.51 s | 3,907,749,760 B | 1,478,279,168 B | 10.67% | 0.9908 (95 disagreements) |
| Q4 g64 | 52.15 s | 3,270,231,552 B | 841,007,104 B | 60.19% | 0.8283 (1,924 disagreements) |

Reading this plainly: **Q8 is the sensible production default.** Its
guided 12-step trajectory drifts from BF16 (10.67% latent relative
RMSE) but the decoded structure is nearly unchanged (IoU 0.9957 @32³,
0.9908 @64³), while using 46% less disk, ~45% less resident memory, and
running ~32% faster in this Debug build. **Q4 fits and runs, but the
structure visibly degrades** (IoU 0.9133 @32³, 0.8283 @64³) for only a
small extra speed gain. The BF16 run reproduces the M1 occupancy record
exactly (2,334 @32³, 10,324 @64³), which cross-checks the inputs. The
other four flow checkpoints (shape/texture 512/1024) have not been
downloaded or measured, and no end-to-end quantized generation has
been run; those gaps remain open.

Stage boundaries now also call `Memory.clearCache()` after each model
scope releases (`SparseStructureStage`, `ShapeSLatStage`,
`TextureSLatStage`), returning MLX's cached buffers to the system
before the next checkpoint loads. This trades allocator reuse for a
lower resident peak across the eight-checkpoint pipeline.
