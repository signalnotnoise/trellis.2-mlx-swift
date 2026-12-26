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
relative RMSE; see `QuantizedDecoderTests`). Production decoder
numbers come from the end-to-end run below, not isolated decoder
benchmarks.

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
other four flow checkpoints (shape/texture 512/1024) were measured
later the same day in the end-to-end run below.

### Production end-to-end generation: full precision vs Q8 (2026-12-23)

All eight production checkpoints (TRELLIS.2-4B snapshot `af44b45`, plus
the TRELLIS-image-large sparse decoder) were converted into two local
bundles — formatVersion 1 full precision (14,967,462,750 weight bytes)
and formatVersion 2 Q8 g64 (8,106,895,566 weight bytes, 54.2%; per-file:
flows 2,584,426,920 → ~1,390 MB each, sparse U-Net decoders
948,490,526 → 504,074,342 shape and 948,458,844 → 504,056,284 texture,
sparse-structure decoder unchanged at 147,591,996) — and each bundle
generated a GLB from the TripoSR chair cutout (512×512 RGBA) with the
external production DINOv3 checkpoint, `--seed 42 --pipeline 512`,
Debug CLI, one run each on an M3 Max (36 GB).

| Bundle | Wall time | Peak footprint | Max RSS | GLB bytes | Vertices / faces |
| --- | --- | --- | --- | --- | --- |
| v1 full precision | 154.21 s | 21,905,410,880 B | 2,670,264,320 B | 58,773,900 | 884,002 / 1,951,052 |
| v2 Q8 g64 | 189.63 s | 21,227,768,256 B | 1,480,409,088 B | 60,509,808 | 903,164 / 2,031,838 |

Geometry comparison (`trimesh`, 50k surface samples per mesh,
point-to-point Chamfer): bounding boxes agree to ~0.001, signed volume
−0.01818 vs −0.01785 (−1.8%; sign is the winding convention), surface
area 3.118 vs 3.264 (+4.7%), Chamfer RMS 0.00594 (0.45% of the
1.334 bounding-box diagonal), Hausdorff 0.0192. So at 512 the Q8 mesh
is geometrically the same chair with slightly rougher surface detail.
The PBR summary factors drift more than the geometry: mean metallic
0.001 (v1) vs 0.074 (Q8) and mean roughness 0.497 vs 0.581, because
those single scalars average the whole texture stage's accumulated Q8
error; treat Q8 texture fidelity as visibly approximate pending a
perceptual check (done later the same day; see the D33 section
below). Two honest surprises: the
Q8 end-to-end run was ~23% **slower** in this Debug build (the sparse
flow alone was faster in Q8; 27 `quantizedMM` calls per decoder conv
appear to cost more than dense FP16 matmuls here), and peak footprint
barely moved because end-to-end peak is dominated by production-width
decoder activations, not weights — max RSS still fell 45%. Neither
mesh is watertight after hole filling at these settings, matching
full-precision behavior rather than a quantization defect. Cascade
and perceptual results follow below; `1536_cascade` has not been run
at production weights yet.

### Production `1024_cascade` and perceptual texture check (2026-12-23, D33)

The default pipeline was run once per bundle (Release CLI, same
chair cutout, seed, and DINOv3; sequential, full precision first, no
thermal warnings recorded):

| Bundle | Wall time | Peak footprint | Max RSS | GLB bytes | Vertices / faces |
| --- | --- | --- | --- | --- | --- |
| v1 full precision | 421.25 s | 31,255,040,176 B | 3,708,059,648 B | 269,902,872 | 4,122,381 / 8,750,536 |
| v2 Q8 g64 | 395.68 s | 32,533,531,528 B | 2,875,097,088 B | 257,276,304 | 3,925,146 / 8,355,772 |

Q8 finished ~6% faster despite running second, consistent with the
D32 parity finding; treat the margin as noise at n=1. Geometry:
Chamfer RMS 0.00522 (0.39% of the 1.333 diagonal), Hausdorff 0.0182,
signed volume −0.01592 vs −0.01772 (11% — volume amplifies small
thickness differences that Chamfer barely registers), area −7.9%.
**Memory warning:** cascade peak footprint is ~31–33 GB on this
36 GB machine in both variants, so `1024_cascade` is near the
ceiling of a 36 GB configuration regardless of quantization; max RSS
still favors Q8 (2.88 vs 3.71 GB).

Perceptual check: both GLB pairs (`512` and cascade) were rendered
as shaded vertex point-splats from four orthographic views (a custom
NumPy splat renderer; no triangle rasterizer is available in this
environment, and single-pixel splat speckle depresses PSNR/SSIM for
both sides equally). Silhouette IoU per view: 0.970–0.990 (512) and
0.972–0.988 (cascade); overlap PSNR 19.5–24.5 dB (512) and
18.9–21.8 dB (cascade); full-frame SSIM 0.82–0.91. Visual
inspection of the sheets shows the same chair in all views —
including the upholstery tufting and turned legs — with no missing
or deformed parts; the visible difference is a slight overall
brightness/color drift (cascade Q8 renders warmer/brighter, 512 Q8
slightly darker, matching the PBR mean drift above), i.e. texture
trajectory divergence rather than a systematic quantization bias.
That closes the "perceptual check" gap at the vertex-color level;
the baked-texture (`--mode texture`) render path, which samples the
same attribute field, was not separately rendered.

### Controlled rerun: the Debug Q8 slowdown does not reproduce (2026-12-23, D32)

The table above is a single back-to-back Debug observation, so the
~23% Q8 deficit was re-measured under controlled conditions: Release
CLI, interleaved order (v1, Q8, v1, Q8), same bundles, image, seed,
and pipeline, load average and `pmset -g therm` logged per run (no
thermal or performance warnings recorded; load averages 1.8–5.1 from
background session processes, so the machine was not idle in either
session). Results: v1 95.69 s / 91.13 s (mean 93.41 s), Q8 89.99 s /
93.50 s (mean 91.75 s) — the ranges overlap, so **end-to-end Q8 is at
parity in Release** (mean 1.8% faster, not significant at n=2). An
isolated production shape-decoder run (real 10,324-coordinate grid,
fixed synthetic features, interleaved ×2 each) agrees: FP16 mean
12.53 s vs Q8 mean 12.59 s, again overlapping ranges, with max RSS
~38% lower for Q8. All four Release GLBs are byte-identical to their
Debug counterparts per bundle, so only timing methodology differed.
Reading both sessions together: the Debug gap was measurement
conditions, not an inherent quantized-conv cost — Debug host-side
per-op overhead penalizes the 27-dispatch quantized conv path
disproportionately (Release sped Q8 up 2.07× vs full precision's
1.65×), and any thermal/background share from the original
back-to-back runs is unknowable after the fact. Q8's durable wins
remain disk bytes (54.2%) and max RSS (−45% end to end); peak
footprint stays activation-dominated (~21.9 GB v1 vs ~21.2 GB Q8)
in both configurations.

Stage boundaries now also call `Memory.clearCache()` after each model
scope releases (`SparseStructureStage`, `ShapeSLatStage`,
`TextureSLatStage`), returning MLX's cached buffers to the system
before the next checkpoint loads. This trades allocator reuse for a
lower resident peak across the eight-checkpoint pipeline.

### Post-decode tail pass (2026-12-26, D38)

Fixture benchmarks (committed as scale-guard tests) for the host
segments that run between the last decoder stage and the returned
mesh, before → after:

| Segment (fixture) | Debug | Release |
|---|---|---|
| `NeighborMap` build, 238k sorted coords | 1.07 s → 0.95 s | 0.222 s → 0.027 s (merge join) |
| `NeighborMap` build, 238k coords reversed (packed-tier proxy order, same shell fixture) | — → 0.92 s | 0.222 s → 0.102 s (packed keys) |
| `NeighborMap` build, 314k genuine `upsample` output (parent-major order; no pre-change run on this fixture) | 1.31 s | 0.178 s (packed keys) |
| `fillHoles`, 636k faces | 0.875 s → 0.480 s | 0.143 s → 0.148 s (one dict, not two) |
| Dual-grid extract, 111k coords / 636k faces | 0.276 s → 0.274 s | 0.052 s → 0.053 s |
| Attribute row packing, 2M × 6 | 0.437 s → 0.406 s | 0.037 s baseline |
| Provider convert, 97k verts (incl. sampling + `validatePBR`) | 0.84 s total, `validatePBR` 0.077 s | 0.038 s total, `validatePBR` 0.0004 s |

Standing guidance from these numbers: in Release the whole host
tail is single-digit seconds at 18M-triangle scale and neighbor
maps are ~0.1–0.4 µs/coord, so do not retain stage maps across
decoders or cache cross-attention KV without in-app stage timing
showing a larger share — both trade peak memory (the binding
constraint at cascade resolutions) for unproven time. Debug builds
pay ~20–30× in this code; treat Debug generation timings as
indicative only (D32 standing rule).
