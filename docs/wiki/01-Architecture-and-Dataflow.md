# 01 — Architecture and Dataflow

## Dependency direction

```
TRELLIS2Runtime (MLX + MLXNN + FLiToRuntime)  <-  TRELLIS2CLI
                               <-  TRELLIS2RuntimeTests
```

One direction only. The CLI and the tests depend on the runtime; the
runtime depends on nothing else in this package.

Inside `TRELLIS2Runtime`, the runtime has three layers:

- **Pure Swift, no MLX** — `TRELLIS2Configuration.swift`,
  `SparseTensor.swift`, `FlowEulerSampler.swift`,
  `PipelineManifest.swift`, `Mesh.swift`. These are testable without a
  GPU and carry every upstream constant.
- **SparseStructureStage / ShapeSLatStage / sparse decoders** —
  `SparseStructureStage` uses the FLiTo decoder with TRELLIS integer
  occupancy extraction; `ShapeSLatStage` runs `SLatFlowModel` over
  canonical batch-zero sparse coordinates and denormalizes the 32-channel
  latent in float32. `SparseConv3d`, `SparseUnetVaeDecoder`, and
  `FlexiDualGridDecoder` decode sparse latents directly from original
  FP16 `FlexGEMM`-layout checkpoints using per-offset `take` and
  `at[].add` accumulation, `SparseChannel2Spatial(2)` bit ordering
  (`dx = subidx & 1`, `dy = (subidx >> 1) & 1`, `dz = (subidx >> 2) & 1`),
  dual-grid field splitting (`vertices`, `intersected`, `quadLerp`), and
  cascade coordinate quantization. `DualGridMeshExtractor` converts those
  fields into a `Mesh` in pure Swift (zero MLX dependency) and optionally
  closes small simple manifold boundary loops via undirected edge
  incidence; `ShapeSLatStage.generateMesh` orchestrates `512`, `1024`,
  `1024_cascade`, and `1536_cascade` end-to-end with call-local
  `low_vram` scoping. `TextureSLatStage` reuses
  `ShapeSLatStage.runConditioningAndShape`, runs 64-channel `SLatFlowModel(.texture)`
  with normalized shape SLat `concatConditioning`, decodes
  `SparseUnetVaeDecoder(.texture)` with shape `guideSubdivisions` scaled
  via `raw * 0.5 + 0.5` into `MeshWithVoxel`, and `SparseVoxelSampler`
  provides pure-Swift `nearest`/`trilinear` sparse grid queries matching
  `FlexGEMM` `grid_sample.cu`. `GLBExporter` encodes `MeshWithVoxel` (or
  plain `Mesh`) into deterministic glTF 2.0 `.glb` bytes in pure Swift
  with either `.vertexColors` (IEC linear `COLOR_0`) or
  `.bakedTextures(textureSize:)` (simplex-dilated PNG atlas).
  `TRELLIS2Runtime.generate(...)` and `TRELLIS2Provider` are wired end to
  end. M4 adds affine Q4/Q8 for flows and sparse U-Net decoders:
  `QuantizedCheckpoint` reads each file's self-describing safetensors
  header (scope `transformer_blocks` or `sparse_unet_decoder`) and the
  loaders swap blocks, convs, and linears between full-precision and
  quantized forms under the same strict loading rules, while the FLiTo
  sparse-structure decoder stays full precision; full-weight
  shape/texture validation remains.
- **Facade** — `TRELLIS2Runtime.swift`: validates a bundle, accepts an
  optional external `conditionerURL` (DINOv3), and delegates
  `generate(imageData:)` / `generate(image:)` to
  `TextureSLatStage.generate(...)`.

## Upstream dataflow (what M1–M3 will implement)

```
image
  -> BiRefNet rembg (briaai/RMBG-2.0)                [gated, non-commercial]
  -> DINOv3 ViT-L/16 conditioner (1024 channels)     [DINOv3 License]
  -> sparse structure flow (8ch, 1536 wide, 30 blocks, bf16)
       + sparse structure decoder (fp16)  -> sparse coords (O-Voxel grid)
  -> shape SLat flow 512 -> (cascade) 1024 (32ch)
       + FlexiDualGridVaeDecoder (res 256, fp16)     -> mesh geometry
  -> tex SLat flow 512 / 1024 (64ch in, 32ch out)
       + SparseUnetVaeDecoder (6ch PBR out, fp16)    -> PBR attrs
  -> MeshWithVoxel -> GLB export (M3)
```

Sparse 3D VAE downsamples 16×. Pipeline types: `512`, `1024`,
`1024_cascade` (default), `1536_cascade`; the sparse-structure grid
resolution per type is 32 / 64 / 32 / 32 (upstream `run()`).

## Image conditioning

`ConditioningImage` caps the longest edge at 1024 pixels. Transparent
input bypasses background removal. An opaque input requires a callback
that returns a same-size transparent foreground. The raster uses sRGB,
alpha above 204/255 for the square crop, and premultiplied RGB over black.
Core Graphics high-quality resizing through FLiTo produces 512² pixels.
This differs from [upstream Pillow Lanczos](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py)
and pixel parity has not been established.

After ImageNet normalization, DINOv3 embeds 32 × 32 patches at 512²
(1,029 tokens) or 64 × 64 patches at 1024² (4,101 tokens), each prefixed
with a class token and four register tokens. The 24 attention blocks rotate
only patch positions. The [TRELLIS extractor](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/modules/image_feature_extractor.py)
uses non-affine final LayerNorm on all tokens. These 1024-wide features
feed both the sparse structure flow (512²) and the shape SLat flows
(512² or 1024²). The CLI accepts `--size 512|1024` on `--condition-sparse`
and `--trace-condition`.

## Samplers

All three stages use `FlowEulerGuidanceIntervalSampler`
(sigma_min 1e-5): the rescaled timestep schedule and the
guidance-interval predicate are already implemented in pure Swift in
`FlowEulerSampler.swift`; the per-stage presets live in
`SamplerParameters` (`.sparseStructure`, `.shapeSLat`, `.texSLat`).

The internal MLXFlowEulerSampler accepts batch-first dense noise and a
velocity closure. It uses [upstream model time and Euler updates](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/samplers/flow_euler.py)
and [classifier-free guidance](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/samplers/classifier_free_guidance_mixin.py).
Strengths zero and one select a single branch. Other strengths combine
both predictions and optionally rescale the predicted clean sample using
standard deviations across all non-batch axes. A nonfinite final sample
throws. SparseStructureFlowModel supplies the closure. It pairs positive image
tokens with zero negative tokens, computes sinusoidal time features and
shares adaptive modulation across 30 blocks. Each block adds a learned
modulation offset, gated self-attention with XYZ rotary phases, image
cross-attention and a gated GELU feed-forward layer. The tanh GELU approximation
runs in FP32 and rounds back to BF16 before the contraction in production.
Normalization runs in
float32. Velocity returns to the sampler in XYZ-channel order. See the
[upstream model](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/models/sparse_structure_flow.py).

Note on attention across stages (verified in upstream
`structured_latent_flow.py`): M1's `SparseStructureFlowModel` operates on
a dense 16³ = 4,096 grid, and M2/M3's `SLatFlowModel` operates on
variable-length active voxel lists (`[1, N, C]`), **both** using
`attn_mode='full'` across all 30 blocks — single-batch `(1, H, N, D)`
global SDPA with 3D RoPE and no `cu_seqlens` or spatial windowing.
`SLatFlowModel` uses population std (`ddof = 0`) during CFG rescaling
to match upstream `VarLenTensor.std`, while the dense sparse-structure
sampler keeps sample std (`ddof = 1`). Sparse 3D submanifold convolutions
and upsampling belong to the M2/M3 VAE decoders
(`FlexiDualGridVaeDecoder` and `SparseUnetVaeDecoder`).

## Sparse stage diagnostics

The CLI calls the same sampler, decoder forward and occupancy extraction
as SparseStructureStage. It accepts precomputed inputs and exports both
occupancy grids from a single decoder evaluation. The optional reference
script reads the original tensors in PyTorch and compares against the
Swift CLI using the same latent. For sparse flow the reference runs
the 12-step schedule on PyTorch MPS, starting with the same noise and
conditioning as the CLI. It promotes `F.gelu(..., approximate="tanh")`
to FP32 before rounding back to the torso dtype so it avoids PyTorch
MPS's low-precision BF16 tanh-GELU kernel and matches PyTorch CPU/CUDA
and Swift MLX. Pass `--fp32-reference` to promote the PyTorch reference
torso to FP32 as a precision gold standard (recorded as
`reference_dtype` in the JSON report). Optionally, one converted MLX
decoder processes both latents so the grid comparison isolates
differences from sampling.
With a baseline CLI, the script also samples the same input file using
the earlier build. Both versions share the same PyTorch reference and
the current CLI performs all decoding. Paired tracing keeps both
independent trajectories. For each replay, PyTorch starts each step from
the preceding state of the build under test. Only the first step shares
the same starting state across builds by construction.
An internal observer can collect the evaluated FP32 state once per Euler
update, after both guidance branches have been combined. Replay starts
each PyTorch update from the preceding MLX state, using the original
noise for step one. Independent trajectories still supply both decodes.

For the last positive velocity prediction, the block comparison uses
the same Swift predictor as sampling. PyTorch resets the hidden state
to the MLX output after measuring each block and uses MLX shared
modulation. A second pass through block 0 resets the state after each
attention residual to isolate the feed-forward update. The output
projection comparison includes final normalization.

### Restarting from a saved state

A diagnostic restart uses the same flow predictor and Euler loop as a
complete sample. After N completed updates the initial model time is
1000 times the warped timestep at index N in the original 12-step preset.
The next update is step N+1. Guidance is evaluated at the original times.
A restart continues from one saved state through to the end. Per-step
replay resets to a saved state before every update.

## Normalization

Shape and tex SLats are normalized with the exact 32-channel mean/std
vectors from upstream `pipeline.json` (`SLatNormalization.shape` /
`.tex`). Changing them is a breaking change (see
`docs/CODING-STANDARDS.md` §8).

## Optional MLX3D provider

Depend on this package's `TRELLIS2Provider` product (root
`Package.swift`, since D34). Import the adapter and MLX3DRuntime in a
host that uses the 0.6.x provider API. The nested
`Integrations/MLX3D` package is now only the provider test harness.

```swift
import Foundation
import MLX3DRuntime
import TRELLIS2Provider

func prepare(bundleURL: URL) async throws -> (MLX3DSession, MLX3DProviderKey) {
    let session = MLX3DSession()
    try await session.register(TRELLIS2Provider.self)
    let key = MLX3DProviderKey(id: TRELLIS2Provider.descriptor.id, bundleURL: bundleURL)
    try await session.load(provider: key)
    return (session, key)
}
```

Registration is experimental and explicit. The session owns discovery,
load coalescing, caching and unload. Pass the external DINOv3 ViT-L/16
checkpoint as `key.auxiliaryURLs[0]` (at most one auxiliary URL is
accepted). Use default key options and one image with automatic options.
MLX3DImageInput.decoded() supplies the first raw frame. Pass an upright
CGImage for oriented photos.

The adapter packs XYZ positions and triangle indices in source order
and uses the shared mesh topology check. Positions stay in TRELLIS.2's
native Z-up space, matching the shared runtime's stored-mesh contract
(generator coordinates; Y-up conversion happens only at export), so
the provider never rotates geometry.

Since D36 the adapter also carries PBR data: per-voxel attributes are
sampled trilinearly at the native vertices (flat bounded sampler, the
same values `GLBExporter` reads), base color is stored once as packed
sRGB `Mesh.vertexColors`, and metallic/roughness/opacity attach as
linear per-vertex `MeshPBR` channels under one `.blend` material,
validated with `Mesh.validatePBR()`. Meshes without voxel attributes
stay geometry-only. Full PBR (textured) export still goes through
`MeshWithVoxel` and `GLBExporter`, or the shared runtime's USDZ writer
from the converted `Mesh`.

Runtime generation emits ordered `TRELLIS2GenerationProgress` stage
ticks (`conditioning` → `sparse-structure` → `sparse-decode` →
`shape` → optional `cascade-upsample`/`cascade-shape` → `texture` →
`shape-decode` → `mesh-extraction` → `texture-decode`), which the
adapter forwards verbatim to the session progress handler.
