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
- **SparseStructureStage** — uses the FLiTo decoder with TRELLIS integer occupancy extraction.
- **Facade** — `TRELLIS2Runtime.swift`: validates a bundle and (M1+)
  will own the model stages. During M1 `generate(imageData:)` throws
  `.notYetImplemented(stage: .sparseStructure)`.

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

After ImageNet normalization, DINOv3 embeds 32 × 32 patches with a
class token and four register tokens. The 24 attention blocks rotate
only patch positions. The [TRELLIS extractor](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/modules/image_feature_extractor.py)
uses non-affine final LayerNorm on all 1,029 tokens. These 1024-wide
features go directly into the existing sparse flow sampler. The CLI and
image-to-coordinate API share preprocessing and feature extraction.
The direct command calls SparseStructureStage.coordinates with the selected
pipeline and seed. The staged CLI exports either the normalized pixels for independent encoder
comparison or explicit noise for replaying the flow sampler.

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

Note the architectural boundary between M1 and later stages: M1's
`SparseStructureFlowModel` operates on a **dense** 16³ = 4,096 grid with
standard 4D global attention (no `cu_seqlens` or spatial windowing).
M2/M3 SLat flow models (`structured_latent_flow.py`) operate on
variable-length sparse voxel sequences and will require single-batch
global reshaping or masked/per-window sparse attention.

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

Add the local package at `Integrations/MLX3D` from a full checkout.
It references the root package by relative path. Import the adapter
and MLX3DRuntime in a host that uses the 0.5.x provider API.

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
load coalescing, caching and unload. Use the default key options and
one image with automatic options. MLX3DImageInput.decoded() supplies
the first raw frame. Pass an upright CGImage for oriented photos.
Both generation entry points throw at sparse structure during M1.

The adapter packs XYZ positions and triangle indices in source order
and uses the shared mesh topology check. It omits colors because PBR
rows belong to voxels. Preserve MeshWithVoxel for future PBR export.
