# AGENTS.md

Router for the `trellis.2-mlx-swift` repository. Read the linked docs
before broad searches.

## Identity and scope

`trellis.2-mlx-swift` is a Swift package: a native Swift + MLX port of
Microsoft's **TRELLIS.2** image-to-3D model (O-Voxel representation,
PBR structured latents) for Apple Silicon. Three products with one
dependency direction: `TRELLIS2Runtime` (library, depends on MLX, MLXNN and
FLiToRuntime) ← `TRELLIS2CLI` (executable) and `TRELLIS2Provider`
(MLX3DRuntime adapter library, in `Sources/TRELLIS2Provider/`; tests stay
in the nested `Integrations/MLX3D` harness package). Tests live in
`TRELLIS2RuntimeTests`. Platforms: macOS 14 / iOS 17 / visionOS 1,
declared once in `Package.swift`. Swift tools 6.3, `mlx-swift`
`0.33.1..<0.34.0`.

**M3 complete (synthetic/reduced validation):** M1 sparse-structure
image-to-coordinate inference is validated against production checkpoints
and an FP32 reference. M2 (shape SLat flow, sparse decoders, dual-grid
mesh extraction, and cascade orchestration) and M3 (texture SLat flow,
guided PBR `MeshWithVoxel` decode, pure-Swift `SparseVoxelSampler`,
pure-Swift `GLBExporter`, wired `TRELLIS2Runtime.generate(...)`,
`TRELLIS2Provider` external DINOv3 support, and CLI `--export-glb` /
`--generate`) are implemented and tested on synthetic/reduced fixtures.
M4 is in progress: affine Q4/Q8 quantization of the five BF16 flow
checkpoints and the two FP16 sparse U-Net decoders (bundle
formatVersion 2, `QuantizedCheckpoint`, scopes `transformer_blocks` /
`sparse_unet_decoder`) and stage-boundary `Memory.clearCache()` are
implemented and tested on synthetic/reduced fixtures, and production
weights are measured end to end at pipeline `512` (Q8 bundle is 54.2%
of full-precision bytes and its GLB geometry matches within 0.45%
Chamfer RMS — see `docs/wiki/04-Memory-and-Performance.md`), as are
`1024_cascade` runs and a perceptual texture check.
`1536_cascade` and Mesquette integration remain. See
`docs/PLAN.md` for M1–M4.

Non-goals (the fence — see `docs/PLAN.md`): no training, no CUDA, no
weights in this repo, and no redistribution of the gated / separately
licensed DINOv3 or RMBG-2.0 models. This package does inference only.

## Documentation index

- [docs/PLAN.md](docs/PLAN.md): milestones M0–M4 and the decision log
  (name checks, prior art, license caveats).
- [docs/CODING-STANDARDS.md](docs/CODING-STANDARDS.md): mandatory coding
  standards (zero scalar MLX indexing, float32 promotion, strict weight
  loading).
- [docs/FILE-STRUCTURE.md](docs/FILE-STRUCTURE.md): canonical repo map.
- [docs/knowledge-graph.md](docs/knowledge-graph.md): human index for
  [docs/knowledge-graph.json](docs/knowledge-graph.json).
- [docs/wiki/01-Architecture-and-Dataflow.md](docs/wiki/01-Architecture-and-Dataflow.md),
  [02-Weights-and-Bundle.md](docs/wiki/02-Weights-and-Bundle.md),
  [03-Build-CI-and-Testing.md](docs/wiki/03-Build-CI-and-Testing.md),
  [04-Memory-and-Performance.md](docs/wiki/04-Memory-and-Performance.md).

## Mandatory `xcodebuild` rule (never `swift build` or `swift test`)

Always build and run tests with `xcodebuild` via `run_tests.sh`:

```bash
./run_tests.sh
xcodebuild build -scheme TRELLIS2CLI -destination 'platform=macOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme TRELLIS2-Package -destination 'platform=macOS' -skipPackagePluginValidation -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

Plain `swift build` and `swift test` omit MLX's compiled Metal shader
library (`default.metallib`). CI (`.github/workflows/ci.yml`) runs
GitHub-hosted (`macos-26`, Xcode 26.5) plus an Ubuntu job running the
Python converter tests by default, with an optional gated self-hosted
Mac Studio lane (`.github/scripts/ci-workspace.sh`, `ENABLE_STUDIO_CI=true`).
CI is the compiler of record.

## Architecture layout

Every runtime file lives in `Sources/TRELLIS2Runtime/`:

- Configuration, sampler presets, SLat normalization, typed errors:
  `TRELLIS2Configuration.swift`
- Pure-Swift sparse coordinates / tensor (no MLX): `SparseTensor.swift`
- Pure-Swift Flow-Euler schedule + guidance-interval math (no MLX):
  `FlowEulerSampler.swift`
- Dense MLX sampling and guidance rescaling: `MLXFlowEulerSampler.swift`
- Upstream `pipeline.json` decoding + bundle manifest / bundle check:
  `PipelineManifest.swift`
- Output value types (`Mesh`, `MeshWithVoxel`, PBR layout): `Mesh.swift`
- Facade (bundle validation and full 8-checkpoint `generate`):
  `TRELLIS2Runtime.swift`
- CLI executable (bundle check, image-to-coordinate inference, sampling, restart diagnostics, tracing, decoding):
  `Sources/TRELLIS2CLI/main.swift`
- Alpha crop and DINOv3 features: `ConditioningImage.swift`, `DINOv3Conditioner.swift`
- Sparse flow transformer and direct BF16 / affine Q4-Q8 loading: `SparseStructureFlowModel.swift`
- Self-describing quantized checkpoint metadata (flow + sparse U-Net decoder scopes) and strict loading: `QuantizedCheckpoint.swift`
- Sampling from image tokens and standalone FLiTo decoding: `SparseStructureStage.swift`
- Sparse-coordinate SLat flow transformer and direct BF16 / affine Q4-Q8 loading: `SLatFlowModel.swift`
- Shape SLat sampling, Float32 denormalization, and CLI diagnostics: `ShapeSLatStage.swift`, `ShapeSLatDiagnostics.swift`
- Sparse 3D submanifold convolution and U-Net VAE decoders (shape + texture, direct FP16 / affine Q4-Q8 loading): `SparseConv3d.swift`, `SparseUnetVaeDecoder.swift`, `FlexiDualGridDecoder.swift`
- Pure-Swift flexible dual-grid mesh extraction and manifold hole filling (no MLX): `DualGridMeshExtractor.swift`
- Pure-Swift sparse 3D voxel attribute sampling (no MLX): `SparseVoxelSampler.swift`
- Texture SLat sampling, guided PBR decoding, full 8-checkpoint orchestration, and CLI diagnostics: `TextureSLatStage.swift`, `TextureSLatDiagnostics.swift`
- Pure-Swift glTF 2.0 binary (`.glb`) exporter with vertex-PBR and baked PNG atlas modes (no MLX): `GLBExporter.swift`
- Local safetensors diagnostics: `SparseStructureDiagnostics.swift` and
  `scripts/compare_conditioner.py`, `scripts/compare_sparse_decoder.py`, `scripts/compare_sparse_flow.py`
  (optional manual comparisons only)
- Weight conversion (decoder payload, flow/decoder validation, pure-NumPy Q4/Q8): `scripts/convert_weights.py`

## Converter & docs checks

Run before finishing any change:

```bash
python3 -m unittest scripts/test_convert_weights.py
```

## Zero-drift rule

A commit that adds, moves, renames, or changes files or public APIs must
update, in that same commit:

- [docs/FILE-STRUCTURE.md](docs/FILE-STRUCTURE.md) when the tree changes,
- [docs/knowledge-graph.json](docs/knowledge-graph.json) and
  [docs/knowledge-graph.md](docs/knowledge-graph.md) — every added file
  gets a node (or joins an existing node's `modules`),
- the affected `docs/wiki/*.md` pages,
- [docs/PLAN.md](docs/PLAN.md) when a decision changes or a milestone
  moves.

Process is **Implement → Test → Document**. No done claim without test
evidence (CI run or local output) and updated docs.
