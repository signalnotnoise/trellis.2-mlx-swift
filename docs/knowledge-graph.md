# Knowledge graph — trellis.2-mlx-swift

Human index for [knowledge-graph.json](knowledge-graph.json). Standards:
[CODING-STANDARDS.md](CODING-STANDARDS.md). Router:
[../AGENTS.md](../AGENTS.md). Design: [PLAN.md](PLAN.md). Platforms:
macOS 14, iOS 17, visionOS 1 (package deployment targets).

Update rule: any commit that adds, moves, renames, or changes a file or
public API updates this graph, [FILE-STRUCTURE.md](FILE-STRUCTURE.md),
and the affected wiki pages **in the same commit**. A file that exists
but is in no node is drift. Pairwise consistency (`dependsOn` ↔
`usedBy`) is verified programmatically; M0 check: **zero violations**,
every file in the tree belongs to a node.

## Shape

```mermaid
flowchart TD
  manifest["Package.swift (TRELLIS2)"]
  config["runtime-configuration"]
  sparse["sparse-tensor"]
  sampler["flow-euler-sampler"]
  pipe["pipeline-manifest"]
  mesh["mesh"]
  facade["runtime-facade"]
  cli["cli (TRELLIS2CLI)"]
  converter["weight-converter"]
  ctests["converter-tests"]
  stests["swift-tests"]
  ci["ci"]
  run["run-tests-script"]
  docs["docs"]
  stage["sparse-structure-stage"] --> config
  stage --> vision["image-conditioning"]
  vision --> config
  stests --> vision
  stage --> sparse
  stage --> flow["sparse-structure-flow"]
  flow --> sampler
  flow --> config
  slat["slat-flow"] --> flow
  slat --> sampler
  slat --> sparse
  slat --> config
  shapestage["shape-slat-stage"] --> slat
  shapestage --> stage
  shapestage --> vision
  shapestage --> sparse
  shapestage --> config
  shapediag["shape-slat-diagnostics"] --> shapestage
  shapediag --> slat
  shapediag --> sparse
  shapediag --> config
  sconv["sparse-conv3d"] --> sparse
  sconv --> config
  svae["sparse-unet-vae-decoder"] --> sconv
  svae --> sparse
  svae --> config
  fdg["flexi-dual-grid-decoder"] --> svae
  fdg --> sparse
  fdg --> config
  fdg --> meshx["dual-grid-mesh-extractor"]
  meshx --> sparse
  meshx --> config
  meshx --> mesh
  shapestage --> fdg
  shapestage --> mesh
  shapestage --> pipe
  shapediag --> fdg
  shapediag --> mesh
  stests --> sconv
  stests --> svae
  stests --> fdg
  stests --> meshx
  vsamp["sparse-voxel-sampler"] --> sparse
  vsamp --> config
  vsamp --> mesh
  texstage["texture-slat-stage"] --> slat
  texstage --> shapestage
  texstage --> stage
  texstage --> vision
  texstage --> fdg
  texstage --> svae
  texstage --> sparse
  texstage --> config
  texstage --> mesh
  texstage --> pipe
  texdiag["texture-slat-diagnostics"] --> texstage
  texdiag --> slat
  texdiag --> svae
  texdiag --> sparse
  texdiag --> config
  texdiag --> mesh
  cli --> texdiag
  stests --> vsamp
  stests --> texstage
  stests --> texdiag
  glb["glb-exporter"] --> vsamp
  glb --> sparse
  glb --> config
  glb --> mesh
  qckpt["quantized-checkpoint"] --> config
  qckpt --> pipe
  flow --> qckpt
  slat --> qckpt
  stests --> qckpt
  converter --> qckpt
  facade --> texstage
  facade --> vision
  facade --> flow
  facade --> slat
  facade --> svae
  texdiag --> glb
  cli --> glb
  stests --> glb
  cli --> shapediag
  stests --> slat
  stests --> shapestage
  stests --> shapediag
  stests --> flow
  stests --> stage
  sampler --> config
  pipe --> config
  mesh --> sparse
  facade --> pipe
  facade --> config
  facade --> mesh
  provider["mlx3d-provider"] --> facade
  provider --> mesh
  provider --> vsamp
  ci --> provider
  run --> provider
  cli --> diag["sparse-diagnostics"]
  diag --> sparse
  diag --> stage
  diag --> vision
  condcheck["conditioner-comparison"] --> cli
  ctests --> condcheck
  diag --> flow
  diag --> config
  stests --> diag
  parity["decoder-comparison"] --> cli
  parity --> converter
  ctests --> parity
  flowcheck["flow-comparison"] --> cli
  flowcheck --> parity
  flowcheck --> converter
  ctests --> flowcheck
  cli --> config
  cli --> facade
  cli --> pipe
  converter --> pipe
  ctests --> converter
  stests --> config
  stests --> sparse
  stests --> sampler
  stests --> pipe
  stests --> facade
  ci --> cli
  ci --> stests
  ci --> ctests
  run --> stests
```

## Where to find things

| Task | Location |
| --- | --- |
| Package manifest, platforms, mlx-swift pin | `Package.swift` (node `manifest`) |
| Sampler presets, normalization vectors, typed errors | `Sources/TRELLIS2Runtime/TRELLIS2Configuration.swift` (node `runtime-configuration`) |
| Alpha preparation and DINOv3 | `ConditioningImage.swift` and `DINOv3Conditioner.swift` (node `image-conditioning`) |
| BF16/Q4/Q8 flow and 3D rotary attention | `Sources/TRELLIS2Runtime/SparseStructureFlowModel.swift` (node `sparse-structure-flow`) |
| Mixed-precision FLiTo decoder, strict loading and occupancy | `Sources/TRELLIS2Runtime/SparseStructureStage.swift` (node `sparse-structure-stage`) |
| Sparse-coordinate BF16/Q4/Q8 SLat flow (shape 32ch / texture 64ch) and sparse 3D RoPE | `Sources/TRELLIS2Runtime/SLatFlowModel.swift` (node `slat-flow`) |
| Shape SLat sampling and Float32 denormalization | `Sources/TRELLIS2Runtime/ShapeSLatStage.swift` (node `shape-slat-stage`) |
| Standalone shape SLat safetensors CLI interchange | `Sources/TRELLIS2Runtime/ShapeSLatDiagnostics.swift` (node `shape-slat-diagnostics`) |
| Submanifold 3×3×3 sparse conv and channel-to-spatial upsampling | `Sources/TRELLIS2Runtime/SparseConv3d.swift` (node `sparse-conv3d`) |
| Direct FP16 sparse U-Net VAE decoder (shape and texture) | `Sources/TRELLIS2Runtime/SparseUnetVaeDecoder.swift` (node `sparse-unet-vae-decoder`) |
| FlexiDualGrid post-processing and cascade coordinate quantization | `Sources/TRELLIS2Runtime/FlexiDualGridDecoder.swift` (node `flexi-dual-grid-decoder`) |
| Pure-Swift flexible dual-grid mesh extraction and manifold hole filling | `Sources/TRELLIS2Runtime/DualGridMeshExtractor.swift` (node `dual-grid-mesh-extractor`) |
| Pure-Swift FlexGEMM nearest/trilinear sparse voxel sampler | `Sources/TRELLIS2Runtime/SparseVoxelSampler.swift` (node `sparse-voxel-sampler`) |
| Texture SLat flow, guided PBR decode, and 8-checkpoint orchestration | `Sources/TRELLIS2Runtime/TextureSLatStage.swift` (node `texture-slat-stage`) |
| Standalone texture SLat sample/decode CLI interchange | `Sources/TRELLIS2Runtime/TextureSLatDiagnostics.swift` (node `texture-slat-diagnostics`) |
| Pure-Swift glTF 2.0 binary (`.glb`) PBR exporter | `Sources/TRELLIS2Runtime/GLBExporter.swift` (node `glb-exporter`) |
| Self-describing affine Q4/Q8 flow checkpoint metadata and strict quantized loading | `Sources/TRELLIS2Runtime/QuantizedCheckpoint.swift` (node `quantized-checkpoint`) |
| Sparse coordinates / canonicalization | `Sources/TRELLIS2Runtime/SparseTensor.swift` (node `sparse-tensor`) |
| Flow-Euler schedule, dense MLX sampling and guidance | `Sources/TRELLIS2Runtime/FlowEulerSampler.swift` and `MLXFlowEulerSampler.swift` (node `flow-euler-sampler`) |
| pipeline.json decoding, bundle manifest v1/v2 + QuantizationSpec + check | `Sources/TRELLIS2Runtime/PipelineManifest.swift` (node `pipeline-manifest`) |
| Mesh / MeshWithVoxel / PBR layout | `Sources/TRELLIS2Runtime/Mesh.swift` (node `mesh`) |
| Facade, bundle-validating init, generate stub | `Sources/TRELLIS2Runtime/TRELLIS2Runtime.swift` (node `runtime-facade`) |
| MLX3D provider product and its tests | `Sources/TRELLIS2Provider/` + `Integrations/MLX3D/` tests (node `mlx3d-provider`) |
| Direct and staged sparse CLI exports | `Sources/TRELLIS2Runtime/SparseStructureDiagnostics.swift` (node `sparse-diagnostics`) |
| Manual DINOv3 token comparison | `scripts/compare_conditioner.py` (node `conditioner-comparison`) |
| Paired sampler builds, schedule restarts, per-build step replay, BF16/FP32 block replay, FP32-GELU MPS fix and `--fp32-reference` gold standard | `scripts/compare_sparse_flow.py` (node `flow-comparison`) |
| Manual PyTorch decoder comparison | `scripts/compare_sparse_decoder.py` (node `decoder-comparison`) |
| CLI behaviour and exit codes | `Sources/TRELLIS2CLI/main.swift` (node `cli`) |
| Checkpoint mapping, decoder conversion + bundle writing | `scripts/convert_weights.py` (node `weight-converter`) |
| Converter tests | `scripts/test_convert_weights.py` (node `converter-tests`) |
| Swift tests + fixtures | `Tests/TRELLIS2RuntimeTests/` (node `swift-tests`) |
| CI and SPI configuration | `.github/workflows/ci.yml`, `.github/scripts/ci-workspace.sh`, `.spi.yml` (node `ci`) |
| Local test entry point | `run_tests.sh` (node `run-tests-script`) |
| All prose documentation | Root docs + `docs/` (node `docs`) |
