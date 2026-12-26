# FILE-STRUCTURE — trellis.2-mlx-swift

Canonical map of the tree during M4. One line per meaningful file or
directory. If a file exists and is not listed here, that is drift —
fix it in the same commit (zero-drift rule, `AGENTS.md`).

```
trellis.2-mlx-swift/
├── .github/
│   ├── scripts/ci-workspace.sh     # Per-run scratch isolation and cleanup for the self-hosted Mac Studio lane
│   └── workflows/ci.yml            # Dual-lane CI: hosted macos-26 + Ubuntu converter tests, gated self-hosted Mac Studio lane
├── .gitignore                      # Build products, weights/bundles, exported 3D outputs
├── .spi.yml                        # Swift Package Index: TRELLIS2Runtime docs, TRELLIS2-Package schemes
├── AGENTS.md                       # Router: identity, xcodebuild rule, architecture, zero-drift rule
├── CHANGELOG.md                    # Release notes (0.1.0 M0, unreleased)
├── CLAUDE.md                       # One-line pointer to AGENTS.md
├── CONTRIBUTING.md                 # Build/test workflow and coding rules for contributors
├── LICENSE                         # MIT, Copyright (c) 2026 Ismael Alex Otero
├── NOTICE                          # Upstream attribution; TRELLIS.2 / DINOv3 / RMBG-2.0 licenses separated
├── Package.swift                   # Package TRELLIS2: TRELLIS2Runtime + TRELLIS2CLI + TRELLIS2Provider, mlx-swift 0.33.1..<0.34.0
├── README.md                       # Overview, M1 status, quickstart, licensing
├── run_tests.sh                    # xcodebuild test runner (never swift test — metallib rule)
├── Integrations/MLX3D/
│   ├── Package.swift               # Provider test harness (tests only; product lives in the root package)
│   └── Tests/TRELLIS2ProviderTests/TRELLIS2ProviderTests.swift # Session and mesh tests
├── Sources/
│   ├── TRELLIS2Runtime/
│   │   ├── TRELLIS2Configuration.swift  # Pipeline types, sampler presets, SLat normalization, TRELLIS2Error
│   │   ├── SparseTensor.swift           # Pure-Swift sparse coordinates, canonical sort + dedup
│   │   ├── MLXFlowEulerSampler.swift    # Dense float32 sampling and clean-sample guidance rescaling
│   │   ├── FlowEulerSampler.swift       # Pure-Swift rescaled schedule + guidance-interval math
│   │   ├── PipelineManifest.swift       # pipeline.json decoding, BundleManifest v1/v2 + QuantizationSpec, bundle check
│   │   ├── QuantizedCheckpoint.swift    # Self-describing affine Q4/Q8 metadata (flow + decoder scopes), strict loading
│   │   ├── Mesh.swift                   # Mesh / MeshWithVoxel value types, PBR attribute layout
│   │   ├── ConditioningImage.swift      # Alpha crop, foreground callback and normalized pixels
│   │   ├── DINOv3Conditioner.swift       # ViT-L/16, 2D RoPE and local checkpoint loading
│   │   ├── SparseStructureFlowModel.swift # BF16/Q4/Q8 transformer, 3D RoPE and strict loading
│   │   ├── SparseStructureDiagnostics.swift # Direct and staged sparse coordinate exports
│   │   ├── SparseStructureStage.swift  # Image-to-coordinate pipeline, sampling and decoding
│   │   ├── SLatFlowModel.swift         # Sparse-coordinate BF16/Q4/Q8 SLat flow (shape 32ch / tex 64ch)
│   │   ├── ShapeSLatStage.swift        # Shape SLat sampling and Float32 denormalization
│   │   ├── ShapeSLatDiagnostics.swift  # Standalone shape SLat safetensors CLI interchange
│   │   ├── SparseConv3d.swift          # FlexGEMM submanifold 3×3×3 sparse conv (FP16 / Q4-Q8) and C2S upsampling
│   │   ├── SparseUnetVaeDecoder.swift  # Direct FP16/Q4-Q8 sparse U-Net decoder (shape 292→508 / tex 284→492)
│   │   ├── FlexiDualGridDecoder.swift  # Dual-grid post-processing and cascade coord quantization
│   │   ├── DualGridMeshExtractor.swift # Pure-Swift FDG mesh extraction and manifold hole filling
│   │   ├── SparseVoxelSampler.swift    # Pure-Swift FlexGEMM nearest/trilinear sparse voxel sampler
│   │   ├── TextureSLatStage.swift      # Texture SLat flow, guided PBR decode, 8-ckpt orchestration
│   │   ├── TextureSLatDiagnostics.swift # Standalone texture SLat sample/decode/export CLI interchange
│   │   ├── GLBExporter.swift           # Pure-Swift glTF 2.0 GLB export (vertex PBR / baked PNG atlas)
│   │   └── TRELLIS2Runtime.swift        # Facade: bundle-validating init + wired generate()
│   ├── TRELLIS2CLI/
│   │   └── main.swift                   # Help, version, bundle check, diagnostics, --export-glb, --generate
│   └── TRELLIS2Provider/
│       └── TRELLIS2Provider.swift       # MLX3DLoadableProvider adapter (imageToMesh) and geometry conversion
├── Tests/
│   └── TRELLIS2RuntimeTests/
│       ├── FixtureLoader.swift          # Loads Fixtures/ via #filePath
│       ├── TRELLIS2ConfigurationTests.swift  # Presets, raw values, normalization vs fixture
│       ├── SparseTensorTests.swift      # Canonicalization, dedup, ordering
│       ├── MLXFlowEulerSamplerTests.swift # Model time, branches, rescaling and validation
│       ├── FlowEulerSamplerTests.swift  # Schedule, warp formula, guidance predicate, Euler step
│       ├── ConditioningImageTests.swift # Alpha handling and reduced image-to-coordinate pass
│       ├── DINOv3ConditionerTests.swift  # Checkpoint layout, rotary phases and features
│       ├── SparseStructureFlowModelTests.swift # Header match, reduced flow and rotary tests
│       ├── SLatFlowModelTests.swift     # Shape/tex header match, sparse RoPE, concat cond, PyTorch ref
│       ├── ShapeSLatStageTests.swift    # Denorm round-trip, 1024² cond, end-to-end and diagnostics tests
│       ├── SparseConv3dTests.swift      # Dense 3D conv parity, C2S bit order, mask validation
│       ├── FlexiDualGridDecoderTests.swift # Header layout, PyTorch decoder parity, cascade quantization
│       ├── DualGridMeshExtractorTests.swift # FDG PyTorch ref, hole filling, input validation
│       ├── SparseVoxelSamplerTests.swift # FlexGEMM trilinear/nearest parity and input validation
│       ├── TextureSLatStageTests.swift   # Tex header, concat flow, PBR decode, 8-ckpt generate
│       ├── GLBExporterTests.swift        # GLB binary spec, linear RGB, PNG atlas, end-to-end runtime
│       ├── SparseStructureDiagnosticsTests.swift # Input checks, coordinate and logit export
│       ├── SparseStructureStageTests.swift # Reduced decoder forward, strict load and pooling
│       ├── PipelineManifestTests.swift  # Fixture decoding, bundle v1/v2 check, quantization validation
│       ├── QuantizedFlowTests.swift     # Q4/Q8 load/sample parity, strict rejection, bundle-v2 generate
│       ├── QuantizedDecoderTests.swift  # Q4/Q8 conv/decode parity, counts, strict rejection, guided decode
│       └── Fixtures/
│           ├── sparse-flow-shapes.json  # Original global and first-block parameter shapes
│           ├── shape-slat-flow-shapes.json # Upstream shape SLat 512/1024 parameter shapes
│           ├── tex-slat-flow-shapes.json   # Upstream texture SLat 512/1024 parameter shapes
│           ├── shape-decoder-shapes.json   # Upstream shape decoder template parameter shapes
│           ├── pipeline.json            # Verbatim copy of microsoft/TRELLIS.2-4B pipeline.json
│           └── normalization.json       # Shape/tex mean+std extracted from pipeline.json
├── scripts/
│   ├── compare_conditioner.py     # Local DINOv3 token comparison against Transformers
│   ├── compare_sparse_flow.py      # Optional PyTorch MPS vs MLX step, block and occupancy checks
│   ├── compare_sparse_decoder.py   # Optional CPU PyTorch vs MLX diagnostic
│   ├── convert_weights.py          # Checkpoint mapping (8), manifest v1/v2 writing; decoder conversion, Q4/Q8
│   └── test_convert_weights.py     # unittest for the mapping, manifest, BF16/FP16 quantization vs MLX
└── docs/
    ├── PLAN.md                     # Milestones M0–M4, upstream facts, decision log D1–D40
    ├── CODING-STANDARDS.md         # Standards: zero scalar MLX indexing, float32, strict loading
    ├── FILE-STRUCTURE.md           # This file
    ├── knowledge-graph.json        # Machine-readable module graph (dependsOn/usedBy)
    ├── knowledge-graph.md          # Human index for the knowledge graph
    └── wiki/
        ├── 01-Architecture-and-Dataflow.md  # Dependency direction, pipeline stages
        ├── 02-Weights-and-Bundle.md         # 8 checkpoints, bundle layout contract
        ├── 03-Build-CI-and-Testing.md       # xcodebuild rule, CI jobs, test inventory
        └── 04-Memory-and-Performance.md     # Memory posture, M4 quantization notes
```
