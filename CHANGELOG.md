# Changelog

All notable changes to `trellis.2-mlx-swift` are documented in this file.

## [Unreleased]

## [0.2.0] - 2026-12-26

- Export sampled color, metallic, roughness and opacity through TRELLIS2Provider using MLX3DRuntime 0.6.x.
- Report generation progress across sampling, decoding and extraction. Support per-request seed and pipeline selection.
- Accelerate sparse neighbor indexing, reduce temporary hole-filling storage and streamline material packing. Add reference comparisons across coordinate orderings and bounds.
- Model weights and the separately gated DINOv3 conditioner remain external.

## [0.1.0] - Initial scaffold

### Added
- SwiftPM package `TRELLIS2` (swift-tools 6.3, macOS 14 / iOS 17 /
  visionOS 1, `mlx-swift` `0.33.1..<0.34.0`) with library product
  `TRELLIS2Runtime`, executable `TRELLIS2CLI`, and test target
  `TRELLIS2RuntimeTests`, following the sibling `signalnotnoise`
  `*-mlx-swift` pattern.
- `TRELLIS2Configuration.swift`: `TRELLIS2PipelineType` (upstream raw
  values `512`, `1024`, `1024_cascade`, `1536_cascade`),
  `SamplerParameters` with the three exact upstream presets
  (sparse structure / shape SLat / tex SLat), `SLatNormalization` with
  the exact 32-channel shape and tex mean/std vectors from upstream
  `pipeline.json`, and the typed `TRELLIS2Error`.
- `SparseTensor.swift`: pure-Swift sparse coordinates with canonical
  sort + dedup (no MLX dependency).
- `FlowEulerSampler.swift`: pure-Swift rescaled timestep schedule and
  guidance-interval predicate mirroring upstream
  `FlowEulerGuidanceIntervalSampler`.
- `PipelineManifest.swift`: Codable decoding of upstream `pipeline.json`
  and the converted-bundle `BundleManifest` with the 8 required
  checkpoint stems and a non-throwing bundle check.
- `Mesh.swift`: `Mesh` / `MeshWithVoxel` value types and the PBR
  attribute layout (base_color 0..<3, metallic 3..<4, roughness 4..<5,
  alpha 5..<6).
- `TRELLIS2Runtime` facade: bundle validation on init;
  `generate(imageData:)` throws `.notYetImplemented(stage:)` (M1+).
- `TRELLIS2CLI` with `--help`, `--version`, and `--check-bundle <dir>`.
- `scripts/convert_weights.py`: real checkpoint mapping table (8
  checkpoints) and manifest/normalization writing, with tensor payload
  conversion stubbed behind a clear `NotImplementedError`;
  `scripts/test_convert_weights.py` covers the mapping and manifest.
- Deterministic XCTest suite for configuration presets, normalization
  vectors (against bundled fixtures), sparse canonicalization, sampler
  schedule math, and manifest decoding. No network, no weights, no
  live model.
- Documentation set: `AGENTS.md`, `docs/PLAN.md`,
  `docs/CODING-STANDARDS.md`, `docs/FILE-STRUCTURE.md`, knowledge-graph
  pair, and four wiki pages; GitHub-hosted CI (macOS build/test via
  `xcodebuild` + Ubuntu Python converter tests); `.spi.yml`.
