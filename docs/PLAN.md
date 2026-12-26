# PLAN — trellis.2-mlx-swift

## 1. What this is

A native Swift + MLX port of Microsoft TRELLIS.2 (image-to-3D, O-Voxel
representation, PBR structured latents) following Alex's existing
`signalnotnoise/*-mlx-swift` pattern (FLiTo, Shap-E, TripoSR): SwiftPM
package, `xcodebuild`-only builds, GitHub-hosted CI, Camino-style docs.

Package `TRELLIS2`; products `TRELLIS2Runtime` (library) and
`TRELLIS2CLI` (executable); tests in `TRELLIS2RuntimeTests`.
Platforms macOS 14 / iOS 17 / visionOS 1 (declared once in
`Package.swift`); swift-tools 6.3; `mlx-swift` `0.33.1..<0.34.0`.

## 2. Upstream facts (verified against signalnotnoise/TRELLIS.2 and
microsoft/TRELLIS.2-4B pipeline.json)

- Sparse 3D VAE downsamples 16×. PBR attrs: base_color 0..<3,
  metallic 3..<4, roughness 4..<5, alpha 5..<6.
- Conditioner: DINOv3 ViT-L/16, `cond_channels` 1024.
- Sparse structure flow: in/out 8ch, model_channels 1536, 30 blocks,
  12 heads, mlp_ratio 5.3334, RoPE, bf16; latent resolution 16,
  structure resolution 64³ (decoder resamples per pipeline type).
- Sparse structure decoder: latent 8ch, channels [512, 128, 32], fp16,
  from TRELLIS-image-large (`ss_dec_conv3d_16l8_fp16`).
- Shape SLat flow (512: res 32; 1024: res 64): in/out 32ch, 1536 model
  channels, 30 blocks. Shape decoder `FlexiDualGridVaeDecoder`:
  resolution 256, channels [1024, 512, 256, 128, 64], latent 32, fp16.
- Tex SLat flow (512/1024): in 64ch, out 32ch. Tex decoder
  `SparseUnetVaeDecoder`: out 6ch (PBR attrs), latent 32.
- Samplers: `FlowEulerGuidanceIntervalSampler`, sigma_min 1e-5.
  Sparse: steps 12, guidance 7.5, rescale 0.7, interval [0.6, 1.0],
  rescale_t 5.0. Shape: steps 12, guidance 7.5, rescale 0.5,
  interval [0.6, 1.0], rescale_t 3.0. Tex: steps 12, guidance 1.0,
  rescale 0.0, interval [0.6, 0.9], rescale_t 3.0.
- Shape and tex SLat normalization: exact 32-channel mean/std vectors
  in `Sources/TRELLIS2Runtime/TRELLIS2Configuration.swift` and
  `Tests/TRELLIS2RuntimeTests/Fixtures/normalization.json`.
- Pipeline types (exact upstream strings in
  `trellis2_image_to_3d.py run()`): `512`, `1024`, `1024_cascade`
  (default), `1536_cascade`.

## 3. Non-goals fence

- No training or fine-tuning.
- No CUDA code paths; MLX/Metal only.
- No weights in this repo (converted bundles live outside git).
- No redistribution of DINOv3 (DINOv3 License) or RMBG-2.0 (gated,
  non-commercial) weights.
- Not a general sparse-tensor framework; sparse support grows only as
  pipeline stages need it.

## 4. Milestones

- **M0 — Scaffold.** Package manifest, CI, docs set;
  configuration + sampler presets + normalization vectors; pure-Swift
  sparse coordinates and Flow-Euler schedule math; `pipeline.json` and
  bundle-manifest decoding; bundle validation; CLI shell; converter
  mapping table + manifest writing (payload conversion stubbed).
  Generation throws `.notYetImplemented(stage:)`.
- **M1 — Sparse structure (done).** DINOv3 conditioner + BiRefNet seam,
  `SparseStructureFlowModel`, `SparseStructureDecoder`, direct BF16 flow loading,
  decoder payload conversion and end-to-end sparse coordinates from an image
  validated against production weights and an FP32 reference. The `generate()`
  facade awaits M2/M3 mesh decoding.
- **M2 — Shape SLat (done; synthetic/reduced tests).** `SLatFlowModel`,
  512²/1024² DINOv3 conditioning, `ShapeSLatStage` (including end-to-end
  `512`/`1024`/`1024_cascade`/`1536_cascade` orchestration and
  `decode`), `SparseConv3d`, `SparseUnetVaeDecoder`,
  `FlexiDualGridDecoder`, and pure-Swift `DualGridMeshExtractor` are
  implemented and tested against independent PyTorch references.
  Production checkpoint validation remains optional/manual once the
  shape checkpoints are downloaded. M3 (texture SLat + PBR
  `MeshWithVoxel` decode) is next.
- **M3 — Texture SLat + decode (done; synthetic/reduced tests).**
  `TextureSLatStage`, `TextureSLatDiagnostics`, pure-Swift
  `SparseVoxelSampler`, pure-Swift `GLBExporter` (vertex PBR and baked
  PNG atlas modes), wired `TRELLIS2Runtime.generate(...)`,
  `TRELLIS2Provider` external DINOv3 `auxiliaryURLs` support, and CLI
  `--export-glb` / `--generate` are implemented and verified (including
  Python `trimesh` GLB parsing). Full-weight production validation for
  shape/texture checkpoints remains optional/manual once downloaded.
- **M4 — Quantization (in progress; quantization done and
  production-validated end to end at 512).** Affine Q4/Q8 for the five
  BF16 flow checkpoints and the two FP16 sparse U-Net decoders (bundle
  formatVersion 2, self-describing safetensors headers, pure-NumPy
  converter quantization verified against MLX `quantized_matmul`),
  plus stage-boundary `Memory.clearCache()`. Production measurements
  2026-12-23: `ss_flow` Q8 keeps occupancy (IoU 0.9908 @64³; Q4 0.8283),
  and full `--generate` runs at pipeline `512` from v1 and Q8 bundles
  produce geometrically matching GLBs (Chamfer RMS 0.45% of bbox
  diagonal) at 54.2% of the weight bytes — see
  `docs/wiki/04-Memory-and-Performance.md`. A controlled Release
  rerun (D32) shows end-to-end Q8 at timing parity, superseding the
  single-run Debug deficit in D31, and `1024_cascade` plus a
  perceptual texture check are now measured too (D33). Still open:
  `1536_cascade` production run and Mesquette integration (awaiting
  provider-placement and bundle-hosting decisions). (Alex's stated
  goal, 2026-12-17: quantize TRELLIS.2 weights so they are not as big
  and can run on MLX.)

## 5. Decision log

- **D1 (2026-12-22) Name.** Repo `trellis.2-mlx-swift`, package
  `TRELLIS2`. Name checks run 2026-12-22: the name is **free** on
  GitHub (no exact repo), on the Swift Package Index (404 and not in
  PackageList; only `SunDay185/trellis2-client-swift` and
  `valentinradu/Trellis` match "trellis"), and on Hugging Face (search
  for `trellis.2-mlx-swift` and `trellis2-mlx-swift` returns [];
  signalNotNoise has only flito-mlx, shap-e-mlx, triposr-mlx).
- **D2 (2026-12-22) Prior art, recorded honestly.** A competing port
  already exists: `xocialize/mlx-trellis2-swift` (Python-free Swift
  port, weights at `xocialize/trellis2-mlx` on Hugging Face). This repo
  is not the first Swift port. Alex's differentiation: (a) his own repo
  pattern and documentation discipline, shared with FLiTo/Shap-E/
  TripoSR; (b) a quantization focus (M4); (c) integration with
  Mesquette and MLX3DRuntime, his own downstream consumers.
- **D3 (2026-12-22) Licenses kept separate.** TRELLIS.2 code + weights
  are MIT (Microsoft). DINOv3 is under Meta's DINOv3 License. RMBG-2.0
  is gated and non-commercial (BRIA). `NOTICE` separates all three;
  neither gated model is redistributed from this repo.
- **D4 (2026-12-22) Pipeline types.** All four upstream strings are in
  `TRELLIS2PipelineType`, including `1536_cascade`, even though the
  TRELLIS.2-4B pipeline.json ships no 1536-specific checkpoints (it
  reuses the 1024 flow models upstream).
- **D5 (2026-12-22) CI lane.** GitHub-hosted (macos-26 / Xcode 26.5),
  adapted from FLiTo, plus an Ubuntu job for the Python converter
  tests. No self-hosted Studio lane at M0.
- **D6 (2026-12-22) Bundle format is a contract.** `manifest.json`
  (formatVersion 1) + `weights/<stem>.safetensors` + `normalization.json`
  + copied `pipeline.json`, as decoded by `BundleManifest`. Changes are
  breaking and must update the converter, the Swift decoder, and the
  tests in the same commit.
- **D7 (2026-12-22) Honest stubs.** Converter tensor-payload conversion
  and `generate(imageData:)` raise/throw explicitly. Nothing in M0
  pretends to generate a mesh.
- **D8 (2026-12-22) Provider preparation at M0.** Keep the MLX3DRuntime
  0.5.x adapter in a separate local package. The root product has no
  dependency on the host. Opt-in registration
  exercises request routing before inference exists. Usable generation,
  material export and production integration remain future milestones.
- **D9 (2026-12-22) Reuse the sparse decoder.** The root package now
  depends directly on FLiToRuntime 0.1.x for the shared TRELLIS decoder.
  M1 starts with standalone decoder conversion, strict loading and integer
  occupancy extraction. Real-weight parity remains pending. D7 still applies to unsupported payloads.
- **D10 (2026-12-22) Mixed precision and sampling.** Header inspection
  showed that the sparse decoder retains FP32 normalization and boundary
  projections. Preserve those values and accept the previous uniform
  FP16 layout as a complete alternate schema. The dense MLX sampler is
  tested with injected velocities and a reduced BF16 flow backbone.
- **D11 (2026-12-22) Load sparse flow directly.** The original BF16
  linear weights match MLX layout. Translate module names during strict
  loading to avoid a second 2.58 GB file. The standalone sampler accepts
  precomputed DINOv3 tokens and explicit noise. It does not load DINOv3.
- **D12 (2026-12-22) Standalone image conditioning.** Combine local
  DINOv3 ViT-L/16, BF16 flow and sparse decoding in SparseStructureStage.
  Reuse FLiTo patch embedding, MLP, LayerScale and final image resize.
  Require a caller-supplied background remover for opaque images.
  The DINOv3 file remains outside the eight-checkpoint bundle. Synthetic
  integration passes. Production compatibility and parity are pending.
- **D13 (2026-12-22) Compare M1 stages independently.** Exchange
  safetensors at the sampler and decoder boundaries. A manual comparison
  with the original decoder checkpoint measured high occupancy overlap
  on synthetic latents. Automated tests use synthetic fixtures only.
  Full-weight flow, DINOv3 and real-image validation remain open.
- **D14 (2026-12-22) Exercise production sparse flow.** Compute the
  concrete token count before constructing MLX arrays. Run the original
  BF16 checkpoint with shared FP32 inputs in Swift and PyTorch MPS.
  Compare the final latents and decode both through one implementation.
  Random normalized tokens yielded empty grids. Use zero tokens as a
  second diagnostic with nonempty occupancy. Both inputs are synthetic.
  Flow parity and real-image validation with DINOv3 remain open.
- **D15 (2026-12-22) Separate single-step error from trajectory drift.**
  Observe completed Euler states only for diagnostics. Compare independent
  trajectories, then replay the PyTorch updates using MLX input states.
  Keep the standalone latent format and public sampling API unchanged.
- **D16 (2026-12-22) Promote the sparse flow GELU calculation.** Replay
  the final positive prediction block by block with shared inputs and a
  diagnostic FP32 control. Evaluate the tanh GELU approximation in FP32,
  then round to the backbone dtype before the contraction. Keep original
  BF16 weights and projections. The seed 42 zero-token run improved at
  both grid resolutions. Real-image and multi-seed validation remain open.
- **D17 (2026-12-22) Compare sampler builds on shared inputs.** Keep
  the FP32 GELU calculation pending broader evidence. On the two new
  zero-conditioning seeds, 64³ IoU improved for 43 and regressed for
  44, leaving their mean effectively unchanged. Report seed 42 separately
  because it informed the precision change. Validate real conditioning
  before drawing conclusions about image quality.
- **D18 (2026-12-22) Retain FP32 GELU after paired seed 44 replay.**
  The current sampler had lower local error at every step on its own
  trajectory. The final reversal also occurred with PyTorch applying the
  last update to each build's incoming state. Keep the production schedule
  unchanged. This synthetic result leaves real-image validation open.
- **D19 (2026-12-22) Validate local DINOv3 conditioning.** Reuse the
  production preprocessing and encoder for CLI traces and flow inputs.
  The original 415 FP32 tensors loaded strictly. On two cutouts, token
  RMSE versus Transformers was below 0.0000022 with shared pixels.
  Keep the checkpoint separate from the bundle. Opaque CLI images still
  require external cutout preparation.
- **D20 (2026-12-22) Expose direct sparse coordinate export.** Run the
  public image-to-coordinate API from the CLI with three local checkpoints.
  Share keyed noise and coordinate serialization with the staged commands.
  Verify the selected grid row for row against staged MLX output. Keep
  this separate from mesh generation and the eight-file bundle check.
  Direct and staged MLX exports matched exactly on the chair and robot.
  The robot's 64³ IoU against independent PyTorch sampling dropped from
  0.989010 on seed 42 to 0.687266 on seed 43. Investigate conditioned
  trajectory divergence before claiming numerical parity.
- **D21 (2026-12-22) Diagnose conditioned trajectory drift with restarts.**
  Continue the original schedule from a saved state without changing
  model time or guidance. The robot seed 43 replay showed substantial
  amplification of earlier state differences. Keep the normal MLX path
  independent of PyTorch. The restart measurements are controls and do
  not establish production parity.
- **D22 (2026-12-22) Resolve robot seed 43 divergence and fix PyTorch MPS reference GELU.**
  Tracing confirmed there is no bug in Swift MLX `SparseStructureFlowModel`
  or `MLXFlowEulerSampler`. PyTorch MPS computed BF16
  `F.gelu(..., approximate="tanh")` with ~30% element error relative to
  exact FP32→BF16 (matching CPU/CUDA and Swift MLX's FP32-promoted
  GELU). Promoting GELU to FP32 in `scripts/compare_sparse_flow.py` and
  adding `--fp32-reference` confirmed Swift MLX BF16 is much closer to
  the FP32 gold standard than PyTorch MPS BF16 (85.63% vs 64.41%
  pre-fix / 73.37% post-fix at 64³, with 85.2% of the differing head
  voxels at `z ≥ 40` present in FP32). The remaining gap vs FP32
  matches pure FP32's own 378× sensitivity to a `5e-4` step-1
  perturbation. M1 sparse-flow numerical parity is settled; next
  milestone is M2 (Shape SLat).
- **D23 (2026-12-22) Direct BF16 SLat flow with full global attention and sparse 3D RoPE.**
  Verified against upstream `trellis2/models/structured_latent_flow.py`
  and Hugging Face safetensors headers: both
  `slat_flow_img2shape_dit_1_3B_{512,1024}_bf16` (and M3's 64-channel
  `tex_slat_flow_model`) share the exact 640-tensor BF16 transformer
  layout with `attn_mode='full'` (no `cu_seqlens` or spatial windowing),
  sparse 3D RoPE over arbitrary `(x, y, z)` coordinates,
  `VarLenTensor` population-std (`ddof = 0`) CFG rescaling, Float32
  `SLatNormalization.shape` denormalization, and 512²/1024² DINOv3
  conditioning. `SLatFlowModel`, `ShapeSLatStage`, and
  `ShapeSLatDiagnostics` reuse M1's block, attention, and sampler code.
  `FlexiDualGridVaeDecoder` (sparse 3D submanifold convolutions and
  upsampling) and dual-grid mesh extraction remain the next M2 slices.
- **D24 (2026-12-22) Direct FP16 sparse U-Net decoders with active-neighbor convolution.**
  Verified directly against `shape_dec_next_dc_f16c32_fp16.safetensors`
  (292 FP16 tensors), `tex_dec_next_dc_f16c32_fp16.safetensors` (284 FP16
  tensors), `JeffreyXiang/FlexGEMM`, and `sparse_unet_vae.py`: both
  checkpoints already ship in `[Co, 3, 3, 3, Ci]` FlexGEMM layout and
  load strictly without weight conversion. `SparseConv3d` uses
  per-offset `take` gather and `at[].add` scatter-add with FP32
  cross-offset accumulation to avoid a 27× `im2col` allocation.
  `SparseChannel2Spatial(2)` uses `dx = subidx & 1`,
  `dy = (subidx >> 1) & 1`, `dz = (subidx >> 2) & 1` and preserves
  `(parentIndex, subidx)` ordering. `SparseUnetVaeDecoder` covers both
  shape (`predSubdiv: true`, 7ch) and texture (`predSubdiv: false`, 6ch,
  consuming `guideSubdivisions`); `FlexiDualGridDecoder` adds dual-grid
  post-processing (`voxelMargin = 0.5`) and cascade coordinate
  quantization with step-down by 128 under `maxNumTokens`. Dual-grid
  mesh extraction and end-to-end orchestration remain M2.3.
- **D25 (2026-12-22) Pure-Swift dual-grid mesh extraction and M2 cascade orchestration.**
  `DualGridMeshExtractor` ports upstream
  `o_voxel.convert.flexible_dual_grid_to_mesh` and
  `CuMesh::fill_holes(max_hole_perimeter)` to pure Swift with zero MLX
  dependency after bulk host readback. Hole filling counts **undirected**
  edge incidence so interior edges with mixed face winding are never
  treated as boundary holes, capping simple manifold loops with
  perimeter `< maxHolePerimeter` via centroid fans aligned to neighboring
  half-edges. `SparseUnetVaeDecoder.upsample` stops early at
  `upsampleTimes` to match `sparse_unet_vae.py`.
  `ShapeSLatStage.generateMesh` orchestrates `512`, `1024`,
  `1024_cascade`, and `1536_cascade` with strict call-local `low_vram`
  model scoping and adds `ShapePipelineCheckpoints` plus CLI
  `--decode-shape-slat` (`fillHoles: false` by default).
  `TRELLIS2Runtime.generate(...)` stays an honest
  `.notYetImplemented(stage: .sparseStructure)` stub until M3 adds
  texture SLat and PBR `MeshWithVoxel`.
- **D26 (2026-12-22) Texture SLat 64ch conditioning, guided PBR decode, and sparse voxel sampling.**
  Verified against Hugging Face safetensors headers for
  `slat_flow_imgshape2tex_dit_1_3B_{512,1024}_bf16` (640 BF16 tensors,
  `input_layer.weight: [1536, 64]`, `out_layer.weight: [32, 1536]`),
  `tex_dec_next_dc_f16c32_fp16.json`, `o_voxel/postprocess.py`, and
  `FlexGEMM` `grid_sample.cu`: `TextureSLatStage` reuses
  `ShapeSLatStage.runConditioningAndShape(...)`, normalizes shape SLat
  with `SLatNormalization.shape` as the 32-channel `concatConditioning`
  input, denormalizes texture SLat with `SLatNormalization.tex`, and
  decodes `SparseUnetVaeDecoder(.texture)` with shape decoder
  `guideSubdivisions` scaled by `raw * 0.5 + 0.5` into `MeshWithVoxel`
  (`origin = [-0.5, -0.5, -0.5]`, `voxelSize = 1 / resolution`,
  `voxelShape = [1, 6, res, res, res]`). `SparseVoxelSampler` ports
  `grid_sample.cu` (`floor(q - 0.5)` trilinear blend renormalized over
  occupied neighbors, plus `nearest`) in pure Swift with `MeshWithVoxel`
  convenience queries. CLI adds `--sample-tex-slat` and
  `--decode-tex-slat`. `GLBExporter` and wiring
  `TRELLIS2Runtime.generate(...)` remain M3.2.
- **D27 (2026-12-22) Pure-Swift PBR GLB export and end-to-end runtime wiring.**
  `GLBExporter` writes deterministic glTF 2.0 binary (`.glb`) files
  with zero MLX dependency using CoreGraphics/ImageIO for PNG encoding.
  It defaults to right-handed Y-up conversion `(x, y, z) -> (x, z, -y)`
  and supports both `.vertexColors` (IEC 61966-2-1 sRGB→linear `COLOR_0`
  plus mean metallic/roughness factors, zero vertex duplication) and
  `.bakedTextures(textureSize:)` (one triangle per square cell with
  closed right-triangle simplex projection for exact gutter dilation,
  straight unpremultiplied `baseColorTexture` PNG, and
  `metallicRoughnessTexture` PNG packed `[0, roughness, metallic, 255]`).
  `TRELLIS2Runtime` accepts optional external `conditionerURL` and
  delegates `generate(imageData:)` / `generate(image:)` to
  `TextureSLatStage.generate(...)`; `TRELLIS2Provider` maps
  `key.auxiliaryURLs.first` to `conditionerURL` (rejecting `> 1`
  auxiliary URLs). CLI adds `--export-glb` and `--generate`. M4
  (quantization, memory tuning, and full-weight benchmarks) is next.
- **D28 (2026-12-22) Flow-only affine quantization, bundle v2, no decoder
  quantization yet.** `QuantizationSpec` (affine, bits 4/8, groupSize
  32/64/128) is recorded both in bundle `formatVersion: 2` manifest
  metadata (bundle-wide and per entry; v1 manifests carrying any
  quantization field are rejected) and in each quantized checkpoint's
  safetensors header (`quantization_mode/bits/group_size/scope`, scope
  `transformer_blocks`). Scope is exactly the seven linear projections
  inside each flow transformer block; norms, biases, `t_embedder`,
  `adaLN_modulation`, boundary layers, all three FP16 decoders, and
  DINOv3 stay full precision. `QuantizedCheckpoint.loadFlowWeights`
  swaps blocks between `Linear` and `QuantizedLinear` per file under
  the unchanged strict verify set, rejecting partial metadata, wrong
  packed/scale dtypes, and FP32 diagnostic promotion. The converter
  quantizes in pure NumPy (`--quantize`, `--quantize-flow`) and refuses
  decoder quantization (`NotImplementedError`, planned M4.2). Stage
  boundaries call `Memory.clearCache()`. Evidence is synthetic/reduced
  (single-layer dequantized parity < 1% relative RMSE, reduced-model
  Q8 < Q4 error, end-to-end Q4 bundle-v2 generation); production
  full-weight accuracy and performance remain unmeasured.
- **D29 (2026-12-23) Q8 is the production default; Q4 is opt-in only.**
  Local production run of `ss_flow_img_dit_1_3B_64_bf16` quantized with
  `--quantize-flow` and sampled by the Debug CLI on the saved M1 chair
  inputs: Q8 g64 = 53.8% of BF16 bytes, ~45% less max RSS, ~32% faster,
  occupancy IoU 0.9908 @64³ vs BF16; Q4 g64 = 29.1% of bytes but IoU
  0.8283 @64³ (structure visibly degrades). Full table and caveats
  (single checkpoint, single input, single warm-cache run each) live in
  `docs/wiki/04-Memory-and-Performance.md`. Shape/texture flows and
  end-to-end quantized generation remain unmeasured.
- **D30 (2026-12-23) Sparse U-Net decoder quantization (M4.2), runtime
  quantized sparse convolution.** New header scope `sparse_unet_decoder`:
  every `SparseConv3d` kernel is flattened in `(kernelIndex, outChannel)`
  order to `[27·Co, Ci]`, affine-quantized along `Ci`, and applied at
  runtime through `quantizedMM` per offset (packed `uint32`, FP16
  scales/biases; FP32 cross-offset accumulation and conv bias unchanged).
  MLP and `to_subdiv` linears swap to `QuantizedLinear` (FP16 scales);
  norms, biases, `from_latent` (32 input channels), and the
  FP32-projected `output_layer` stay FP16. The FLiTo sparse-structure
  decoder is never quantized (different dense-conv layout, smallest
  decoder). Production tensor counts become 508 (shape) / 492 (texture).
  The decoder loader swaps modules to match the file header under the
  unchanged strict verify set and cross-rejects the flow scope (and vice
  versa). The converter quantizes FP16 sources in pure NumPy via a shared
  affine core (`--quantize-decoder`, bundle `--quantize` now covers 7 of 8
  checkpoints), verified against MLX `quantized_matmul` in the Python
  tests. Evidence is synthetic/reduced (single-conv dequantized parity
  < 1% relative RMSE, guided decode parity with Q8 < Q4, end-to-end
  guided PBR decode on Q8 decoders); no production decoder checkpoint
  has been downloaded or measured yet.
- **D31 (2026-12-23) Production end-to-end Q8 validation at pipeline
  512.** Downloaded the remaining TRELLIS.2-4B checkpoints (four SLat
  flows, both sparse U-Net decoders) and built local v1
  (14,967,462,750 weight bytes) and Q8 g64 v2 (8,106,895,566 bytes,
  54.2%) bundles; both pass `--check-bundle`. `--generate` (TripoSR
  chair cutout, production DINOv3, seed 42, Debug CLI, one run each):
  v1 154.21 s / peak footprint 21.91 GB / 884,002 verts; Q8 189.63 s /
  21.23 GB / 903,164 verts. Geometry matches (Chamfer RMS 0.45% of
  bbox diagonal, volume within 1.8%); PBR mean factors drift more
  (metallic 0.001→0.074, roughness 0.497→0.581) and remain unchecked
  perceptually. Q8 end-to-end was slower in Debug despite the sparse
  flow alone being faster, and peak footprint is activation-dominated,
  so Q8's proven wins are disk size and max RSS (−45%), not Debug wall
  time. `1024_cascade`/`1536_cascade` production runs and
  Release-build benchmarks remain open. Full table in
  `docs/wiki/04-Memory-and-Performance.md`.
- **D32 (2026-12-23) The D31 Debug Q8 slowdown was measurement
  conditions; Release Q8 is at parity.** Controlled rerun of the D31
  comparison (Release CLI, interleaved v1/Q8/v1/Q8, same bundles,
  image, seed, and `512` pipeline; load average and thermal state
  logged, no thermal warnings): v1 mean 93.41 s vs Q8 mean 91.75 s
  with overlapping ranges, and an isolated production shape-decoder
  run agrees (FP16 mean 12.53 s vs Q8 12.59 s). Release GLBs are
  byte-identical to the Debug GLBs per bundle. Conclusion: Debug
  host per-op overhead on the 27-dispatch quantized conv path (plus
  any unknowable single-run machine share) explained the deficit;
  Q8's proven wins are disk bytes (54.2%) and max RSS (−45%), with
  timing parity at pipeline 512 in Release. D31's Debug table stays
  as the historical single-run observation, explicitly superseded
  for timing conclusions by this entry and the wiki rerun section.
- **D33 (2026-12-23) `1024_cascade` production runs and perceptual
  texture check.** Default pipeline, Release CLI, same chair/seed/
  DINOv3, one run per bundle: v1 421.25 s (peak footprint 31.26 GB,
  4,122,381 verts) vs Q8 395.68 s (32.53 GB, 3,925,146 verts);
  Chamfer RMS 0.39% of bbox diagonal, signed volume within 11%.
  Cascade peak footprint (~31–33 GB) is near this 36 GB machine's
  ceiling in both variants — a deployment constraint independent of
  quantization. Perceptual check (custom shaded point-splat renders,
  4 views, both GLB pairs): silhouette IoU 0.970–0.990, overlap PSNR
  18.9–24.5 dB, full-frame SSIM 0.82–0.91, and visual inspection
  confirms the same chair including upholstery tufting, with only
  slight brightness drift (direction differs by pipeline, so it is
  trajectory divergence, not a Q8 bias). Splat-render limits are
  recorded in the wiki; `--mode texture` output was not separately
  rendered. `1536_cascade` remains unrun.
- **D34 (2026-12-23) Mesquette integration shape: root provider
  product, published Q8 bundle, per-user DINOv3.** User decisions:
  `TRELLIS2Provider` becomes a product of this repo's root
  `Package.swift` (source moved to `Sources/TRELLIS2Provider/`, root
  package now resolves `mlx-3d-runtime-swift` 0.5.x, nested
  `Integrations/MLX3D` reduced to a tests-only harness with scheme
  `TRELLIS2Integration-Package`), tagged `v0.1.0` for downstream
  version dependencies. Mesquette registers it externally via
  `ProviderRegistry` (not a builtin), with image-only picker routing
  under the same invariant as TripoSR. Weights: the MIT Q8 bundle is
  published to a `signalNotNoise` Hugging Face repo for
  `HFBundleDownloader`; DINOv3 is never redistributed — Mesquette
  downloads it from `facebook/dinov3-vitl16-pretrain-lvd1689m` with
  each user's own HF token (owner account access verified granted
  2026-12-23 via `whoami` + signed-download redirect; the repo is
  `gated: manual`, so every end user needs their own Meta approval).
  Scope this session: wire and build-verify Mesquette (its tree has
  unrelated in-progress work and stays uncommitted); no in-app
  production generation run. Note Mesquette additionally needs its
  MLX3DRuntime pin raised 0.3.0 → 0.5.0 because the provider API
  only exists since 0.5.0.
- **D35 (2026-12-25) Mesquette integration landed; Q8 bundle
  published.** Following D34: `v0.1.1` added
  `TRELLIS2GenerationOptions` (per-request pipeline type and seed via
  `.custom(...)`); Mesquette was wired additively and left
  uncommitted (`AppGenerationModel` with the same persisted raw
  values, `trellisMesh` in the session store, `TrellisSettings` on
  generation records, pickers and parameter controls on macOS/iOS/
  visionOS, MCP model selection, AGENTS/knowledge-graph invariants)
  with its MLX3DRuntime pin at 0.5.0. Build verification passed for
  macOS and iOS through both `Mesquette.xcodeproj` and
  `Mesquette-Dev.xcworkspace` (each keeps its own `Package.resolved`;
  both pin trellis 0.1.1), plus the model-selection/downloader/
  persistence test classes including a TRELLIS.2 selection test. No
  in-app generation was run, per D34 scope. The Q8 bundle is
  published at `signalNotNoise/trellis2-mlx` revision
  `c2856a15023b301726720d975f757f2ea4d00e35` (16 files,
  8,106,912,534 bytes; remote `checksums.sha256` verified identical
  to the prepared bundle), and Mesquette's
  `HFBundleDownloader.trellis2Revision` pins that commit. DINOv3 is
  excluded from the repo as decided; Mesquette resolves it per user
  with `HF_TOKEN`. Still open: in-app production generation proof,
  a DINOv3 token settings UI beyond the environment variable, and
  the `1536_cascade` production run.
- **D36 (2026-12-25) Provider PBR color, per-stage progress, and the
  axis-boundary verdict (from the Mesquette Train test).** The first
  in-app generation (Q8 `1024_cascade` seed 0, 831.61 s, 15,724,552
  triangles) produced a white locomotive apparently lying on its
  side with progress stuck at 2%. All three symptoms were verified
  against code. (1) Color: `TRELLIS2Provider.geometry` dropped PBR
  attributes under the mistaken assumption that per-voxel rows
  cannot become vertex colors. It now samples attributes
  trilinearly at native vertices through a new flat sampler
  (`SparseVoxelSampler.sampleFlat`, one packed buffer, 12 floats
  per vertex peak extra) and emits packed sRGB `vertexColors` plus
  linear metallic/roughness/opacity as `MeshPBR` (single `.blend`
  material, `validatePBR()`), integrating against the shared-PBR
  API in the local mlx-3d-runtime checkout; meshes without
  attributes keep the geometry-only fallback. (2) Axes: converting
  positions in the provider would be wrong. The shared runtime's
  documented contract stores meshes in generator coordinates
  (Shap-E/TripoSR/TRELLIS.2 all Z-up) and converts to Y-up only at
  export; converting here would double-convert on export and break
  Z-up consumers such as HybridMetal. Provider positions therefore
  stay native Z-up (locked by test); upright SceneKit display is a
  Mesquette-side gap shared by all Z-up MLX3D meshes. (3) Progress:
  the runtime emitted none and Mesquette drops at floor 0 for
  unknown phases, hence 2%. Runtime now emits ordered
  `TRELLIS2GenerationProgress` ticks (conditioning,
  sparse-structure, sparse-decode, shape, cascade-upsample,
  cascade-shape, texture, shape-decode, mesh-extraction,
  texture-decode; start at 0 and completion tick per phase, Euler
  steps for flows, U-Net stages for decoders), forwarded verbatim
  by the provider; Mesquette maps them to labels/weights/spans and
  MCP status reads the same `model.progress`. Cancellation during
  sampling is test-covered at runtime level. This change set is
  **uncommitted and compiles against the local mlx-3d-runtime
  checkout** (temporary path dependency in `Package.swift`, marked
  `TEMP-LOCAL-PBR`); it lands properly once the shared PBR API is
  released and the versioned requirement is restored and bumped.
  Still open: Mesquette SceneKit upright display for Z-up meshes,
  full PBR material consumption in Mesquette renderers (in progress
  there under `MLX_PBR`), quality presets/MCP pipeline selection,
  preview LOD, measured Release performance work, and the
  `1536_cascade` production run.
- **D37 (2026-12-25) Roadmap continuation: presets, MCP pipeline
  selection, and performance evidence.** Mesquette `QualityPreset`
  now maps to TRELLIS.2 pipelines (preview `512`, standard `1024`,
  high `1024_cascade`; the pipeline picker remains a manual
  override). This makes standard — not cascade — the first-run
  TRELLIS.2 default, a deliberate change justified by cascade's
  ~32 GB peak footprint (D33) and 831.61 s in-app Debug train run;
  `1536_cascade` is deliberately unmapped (no production run).
  MCP `generateFromImage` accepts a per-job `pipeline`
  (`512|1024|1024_cascade`) for `trellis2` only, validated before
  any generation starts. Performance evidence gathered without new
  generation runs: the new flat sampler measures 0.568 s per 100k
  trilinear samples in Debug and 0.018 s in Release
  (`testFlatSamplerPerformanceAtScale`), i.e. roughly 1.3 s to
  color ~7.8M vertices in Release — negligible beside sampling; a
  packed-integer lookup-key experiment measured 0.563 s Debug
  (within noise) and was reverted. SceneKit FPS samples from the
  Train run (15.7M triangles) average 108 FPS for one instance and
  73 FPS for three clones on the test machine, so preview LOD is
  not urgent on this hardware; it remains Mesquette-owned work
  (HybridMetal prepared-triangle seam in progress there, full mesh
  retained for export) rather than a runtime change. Generation
  time is dominated by flow sampling (Debug process samples put
  shape + texture flows at the majority of 831.61 s; Release CLI
  cascade was 395-421 s in D33 on a different input/seed, an
  indicative ~2x Debug penalty only). No runtime optimization was
  landed on speculation: conditioning already evaluates DINOv3
  once and reuses tokens across stages. Remaining, in order:
  in-app visual confirmation of color + upright display,
  SceneKit upright handling (Mesquette), the mlx-3d PBR release
  and dependency bump that lets this stack commit, SceneKit
  preview LOD if smaller-device evidence demands it, and the
  `1536_cascade` production run.
- **D38 (2026-12-26) Post-decode tail performance pass, measured.**
  Mesquette Debug evidence (four 512 generations, 1,319 s total)
  put 708 s after the `shape-decode` phase start and 306 s after
  the final 98% progress tick, with a 140 ms process sample caught
  inside mlx-3d's `Mesh.validatePBR()`. Controlled fixture
  benchmarks (Debug + Release, quality unchanged, no new peak
  retention) found: sparse neighbor-map construction is now a
  three-tier builder in `SparseConv3d.NeighborMap` — merge join
  for canonical sorted coordinates (Release 0.222 s → 0.027 s per
  238k-coordinate build), packed `UInt64` keys for unsorted
  in-range orders (0.102 s on a reversed-shell proxy, 0.178 s per
  314k genuine upsample output), struct-keyed fallback otherwise —
  shared by both decoders at every stage; `fillHoles` edge
  accounting is one packed-key dictionary probe per edge instead
  of two struct-keyed dictionaries (Debug 0.875 s → 0.480 s per
  636k faces, Release unchanged, half the transient dictionaries);
  texture attribute rows and provider position/face/channel
  buffers are bulk-copied contiguous blocks (`flattenRows3`,
  pointer deinterleave; Release row flatten 5.1× `flatMap`).
  Assessed and **not** landed: cross-decoder neighbor-map reuse
  (merge-join build is now ~0.1–0.4 µs/coord, while retaining all
  stage maps would hold hundreds of MB of index tensors through
  texture decoding against the no-peak-growth constraint);
  per-block cross-attention KV caching (est. ~0.75 GB retained at
  1024² conditioning for a small FLOP share when sparse N ≫
  context tokens — needs in-app stage timing before landing);
  GPU extraction/sampling (host Release segments total seconds at
  18M-triangle scale vs minutes of GPU flow sampling); a custom
  `SparseCoordinate` hash (measured neutral in all three
  dictionary consumers, reverted). `validatePBR` measured 9% of
  Debug provider conversion and ~1% in Release at 97k vertices —
  the sample was a snapshot coincidence, not the tail driver;
  Mesquette also validates again in `prepareMesh`, flagged for
  de-duplication on their side. The dominant Debug tail cost is
  the trilinear sampler itself (Release 0.18 µs/sample), i.e.
  build configuration. All parity suites pass unchanged
  (extraction faces, hole filling incl. mixed winding, decoder
  dense reference, PBR sampling, cancellation). Uncommitted with
  the D36/D37 stack pending the mlx-3d PBR release.

### D39 — Publish 0.2.0

The remote MLX3DRuntime 0.6.x requirement supersedes D36’s temporary local checkout. Both test schemes resolved 0.6.0.

- **D40 (2026-12-26) Dual-lane CI with optional self-hosted Mac Studio lane.**
  Supersedes D5's "No self-hosted Studio lane at M0". Keep the default
  GitHub-hosted `macos-26` (Xcode 26.5) and Ubuntu converter jobs so
  public PRs and forks stay green while no repo-level Studio runner is
  registered on `signalnotnoise/trellis.2-mlx-swift`, and add an
  optional `[self-hosted, macOS, mac-studio]` lane matching the
  HybridMetal / SpatialRig pattern: isolated per-run scratch directories
  via `.github/scripts/ci-workspace.sh` under `.trellis2-ci/`, gated on
  `vars.ENABLE_STUDIO_CI == 'true'`, the protected `mac-studio` GitHub
  Environment, and same-repo events excluding `dependabot[bot]`. No
  `sudo` or `xcode-select -s` on the persistent runner, and no
  `pull_request_target`.
