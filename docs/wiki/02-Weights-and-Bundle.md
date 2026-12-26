# 02 — Weights and Bundle

## The 8 checkpoints

| Key | Source repo | Stem | Dtype |
| --- | --- | --- | --- |
| sparse_structure_flow_model | microsoft/TRELLIS.2-4B | ss_flow_img_dit_1_3B_64_bf16 | bfloat16 |
| sparse_structure_decoder | microsoft/TRELLIS-image-large | ss_dec_conv3d_16l8_fp16 | float16 + float32 |
| shape_slat_flow_model_512 | microsoft/TRELLIS.2-4B | slat_flow_img2shape_dit_1_3B_512_bf16 | bfloat16 |
| shape_slat_flow_model_1024 | microsoft/TRELLIS.2-4B | slat_flow_img2shape_dit_1_3B_1024_bf16 | bfloat16 |
| shape_slat_decoder | microsoft/TRELLIS.2-4B | shape_dec_next_dc_f16c32_fp16 | float16 |
| tex_slat_flow_model_512 | microsoft/TRELLIS.2-4B | slat_flow_imgshape2tex_dit_1_3B_512_bf16 | bfloat16 |
| tex_slat_flow_model_1024 | microsoft/TRELLIS.2-4B | slat_flow_imgshape2tex_dit_1_3B_1024_bf16 | bfloat16 |
| tex_slat_decoder | microsoft/TRELLIS.2-4B | tex_dec_next_dc_f16c32_fp16 | float16 |

The original safetensors headers for the [eight pipeline entries](https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/pipeline.json)
were inspected on 2026-12-22. Each flow file contains 640 BF16 tensors.
Shape and texture decoders contain 292 and 284 FP16 tensors respectively.
The [sparse decoder](https://huggingface.co/microsoft/TRELLIS-image-large/blob/main/ckpts/ss_dec_conv3d_16l8_fp16.safetensors)
contains 36 FP16 tensors in the internal convolutions and 38 FP32 tensors
in normalization and input/output projections. The mapping's dtype is
nominal. The storage field records the exception for --list-mapping.

This table is the single mapping implemented by
`scripts/convert_weights.py` (`CHECKPOINTS`) and mirrored by
`BundleManifest.requiredModels` in Swift. The Python tests assert the
two agree with upstream `pipeline.json`.

## Bundle layout (compatibility contract, formatVersion 1 and 2)

```
bundle/
  manifest.json        # {formatVersion, package, models[{key, file, sourceRepository, sourceStem, quantization?}], quantization?}
  normalization.json   # {shape_slat: {mean, std}, tex_slat: {mean, std}}
  pipeline.json        # verbatim upstream copy
  weights/<stem>.safetensors
```

`TRELLIS2CLI --check-bundle <dir>` and `BundleManifest.check` validate
the TRELLIS2 v1 or v2 identity, unique keys, canonical checkpoint metadata
and eight regular files within the bundle. Missing entries are reported in
upstream order. M0 checks neither the tensor contents nor the two JSON
sidecars. Separately, PipelineManifest.decode checks sampler settings
and 32 finite means and positive scales per normalization block. Weights are never committed to this repo.

**Format version 2 (M4)** adds optional quantization metadata and nothing
else. The manifest may carry a bundle-wide `quantization`
(`{bits, groupSize, mode}`) and each model entry may carry its own. Version 1
manifests that contain any quantization field are rejected, and version 2
specs are validated (affine mode only, `bits` 4 or 8, `groupSize` 32, 64, or
128). Model identity (key, file, source repository, source stem) is unchanged
between versions, so v1 bundles keep working untouched.

Quantization has two scopes, recorded in each checkpoint's header.
`transformer_blocks` covers the five BF16 flow checkpoints, and within
each of those only the seven linear projections inside each transformer
block (`self_attn.to_qkv/to_out`, `cross_attn.to_q/to_kv/to_out`,
`mlp.mlp.0/2`); flow norms, biases, `t_embedder`, `adaLN_modulation`,
and input/output layers stay BF16. `sparse_unet_decoder` (M4.2) covers
the two FP16 sparse U-Net decoders: every `SparseConv3d` kernel
(flattened `(kernelIndex, outChannel)` to `[27·Co, Ci]`) plus the MLP
and `to_subdiv` linears, while decoder norms, biases, `from_latent`,
and the FP32-projected `output_layer` stay FP16. The FLiTo
sparse-structure decoder and the external DINOv3 conditioner are never
quantized, so a `--quantize` bundle carries the spec on 7 of its 8
entries. Each quantized checkpoint is self-describing: its safetensors
header carries `quantization_mode`, `quantization_bits`,
`quantization_group_size`, and `quantization_scope`, and the Swift
loaders refuse partial or unsupported metadata, the other scope's
files, stray `.scales`/`.biases` tensors, and FP32 diagnostic
promotion of quantized files. Packed weights are `uint32`; scales and
biases keep the checkpoint's own float dtype (BF16 flows, FP16
decoders). Tensor counts when quantized: 1060 per 30-block flow
(640 baseline + 30 × 7 × scales/biases), 508 shape decoder
(292 + 108 × 2), and 492 texture decoder (284 + 104 × 2).

**Published Q8 bundle (D34/D35).** The production-validated Q8
bundle is published at Hugging Face repo `signalNotNoise/trellis2-mlx`,
revision `c2856a15023b301726720d975f757f2ea4d00e35` (16 files,
8,106,912,534 bytes including README/LICENSE/NOTICE and a
`checksums.sha256` covering every other file). Consumers should pin
that revision and verify digests, as Mesquette's
`HFBundleDownloader.trellis2Revision` does. DINOv3 is deliberately
absent from the repo: it is Meta-gated, and each user downloads it
from `facebook/dinov3-vitl16-pretrain-lvd1689m` with their own
approved account.

## Conversion status

Only the sparse decoder requires conversion for M1. The converter accepts FP16
or FP32, moves Conv3d kernels from OIDHW to ODHWI and maps out_layer.0
and out_layer.2 to out_norm and out_conv. It rejects key collisions and
nonfinite results before replacing the destination. Other payloads
raise NotImplementedError.

For M4 the converter also validates the five flow checkpoints (strict BF16
name/shape layout) and the shape/texture decoders (FP16), and can
quantize flows and sparse U-Net decoders with
`--quantize {4,8} --group-size {32,64,128}` for a whole bundle or
`--quantize-flow SRC DST --key <flow key>` /
`--quantize-decoder SRC DST --key <decoder key>` for one file. The
quantizer is pure NumPy (no MLX or PyTorch at conversion time, one shared
affine core for BF16 and FP16 sources) and writes the MLX packed layout;
the Python tests verify both dtypes against MLX's own `quantized_matmul`
when MLX is installed. Writing a quantized bundle sets
`formatVersion: 2` and records the spec per flow/decoder entry (never on
the sparse-structure decoder entry).

Both `shape_dec_next_dc_f16c32_fp16.safetensors` (292 FP16 tensors) and
`tex_dec_next_dc_f16c32_fp16.safetensors` (284 FP16 tensors) already ship
in `FlexGEMM` `[Co, 3, 3, 3, Ci]` layout and load directly through
`SparseUnetVaeDecoder.load(from:)` with zero weight conversion required.
Strict loading verifies exact key translation (`from_latent`,
`output_layer`, `blocks.<i>.<j>.*`, and `to_subdiv` on shape), FP16
dtype, exact shapes, and no unexpected keys. The same loader accepts
converted `sparse_unet_decoder`-scope files (508/492 tensors), swapping
convs and MLP/`to_subdiv` linears to their quantized forms to match the
header; originals keep loading untouched.

## Image to coordinates

For an upright transparent CGImage, provide three local safetensors files.

```swift
let voxels = try SparseStructureStage.coordinates(
    image: image, conditioner: dinoURL, flow: flowURL, decoder: convertedDecoderURL)
```

Use a separately licensed [DINOv3 ViT-L/16 checkpoint](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
with the [Transformers 4.57.1 module layout](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/dinov3_vit/modeling_dinov3_vit.py),
the original sparse flow and the converted sparse decoder. The conditioner
expects one unprefixed file. The original checkpoint contains 415 FP32 tensors.
See [manual validation](03-Build-CI-and-Testing.md#manual-image-conditioning).
No credentials, weights or model downloads are included.

For opaque images supply `removeBackground`, a synchronous throwing
closure returning a transparent cutout of the same dimensions. Otherwise
the call throws `.notYetImplemented(stage: .rembg)`. The configuration
seed initializes an explicit MLX random key. Use the standalone sampler
below to provide exact noise for cross-framework comparisons.

## Standalone sparse flow

Supply the original local `ss_flow_img_dit_1_3B_64_bf16.safetensors`.
The Swift loader remaps names, checks all 640 shapes and BF16 dtypes,
rejects extra keys and applies the strict MLXNN update. The sampler can
run independently of the eight-checkpoint manifest.

```swift
let latent = try SparseStructureStage.sample(
    noise: noise, conditioning: tokens, checkpoint: flowURL)
let coordinates = try SparseStructureStage.decode(
    latent: latent, checkpoint: convertedDecoderURL)
```

Use 32,768 finite float32 noise values in [16,16,16,8] XYZ-channel order
and flattened [tokenCount,1024] DINOv3 features for one image. The caller
supplies both arrays. The default 12-step sparse schedule is deterministic
for fixed inputs. The host initializer requires a concrete token count,
computed from the validated feature length. The 512-pixel input uses
1,029 tokens. The [manual flow comparison](03-Build-CI-and-Testing.md#manual-flow-comparison)
accepts the same CLI input file via `--inputs`.

## Standalone shape SLat flow

Supply an original local BF16
`slat_flow_img2shape_dit_1_3B_512_bf16.safetensors` or
`slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors` checkpoint. Both
share the exact 640-tensor layout (32 channels in/out, 1536 width,
30 blocks, `attn_mode='full'`) and load directly without conversion.
`SLatFlowModel` also defines the 64-channel input layout for M3 texture
SLat via `concatConditioning`.

```swift
let shapeSLat = try ShapeSLatStage.sample(
    coordinates: voxels, noise: noise, conditioning: tokens, checkpoint: shapeFlowURL)
```

For end-to-end image conditioning at 512² or 1024², call the image
overload with `conditioningResolution: 512` (for the 512 model) or
`1024` (for the 1024 model). The stage samples in float32 using
population-std (`ddof = 0`) CFG rescaling and returns a `SparseTensor`
with denormalized 32-channel features (`slat * std + mean`).

To decode a shape SLat to a `Mesh` or run the full M2 pipeline (`512`,
`1024`, `1024_cascade`, or `1536_cascade`), use
`ShapeSLatStage.decode(shapeSLat:checkpoint:resolution:fillHoles:maxHolePerimeter:)`
or `ShapeSLatStage.generateMesh(image:checkpoints:configuration:)`.
`ShapePipelineCheckpoints(bundleURL:conditioner:)` resolves the five
shape-stage checkpoints from a validated bundle while keeping DINOv3
outside the bundle.

## Standalone texture SLat and PBR decode

`slat_flow_imgshape2tex_dit_1_3B_{512,1024}_bf16.safetensors` share the
640-tensor BF16 layout with `input_layer.weight: [1536, 64]` and
`out_layer.weight: [32, 1536]`, loading directly without conversion.
`TextureSLatStage.sample` normalizes the 32-channel shape SLat as
`concatConditioning` and denormalizes outputs with `SLatNormalization.tex`.
`TextureSLatStage.decode` runs `FlexiDualGridDecoder` first, releases it,
then runs `SparseUnetVaeDecoder(.texture)` with `guideSubdivisions` and
scales `raw * 0.5 + 0.5` in FP32 into `MeshWithVoxel`.
`TextureSLatStage.generate(image:checkpoints:configuration:)` runs all
eight checkpoints (resolved via `PipelineCheckpoints(bundleURL:conditioner:)`,
keeping DINOv3 outside the bundle). `TRELLIS2Runtime(bundleURL:conditionerURL:configuration:)`
wires the same pipeline through `generate(imageData:)` and `generate(image:)`,
and `GLBExporter` writes deterministic glTF 2.0 `.glb` files in pure Swift.

## Standalone decoder

Pass a single flat XYZ-channel latent and the converted file URL to
`try SparseStructureStage.decode(latent: latent, checkpoint: url, pipeline: .cascade1024)`.
The latent contains 16 × 16 × 16 × 8 floats. Loading checks exact keys,
shapes and per-key dtype before strict MLXNN update. New conversions
preserve FP32 projections and normalization. Uniform FP16 files from
the first converter still load, but reconvert from the original to
recover full precision. Other dtype mixtures are rejected. The decoder matches
[Microsoft's configuration](https://huggingface.co/microsoft/TRELLIS-image-large/blob/main/ckpts/ss_dec_conv3d_16l8_fp16.json).
Following the [upstream pipeline](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py#L215-L222),
threshold float32 logits above zero, pool occupied cells for 32³ output
and retain original spatial axis order. The result is a SparseTensor
with integer batch-zero coordinates. This entry point bypasses the
eight-file bundle check. See the [manual decoder comparison](03-Build-CI-and-Testing.md#manual-decoder-comparison).

## Sparse CLI files

Use local safetensors paths. Outputs must be new files. Shape order is
batch, X, Y, Z, channel for dense grids.

| Command | Checkpoint | Inputs | Output tensors |
| --- | --- | --- | --- |
| `--sparse-coordinates` | Local DINOv3, original BF16 flow, converted decoder | Upright transparent cutout, first frame | One Int32 tensor `coords_32` or `coords_64` [N,4] |
| `--condition-sparse` | Local DINOv3 | Upright transparent cutout, first frame (`--size 512\|1024`) | FP32 `conditioning` [1,1029,1024] (512) or [1,4101,1024] (1024) and seeded MLX `noise` [1,16,16,16,8] |
| `--trace-condition` | Local DINOv3 | Same cutout (`--size 512\|1024`) | Same tokens and normalized FP32 `pixels` [1,512,512,3] or [1,1024,1024,3] |
| `--sample-sparse` | Original BF16 flow | `noise` [1,16,16,16,8] and `conditioning` [1,N,1024] | FP32 `latent` [1,16,16,16,8] |
| `--trace-sparse` | Original BF16 flow | Same as `--sample-sparse` | FP32 `states` [12,1,16,16,16,8] in step order |
| `--trace-blocks` and `--trace-blocks-fp32` | Original BF16 flow | Same keys as sampling, with step 11 state in `noise` | FP32 activations and velocity |
| `--decode-sparse` | Converted decoder | `latent` [1,16,16,16,8] | FP32 `logits` [1,64,64,64,1], Int32 `coords_32` and `coords_64` [N,4] |
| `--sample-shape-slat` | Original BF16 shape SLat flow (512 or 1024) | Canonical batch-zero Int32 `coords` [N,4], FP32 `noise` [1,N,32], and `conditioning` [1,T,1024] | Canonical Int32 `coords` [N,4] and denormalized FP32 `feats` [N,32] |
| `--decode-shape-slat` | Original FP16 shape decoder | Canonical batch-zero Int32 `coords` [N,4] and FP32 `feats` [N,32] (`--resolution N`, default 1024) | FP32 `vertices` [V,3] and Int32 `faces` [F,3] without hole filling |
| `--sample-tex-slat` | Original BF16 texture SLat flow (512 or 1024) | Canonical batch-zero Int32 `coords` [N,4], FP32 `shape_feats` [N,32], `noise` [1,N,32], `conditioning` [1,T,1024] | Canonical Int32 `coords` [N,4] and denormalized FP32 `feats` [N,32] |
| `--decode-tex-slat` | Original FP16 shape and texture decoders | Canonical batch-zero Int32 `coords` [N,4], FP32 `shape_feats` [N,32], `tex_feats` [N,32] (`--resolution N`, default 1024) | FP32 `vertices` [V,3], Int32 `faces` [F,3], Int32 `voxel_coords` [M,4], FP32 `voxel_attrs` [M,6] |
| `--export-glb` | None (pure Swift) | `--decode-tex-slat` safetensors (`--resolution N`, `--mode vertex\|texture`, `--texture-size N`, `--up-axis y\|native`) | glTF 2.0 binary `.glb` |
| `--generate` | Bundle dir + external DINOv3 | Upright transparent cutout image (`--seed N`, `--pipeline ...`, `--mode vertex\|texture`, `--texture-size N`, `--up-axis y\|native`) | glTF 2.0 binary `.glb` |

Append `--seed N` to `--condition-sparse` or `--sparse-coordinates` to override
the default UInt64 seed 42. Both use the same MLX random key and noise
shape. Only the direct command accepts `--pipeline`. Values `512`,
`1024_cascade` (default) and `1536_cascade` select a 32³ grid. The
non-cascade `1024` mode selects a 64³ grid. These names select the sparse
grid only. No shape or texture model runs.

For a diagnostic restart, append `--resume-after N` to `--sample-sparse`.
N must be 1 through 11. Put the FP32 state after step N in the `noise`
slot and supply the original conditioning. The loader can validate shape
and finiteness but cannot determine the state's step or source. Keep the
trace, checkpoint and image tokens from one run together. The result is
a normal final latent. Partial trace export is unsupported.

The sampler uses the default 12-step sparse preset. The trace excludes
initial noise. Its final slice is the latent. Use the single-key latent
file from `--sample-sparse` or the comparison script for decoding.
Coordinate columns
are batch, X, Y and Z, sorted lexicographically. Empty results retain
shape [0,4].

Block traces store `input`, `block_0` through `block_29`, `block_0_self`
and `block_0_cross` as [1,4096,1536], plus `modulation` [1,9216] and
`velocity` [1,16,16,16,8]. Both modes require the original BF16 tensor
types and shapes. FP32 promotion happens in memory for diagnostics only.

## Licenses

TRELLIS.2 weights are MIT (Microsoft). DINOv3 and RMBG-2.0 are **not**
part of the 8-checkpoint bundle and keep their own licenses — see
`NOTICE`. Quantized bundles (formatVersion 2; flows and sparse U-Net decoders) landed in M4; they
carry the same MIT terms as the BF16 originals they derive from.
