# trellis.2-mlx-swift

Native Swift + MLX port of **Microsoft TRELLIS.2** — the 4B image-to-3D
model built on the O-Voxel representation and sparse structured latents
(SLat) with PBR attributes — for Apple Silicon.

## Status — M1 in progress

The standalone sparse decoder converts a sampled latent into integer voxel
coordinates. It reuses FLiToRuntime 0.1.1 and has synthetic test coverage.
The [BF16 sparse flow transformer](docs/wiki/02-Weights-and-Bundle.md#standalone-sparse-flow)
runs through the MLX Flow-Euler loop with caller-supplied noise and image
tokens. Tests cover a reduced synthetic model and the production tensor layout. The sparse
decoder preserves the [original mixed precision](docs/wiki/02-Weights-and-Bundle.md).

The [image-to-coordinate API](docs/wiki/02-Weights-and-Bundle.md#image-to-coordinates)
combines DINOv3, sparse flow and decoding. It requires separately supplied
local weights and a foreground cutout callback for opaque images. The [production decoder comparison](docs/wiki/03-Build-CI-and-Testing.md#manual-decoder-comparison)
uses synthetic latents. The [production flow comparison](docs/wiki/03-Build-CI-and-Testing.md#manual-flow-comparison)
runs all 12 steps with synthetic or image-derived tokens. The
[production DINOv3 comparison](docs/wiki/03-Build-CI-and-Testing.md#manual-image-conditioning)
uses two transparent cutouts. Broader image quality validation remains open.

**Image-to-mesh generation is unavailable.** Both runtime
generation methods throw `.notYetImplemented(stage: .sparseStructure)`.
See the [milestones](docs/PLAN.md).

## Experimental MLX3D integration

The root package's `TRELLIS2Provider` product
(`Sources/TRELLIS2Provider/`) targets MLX3DRuntime 0.5.x. Register it
with an `MLX3DSession`, pass a converted bundle (and the external
DINOv3 checkpoint as the key's single auxiliary URL), and route one
image to `TRELLIS2Runtime.generate(image:)`. See the
[registration example](docs/wiki/01-Architecture-and-Dataflow.md#optional-mlx3d-provider).

## The upstream pipeline

TRELLIS.2 (`microsoft/TRELLIS.2-4B`, MIT) generates a PBR mesh from one
image in five stages:

1. **Background removal** — BiRefNet (`briaai/RMBG-2.0`).
2. **Image conditioning** — DINOv3 ViT-L/16
   (`facebook/dinov3-vitl16-pretrain-lvd1689m`, 1024 conditioning channels).
3. **Sparse structure** — `SparseStructureFlowModel` (8ch latent,
   1536 model channels, 30 blocks) + `SparseStructureDecoder` (from
   `microsoft/TRELLIS-image-large`).
4. **Shape SLat** — flow models at resolution 512 / 1024 (32ch) +
   `FlexiDualGridVaeDecoder` (resolution 256).
5. **Texture SLat** — flow models at 512 / 1024 (64ch in, 32ch out) +
   `SparseUnetVaeDecoder` emitting 6 PBR channels: base_color (0..<3),
   metallic (3..<4), roughness (4..<5), alpha (5..<6).

Default pipeline type is `1024_cascade`; `512`, `1024`, and
`1536_cascade` are also accepted upstream.

## Requirements

- macOS 14+, Xcode with Metal Toolchain (or iOS 17+ / visionOS 1+ for
  `TRELLIS2Runtime`)
- Swift tools `6.3`, `mlx-swift` `0.33.1..<0.34.0`
- Python 3.10+ with `numpy` and `safetensors>=0.5` for `scripts/convert_weights.py` tests

## Quickstart

### Swift Package Manager

```swift
.package(url: "https://github.com/signalnotnoise/trellis.2-mlx-swift.git", from: "0.1.0")
```

Then add `.product(name: "TRELLIS2Runtime", package: "trellis.2-mlx-swift")`
to your target dependencies.

### Build and test

```bash
./run_tests.sh
```

Always build and test with `xcodebuild` (plain `swift build` /
`swift test` omit MLX's Metal shader bundle):

```bash
xcodebuild build -scheme TRELLIS2CLI -destination 'platform=macOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme TRELLIS2-Package -destination 'platform=macOS' -skipPackagePluginValidation -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

### CLI

```bash
TRELLIS2CLI --help
TRELLIS2CLI --version
TRELLIS2CLI --sparse-coordinates model.safetensors flow.safetensors decoder.safetensors cutout.png coords.safetensors
TRELLIS2CLI --condition-sparse model.safetensors cutout.png inputs.safetensors
TRELLIS2CLI --sample-sparse flow.safetensors inputs.safetensors latent.safetensors
TRELLIS2CLI --trace-sparse flow.safetensors inputs.safetensors trace.safetensors
TRELLIS2CLI --decode-sparse decoder.safetensors latent.safetensors output.safetensors
TRELLIS2CLI --check-bundle <bundle_dir>   # validates manifest + all 8 checkpoints
```

The [sparse commands](docs/wiki/02-Weights-and-Bundle.md#sparse-cli-files)
run independently of the bundle check and refuse to overwrite outputs.
For `--sparse-coordinates`, supply the local DINOv3 checkpoint, original
BF16 sparse flow, converted decoder and an upright transparent cutout.
The default seed is 42 and the default grid is 32³. Append
`--seed 43 --pipeline 1024` for a different sample on a 64³ grid.
The result contains occupied voxel indices. Mesh generation is still pending.

### Convert checkpoints

```bash
python3 -m pip install numpy "safetensors>=0.5"
python3 scripts/convert_weights.py --list-mapping
python3 scripts/convert_weights.py --pipeline-json path/to/pipeline.json \
  --output ./trellis2_bundle --ss-decoder path/to/ss_dec_conv3d_16l8_fp16.safetensors
```

Omit `--ss-decoder` to write only the manifest and JSON sidecars.
The decoder is the first of eight checkpoints. The full bundle check
will still report the other seven missing. For standalone use see
[decoder input and output](docs/wiki/02-Weights-and-Bundle.md#standalone-decoder).

## Licensing — read this before using weights

- **This code** and the **TRELLIS.2 code + weights** (Microsoft) are
  MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **DINOv3** weights are under Meta's DINOv3 License (not MIT) and are
  not redistributed here.
- **RMBG-2.0** (BRIA AI) is a **gated, non-commercial** model. It is
  not redistributed here, and its license caveat applies to any
  pipeline that uses it for background removal.

No pretrained weights are included in this repository.

## Name availability (checked 2026-12-22)

`trellis.2-mlx-swift` was free on GitHub (no exact repo), on the Swift
Package Index (not listed; only unrelated `trellis` matches), and on
Hugging Face (no `trellis.2-mlx-swift` / `trellis2-mlx-swift` repos).
Details in [docs/PLAN.md](docs/PLAN.md).

## Documentation

Start at [AGENTS.md](AGENTS.md) — the router — then
[docs/PLAN.md](docs/PLAN.md) and the
[docs/wiki/](docs/wiki/01-Architecture-and-Dataflow.md) pages.
