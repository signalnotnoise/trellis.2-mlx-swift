import Foundation
import TRELLIS2Runtime

private func printUsage() {
    let usage = """
    TRELLIS2CLI — TRELLIS.2 Swift/MLX image-to-3D runtime (M3 complete)

    USAGE:
      TRELLIS2CLI --check-bundle <bundle_dir>
      TRELLIS2CLI --sparse-coordinates <dino> <flow> <converted-decoder> <cutout.png> <output.safetensors>
                  [--seed N] [--pipeline 512|1024|1024_cascade|1536_cascade]
      TRELLIS2CLI --condition-sparse <dino.safetensors> <cutout.png> <inputs.safetensors> [--seed N] [--size 512|1024]
      TRELLIS2CLI --trace-condition <dino.safetensors> <cutout.png> <trace.safetensors> [--size 512|1024]
      TRELLIS2CLI --sample-sparse <flow.safetensors> <inputs.safetensors> <latent.safetensors> [--resume-after N]
      TRELLIS2CLI --trace-sparse <flow.safetensors> <inputs.safetensors> <trace.safetensors>
      TRELLIS2CLI --trace-blocks[-fp32] <flow.safetensors> <inputs.safetensors> <blocks.safetensors>
      TRELLIS2CLI --decode-sparse <decoder.safetensors> <latent.safetensors> <output.safetensors>
      TRELLIS2CLI --sample-shape-slat <flow.safetensors> <inputs.safetensors> <slat.safetensors>
      TRELLIS2CLI --decode-shape-slat <decoder.safetensors> <slat.safetensors> <mesh.safetensors> [--resolution N]
      TRELLIS2CLI --sample-tex-slat <flow.safetensors> <inputs.safetensors> <tex_slat.safetensors>
      TRELLIS2CLI --decode-tex-slat <shape-decoder.safetensors> <tex-decoder.safetensors> <inputs.safetensors> <pbr.safetensors> [--resolution N]
      TRELLIS2CLI --export-glb <pbr.safetensors> <output.glb> [--resolution N] [--mode vertex|texture] [--texture-size N] [--up-axis y|native]
      TRELLIS2CLI --generate <bundle_dir> <dino.safetensors> <cutout.png> <output.glb> [--seed N] [--pipeline 512|1024|1024_cascade|1536_cascade] [--shape-steps N] [--shape-cfg F] [--mode vertex|texture] [--texture-size N] [--up-axis y|native]
      TRELLIS2CLI --version | --help

    OPTIONS:
      --check-bundle <dir>  Validate a converted bundle: manifest.json must
                            decode and all 8 required checkpoints must be
                            present. Exits 0 when valid, 1 when not.
      --sparse-coordinates  Run image to integer coordinates with local safetensors.
                            Default 1024_cascade yields a 32³ grid. Use 1024 for 64³.
      --condition-sparse    Encode an upright transparent cutout and add seeded noise.
      --seed N              Unsigned 64-bit seed for either command (default 42).
      --trace-condition     Export normalized pixels and DINOv3 tokens for comparison.
      --size 512|1024       DINOv3 conditioning resolution for --condition-sparse or --trace-condition (default 512).
      --sample-sparse       Sample one latent from float32 noise [1,16,16,16,8]
                            and conditioning [1,N,1024] using the sparse preset.
      --resume-after N      Treat noise as the state after step N (1–11) for --sample-sparse.
      --trace-sparse        Save all 12 post-step float32 states for comparison.
      --trace-blocks        Trace final-step positive velocity using step 11 state as noise.
      --trace-blocks-fp32   Repeat with BF16 weights promoted to float32 for diagnosis.
      --decode-sparse       Decode one float32 latent [1,16,16,16,8].
                            Write logits and 32/64 grid coordinates to a new file.
      --sample-shape-slat   Sample and denormalize a 32-channel shape SLat from Int32 coords [N,4],
                            float32 noise [1,N,32], and conditioning [1,T,1024].
      --decode-shape-slat   Decode a 32-channel shape SLat (`coords`, `feats`) into FP32 `vertices` [V,3]
                            and Int32 `faces` [F,3] without hole filling.
      --resolution N        Positive output voxel resolution for --decode-shape-slat or --decode-tex-slat (default 1024).
      --sample-tex-slat     Sample and denormalize a 32-channel texture SLat from Int32 coords [N,4],
                            FP32 shape_feats [N,32], noise [1,N,32], and conditioning [1,T,1024].
      --decode-tex-slat     Decode aligned shape and texture SLats (`coords`, `shape_feats`, `tex_feats`)
                            into `vertices`, `faces`, `voxel_coords`, and 6ch PBR `voxel_attrs`.
      --export-glb          Export a `--decode-tex-slat` safetensors file to a glTF 2.0 binary `.glb`.
      --generate            Run the full 8-checkpoint bundle + external DINOv3 image-to-GLB pipeline.
                            Automatically loads sampler defaults from <bundle_dir>/pipeline.json
                            when present (CLI flags override loaded values).
      --shape-steps N       Override shape SLat sampler step count for --generate (default: pipeline.json or 12).
      --shape-cfg F         Override shape SLat CFG guidance strength for --generate (default: pipeline.json or 7.5).
      --mode vertex|texture Material encoding for --export-glb or --generate (default vertex).
      --texture-size N      Atlas resolution in 16...8192 for --mode texture (default 1024).
      --up-axis y|native    Output axis orientation for --export-glb or --generate (default y).
      --version             Print the TRELLIS2Runtime version.
      --help, -h            Print this help.

    ENVIRONMENT:
      TRELLIS2_PROFILE=1    Print per-stage wall-clock timing breakdown to stderr for --generate.

    Opaque images require external cutout preparation. Flow and sparse U-Net decoder checkpoints support full precision and affine Q4/Q8 (bundle v1/v2).
    """
    print(usage)
}

private func stderrPrint(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

private func checkBundle(path: String) -> Int32 {
    let url = URL(fileURLWithPath: path)
    let result = BundleManifest.check(bundleURL: url)
    if result.isValid {
        print("Bundle OK: \(path)")
        if let manifest = try? BundleManifest.load(from: url) {
            print("Format version: \(manifest.formatVersion)")
            let quantized = manifest.models.compactMap { entry -> String? in
                guard let spec = entry.quantization else { return nil }
                return "\(entry.key)=q\(spec.bits)g\(spec.groupSize)"
            }
            if quantized.isEmpty {
                print("Quantization: none (full precision)")
            } else {
                print("Quantized checkpoints: \(quantized.count)/\(BundleManifest.requiredModels.count) (\(quantized.joined(separator: ", ")))")
            }
        }
        print("Checkpoints present: \(result.presentStems.count)/\(BundleManifest.requiredCheckpointStems.count)")
        return 0
    }
    stderrPrint("Bundle INVALID: \(path)")
    for problem in result.problems {
        stderrPrint("  - \(problem)")
    }
    if !result.missingStems.isEmpty {
        stderrPrint("  Missing checkpoints: \(result.missingStems.joined(separator: ", "))")
    }
    return 1
}

let arguments = Array(CommandLine.arguments.dropFirst())

guard let first = arguments.first else {
    printUsage()
    exit(0)
}

switch first {
case "--help", "-h":
    printUsage()
    exit(0)
case "--version":
    print(TRELLIS2Runtime.version)
    exit(0)
case "--sparse-coordinates", "--condition-sparse", "--trace-condition", "--sample-sparse", "--trace-sparse",
     "--decode-sparse", "--trace-blocks", "--trace-blocks-fp32", "--sample-shape-slat", "--decode-shape-slat",
     "--sample-tex-slat", "--decode-tex-slat":
    let direct = first == "--sparse-coordinates"
    let pathCount: Int
    switch first {
    case "--sparse-coordinates": pathCount = 5
    case "--decode-tex-slat": pathCount = 4
    default: pathCount = 3
    }
    guard arguments.count > pathCount else {
        stderrPrint("error: \(first) requires \(pathCount) paths")
        exit(2)
    }
    var config = TRELLIS2Configuration.upstreamDefault
    var completedSteps = 0
    var imageSize = 512
    var decodeResolution = 1024
    var flags = arguments.dropFirst(pathCount + 1)
    var seen = Set<String>()
    while let flag = flags.popFirst() {
        guard let value = flags.popFirst(), seen.insert(flag).inserted else {
            stderrPrint("error: missing value or duplicate option \(flag)")
            exit(2)
        }
        if flag == "--seed", direct || first == "--condition-sparse", let seed = UInt64(value) {
            config.seed = seed
        } else if flag == "--size", first == "--condition-sparse" || first == "--trace-condition",
                  let size = Int(value), size == 512 || size == 1024 {
            imageSize = size
        } else if flag == "--resolution", first == "--decode-shape-slat" || first == "--decode-tex-slat",
                  let resolution = Int(value), resolution > 0 {
            decodeResolution = resolution
        } else if flag == "--resume-after", first == "--sample-sparse", let step = Int(value),
                  (1..<config.sparseStructureSampler.steps).contains(step) {
            completedSteps = step
        } else if flag == "--pipeline", direct, let pipeline = TRELLIS2PipelineType(rawValue: value) {
            config.pipelineType = pipeline
        } else {
            stderrPrint("error: invalid option or value for \(first): \(flag) \(value)")
            exit(2)
        }
    }
    let output = URL(fileURLWithPath: arguments[pathCount])
    guard output.pathExtension == "safetensors" else {
        stderrPrint("error: output must have a .safetensors extension")
        exit(2)
    }
    guard !FileManager.default.fileExists(atPath: output.path) else {
        stderrPrint("error: output already exists at \(output.path)")
        exit(1)
    }
    do {
        let checkpoint = URL(fileURLWithPath: arguments[1])
        let input = URL(fileURLWithPath: arguments[pathCount - 1])
        let data: Data
        switch first {
        case "--sparse-coordinates":
            data = try SparseStructureDiagnostics.coordinates(
                conditioner: checkpoint, flow: URL(fileURLWithPath: arguments[2]),
                decoder: URL(fileURLWithPath: arguments[3]), input: input, configuration: config)
        case "--condition-sparse", "--trace-condition":
            data = try SparseStructureDiagnostics.condition(
                checkpoint: checkpoint, input: input, trace: first == "--trace-condition",
                seed: config.seed, imageSize: imageSize)
        case "--sample-shape-slat":
            data = try ShapeSLatDiagnostics.sample(checkpoint: checkpoint, input: input)
        case "--decode-shape-slat":
            data = try ShapeSLatDiagnostics.decode(
                checkpoint: checkpoint, input: input, resolution: decodeResolution
            )
        case "--sample-tex-slat":
            data = try TextureSLatDiagnostics.sample(checkpoint: checkpoint, input: input)
        case "--decode-tex-slat":
            data = try TextureSLatDiagnostics.decode(
                shapeDecoder: checkpoint,
                texDecoder: URL(fileURLWithPath: arguments[2]),
                input: input,
                resolution: decodeResolution
            )
        case "--decode-sparse":
            data = try SparseStructureDiagnostics.decode(checkpoint: checkpoint, input: input)
        case "--trace-blocks", "--trace-blocks-fp32":
            data = try SparseStructureDiagnostics.blocks(
                checkpoint: checkpoint, input: input, float32: first == "--trace-blocks-fp32")
        default:
            data = try SparseStructureDiagnostics.sample(
                checkpoint: checkpoint, input: input, trace: first == "--trace-sparse", completedSteps: completedSteps)
        }
        try data.write(to: output, options: .withoutOverwriting)
        print("Wrote sparse results to \(output.path)")
    } catch {
        stderrPrint("error: \(error)")
        exit(1)
    }
case "--export-glb", "--generate":
    let isGenerate = first == "--generate"
    let pathCount = isGenerate ? 4 : 2
    guard arguments.count > pathCount else {
        stderrPrint("error: \(first) requires \(pathCount) paths")
        exit(2)
    }
    var config = TRELLIS2Configuration.upstreamDefault
    if isGenerate {
        let pipelineURL = URL(fileURLWithPath: arguments[1]).appendingPathComponent("pipeline.json")
        if FileManager.default.fileExists(atPath: pipelineURL.path) {
            do {
                let data = try Data(contentsOf: pipelineURL)
                let manifest = try PipelineManifest.decode(from: data)
                config.sparseStructureSampler = manifest.sparseStructureSampler.params
                config.shapeSLatSampler = manifest.shapeSLatSampler.params
                config.texSLatSampler = manifest.texSLatSampler.params
            } catch {
                stderrPrint("error: failed to load pipeline.json at \(pipelineURL.path): \(error)")
                exit(1)
            }
        }
    }
    var resolution = 1024
    var mode = "vertex"
    var textureSize = 1024
    var upAxis: GLBUpAxis = .yUp
    var flags = arguments.dropFirst(pathCount + 1)
    var seen = Set<String>()
    while let flag = flags.popFirst() {
        guard let value = flags.popFirst(), seen.insert(flag).inserted else {
            stderrPrint("error: missing value or duplicate option \(flag)")
            exit(2)
        }
        if flag == "--seed", isGenerate, let seed = UInt64(value) {
            config.seed = seed
        } else if flag == "--pipeline", isGenerate, let pipeline = TRELLIS2PipelineType(rawValue: value) {
            config.pipelineType = pipeline
        } else if flag == "--shape-steps", isGenerate, let steps = Int(value), steps > 0 {
            config.shapeSLatSampler.steps = steps
        } else if flag == "--shape-cfg", isGenerate, let cfg = Double(value), cfg.isFinite, cfg >= 0 {
            config.shapeSLatSampler.guidanceStrength = cfg
        } else if flag == "--resolution", !isGenerate, let res = Int(value), res > 0 {
            resolution = res
        } else if flag == "--mode", value == "vertex" || value == "texture" {
            mode = value
        } else if flag == "--texture-size", let size = Int(value), (16...8192).contains(size) {
            textureSize = size
        } else if flag == "--up-axis", value == "y" || value == "native" {
            upAxis = value == "y" ? .yUp : .native
        } else {
            stderrPrint("error: invalid option or value for \(first): \(flag) \(value)")
            exit(2)
        }
    }
    let output = URL(fileURLWithPath: arguments[pathCount])
    guard output.pathExtension.lowercased() == "glb" else {
        stderrPrint("error: output must have a .glb extension")
        exit(2)
    }
    guard !FileManager.default.fileExists(atPath: output.path) else {
        stderrPrint("error: output already exists at \(output.path)")
        exit(1)
    }
    let options = GLBExportOptions(
        upAxis: upAxis,
        materialMode: mode == "texture" ? .bakedTextures(textureSize: textureSize) : .vertexColors
    )
    do {
        let profileEnabled = ProcessInfo.processInfo.environment["TRELLIS2_PROFILE"] == "1"
        let data: Data
        if isGenerate {
            if profileEnabled {
                stderrPrint(
                    "[CONFIG] pipeline=\(config.pipelineType.rawValue) seed=\(config.seed) "
                        + "ss_steps=\(config.sparseStructureSampler.steps) "
                        + "shape_steps=\(config.shapeSLatSampler.steps) "
                        + "shape_cfg=\(config.shapeSLatSampler.guidanceStrength) "
                        + "tex_steps=\(config.texSLatSampler.steps)"
                )
            }
            let runtime = try TRELLIS2Runtime(
                bundleURL: URL(fileURLWithPath: arguments[1]),
                conditionerURL: URL(fileURLWithPath: arguments[2]),
                configuration: config
            )
            let imageData = try Data(contentsOf: URL(fileURLWithPath: arguments[3]))
            let result = try runtime.generate(imageData: imageData)
            let exportStart = CFAbsoluteTimeGetCurrent()
            data = try GLBExporter.encode(result, options: options)
            if profileEnabled {
                let elapsed = CFAbsoluteTimeGetCurrent() - exportStart
                stderrPrint(String(
                    format: "[PROFILE] 6_glb_export: %.3fs (vertices=%d, faces=%d, glb_bytes=%d)",
                    elapsed, result.vertices.count, result.faces.count, data.count
                ))
            }
        } else {
            data = try TextureSLatDiagnostics.exportGLB(
                input: URL(fileURLWithPath: arguments[1]),
                resolution: resolution,
                options: options
            )
        }
        try data.write(to: output, options: .withoutOverwriting)
        print("Wrote GLB to \(output.path)")
    } catch {
        stderrPrint("error: \(error)")
        exit(1)
    }
case "--check-bundle":
    guard arguments.count == 2 else {
        stderrPrint("error: --check-bundle requires exactly one <bundle_dir> argument")
        exit(2)
    }
    exit(checkBundle(path: arguments[1]))
default:
    stderrPrint("error: unknown argument '\(first)'")
    printUsage()
    exit(2)
}
