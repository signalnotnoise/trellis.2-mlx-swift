import Foundation
import TRELLIS2Runtime

private func printUsage() {
    let usage = """
    TRELLIS2CLI — TRELLIS.2 Swift/MLX image-to-3D runtime (M2 complete)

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
      --resolution N        Positive output voxel resolution for --decode-shape-slat (default 1024).
      --version             Print the TRELLIS2Runtime version.
      --help, -h            Print this help.

    Image-to-mesh generation is pending; see docs/PLAN.md for milestones.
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
     "--decode-sparse", "--trace-blocks", "--trace-blocks-fp32", "--sample-shape-slat", "--decode-shape-slat":
    let direct = first == "--sparse-coordinates"
    let pathCount = direct ? 5 : 3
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
        } else if flag == "--resolution", first == "--decode-shape-slat",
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
