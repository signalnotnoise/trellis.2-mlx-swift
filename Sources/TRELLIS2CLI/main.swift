import Foundation
import TRELLIS2Runtime

private func printUsage() {
    let usage = """
    TRELLIS2CLI — TRELLIS.2 Swift/MLX image-to-3D runtime (M1 in progress)

    USAGE:
      TRELLIS2CLI --check-bundle <bundle_dir>
      TRELLIS2CLI --condition-sparse <dino.safetensors> <cutout.png> <inputs.safetensors>
      TRELLIS2CLI --trace-condition <dino.safetensors> <cutout.png> <trace.safetensors>
      TRELLIS2CLI --sample-sparse <flow.safetensors> <inputs.safetensors> <latent.safetensors>
      TRELLIS2CLI --trace-sparse <flow.safetensors> <inputs.safetensors> <trace.safetensors>
      TRELLIS2CLI --trace-blocks[-fp32] <flow.safetensors> <inputs.safetensors> <blocks.safetensors>
      TRELLIS2CLI --decode-sparse <decoder.safetensors> <latent.safetensors> <output.safetensors>
      TRELLIS2CLI --version | --help

    OPTIONS:
      --check-bundle <dir>  Validate a converted bundle: manifest.json must
                            decode and all 8 required checkpoints must be
                            present. Exits 0 when valid, 1 when not.
      --condition-sparse    Encode an upright transparent cutout and add seed 42 noise.
      --trace-condition     Export normalized pixels and DINOv3 tokens for comparison.
      --sample-sparse       Sample one latent from float32 noise [1,16,16,16,8]
                            and conditioning [1,N,1024] using the sparse preset.
      --trace-sparse        Save all 12 post-step float32 states for comparison.
      --trace-blocks        Trace final-step positive velocity using step 11 state as noise.
      --trace-blocks-fp32   Repeat with BF16 weights promoted to float32 for diagnosis.
      --decode-sparse       Decode one float32 latent [1,16,16,16,8].
                            Write logits and 32/64 grid coordinates to a new file.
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
case "--condition-sparse", "--trace-condition", "--sample-sparse", "--trace-sparse",
     "--decode-sparse", "--trace-blocks", "--trace-blocks-fp32":
    guard arguments.count == 4 else {
        stderrPrint("error: \(first) requires checkpoint, input and output paths")
        exit(2)
    }
    let output = URL(fileURLWithPath: arguments[3])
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
        let input = URL(fileURLWithPath: arguments[2])
        let data: Data
        switch first {
        case "--condition-sparse", "--trace-condition":
            data = try SparseStructureDiagnostics.condition(
                checkpoint: checkpoint, input: input, trace: first == "--trace-condition")
        case "--decode-sparse":
            data = try SparseStructureDiagnostics.decode(checkpoint: checkpoint, input: input)
        case "--trace-blocks", "--trace-blocks-fp32":
            data = try SparseStructureDiagnostics.blocks(
                checkpoint: checkpoint, input: input, float32: first == "--trace-blocks-fp32")
        default:
            data = try SparseStructureDiagnostics.sample(
                checkpoint: checkpoint, input: input, trace: first == "--trace-sparse")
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
