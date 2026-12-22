import Foundation
import TRELLIS2Runtime

private func printUsage() {
    let usage = """
    TRELLIS2CLI — TRELLIS.2 Swift/MLX image-to-3D runtime (M0 scaffold)

    USAGE:
      TRELLIS2CLI --check-bundle <bundle_dir>
      TRELLIS2CLI --version | --help

    OPTIONS:
      --check-bundle <dir>  Validate a converted bundle: manifest.json must
                            decode and all 8 required checkpoints must be
                            present. Exits 0 when valid, 1 when not.
      --version             Print the TRELLIS2Runtime version.
      --help, -h            Print this help.

    Generation is not implemented in M0; see docs/PLAN.md for milestones.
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
