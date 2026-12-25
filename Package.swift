// swift-tools-version: 6.3
import PackageDescription

// TRELLIS2 — native Swift + MLX port of Microsoft TRELLIS.2 (image-to-3D
// with O-Voxel / PBR structured latents).
//
// Three products, one dependency direction:
//   TRELLIS2Runtime (library, depends on MLX, MLXNN and FLiToRuntime)
//     <- TRELLIS2CLI (executable, depends on TRELLIS2Runtime only)
//     <- TRELLIS2Provider (library, depends on TRELLIS2Runtime and MLX3DRuntime)
//     <- TRELLIS2RuntimeTests (tests, depend on TRELLIS2Runtime)
//
// Platforms are declared here once: macOS 14 / iOS 17 / visionOS 1,
// matching the sibling signalnotnoise *-mlx-swift packages.
let package = Package(
    name: "TRELLIS2",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .visionOS(.v1),
    ],
    products: [
        .library(
            name: "TRELLIS2Runtime",
            targets: ["TRELLIS2Runtime"]
        ),
        .executable(
            name: "TRELLIS2CLI",
            targets: ["TRELLIS2CLI"]
        ),
        .library(
            name: "TRELLIS2Provider",
            targets: ["TRELLIS2Provider"]
        ),
    ],
    dependencies: [
        // Accept patch updates in the MLX Swift 0.33 series.
        // 0.33.1 is the minimum supported release.
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.33.1"..<"0.34.0"),
        .package(url: "https://github.com/signalnotnoise/flito-mlx-swift.git",
                 .upToNextMinor(from: "0.1.1")),
        .package(url: "https://github.com/signalnotnoise/mlx-3d-runtime-swift.git",
                 .upToNextMinor(from: "0.5.0")),
    ],
    targets: [
        .target(
            name: "TRELLIS2Runtime",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "FLiToRuntime", package: "flito-mlx-swift"),
            ]
        ),
        .executableTarget(
            name: "TRELLIS2CLI",
            dependencies: ["TRELLIS2Runtime"]
        ),
        .target(
            name: "TRELLIS2Provider",
            dependencies: [
                "TRELLIS2Runtime",
                .product(name: "MLX3DRuntime", package: "mlx-3d-runtime-swift"),
            ]
        ),
        .testTarget(
            name: "TRELLIS2RuntimeTests",
            dependencies: [
                "TRELLIS2Runtime",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "FLiToRuntime", package: "flito-mlx-swift"),
            ]
        ),
    ]
)
