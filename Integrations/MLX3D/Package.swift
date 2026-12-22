// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "TRELLIS2Integration",
    platforms: [.macOS(.v14), .iOS(.v17), .visionOS(.v1)],
    products: [.library(name: "TRELLIS2Provider", targets: ["TRELLIS2Provider"])],
    dependencies: [
        .package(name: "TRELLIS2", path: "../.."),
        .package(url: "https://github.com/signalnotnoise/mlx-3d-runtime-swift.git",
                 .upToNextMinor(from: "0.5.0")),
    ],
    targets: [
        .target(name: "TRELLIS2Provider", dependencies: [
            .product(name: "TRELLIS2Runtime", package: "TRELLIS2"),
            .product(name: "MLX3DRuntime", package: "mlx-3d-runtime-swift"),
        ]),
        .testTarget(name: "TRELLIS2ProviderTests", dependencies: ["TRELLIS2Provider"]),
    ]
)
