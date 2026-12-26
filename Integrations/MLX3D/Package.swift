// swift-tools-version: 6.3
import PackageDescription

// Test harness for the TRELLIS2Provider product, which is declared by the
// root TRELLIS2 package (Sources/TRELLIS2Provider). This nested package
// exists so provider tests can run without adding an MLX3DRuntime test
// dependency to TRELLIS2RuntimeTests.
let package = Package(
    name: "TRELLIS2Integration",
    platforms: [.macOS(.v14), .iOS(.v17), .visionOS(.v1)],
    products: [],
    dependencies: [
        .package(name: "TRELLIS2", path: "../.."),
    ],
    targets: [
        .testTarget(name: "TRELLIS2ProviderTests", dependencies: [
            .product(name: "TRELLIS2Provider", package: "TRELLIS2"),
        ]),
    ]
)
