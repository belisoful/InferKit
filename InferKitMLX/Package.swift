// swift-tools-version:5.9
import PackageDescription

// InferKitMLX is a companion package: it adds MLX-backed inference on top of the InferKit core
// without raising the core's platform floor or adding dependencies to it. MLX needs Apple Silicon
// and a newer OS, so this package is opt-in. Every model here is implemented in MLXNN against its
// reference, so the only dependency is mlx-swift itself.
let package = Package(
    name: "InferKitMLX",
    platforms: [
        .macOS(.v14),
        // mlx-swift's own floor.
        .iOS(.v17),
    ],
    products: [
        .library(name: "InferKitMLX", targets: ["InferKitMLX"]),
    ],
    dependencies: [
        .package(path: ".."),
        // A REVISION pin: every parity figure is measured on one mlx core, and a newer core moves arithmetic.
        // This is 0.33.1 (mlx core 0.32.5) with mlx-swift#537, which leaves mlx's debug checks out of a release
        // build; with them a small 4-bit decoder writes 36 % fewer tokens a second. No tag carries it. Core 0.32.2
        // frees the zero that pads a convolution's input channels before the GPU reads it; ml-explore/mlx#4660
        // fixes that from core 0.32.4. SwiftPM accepts a revision only from a root package.
        .package(url: "https://github.com/ml-explore/mlx-swift", revision: "5062160f61fc7e5d9e0612ad507f3b412085200b"),
        // Dev-only build plugin for `swift package generate-documentation`; not linked into the library.
        .package(url: "https://github.com/apple/swift-docc-plugin", from: "1.3.0"),
    ],
    targets: [
        // Objective-C exception scopes and a query of mlx's C++, which Swift cannot write. InferKitMLX imports
        // it internally, so no product exports it and a binary consumer never imports it.
        .target(
            name: "InferKitMLXSupport",
            dependencies: [.product(name: "MLX", package: "mlx-swift")]
        ),
        .target(
            name: "InferKitMLX",
            dependencies: [
                "InferKitMLXSupport",
                .product(name: "InferKit", package: "InferKit"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        // A maintainer tool: writes the model catalog's manifest and lists the sources
        // Tools/catalog/measure.py measures. No product names it, so a consumer does not build it.
        .executableTarget(
            name: "inferkit-catalog",
            dependencies: [
                .product(name: "InferKit", package: "InferKit"),
                "InferKitMLX",
            ]
        ),
        // An Objective-C backend for the forwarding tests, whose raise runs no Swift frame.
        .target(
            name: "InferKitMLXTestSupport",
            dependencies: [.product(name: "InferKit", package: "InferKit")],
            path: "Tests/InferKitMLXTestSupport"
        ),
        .testTarget(
            name: "InferKitMLXTests",
            dependencies: ["InferKitMLX", "InferKitMLXSupport", "InferKitMLXTestSupport"]
        ),
        // Compiled + run by CI so the MLX snippets in Docs/examples.md cannot silently drift.
        .testTarget(
            name: "InferKitMLXExamples",
            dependencies: ["InferKitMLX"],
            path: "Examples"
        ),
        // Objective-C: proves an ObjC consumer builds and drives an MLX model through the registry.
        .testTarget(
            name: "InferKitMLXObjCExamples",
            dependencies: [
                .product(name: "InferKit", package: "InferKit"),
                "InferKitMLX",
            ],
            path: "ObjCExamples"
        ),
    ]
)
