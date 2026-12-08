// swift-tools-version: 5.9
//
// TensorFoldProvider (the app's own source, linked in Sources/TensorFoldProvider)
// against a fake engine built from the engine's C header, so the provider's
// streaming, stop sequences, cancellation, errors and stats are tested without
// the model or an iPhone. Run on a Mac:
//
//     cd tools/tensorfold-provider && swift test
//
// Sources/TFEngineFake/include/tfqwen4.h is the engine API the provider is
// written against; ios/scripts/stage-tensorfold.sh refuses an engine whose
// header differs from it.

import PackageDescription

let header = Context.packageDirectory + "/Sources/TFEngineFake/include/tfqwen4.h"

let package = Package(
    name: "TensorFoldProviderCheck",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../../swift")],
    targets: [
        .target(name: "TFEngineFake"),
        // The app reaches the header through its bridging header; here, the same import.
        .target(
            name: "TensorFoldProvider",
            dependencies: [.product(name: "MCPZimKit", package: "swift"), "TFEngineFake"],
            swiftSettings: [.define("MCPZIM_TENSORFOLD"), .unsafeFlags(["-import-objc-header", header])]),
        .testTarget(
            name: "TensorFoldProviderTests",
            dependencies: ["TensorFoldProvider"],
            swiftSettings: [.unsafeFlags(["-import-objc-header", header])]),
    ]
)
