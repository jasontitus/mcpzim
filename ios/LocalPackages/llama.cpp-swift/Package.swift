// swift-tools-version:5.9
//
// Wrapper SPM package over the upstream llama.cpp XCFramework.
//
// Vendored from:
//   PrismML-Eng/llama.cpp release tag `prism-b12232-f702476` (2026-11-25).
//   This build supplies the Q1_0_g128 Metal path for the phone's Bonsai 27B
//   1-bit model and the PQ2_0 + Hadamard-activation runtime that Ternary
//   Bonsai 2.5 27B (Mac) requires. It REJECTS the legacy Prism Q2_0 layout
//   (ggml type id 42) — v1 ternary must use Ternary-Bonsai-27B-PQ2_0.gguf.
//
// The XCFramework ships iOS device + iOS sim + macOS + visionOS (device+sim)
// + tvOS (device+sim) slices with Metal embedded via
// GGML_METAL_EMBED_LIBRARY=ON. See build-xcframework.sh upstream for the
// exact cmake flags. We don't modify the framework — just expose it as a
// local binaryTarget so the rest of the project can `import llama` and
// hit the C API directly.
//
// UPGRADE PROCEDURE (weekly-ish):
//   1. Check out the desired PrismML-Eng/llama.cpp `prism` commit.
//   2. Run its `build-xcframework.sh` with Xcode's Metal toolchain installed.
//   3. `rm -rf ios/LocalPackages/llama.cpp-swift/llama.xcframework`
//   4. Copy `build-apple/llama.xcframework` here.
//   5. Bump the pinned commit in this comment and in HOW_TO_BUILD.md.
//   6. Rebuild the app — any newly-renamed C symbols will surface as
//      compile errors against our `LlamaCppProvider.swift` wrapper.
//
// Keep the exact tag pinned. Older engines (e.g. the previous 62061f9 pin)
// load Bonsai 2.5's Hadamard-rotated weights without error and emit garbage.

import PackageDescription

let package = Package(
    name: "LlamaCppSwift",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        // Re-export the `llama` C module so callers say `import llama`.
        .library(name: "LlamaCppSwift", targets: ["LlamaCppSwift"]),
    ],
    targets: [
        // The actual binary. XCFramework contains a `llama.framework`
        // per platform slice and an `Info.plist` selecting the right
        // slice at build time. No Swift or Obj-C code of our own here
        // — we re-export the framework's `llama` module via the
        // umbrella below.
        .binaryTarget(
            name: "llama",
            path: "llama.xcframework"
        ),
        // Thin Swift umbrella so the rest of the project imports
        // `LlamaCppSwift` and the framework's `import llama` is
        // transitively available. Also a natural place to put any
        // Swift-side helpers that wrap raw C pointers (we keep those
        // in the app target for now — this stays empty).
        .target(
            name: "LlamaCppSwift",
            dependencies: ["llama"],
            path: "Sources/LlamaCppSwift"
        ),
    ]
)
