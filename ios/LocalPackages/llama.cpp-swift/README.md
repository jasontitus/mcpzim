# LlamaCppSwift — vendored llama.cpp XCFramework wrapper

This SPM package wraps a `llama.xcframework` built from the
[PrismML llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp), release
tag `prism-b12220-41c86f7` (2026-11-25). This exact provenance is important:
the Mac model (Ternary Bonsai 2.5 27B, `PQ2_0`) needs Prism's PQ2_0 kernels
and the Hadamard activation runtime. Older engines load 2.5 weights silently
and produce garbage; this engine in turn rejects the legacy Prism `Q2_0`
(type id 42) v1 ternary file — use `Ternary-Bonsai-27B-PQ2_0.gguf` for v1.
The phone's `Bonsai-27B-Q1_0.gguf` loads unchanged.

The xcframework itself (~871 MB with ios device + ios sim + macOS +
visionOS device/sim + tvOS device/sim slices) is **not checked into
git** — restore it from the pinned Prism build or rebuild that exact commit.

## Restore after a fresh clone

Check out Prism tag `prism-b12220-41c86f7`, run its `build-xcframework.sh`, and copy
`build-apple/llama.xcframework` into this directory. Do not substitute a stock
release archive: it will not load the current ternary Bonsai GGUF.

Verify:

```sh
ls llama.xcframework/Info.plist   # should exist
```

Then `xcodegen generate` in `ios/` will pick up the package and the
build target (`MCPZimChat`) can `import llama`.

## Upgrading

See `Package.swift`'s header comment for the canonical upgrade procedure.
Benchmark the phone Q1 model before changing runtimes, and verify the Mac Q2
model format before replacing the framework. Update the pinned revision here
and in `Package.swift` together.
