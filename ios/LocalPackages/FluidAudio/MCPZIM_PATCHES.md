# MCPZim FluidAudio fork

Upstream: <https://github.com/FluidInference/FluidAudio>

Base version: `0.18.4` (vendored 2026-11-26; previously `0.15.5` / `19600a48`)

Vendored without upstream's `.claude`, `.github`, `Documentation`, `Scripts`,
`banner.png`, `CLAUDE.md`, `.gitignore`, `.pre-commit-config.yaml` and the
podspec.

This local package preserves FluidAudio's source, tests, CLI, license, and
notices. MCPZim carries two intentional changes:

- `Supertonic3Constants.maxChunkLengthLatin` is 96 instead of upstream's 70.
- `Package@swift-6.2.swift` enables only the `TTS` trait by default (upstream:
  `NemoTextProcessing`, `TTS`, `Diarizer`). The NeMo engine is a prebuilt Rust
  staticlib; its `rust_eh_personality` is a fourth unwind personality next to
  Swift, C++ and Objective-C, and the iOS app link fails with "Too many
  personality routines for compact unwind to encode". Zimfo uses neither NeMo
  text normalization nor diarization. (`Package.swift`, for tools < 6.2, still
  links everything; Xcode 26+ uses the 6.2 manifest.)

FluidAudio issue #669 measured much better aggregate word accuracy at 70 than
at 110, including 17.6% WER for one 105-character phrase. However, issue #736
and MCPZim's iPhone 17 Pro Max listening tests found that 70-character chunks
produce obvious sentence restarts during paragraph narration. MCPZim therefore
uses 96 as a compromise, with app-level boundary-aware silence trimming and a
94-character dispatch ceiling. Keep the dispatch ceiling two characters below
the library limit.

Before updating the upstream base, rerun:

1. FluidAudio's `Supertonic3TypesTests` and `Supertonic3TextChunkerTests`.
2. MCPZimKit's `StreamingSpeechPolicyTests`.
3. The physical-device Washington acceptance passage in `RootView` using
   `MCPZIM_BENCH_SUPERTONIC=1`, checking continuity and every spoken word.

## 0.18.4 note (2026-11-26)

0.18.0 switched Supertonic 3 to the `_v2` Core ML bundles (#1002), which fix a
padding leak that left audible energy in the last ~250 ms of most chunks. That
leak may account for part of the "sentence restart" effect the 96-character
cap was chosen against. The 96 cap is kept for now; re-run the device
acceptance above at both 70 and 96 and drop this patch if 70 is now clean.
Existing installs see the `_v2` filenames as missing and re-download the
Supertonic assets once.
