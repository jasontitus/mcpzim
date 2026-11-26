# Bonsai 2.5 27B upgrade (2026-11-25)

## What changed

| Area | Before | After |
|---|---|---|
| llama.cpp engine (`ios/LocalPackages/llama.cpp-swift`) | Prism `62061f9` per docs; in practice a Sep-24 fork build (`~/experiments/llama.cpp`, `downstream/metal-ptq1-m5-tuning` @ `ccb971395`) | Prism release tag **`prism-b12220-41c86f7`** |
| Mac model (`#if os(macOS)` in `ChatSession.swift`) | Ternary Bonsai 27B v1, `Ternary-Bonsai-27B-Q2_0.gguf` | **Ternary Bonsai 2.5 27B**, `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (7,253,354,848 B, sha256 `103a11c9…aa85`) |
| Phone model | Bonsai 27B 1-bit `Bonsai-27B-Q1_0.gguf` | **unchanged** (same file loads on the new engine) |
| `LlamaCppProvider.swift` | `llama_sampler_init_penalties(-1, …)` (4 args) | b10816+ signature `(n_vocab, n_ctx, …)` — full-context history, same behaviour |
| Eval tooling | v1 ternary only | `ProbeE2ECLI` recognises 2.5 by filename; `tools/bonsai-ab/compare.sh` ternary leg → 2.5 |

Why the engine had to move: Bonsai 2.5 stores weights in a Hadamard-rotated
basis and needs the matching activation runtime. Older engines load the file
**without error and emit garbage**. The new engine in turn **rejects** the
legacy Prism `Q2_0` (type id 42) v1 ternary file; Prism republished the same
v1 weights as `Ternary-Bonsai-27B-PQ2_0.gguf` (sha256 `e4781999…`) if v1 is
ever needed again.

Why 2.5 is Mac-only: there is no 1-bit 2.5. The smallest file (`PTQ1_0`,
5.99 GB) is over the iPhone 17 Pro Max 6144 MB per-process budget.

## Evaluation (Mac, llama-server grid)

Full table: `tools/llama-smoke/GRID_RESULTS_BONSAI25_TERNARY_27B_MAC.md`.
16 scenarios × 2 seeds, ABBA leg order, same engine + app-matching flags.

| model | pass | decode tok/s |
|---|---|---|
| Ternary Bonsai 2.5 27B | **27/32** | 19.1 |
| Ternary Bonsai 27B v1 | 24/32 | 19.1 |
| Bonsai 27B 1-bit v1 (phone) | 25/32 | 25.2 |

2.5's wins are grounding: it calls tools where v1 answered from memory
(including a v1 hallucination of "WWI ≈ 100 million casualties"). Modest
sample — read as a consistent edge, not a large one.

## OPEN: phone memory check (gate for shipping)

The upgrade was approved **conditional on unchanged on-device memory** for the
phone's 1-bit model under the new engine. Not yet measured — the build host
was an SSH session that couldn't reach the phone or sign.

Procedure on the Mac the phone is plugged into:

1. **Baseline first, before pulling this branch** (the branch no longer
   compiles against old engines). On `main`, with that Mac's existing
   framework, back it up and build + install:
   ```sh
   cp -R ios/LocalPackages/llama.cpp-swift/llama.xcframework ~/llama.xcframework.baseline
   ```
   Build/install per HOW_TO_BUILD ("Headless / scripted build + deploy").
2. On the phone select **Bonsai 27B (1-bit · Metal)** (downloaded), then
   launch the silent greedy benchmark:
   ```sh
   xcrun devicectl device process launch --device 5AE213CA-315A-532A-878B-2CC4EB051ABD \
     --environment-variables '{"MCPZIM_BENCH_LATENCY":"1"}' com.tiltastech.zimfo
   ```
   Collect the `perf prefill … footprint=` / `perf complete … footprint=`
   lines (`ios/scripts/mcp-logs.sh recent 400`).
3. `git checkout bonsai-2.5`, rebuild the framework from
   `prism-b12220-41c86f7` (HOW_TO_BUILD "First-time setup"), build + install,
   repeat step 2. Then once more each (ABBA: baseline, new, new, baseline) so
   thermal/memory drift cancels.
4. Ship only if peak footprint per case is within noise of baseline.
   If it's higher, restore `~/llama.xcframework.baseline` and don't merge.

## Other build-host fixes found along the way

- `GoogleService-Info.plist` is gitignored and gets deleted by pulling
  `e393b11d`; restore steps are now in HOW_TO_BUILD.
- Xcode 27.2 needs `xcodebuild -downloadComponent MetalToolchain` again.
