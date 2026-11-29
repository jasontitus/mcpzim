# How to build and run

Durable notes on every working build + run incantation in this repo. Update this file whenever you add a target or discover a working invocation. The context window is not durable; this file is.

## First-time setup after a fresh clone

The prebuilt `llama.xcframework` (~871 MB, 7 platform slices) isn't
checked in. Bonsai's Q1/Q2 formats require Prism ML's llama.cpp fork;
the upstream release framework does not contain those kernels. Restore
the pinned runtime once:

```sh
git clone https://github.com/PrismML-Eng/llama.cpp /tmp/prism-llama.cpp
cd /tmp/prism-llama.cpp
git checkout prism-b12232-f702476   # keep in sync with Package.swift
bash build-xcframework.sh

cd /path/to/mcpzim
rsync -a --delete \
  /tmp/prism-llama.cpp/build-apple/llama.xcframework/ \
  ios/LocalPackages/llama.cpp-swift/llama.xcframework/
```

Without this, SPM fails to resolve `LlamaCppSwift` and the iOS build
errors out on `import llama`. An upstream framework may compile but will
reject Bonsai's `Q1_0_g128`/`PQ2_0` tensors at load time, and a pre-b12220
Prism build loads Bonsai 2.5's Hadamard-rotated weights silently but emits
garbage. Since 2026-11-25 the code also uses the b10816+
`llama_sampler_init_penalties(n_vocab, …)` signature, so an older framework
fails to compile. Back up the existing framework before replacing it (it is
not in git). See
`ios/LocalPackages/llama.cpp-swift/README.md` for the upgrade procedure.

## CoreKiwix.xcframework (gitignored, one-time per clone)

`ios/MCPZimChat/Frameworks/CoreKiwix.xcframework` is the Kiwix release build
that kiwix-apple also pins: `libkiwix_xcframework-14.2.1-2` (libkiwix 14.2.1,
libzim 9.7.0, Xapian 1.4.23). Restore it, adding the Clang module map to each
slice exactly as kiwix-apple's Brewfile does:

```sh
cd ios/MCPZimChat/Frameworks
curl -L -o - https://download.kiwix.org/release/libkiwix/libkiwix_xcframework-14.2.1-2.tar.gz \
  | tar -x --strip-components 2
for s in ios-arm64 ios-arm64_x86_64-simulator macos-arm64_x86_64; do
  printf 'module CoreKiwix {\n    header "kiwix/version.h"\n    export *\n}\n' \
    > "CoreKiwix.xcframework/$s/Headers/module.modulemap"
done
```

## Firebase config (gitignored, one-time per clone)

`ios/MCPZimChat/GoogleService-Info.plist` is untracked (GitHub secret alert,
e393b11d), and pulling that commit deletes the local copy. A missing plist
fails the build with `Build input file cannot be found: …GoogleService-Info.plist`.
Restore it from Firebase (needs `firebase login`):

```sh
firebase apps:sdkconfig IOS 1:140100820743:ios:96d51d5d1179735ff46fa2 \
  --project tiltastech-zimfo -o ios/MCPZimChat/GoogleService-Info.plist
```

Don't copy another app's plist — the BUNDLE_ID must be `com.tiltastech.zimfo`.

## Metal Toolchain (Xcode 26+, one-time)

Xcode 26 split the `metal` shader compiler into a separately-downloaded
component. Without it the build dies at the first `CompileMetalFile` (e.g.
`mlx-swift_Cmlx` → `arg_reduce.metal`) with:

> error: cannot execute tool 'metal' due to missing Metal Toolchain; use:
> xcodebuild -downloadComponent MetalToolchain

Fix once (~688 MB, no Apple-ID auth needed):

```sh
xcodebuild -downloadComponent MetalToolchain
xcrun metal --version                          # confirm it works
```

Same class of one-time prerequisite as the iOS platform SDK — survives
across builds, only needed after a fresh Xcode (re)install/upgrade.

## iOS app (on physical iPhone)

### Headless / scripted build + deploy (verified 2026-05-30)

**This is the proven "push to my phone" path.** Keep `-allowProvisioningUpdates`;
do **NOT** add the `-authenticationKey*` flags. Those are two different things —
don't conflate them (a past edit stripped both and broke device builds):

```sh
cd ios
xcodegen generate            # only if project.yml changed
xcodebuild -project MCPZimChat.xcodeproj \
  -scheme MCPZimChat \
  -destination 'generic/platform=iOS' \
  -configuration Debug \
  -derivedDataPath build \
  -skipMacroValidation \
  -allowProvisioningUpdates \
  DEVELOPMENT_TEAM=A6G8H8NGAM \
  build > /tmp/ios_build.log 2>&1
grep -c "BUILD SUCCEEDED" /tmp/ios_build.log   # 1 = success (don't trust $? if piped)
```

> ⚠️ **`-allowProvisioningUpdates` is required, not optional.** Apple Development
> certs are short-lived, so a build *without* it works only while a profile is
> cached, then suddenly fails with `No "iOS Development" signing certificate ...
> matching team ID "A6G8H8NGAM"`. Diagnose with `security find-identity -v -p
> codesigning` — in the failed state it lists only *Developer ID Application* /
> *Apple Distribution* (no *Apple Development*). `-allowProvisioningUpdates`
> re-mints a development cert/profile from the signed-in Apple ID and signs;
> it's a no-op when one is already cached, so it's safe to always include.
>
> **TestFlight authentication on the Mac Studio:** the working API-key mapping
> is stored privately at `~/.config/zimfo/testflight.env` (mode `600`).
> `ios/scripts/testflight-upload.sh` loads it automatically; do not fall back
> to Xcode's stale Apple-ID token and do not put the private values in this
> repository. See `docs/SIGNED_APP_BUILDS.md` for the canonical runbook.

### TestFlight — one command

From the repository root:

```sh
ios/scripts/testflight-upload.sh
```

It creates a unique timestamped Release archive (unsigned by design; it checks
the bundle ID `com.tiltastech.zimfo`), then distribution-signs it for team
`A6G8H8NGAM` at export and uploads it using the private API-key config. If upload authentication/networking fails after the
archive completes, reuse the printed `.xcarchive` with
`MCPZIM_EXISTING_ARCHIVE=...`; never pay for the compile twice. The exact
retry command and success markers are in `docs/SIGNED_APP_BUILDS.md`.

Install and launch on a device:

```sh
# install to Jazzman 17 (edit UUID if device changes)
xcrun devicectl device install app \
  --device 5AE213CA-315A-532A-878B-2CC4EB051ABD \
  build/Build/Products/Debug-iphoneos/MCPZimChat.app

# terminate old process so the new build actually runs
PID=$(xcrun devicectl device info processes --device 5AE213CA-315A-532A-878B-2CC4EB051ABD 2>/dev/null \
      | grep MCPZimChat | awk '{print $1}' | head -1)
[ -n "$PID" ] && xcrun devicectl device process terminate \
  --device 5AE213CA-315A-532A-878B-2CC4EB051ABD --pid "$PID"

xcrun devicectl device process launch \
  --device 5AE213CA-315A-532A-878B-2CC4EB051ABD \
  com.tiltastech.zimfo
```

Gotchas learned the hard way:
- **`-skipMacroValidation`** is required — `MLXHuggingFace` exposes Swift macros Xcode otherwise blocks.
- **The phone must be UNLOCKED to launch.** `install` works while locked; `process launch` fails with `FBSOpenApplicationErrorDomain error 7 (Locked)`. Unlock, then relaunch (or just tap the icon).
- **iOS-only compile errors don't show up in `swift test`** — that only builds MCPZimKit, not the iOS target. Missing imports / optional unwraps / wrong dict keys in `ChatSession.swift` fail ONLY in this device build. Always device-build before claiming iOS code works.
- When backgrounding the build, don't end the command in `echo` and trust the exit code — the echo makes the task report exit 0 even on BUILD FAILED. Grep the logfile for `BUILD SUCCEEDED`.

Device UUIDs:
- Jazzman 17 (iPhone 17 Pro Max): `5AE213CA-315A-532A-878B-2CC4EB051ABD`
- Hardware serial: `00008150-000669303687801C` (what `idevice_id -l` returns — `devicectl` accepts it too)

List all attached devices: `xcrun devicectl list devices`.

## Vendored mlx-swift-lm (KV-cache quantization)

`ios/project.yml` pins `mlx-swift-lm` to `path: LocalPackages/mlx-swift-lm`. Since 2026-11-26 this is upstream **3.33.0** (on mlx-swift 0.33.0, swift-transformers 1.4.0, swift-huggingface 1.0.1) with one carried patch — a bounded segment in `NaiveStreamingDetokenizer` so per-token detokenisation in `Gemma4Provider.generate()` is not quadratic in paragraph length. `ios/LocalPackages/mlx-swift-lm/MCPZIM_PATCHES.md` is the source of truth: it lists the carried patch (diff in `MCPZIM_PATCHES.patch`) and why every patch from the old 3.31.3 fork (`MCPZIM_PATCHES-3.31.3.patch`) was dropped.

Gemma 4 quantized KV no longer needs a local patch: upstream #237/#342 route `QuantizedKVCacheProtocol` caches through `updateQuantized` + `quantizedScaledDotProductAttention`, hand KV-shared layers (Gemma 4 layers 15..34) the donor's full-history *quantized* tuple, and drop the redundant `k_proj`/`v_proj`/`k_norm` tensors that PTQ checkpoints still ship for those layers. (The old fork removed those modules without the sanitize step, so `mlx-community/gemma-4-e2b-it-4bit` failed to load: `incompatibleItems … layers.15.self_attn.k_proj`.)

Gate: `DeviceProfile.useQuantizedKVCache` (true on iPhone/iPad tiers, false on Mac). The provider quantizes **its own** cache array (`Gemma4Provider.quantizeOwnedKVCache`: 4-bit, group 64) after `primeCache` and after every turn; it deliberately passes `kvBits: nil` to `TokenIterator`, because the iterator only converts entries in its private copy of the array and the cache published for the next turn would keep stale FP16 full-attention layers (3.33 asserts "Attention cache offsets diverged before storage adoption" on reuse of such a cache). Net effect: a fresh-prefill turn decodes against FP16 K/V, everything reused across turns is 4-bit. Prefill uses `prefill: .init(stepSize: 128)` (3.33 balanced chunking: the fewest equal chunks of at most 128 tokens). Sliding (`RotatingKVCache`) layers stay FP16 because upstream MLX doesn't support rotating-quantized yet. `MCPZimEvalCLI --mlx-smoke --quant-kv` exercises this phone path on a Mac.

Historical note: before 2026-04-21 the patch lived in a separate `Swift-gemma4-core` fork. `KV_CACHE_COMPRESSION.md` "Status as of 2026-04-21" has the migration notes.

If you bump the upstream version (mlx-swift-lm is a *path* package, so it never appears under `ios/build/SourcePackages/checkouts` — clone the tag instead):

```sh
TAG=3.33.0
SRC=$(mktemp -d)/mlx-swift-lm
git clone --depth 1 --branch "$TAG" https://github.com/ml-explore/mlx-swift-lm "$SRC"
mv ios/LocalPackages/mlx-swift-lm/MCPZIM_PATCHES* "$(dirname "$SRC")/"   # keep the record
rm -rf ios/LocalPackages/mlx-swift-lm
# AGENTS.md / CLAUDE.md are upstream's own coding-agent instructions — keep them out.
rsync -a --exclude ".build" --exclude ".git" --exclude ".swiftpm" \
  --exclude AGENTS.md --exclude CLAUDE.md "$SRC/" ios/LocalPackages/mlx-swift-lm/
# Re-apply what MCPZIM_PATCHES.md still lists as carried (check each against
# the new tag first), then refresh MCPZIM_PATCHES.patch.
```

Keep the `mlx-swift` range in `ios/project.yml` (declared directly for `MCPZimTTSBenchCLI`) inside mlx-swift-lm's `.upToNextMinor` requirement, and keep `ios/LocalPackages/kokoro-ios/Package.swift`'s mlx-swift range open-ended — the app, mlx-swift-lm and KokoroSwift must resolve to ONE mlx-swift. Avoid mlx-swift 0.32.2 (launch crash on iOS < 26.4).

After bumping, regenerate the project and re-resolve (SPM only moves the pins whose constraints changed):

```sh
cd ios && xcodegen generate && \
  xcodebuild -project MCPZimChat.xcodeproj -scheme MCPZimChat \
  -derivedDataPath build -resolvePackageDependencies
```

Build with `-skipMacroValidation` — `MLXHuggingFace` exposes Swift macros and Xcode wants explicit approval by default. Add that flag to any scripted `xcodebuild` invocation that touches the iOS target.

Regression check for a bump (before AND after, same commands): `tools/mlx-upgrade-2026-11/run-llm-smoke.sh <phase>` (greedy `MCPZimEvalCLI --mlx-smoke`, FP16 and phone-quantized KV) and `tools/mlx-upgrade-2026-11/run-kokoro.sh <phase>` + `compare_kokoro.py`; see `tools/mlx-upgrade-2026-11/README.md`.

`tools/gemma-smoke/Package.swift` still uses the retired `Swift-gemma4-core` URL (the harness is FP16-only — LCP + tokenizer tests — so hasn't been migrated to the upstream stack yet).

## Over-WIFI crash debugging (no USB, no Xcode GUI)

Hard-won 2026-07-02: two on-device llama.cpp deaths (one mid-`generate`,
one mid-model-load) produced **no `.ips` of any kind** — no crash report,
no JetsamEvent, no gpuRestart. The `idevice*` tools need USB. The ONLY
reliable over-wifi forensics are the app's own persisted logs plus
`devicectl`:

```sh
# Deploy + VERIFY (install → launch → watch liveness 45 s → auto-pull any
# new crash reports). NEVER trust install+launch alone — a build can
# crash-loop while "Launched application" reports success.
ios/scripts/mcp-deploy-verify.sh            # after a build
ios/scripts/mcp-deploy-verify.sh watch      # just watch the running app

# The app streams every debug() line synchronously to
# Documents/debug-logs/<launch-timestamp>.log (survives crash/jetsam).
# List + pull them over wifi:
xcrun devicectl device info files --device <UUID> \
  --domain-type appDataContainer --domain-identifier com.tiltastech.zimfo \
  --subdirectory "Documents/debug-logs"
xcrun devicectl device copy from --device <UUID> \
  --domain-type appDataContainer --domain-identifier com.tiltastech.zimfo \
  --source "Documents/debug-logs/<file>.log" --destination /tmp/<file>.log

# System crash reports (when they DO exist) are listable the same way:
xcrun devicectl device info files --device <UUID> --domain-type systemCrashLogs
```

Reading the tea leaves: a log whose last line is `backgrounded — dropping
KV cache` was a NORMAL background kill. Anything else (`iter 0 ·
generate(…)`, `Loading <model>…`) means the app died mid-work in the
foreground. `ChatSession.init` now detects this automatically and writes
`⚠️ PREVIOUS SESSION ENDED UNCLEANLY` + the tail into the new session's
log and the debug pane (`LogArchive.previousSessionUncleanTail`).

Also useful: `devicectl device process launch --console` attaches stdout
(catches C-level abort messages llama.cpp prints before dying) — but note
your own ctrl-C/timeout then SIGTERMs the app.

## Device syslog (no more copy-paste from the in-window debug pane)

`ios/scripts/mcp-logs.sh` wraps `idevicesyslog -p MCPZimChat` and writes to `/tmp/mcp-syslog.log`. The app's `ChatSession.debug()` goes through OSLog so the streamer captures it.

```sh
ios/scripts/mcp-logs.sh start            # once per Mac boot
ios/scripts/mcp-logs.sh status           # check it's alive + bytes captured
ios/scripts/mcp-logs.sh tail             # last 60 app-filtered lines
ios/scripts/mcp-logs.sh recent 400       # last N lines
ios/scripts/mcp-logs.sh since '12:35'    # since timestamp
ios/scripts/mcp-logs.sh stop
```

Restart the streamer after a USB reconnect or app reinstall — `status` will still say "running" even if idevicesyslog stopped forwarding. Bytes-captured staying flat for > a minute is the tell.

## Crash logs

```sh
idevicecrashreport -e -k -f MCPZim ./crashes
```

**Always pass `-f MCPZim`.** Without the filter it copies thousands of system `.ips` files.

## mcp-crashes.sh — crash triage helper

`ios/scripts/mcp-crashes.sh` wraps the `idevicecrashreport` + `.ips` parsing loop we used to do by hand. Assumes one device attached; override with `MCPZIM_DEVICE_UUID=... mcp-crashes.sh ...` if there are several.

```sh
# Default: pull MCPZim + Jetsam, list newest 5 of each, summarise the top one.
ios/scripts/mcp-crashes.sh            # == `scan`

# Pull fresh (drops new .ips into /tmp/mcpzim-crash + /tmp/mcpzim-jetsam).
# Add --all to also sweep the unfiltered crash queue into /tmp/mcpzim-crash-all.
ios/scripts/mcp-crashes.sh pull
ios/scripts/mcp-crashes.sh pull --all

# List.
ios/scripts/mcp-crashes.sh mcpzim [N]     # app crashes, newest first
ios/scripts/mcp-crashes.sh jetsam [N]     # JetsamEvent-*.ips, newest first
ios/scripts/mcp-crashes.sh today          # just today

# Parse one .ips (captureTime, exception, faulting stack, jetsam RSS / peak).
ios/scripts/mcp-crashes.sh summary /tmp/mcpzim-jetsam/JetsamEvent-...ips

# Memory trajectory from the syslog buffer — requires mcp-logs.sh to be running.
ios/scripts/mcp-crashes.sh mem            # n/min/max/avg + last 15 samples
ios/scripts/mcp-crashes.sh peaks [N]      # top N peak mem readings (default 20)
```

The jetsam-summary line is the one to read first. A healthy MCPZim sample on an iPhone 17 Pro Max sits around RSS ≤ 5 GB; `rss=6[0-9]{3} MB` with `freeze_skip_reason: out-of-slots` means we crossed the hard 6144 MB process cap and iOS jetsammed us. `largestProcess: MCPZimChat` names us as the culprit; `largestProcess: Oura` (or similar third-party app) means we weren't the killer — the event is incidental system pressure, MCPZim may not have been killed at all.

If `mem` / `peaks` complain about no syslog buffer, check `mcp-logs.sh status` and restart the streamer (the `idevicesyslog` USB transport drops silently after a device disconnect — the script's `running` flag is stale; only `bytes` growing over time confirms forwarding).

## MCPZimEvalCLI (multi-model eval matrix)

Headless macOS executable that runs `EvalHarness` — the full multi-model × scenario scorecard — in its own clean process. Replaces the old `MCPZimChatMacTests/MultiModelEvalTests.swift` XCTest target: that setup injected the test bundle into `MCPZimChatMac.app`, stood up a second `ChatSession` inside the app's `@main` process, and crashed MLX's `slice_update` when both sessions raced on the GPU.

```sh
cd ios
xcodegen generate   # only if you edited project.yml
xcodebuild -project MCPZimChat.xcodeproj \
  -scheme MCPZimEvalCLI \
  -destination 'platform=macOS' \
  -configuration Debug \
  -skipMacroValidation \
  build

# Binary lands in DerivedData alongside MCPZimChatMac.
BIN=~/Library/Developer/Xcode/DerivedData/MCPZimChat-*/Build/Products/Debug/MCPZimEvalCLI
$BIN --help
$BIN                                    # full matrix (all cached variants × all scenarios)
$BIN --variant qwen3-4b                 # filter variants by substring (repeatable)
$BIN --scenario restaurants_in_sf       # filter scenarios by substring (repeatable)
$BIN --variant gemma4 --scenario compare_musk_bezos   # combine filters
```

Exit codes: 0 = every scenario had at least one passing variant; 1 = some scenario failed on every variant; 2 = no matching variant weights cached (or argv error); 3 = harness threw.

Scenarios + fixtures live in `ios/MCPZimEval/EvalHarness.swift`. Add a new scenario by extending `EvalHarness.scenarios` and dropping a fixture builder.

## gemma-smoke (headless macOS CLI)

A standalone CLI harness at `tools/gemma-smoke/` for iterating on the Gemma-4 + MCPZim prompt stack on Mac. Does NOT run via `swift run` — MLX can't find its `.metallib` because `swift build` skips the Metal compile step that Xcode's build system runs. Build with xcodebuild and run the produced binary directly:

```sh
cd tools/gemma-smoke

# Build once (slow — compiles MLX + metallib + Gemma core). Produces:
#   .build-xcode/Build/Products/Debug/GemmaSmoke
#   .build-xcode/Build/Products/Debug/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib
xcodebuild -scheme GemmaSmoke \
  -destination 'generic/platform=macOS' \
  -derivedDataPath .build-xcode \
  -configuration Debug build

# MUST run from the Debug dir so the metallib next to the binary resolves.
cd .build-xcode/Build/Products/Debug
./GemmaSmoke "your prompt here"
```

First run downloads Gemma-4-4b-it-4bit into `~/.cache/huggingface/` (~1.6 GB). Subsequent runs start in < 10 s.

Binary accepts a positional prompt arg; defaults to "tell me about baseball".

## cache-probe / prompt-experiment (KV-cache diagnostics)

Two env-var-selected modes on the same `GemmaSmoke` binary:

```sh
# Tokenizer stability + BPE round-trip check (single-turn scenario)
GEMMA_SMOKE_MODE=cache-probe ./GemmaSmoke "tell me about baseball"

# Multi-turn LCP comparison across preamble layouts — use this when
# you're about to change anything in composeSystemMessage /
# categoryHint / locationLineText. Saves ~1 min per iOS install cycle.
GEMMA_SMOKE_MODE=prompt-experiment ./GemmaSmoke "x"
```

`prompt-experiment` reports `LCP vs primed` / `LCP vs cached` / `hit=YES|no` for each layout in `tools/gemma-smoke/Sources/GemmaSmoke/PromptExperiment.swift`. Add a new `Layout<X>` function and register it in `run()`'s `for (label, runner)` list to test a candidate; no iOS rebuild needed.

## llm-smoke (Python cross-family model bench)

`tools/llm-smoke/` is the Python-mlx-lm / mlx-vlm harness suite used to
produce `ON_DEVICE_MODEL_REPORT_2026-04-23.md`. It runs any
`mlx-community` model (Gemma 3, Gemma 4, Qwen 3, Phi 4-mini, Nemotron,
gemma-3n, gemma-3-12b) against the 9 tool-selection scenarios from
`ios/MCPZimEval/EvalHarness.swift` and reports accuracy + prefill/decode
tok/s + peak memory at configurable preamble sizes. Everything runs on
mac — no iOS device needed. Managed via `uv` with Python 3.12.

### Setup

```sh
cd tools/llm-smoke
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install mlx-lm mlx-vlm psutil
```

### Scripts

| Script | Purpose |
|---|---|
| `eval.py MODEL_ID [all\|one]` | 9-scenario tool-call eval via mlx-lm (HF chat template + manual tool injection fallback for Phi-4-mini). |
| `eval_gemma4.py MODEL_ID` | Same eval via mlx-vlm — required for Gemma 4 (mlx-lm rejects its shared-KV layer weights). |
| `eval_gemma4_native.py MODEL_ID` | Gemma 4 eval using the Python port of `MCPZimKit.Gemma4PromptTemplate` + `Gemma4ToolFormat` — matches what ships in the iOS app. |
| `bench.py MODEL_ID --mode all` | Memory + warm-cache probe for one model (mlx-lm). |
| `bench_memory.py --sizes 7000,20000,40000` | Cross-model peak-memory bench at controlled preamble sizes. |
| `bench_memory_gemma4.py` | Same, but via mlx-vlm for Gemma 4. |
| `bench_kv.py MODEL_ID` | Gemma 3 KV-cache variant sweep (default / bounded_512 / kv_bits=8 / kv_bits=4). |

### Example runs

```sh
# 9-scenario eval for the app's default candidates
python eval.py mlx-community/Qwen3-4B-Instruct-2507-4bit
python eval.py mlx-community/gemma-3-4b-it-4bit
python eval_gemma4_native.py mlx-community/gemma-4-e2b-it-4bit

# Memory comparison 7k/20k/40k across the main three candidates
python bench_memory.py --which gemma3 --sizes 7000,20000,40000
python bench_memory.py --which qwen   --sizes 7000,20000,40000
python bench_memory_gemma4.py --sizes 7000,20000,40000

# KV cache variants on Gemma 3
python bench_kv.py mlx-community/gemma-3-4b-it-4bit
```

### Shared pieces

- `gemma4_format.py` — Python port of the Gemma 4 custom mini-format (`<|tool_call>call:NAME{k:v,…}<tool_call|>` + `<|"|>…<|"|>` quoted strings + nested objects). Used by `eval_gemma4_native.py` so the mac eval matches the Swift template byte-for-byte.
- Scenario + tool definitions live in `eval.py` (`CASES`, `TOOLS`). Every other script imports from there — change the tool surface once.

### Reproducing the scorecard

See `ON_DEVICE_MODEL_REPORT_2026-04-23.md` for full methodology. Quick
reproduction:

```sh
source .venv/bin/activate
for m in \
  mlx-community/Qwen3-4B-Instruct-2507-4bit \
  mlx-community/gemma-3-4b-it-4bit \
  mlx-community/gemma-3-4b-it-qat-4bit \
  mlx-community/gemma-3-4b-it-4bit-DWQ \
  mlx-community/gemma-3n-E2B-it-lm-4bit \
  mlx-community/gemma-3n-E4B-it-lm-4bit \
  mlx-community/Phi-4-mini-instruct-4bit \
  mlx-community/Phi-4-mini-instruct-6bit \
; do python eval.py "$m" all ; done
python eval_gemma4_native.py mlx-community/gemma-4-e2b-it-4bit
python eval_gemma4_native.py mlx-community/gemma-4-e4b-it-4bit
python bench_memory.py --sizes 7000,20000,40000
```

## Streetzim viewer hook (window.streetzimRouting)

`RouteWebView.swift` and `PlacesWebView.swift` inject JS that calls into `window.streetzimRouting` on the embedded streetzim viewer to drive routing, drive-mode, multi-place pins, coverage rings, and camera/chrome. The hook is exposed at the end of `initRouting()` in `../streetzim/resources/viewer/index.html`. All the backing state (`lastRoute`, `modeBtns`, `setOriginFromLatLon`, `graph`) lives inside that function, so the window object is the only seam.

Current hook surface (`version: 3`):

- `setOrigin(lat, lon, label)` / `setDest(lat, lon, label)` — geocode a coord to the nearest graph node, drop a marker, trigger route compute if both ends are set.
- `loadGraph()` — kick off the lazy graph fetch (the viewer ordinarily does this on first toggle click).
- `clickMode(mode)` — low-level, fires the routing-panel mode button click handler (toggles).
- `enterDriveMode(mode, origLat, origLon, destLat, destLon)` — atomic: loadGraph → set origin+dest → await route → `driveMode.enter()` directly, sync go-row chrome. Returns a Promise. **Preferred path for host containers.**
- `exitDriveMode()` / `switchDriveMode(newMode)` — explicit control.
- `clearRoute()` — removes markers, line, go-row.
- `showPlaces(places, opts)` / `clearPlaces()` — multi-pin display with popups + optional `fitBounds`. Each place: `{lat, lon, label, description?, color?}`.
- `showRadiusRing({lat, lon, radiusKm, color?})` / `clearRadiusRing()` — dashed coverage circle for "near me" queries.
- `flyTo({lat, lon, zoom, pitch, bearing, duration})` — camera control.
- `setChromeVisibility({search, controls, panel})` — hide/show the viewer's own UI when the host overlays its own.
- Getters: `graphReady`, `hasRoute`, `driveActive`, `lastEnteredMode`.

Updating the hook requires rebuilding the streetzim ZIM so the patched `index.html` ships inside the ZIM blob the app reads:

```sh
cd ../streetzim && ./build_world_and_us.sh          # or a narrower regional build script
```

Until the rebuilt ZIM replaces the one on the device, calls to missing-method branches time out silently (the iOS JS polls for 30 s and logs the timeout via the WebView console bridge — the plain map still renders). The iOS side always feature-detects (`typeof window.streetzimRouting.enterDriveMode === "function"`) and falls back to the older step-by-step path when a capability is missing, so the app never hard-fails on an older ZIM.

The drive PWA at https://streetzim.web.app ships the same viewer via the predeploy `scripts/sync-drive-viewer.sh` — `firebase deploy --only hosting` from `../streetzim/` refreshes both without rebuilding ZIMs.

## iOS chat-bubble map rendering (RouteWebView + PlacesWebView)

Two parallel `WebView`-backed SwiftUI views render tool results against the streetzim viewer:

- **`RouteWebView`** — triggered by `traceHasRoute` for `plan_driving_route`, `route_from_places`, `show_map`. Draws the polyline, exposes Drive/Walk/Bike pills that call `enterDriveMode` on tap.
- **`PlacesWebView`** — triggered by `traceHasPlaces` for `near_named_place`, `near_places`, `nearby_stories`, `nearby_stories_at_place`. Parses the tool's `results` / `stories` array into `{lat, lon, label, description}` and renders via `showPlaces` + `showRadiusRing` around the search origin.

Both live only for the **newest assistant message** (see `isLatestAssistant` in `ChatView.swift::MessageRow`). Older traces collapse to a `MapPlaceholder` chip — a live WKWebView + MapLibre instance is ~300–500 MB of Metal buffers, so stacking them across a dozen tool calls reliably trips the iPhone's 6 GB jetsam cap mid-generation.

## Qwen 3.5 hybrid-cache cannot reuse across turns

Qwen 3.5 4B forces a full prefill (~13 s on a 7k-token preamble) every
turn because its hybrid attention (MambaCache + KVCacheSimple) trips
`broadcast_shapes (128,256) vs (129,256)` on partial-prefix reuse. Root
cause + upstream status + mitigation options documented separately in
`QWEN35_HYBRID_CACHE.md`. The short answer: we're pinned at
`mlx-swift-lm` 3.31.3 which is HEAD; the upstream fix
(mlx-swift-lm#157) hasn't been written yet. For fast multi-turn on
device, prefer Qwen 3 4B (non-hybrid, same 9/9 eval score).

## Model picker — on-device candidates

`ChatSession.init()` builds the provider list every launch. The current
(2026-04-23) picker contents:

| id | Display | Weights HF repo | Template | Notes |
|---|---|---|---|---|
| `gemma4-e2b-it-4bit` | Gemma 4 E2B (4-bit · multimodal) | `mlx-community/gemma-4-e2b-it-4bit` | `Gemma4Template` | App default; vision+audio encoders stay resident (~750 MB tax). |
| `gemma4-e2b-it-4bit-text` | Gemma 4 E2B Text (4-bit · text-only) | `mlx-community/Gemma4-E2B-IT-Text-int4` | `Gemma4Template` | Weaker tool-calling under long preambles; kept for A/B. |
| `gemma3-4b-it-text-4bit` | Gemma 3 4B IT (4-bit · text) | `mlx-community/gemma-3-text-4b-it-4bit` | `Gemma3Template` | Benched 7/9 on mac eval; dense (no Qwen 3.5 hybrid bug). Text-only checkpoint — the multimodal `gemma-3-4b-it-4bit` weights mismatch mlx-swift-lm 3.31.3's `Gemma3TextModel` `o_proj` shape. |
| `qwen3-4b-4bit` | Qwen 3 4B (4-bit) | `mlx-community/Qwen3-4B-4bit` | `QwenChatMLTemplate` | Prior baseline. |
| `qwen35-4b-4bit` | Qwen 3.5 4B (4-bit) | `mlx-community/Qwen3.5-4B-MLX-4bit` | `QwenChatMLTemplate` | Forces full prefill per turn — see above. |
| `qwen3-1-7b-4bit` | Qwen 3 1.7B (4-bit) | `mlx-community/Qwen3-1.7B-4bit` | `QwenChatMLTemplate` | Small-slot fallback for ≤4 GB iPhones. |
| `gemma3-12b-it-text-4bit` *(mac only)* | Gemma 3 12B IT (4-bit · text · mac) | `mlx-community/gemma-3-text-12b-it-4bit` | `Gemma3Template` | 9/9 on eval at the non-text-only QAT variant; peak 9–13 GB on mac. Gated `#if os(macOS)` in ChatSession.init. Text-only checkpoint for mlx-swift-lm compatibility. |

`Gemma3Template` is a sibling of `QwenChatMLTemplate` — same JSON-in-tags
tool-call convention, different turn markers
(`<start_of_turn>` / `<end_of_turn>` vs `<|im_start|>` / `<|im_end|>`).
Gemma 3 isn't natively tool-tuned; the model learns the format from the
in-system demonstration the template emits.

When adding a new model: build a `ModelTemplate`-conforming struct for
its family if one doesn't exist, append a `Gemma4Provider` entry in
`ChatSession.init()` (despite the name, that class is the generic MLX
provider — the template slot is what differs across families), and pass
the `template:` argument. No other wiring changes — the adapter + router
are template-agnostic.

## Preemptive memory guard before MLX generate()

MLX's Metal backend doesn't surface command-buffer errors as Swift errors — when the GPU runs out of memory mid-eval the underlying C++ throws and the process terminates before any Swift `catch` can fire. `ChatSession.runGenerationLoop` checks `os_proc_available_memory()` at the top of each iter and refuses to start a new prefill/sample if headroom is below ~700 MB, surfacing a chat error message instead of an `abort_trap`.

## "Send Debug Report" button (debug pane)

The debug pane has a **Report** button (next to Copy / Clear) that emits the current chat messages + live debug log through `os.Logger` as a base64-encoded chunked stream. When `ios/scripts/mcp-logs.sh` is running (required — that's the transport), the chunks land in `/tmp/mcp-syslog.log` and the reassembler script pulls them back out:

```sh
# after the user taps Report on the phone
bash ios/scripts/mcp-report.sh latest
#   → writes /tmp/mcpzim-debug-reports/<hash>.json, prints a preview
```

Other commands:
- `mcp-report.sh list` — every `(hash, chunks, bytes, complete?)` tuple seen in the buffer.
- `mcp-report.sh pull <HASH>` — reassemble a specific (older) report by hash.

The button also clears `debugEntries` after emission so the next bad query produces a clean report. The button flashes `Sent · <HASH>` for ~2.5 s so the user can tell you which one to fetch ("crappy results, hash AB12").

Wire format lives in `ios/MCPZimChat/Chat/DebugReport.swift`. The payload type (`SerializedDebugReport`) is Codable + flat, so `jq` works out of the box on the reassembled JSON.

## Fast-path intent routing (skip the LLM entirely)

On Qwen 3.5 4B a single turn eats ~13 s of prefill before the first token streams. Queries that are already structurally identical to a tool call shouldn't pay that — we pattern-match them in `IntentRouter.classify()` (swift/Sources/MCPZimKit/IntentRouter.swift) and dispatch the tool directly. Current fast paths:

| Query shape | Tool | Notes |
|---|---|---|
| `what is here` / `where am I` / `what's around me` | `what_is_here` | no args — MCP adapter fills `lat`/`lon` from `hostStateProvider` at dispatch time |
| `<cat> near me / around here` | `near_places` | needs GPS; ordered AFTER `what_is_here` so "what is around me" doesn't land here with `kind="what is"` |
| `[polite]? directions/route/navigate to <X>` | `route_from_places` | `polite` accepts `give me`, `show me`, `get me`, `find me`, `tell me`, `please`, `can/could/would/will you`, `I need / I want / I'd like` |
| `[polite]? how do I get to <X>` / `take me to <X>` | `route_from_places` | same polite stripping |
| `<cat> in/near/at/around <Y>` | `near_named_place` | skips when the query starts with an interrogative (`what`, `where`, `how`, …) so `"where can I find bars in SF"` still falls to the LLM for phrasing |
| `compare <A> and/vs/versus/with/to <B>` | `compare_articles` | exactly the Case-2 dropped turn from the log (Qwen 3.5 emitted `" "` splice); fast-path sidesteps it |
| `tell me about <X>` / `what is X` / `who is/was X` / `give me an overview of X` | `article_overview` | last in the chain so specific patterns win first; guarded against navigational pronouns (`my`, `this`, `here`) so `"what is my next turn"` still falls to the LLM |

Each fast path also synthesises a reply in `IntentRouter.synthesize*` so the LLM can be skipped entirely — see `testSynthesize*` for the expected shapes. The caption alone isn't the full answer on article/compare queries (no narrated prose), but skipping 15 s of prefill + the malformed-JSON risk is worth the stylistic downgrade. Follow-up work: wire the article sheet to open automatically on `article_overview` / `compare_articles` so the user gets the full body alongside the caption.

Why polite prefixes matter: voice input routinely emits `"Give me directions to SF"`. Before the prefix strip, that fell to the LLM and Qwen 3.5 4B emitted malformed JSON (`{"name": "route_from_places",,"arguments": {...,,...,}}`) with 20% probability — a silent dropped turn after 15 s of waiting. See `dropped-request.log` for a capture.

## Defensive `zim` arg sanitization

`MCPToolAdapter.dispatch` strips a hallucinated `zim` filename
before any tool runs. When the model passes a `zim` value that
doesn't match (exact, then case-insensitive) any loaded ZIM
filename, the arg is removed and the underlying tool falls back to
"search all loaded ZIMs" — same behaviour as if the model had
omitted the arg entirely.

Real on-device capture (Qwen 3 4B 4-bit, see `dropped-request.log`
follow-up):

```
compare_articles({
  "titles": ["South Korea", "North Korea"],
  "zim":    "wikipediapedia_en_all maxi 2025-10.zim"   ← hallucinated
})
```

The actual loaded ZIM is `wikipedia_en_all_maxi_2025-10.zim`
(no duplicated "pedia", underscores not spaces). Without the
sanitiser, the tool returned an "unknown ZIM" error in 285 bytes,
and iter 1 mangled the entity names ("south kri", "north kri")
while writing prose about that error. With the sanitiser the same
emission falls through to a successful all-ZIMs search.

Pure logic in `MCPToolAdapter.sanitizeZim(_:loadedZimNames:)`,
exercised by `SanitizeZimArgTests` (no async or stub plumbing
required). The async wrapper `sanitizeOptionalZimArg` only awaits
`service.inventory()` when a `zim` arg is actually present, so
the typical no-`zim` dispatch path stays free.

We never *substitute* a near-miss. A "close" filename could
legitimately be a different ZIM (en vs es, full vs nopic, …) and
the wrong substitution would be worse than no pin. Strip-only is
the safer contract.

## Qwen tool-call JSON repair

`QwenChatMLTemplate.repairJSON` (swift/Sources/MCPZimKit) runs as a second-chance decode whenever strict `JSONSerialization` rejects a `<tool_call>` body. Repairs observed in the wild on Qwen 3.5 4B 4-bit:

1. **Double commas** → collapse to single. Real capture: `{"name": "route_from_places",,"arguments": …}`.
2. **Trailing comma** before `}` or `]`. Qwen leaks JavaScript habits (`{"kinds": ["bar",]}`).
3. **Whitespace-only string wedged before a bareword** (`["North Korea", " "South Korea"]` → `["North Korea", "South Korea"]`). The model spliced `" "` into the array at what should have been the next opening quote; collapsing the `" "` back to a single `"` re-joins the halves. Gated on the following char being a non-delimiter so intentional `" "` values survive.
4. **Brace-balance clip repair** — original behaviour, adds missing `}` when a turn was clipped by `<|im_end|>` mid-object.

All four are covered by `QwenClippedToolCallTests` with verbatim captures from `dropped-request.log` and a guard test to prove intentional whitespace-only values aren't clobbered.

## LFM2.5-8B-A1B fine-tune — beats Gemma (2026-05-29)

Best on-device model to date on the 13-scenario tool-call grid:
**v7-full Q3_K_M = 12/13 @ 4.16 GB peak RSS, q8_0 KV** — beats the
Gemma 3 4B FT V7C ship default (10/13 @ 3.18 GB) by 2 scenarios, runs
~1.8× faster (1.5B active MoE), 46 tok/s on iPhone (Enclave),
multilingual. Costs ~1 GB more RAM than Gemma but ~1 GB *less* than the
LFM2.5 Q4_K_M (5.16 GB) baseline.

Artifact: `tools/fine-tune/ft-out-lfm2.5-8b-v7full/` (Q3_K_M 3.83 GB +
Q4_K_M 4.80 GB + adapters). Frontier + methodology:
`tools/llama-smoke/LFM25_MEMORY_PERF_FRONTIER.md`.

Reproduce (full pipeline; ~50 min on M2 Max with a clean GPU — kill
LM Studio + `omlx serve` first, concurrent Metal work triggers aborts):

```sh
cd tools/fine-tune
# train_v7_filtered.jsonl = base + chain-heavy + 317 targeted hard-case rows
# (explainer/narrate templates from generate_chains3.py). retry_lfm2_train.sh
# retries the stochastic mlx-swift iter-1 Metal abort + salvages aborts >=600.
ITERS=800 BATCH_SIZE=2 MAX_SEQ_LEN=1792 LEARN_RATE=1.5e-5 \
  bash retry_lfm2_train.sh train_v7_filtered.jsonl   # → fuse/convert/quantize Q4_K_M
# best quant: requantize the f16 to Q3_K_M (CPU; better acc here than Q4_K_M)
.llama.cpp-src/build/bin/llama-quantize \
  ft-out-lfm2.5-8b/lfm2.5-8b-a1b-ft.f16.gguf \
  ft-out-lfm2.5-8b/lfm2.5-8b-a1b-ft.Q3_K_M.gguf Q3_K_M
# eval: cd ../llama-smoke && grid.py --models lfm2.5-8b-a1b-ft-q3km --only Q3_K_M --kv q8_0/q8_0
```

`finetune_lfm2.sh` is the LFM2-specific pipeline (vs the Gemma one below):
after mlx-lm fuse it unstacks the stacked MoE experts
(`switch_mlp.{gate,up,down}_proj` → per-expert `experts.{i}.w{1,2,3}`),
permutes `conv.conv.weight` (C,K,1)→(C,1,K), restores the upstream
tokenizer, and patches the LFM2.5 BPE hash into the local
`convert_hf_to_gguf.py`. Shipping LFM2.5 in-app still needs an iOS
`ModelTemplate` (ChatML-ish turns + Pythonic `<|tool_call_start|>` body).

## Fine-tune pipeline (Gemma 3 4B LoRA)

`tools/fine-tune/` turns a teacher's synthetic tool-calling trajectories into a LoRA-fine-tuned Q4_K_M GGUF for the iOS app.

```sh
cd tools/fine-tune

# 1. Generate training data (LM Studio running gemma-3-27b-it teacher
#    on this Mac, same GPU as MLX — they CAN'T run concurrently).
.venv/bin/python generate.py \
  --base-url http://192.168.68.68:1234/v1 \
  --model gemma-3-27b-it --n 550 --concurrency 4 \
  --out train.jsonl --fail-log train_fails.jsonl

# Optional: boost specific categories when tool coverage is uneven.
#   --boost narrate=8,current_place=3,wiki_search=4

# 2. Generate 2-turn chains (article_overview → get_article_section)
#    — the single-turn generator above emits zero get_article_section
#    calls, so chain scenarios in llama-smoke fail without these.
.venv/bin/python generate_chains.py --n 150 --out train_chains.jsonl

# 3. Train + fuse + convert + quantize.
cat train.jsonl train_chains.jsonl > train_combined.jsonl
bash finetune.sh train_combined.jsonl
# → ft-out/gemma3-4b-it-ft.Q4_K_M.gguf
```

### Fan out data-gen across multiple teachers

Single-teacher gen on this Mac tops out around 0.9–2/min (same GPU drives the teacher and any concurrent MLX workload). Fanning out 3+ LM Studio boxes running the same 27B teacher increases throughput linearly. Typical setup while iterating:

| machine          | role              | IP                   | notes                                      |
|------------------|-------------------|----------------------|--------------------------------------------|
| M2 Max (this Mac)| teacher + trainer | `192.168.68.68:1234` | can't run LM Studio + MLX fine-tune simultaneously; same GPU |
| Mac Studio       | teacher           | `192.168.68.104:1234`| M2 Ultra, ~3–4× M2 Max throughput          |
| PC (RTX 3090, WSL2) | teacher        | `192.168.68.70:1234` | fastest: ~5× M2 Max; disable LM Studio auth for LAN use |

Each teacher gets a fresh seed so their sampled queries don't overlap:

```sh
# M2 Max chain gen (seed 777 for continuity with prior runs)
.venv/bin/python generate_chains.py \
  --base-url http://192.168.68.68:1234/v1 --model gemma-3-27b-it \
  --n 150 --concurrency 4 --out train_chains.jsonl --seed 777 &

# Mac Studio — different model name, that server uses the QAT variant
.venv/bin/python generate_chains.py \
  --base-url http://192.168.68.104:1234/v1 --model gemma-3-27b-it-qat \
  --n 150 --concurrency 4 --out train_chains_studio.jsonl --seed 2025 &

# 3090 — biggest throughput machine, aim it at the weakest tools
.venv/bin/python generate.py \
  --base-url http://192.168.68.70:1234/v1 --model gemma-3-27b-it \
  --n 250 --concurrency 4 --max-tokens 640 --think \
  --boost compare=10,narrate=4,current_place=2,wiki_search=4 \
  --out train_compare.jsonl --fail-log train_compare_fails.jsonl --seed 5555 &
```

All three write to separate files (`*.jsonl`) to avoid append-write races. Concatenate at the end. Scripts are **resumable** — each counts existing lines on restart and skips that many sampled queries. If a teacher dies mid-run (LM Studio auto-unload, network blip), just rerun the same command.

### Gotchas when fanning out

1. **LM Studio's `Max Concurrent Predictions`** caps server-side parallelism (typically 4 by default). Client `--concurrency 8` without bumping the server just queues the extra workers. Reload the model via GUI → Developer → model settings → Max Concurrent Predictions, or `lms load <model> --parallel N --ttl 7200 -y`. The TTL prevents idle auto-unload mid-run.

2. **LM Studio "Compute error"** — we saw this when MLX fine-tune started on the same Mac that was also serving the teacher; both hit Metal and the teacher's kernels got evicted. Rule: **one compute-heavy job per Mac**. Once MLX training starts on a Mac, its LM Studio becomes unreliable until training finishes.

3. **Authentication on newer LM Studio** — the Mac Studio + PC builds shipped with auth enabled by default. Either provide the bearer token or disable auth in Developer → Server Settings for LAN-only use.

4. **`--fail-log`** — always pass this; silent failures hide regressions. Past smoking guns caught here: `400 Context size has been exceeded` (prompt too long), `400 No models loaded` (LM Studio unloaded under idle).

5. **Prompt format MUST match inference.** `generate.py`'s `trajectory_to_jsonl` folds system + tool block into the first user message (eval-matched). Older trajectories with discrete `{"role":"system"}` need to be converted via a short script (see git history around `train_compare.jsonl` → `train_compare_v2.jsonl`). Training on mismatched format silently regresses.

### Multi-source training-data recipe we actually used

End-state was a 1577-example dataset assembled from five parallel streams:

| source                    | rows | seed  | teacher box | notes                              |
|---------------------------|------|-------|-------------|------------------------------------|
| `train_v2.jsonl`          | 554  | 42    | M2 Max      | original single-turn               |
| `train_compare_v2.jsonl`  | 250  | 5555  | 3090        | `--boost compare=10,…`             |
| `train_weaktools_v2.jsonl`| 248  | 6666  | 3090        | `--boost narrate=15,current_place=4,wiki_search=8` |
| `train_chains.jsonl`      | 150  | 777   | M2 Max      | 2-turn chains                      |
| `train_chains_studio.jsonl` | 146 | 2025 | Mac Studio  | 2-turn chains, QAT model           |
| `train_chains_studio2.jsonl`| 150 | 3333 | Mac Studio  | 2-turn chains, round 2             |
| `train_chains_3090.jsonl` | 79   | 9999  | 3090        | 2-turn chains, partial (LM Studio reload killed it) |

`cat *.jsonl > train_v3.jsonl` at the end. 70% single-turn / 30% chain ratio empirically worked for our tool mix; adjust if the 13-scenario eval shows different holes.

Gotchas I burned time on:

1. **Prompt format must match eval/iOS exactly.** The student is trained in the distribution it'll see at inference, and the iOS Gemma3Template folds system + tool-block into the first user message (Gemma 3 has no `system` role). A training JSONL that uses `{"role": "system"}` renders to a different prompt after `apply_chat_template` and the FT silently regresses. `generate.py`'s `trajectory_to_jsonl` now emits the eval-matched fold-into-user preamble.

2. **LM Studio context exceeded with long prompts.** Teacher defaults to ~2k ctx; system prompt + tool descriptions + 1024 max_tokens blew the budget ~50% of the time. Trimmed SYSTEM_PROMPT to 334 tokens + `max_tokens=640`. Use `--fail-log` to catch future regressions.

3. **Metal GPU watchdog aborts long-sequence training.** `kIOGPUCommandBufferCallbackErrorImpactingInteractivity` fires at peak mem ~35 GB when training on 700+ token examples at batch-size=4, layers=16. Workaround: lower `BATCH_SIZE=2` or `LORA_LAYERS=8`. Val loss plateaus by iter 200 anyway — iter-300 checkpoint is a fine stopping point if you crash at iter 340.

4. **mlx_lm fuse `--export-gguf` doesn't support gemma3.** Use the llama.cpp `convert_hf_to_gguf.py` path — but mlx's re-serialised tokenizer has a different hash than what the convert script recognises, throwing `NotImplementedError: BPE pre-tokenizer was not recognized`. `finetune.sh` copies the original tokenizer.{json,model,_config.json} from the HF base-model cache over the fused-hf copies after fuse. LoRA doesn't touch the tokenizer so this is safe.

5. **`--de-quantize` → `--dequantize`.** mlx-lm renamed the flag; old `finetune.sh` silently broke.

6. **`torch` missing for convert script.** llama.cpp's `convert_hf_to_gguf.py` imports torch at top-level but omits it from `requirements-convert_hf_to_gguf.txt` (platform-specific wheel). Install separately: `uv pip install torch`.

A/B eval against stock: `tools/llama-smoke/grid.py --models gemma3-4b --only Q4_K_M --kv q8_0/q8_0 --out GRID_RESULTS_FT_AB.md`. The fine-tuned model has a `ModelSpec` with `local_paths={"Q4_K_M": "…/ft-out/…"}`; `eval.py` grew `--local-path` for this.

### Train multiple base models in parallel

`finetune.sh` reads `BASE_MODEL`, `MODEL_TAG`, and `OUT_DIR` env vars so any base + tag can be paired. `train_all.sh` is a wrapper that walks a list of candidates (gemma 3 4b, gemma 3 1b, qwen 3.5 4b, qwen 3.5 1.7b by default) and runs them sequentially:

```sh
cat train_v2.jsonl train_compare_v2.jsonl train_weaktools_v2.jsonl \
    train_chains*.jsonl train_places_diverse*.jsonl > train_v4_combined.jsonl
bash train_all.sh train_v4_combined.jsonl
```

Each candidate produces `ft-out-<tag>/<tag>.Q4_K_M.gguf`. Skip-if-exists guard means it's safe to re-run after partial completion. `grid.py` already has `ModelSpec` entries pointing at each output path, so:

```sh
cd ../llama-smoke
.venv/bin/python grid.py \
  --models gemma3-4b,gemma3-1b,qwen3.5-4b,qwen3.5-1.7b \
  --only Q4_K_M --kv q8_0/q8_0 --out GRID_RESULTS_FT_MATRIX.md
```

A few practical notes:
- **Qwen has a real `system` role**, while our training data folds preamble into the first user turn (Gemma 3 has no system role). Inference-time iOS uses `QwenChatMLTemplate` which DOES use system role. The Qwen FT may need a one-shot dataset re-emit (system + user split) if val loss plateaus high — watch the curve.
- **Qwen 3.5 hybrid-cache reuse bug** (see "Qwen 3.5 hybrid-cache cannot reuse across turns" further down) is an upstream MLX/llama.cpp issue that breaks multi-turn KV reuse; ggml-org are working on it. Until fixed, expect Qwen multi-turn scenarios to be slower than Gemma even after fine-tune. Worth shipping anyway as a backup tier.
- **Smaller bases (1B, 1.7B)** absorb the same dataset on less LoRA capacity — drop `LORA_RANK` from 16 to 8 if you see overfit signal in val loss (`LORA_RANK=8 bash train_all.sh ...`).

## Why this exists

Every time the conversation compacts I forget how to invoke the macOS tools because the knowledge lives in scrolled-off chat, not in a file. If you add a new target or find a working incantation, add a section here.

## Model quantization — imatrix i-quants (the shipping LFM recipe)

The shipping LFM2.5 FT quant is **IQ3_XS with an importance matrix** computed
on our own tool-call transcripts — a strict Pareto win over plain Q3_K_M
(same 12/13, −0.53 GB peak RSS, ~+24% decode; full sweep table in
`tools/llama-smoke/LFM25_MEMORY_PERF_FRONTIER.md`). To requantize this FT
(or apply the recipe to a future one):

```sh
cd tools/fine-tune
OUT=ft-out-lfm2.5-8b-v7full     # the FT artifact dir (adapters/ must exist)

# 0. If the f16 GGUF is missing (cleanup deletes it), re-fuse from adapters —
#    every finetune_lfm2.sh stage is existence-guarded, so with adapters +
#    Q4_K_M present it ONLY runs fuse → unstack → f16 convert (~7 min).
#    NEEDS ~35 GB free disk (fused-hf ~17G + f16 ~16G); verify the f16 is
#    >16 GB before deleting fused-hf — a disk-full convert dies at 96% and
#    leaves a TRUNCATED gguf (OSError "0 written").
OUT_DIR="$PWD/$OUT" bash finetune_lfm2.sh train_v7_filtered.jsonl

# 1. Calibration text = our own training transcripts (the model's real
#    workload). ~2 MB of message contents, shuffled:
#    (see the python snippet in git history, commit 64ee537 — concatenates
#    message contents from $OUT/train.jsonl to /tmp/lfm_calib.txt)

# 2. Importance matrix (~50 min on M2 Max for a 16G f16):
.llama.cpp-src/build/bin/llama-imatrix \
  -m $OUT/lfm2.5-8b-a1b-ft.f16.gguf -f /tmp/lfm_calib.txt \
  -o $OUT/imx/lfm.imatrix -ngl 99 -fa on
# The 17 MB imatrix is REUSABLE for any quant of the same weights — keep it.

# 3. Quantize (i-quants NEED the imatrix; without it IQ2/IQ3 are garbage):
.llama.cpp-src/build/bin/llama-quantize --imatrix $OUT/imx/lfm.imatrix \
  $OUT/lfm2.5-8b-a1b-ft.f16.gguf $OUT/imx/lfm2.5-8b-a1b-ft.imx.IQ3_XS.gguf IQ3_XS

# 4. Score + bench (grid has ±1 noise on the borderline chains at temp
#    0.2–0.3 — run the grid 3× and take the majority before believing a delta):
cd ../llama-smoke
.venv/bin/python grid.py --models lfm2.5-v7-imx --only IQ3_XS --kv q8_0/q8_0
```

Sweep findings (2026-06-10): K-quants lose to imatrix i-quants below ~3.5 bpw
(Q3_K_S = 9/13 despite being bigger than IQ3_XS's 12/13); IQ2_M (2.6 bpw)
collapses to 5/13 — sub-3-bpw needs an MoE-aware per-tensor mix
(`llama-quantize --tensor-type 'PATTERN=TYPE'`: experts low, router/attention/
embeddings high) or true QAT, neither attempted yet. imatrix at the SAME size
(Q3_K_M) does not move the headline — the win is the i-quant format + imatrix
together.

Ship path: upload the gguf to `sliderforthewin/lfm2.5-8b-a1b-ft-GGUF`, update
`ggufFilename` (+ `approximateMemoryMB`, displayName) in the `lfm25_ft` entry
in `ChatSession.init` — keep the provider `id` unchanged so device model
selections persist. Phones re-download the new file on next launch (~3.3 GB).

### Disk cleanup — what's safe to delete from `tools/fine-tune/`

The `ft-out-lfm2.5-8b-*` dirs balloon to ~70 GB, almost all **regenerable
intermediates**. The rule: **`adapters/adapters.safetensors` + `imx/lfm.imatrix`
are the seeds; everything else re-derives from them** (re-fuse → f16 in ~7 min
via the `finetune_lfm2.sh` guards above, then requantize). So the only things
worth keeping per FT run are:

- `adapters/adapters.safetensors` — the LoRA (the moat). *(The numbered
  `NNNNNNN_adapters.safetensors` save-every-50 checkpoints are ~2.9 GB of dead
  weight once the run finished cleanly — keep only the final.)*
- `imx/lfm.imatrix` (~17 MB) — reusable importance matrix for this FT.
- the **shipping** quant (`imx/…IQ3_XS.gguf`) — though it's also on HF.
- `train.jsonl` / the `train_*.jsonl` recipe inputs (small; regenerating costs
  teacher time).

Safe to delete (zero risk — regenerable, or backed up on HF):

```sh
cd tools/fine-tune
# pure intermediates:
rm -rf ft-out-lfm2.5-8b-*/fused-hf                    # fused HF safetensors (~16 GB/run)
rm -f  ft-out-lfm2.5-8b-*/*.f16.gguf                  # f16 convert (~16 GB/run; re-fuse in ~7 min)
# losing quant-sweep candidates (result recorded in LFM25_MEMORY_PERF_FRONTIER.md):
rm -f  ft-out-lfm2.5-8b-v7full/imx/*.{Q3_K_M,Q3_K_S,IQ3_XXS,IQ2_M}.gguf
# shelved-experiment + on-HF quants (v8hist lost to v7; v7 Q3_K_M is on HF):
rm -f  ft-out-lfm2.5-8b-v8hist/*.gguf ft-out-lfm2.5-8b-v7full/*.Q[34]_K_M.gguf
```

Historical note: the v8hist run (v7 + 224 history chains) was shelved at 11/13
— its `adapters/` is kept as the experiment record, the rest of its dir is
deletable. Deleting a `q3km` GGUF that a `grid.py` ModelSpec points at just
means re-pulling from HF before the next grid run; the IQ3_XS ship spec is
unaffected.
