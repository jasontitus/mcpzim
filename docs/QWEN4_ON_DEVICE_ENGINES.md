# Qwen4-35B-A3B on device: engines, switching, benchmarking

Status: two engines behind one template. TensorFold's engine runs in-process
on the iPhone today (`TensorFoldProvider`, below); mlx-serve runs as a Mac/LAN
server, and its in-process iPhone build is a phased plan. MCPZimKit and its
872 tests pass under Swift 6.4.3 on Linux; the mlx-serve provider type-checks
there, and the TensorFold provider's 9 tests pass there against a fake engine.
The app target itself still needs a Mac build and a device run.

## What TensorFold learned running Qwen4 on an 8 GB iPhone

TensorFold's phone preview runs `RadixArk/Qwen4-35B-A3B-NVFP4` (46.9 GB on
disk) on an iPhone 16 Pro Max in about 4.3 GiB peak, at roughly 6 tok/s for
short answers and 4.2 to 5.8 tok/s in long spoken chats. These are the measured
points that carry over to any engine:

| Learning | Why it matters | Where it lands for us |
|---|---|---|
| Routed experts are **streamed from flash** through a bounded LRU cache (1536 MB), with read-ahead of at most 2 predicted next-layer experts | 256 experts x 40 layers cannot be resident; a phone has ~5 GB usable | mlx-serve already streams experts for other MoE plugins (`src/sdk/weights/streamed/`, opted into with `Streamed.forLoad`, `moe.bindStreamed` and `Caps.experts_stream`, as `qwen3_5` does). `qwen4_exp` now does on our branch, on macOS only: Phase 2 |
| Dense/shared matrices stay **resident at 8-bit** | Shared weights are touched every token; flash reads would dominate | Resident, but at the pack's 4 bits: 1.59 GB. At 8 bits they take 3.0 GB, which pushes the prefill peak past the app's 5.5 GB model budget (see "Will it fit in iPhone memory?") |
| **Layer-major prefill** in blocks of ≤512 tokens: each layer runs over the whole prompt so its experts are fetched once, deduplicated | 163-token prompt: 11.9 vs 6.7 tok/s, 8.3 vs 24.1 GB of flash reads | The single largest win for a tool-heavy agent like ours (long system prompt + tool results). Phase 3 |
| Warm the experts the last prompt token routed to | The first reply token finds its experts in memory | Phase 3, same pass |
| **Prime the system prompt** right after load | Our system prompt + tool schema is ~2-3k tokens; at phone prefill rates that is minutes | mlx-serve's prefix cache (+ SSD tier) does this once and keeps it across launches; the app sends the system turn at load |
| `com.apple.developer.kernel.increased-memory-limit`; expert cache = available − 2.9 GB | Without it the app is jetsam-killed | The app already carries it and `extended-virtual-addressing` (`MCPZimChat-iOS.entitlements`). With it iOS caps the process at 6144 MiB whatever the RAM (`DeviceProfile.swift`). mlx-serve sizes the expert cache in slot rows per layer, not bytes: 21 rows is TensorFold's 1536 MB |
| A18 Pro kernels: 32-thread threadgroups for 4/8-bit expert GEMVs, serial per-column 4-bit experts, split expert execution, keep the GPU warm | Phone GPUs are occupancy-starved at decode width | Measure mlx-serve's `moe_affine4` / `gatherQmv` on A18 first; port only what loses |
| Greedy reference check after every change | Phone kernels drift silently | `engine_ab.py --temperature 0` reports "same text as" the reference arm |
| Context 4096 | Memory and prefill time, not the model | Too small for us: our tools prompt alone is ~6k tokens. On the phone, pin 8k to 16k: KV and QSA state cost 22.4 KB a token, and at 32k the prefill peak passes the app budget. The LAN provider can keep ctx 0 (auto) |

TensorFold's original C API (`tf_qwen4_chat`) takes user text only and keeps
its own chat template, so it cannot run our tool loop. Our TensorFold branch adds
`tf_qwen4_complete`, which takes the prompt we render (next section).

## Engine architecture in MCPZim

```
ChatSession ── ModelProvider ──┬─ LlamaCppProvider / MLX providers (existing)
                               ├─ MLXServeProvider ── HTTP /v1/completions ── mlx-serve
                               │        │                                  (Mac on LAN today,
                               │        │                                   in-process on iPhone: phase 1)
                               └─ TensorFoldProvider ── tf_qwen4_complete ── libtfqwen4.a (in-process, iPhone)
                                        │
                                        └─ both: Qwen4Template (MCPZimKit) renders the prompt + parses tool calls
```

- **One template, any engine.** `Qwen4Template` renders the exact bytes of the
  model's own `chat_template.jinja` (thinking off: `Reasoning effort is set to
  off.`, tools in the first system turn, `<think></think>` on every assistant
  turn) and parses the XML tool calls (`<function=…><parameter=…>`). The
  provider sends the rendered text to `/v1/completions`, so mlx-serve's own
  template and tool parser are never in the loop: the same prompt reaches every
  engine, and differences are the engine's.
- **`MLXServeProvider`** (`ios/MCPZimChat/Providers/MLXServeProvider.swift`):
  `load()` waits for `/health` and asks `/v1/load-model` for the model;
  `generate` streams SSE and fills `GenerationStats` from the server's own
  `timings` (prefill ms, decode tok/s, cached tokens), with the client
  stopwatch as fallback.
- **Settings** (UserDefaults): `mlxServeBaseURL` (default
  `http://127.0.0.1:8080`), `mlxServeModel` (default
  `mlx-community/Qwen4-35B-A3B-4bit`, an mlx-serve discovery id or a path).
- **Engine switch** = pick "Qwen4 35B-A3B (mlx-serve)" or "Qwen4 35B-A3B
  (TensorFold)" in the model picker. Neither becomes the default model.
- The in-process server compiles only with `MCPZIM_MLXSERVE` defined and
  `libmlxserve.a` linked (`mlxserve_start` from mlx-serve's `src/ios_lib.zig`).
  Without it the provider talks to whatever `mlxServeBaseURL` points at.

New Swift files are not in `ios/MCPZimChat.xcodeproj` until someone runs
`xcodegen generate` in `ios/` on a Mac. Then check the Mac target's team is
still `A6G8H8NGAM`.

## TensorFold engine (in-process on the iPhone)

`TensorFoldProvider` (`ios/MCPZimChat/Providers/TensorFoldProvider.swift`)
links TensorFold's Qwen4 Metal engine into the app. It is the engine that
already runs this model on an iPhone. The provider hands `Qwen4Template`'s
rendered prompt to `tf_qwen4_complete`, so the engine is the only difference
between its `[Perf]` rows (`runtime=tensorfold`) and mlx-serve's.

**Engine API** (jasontitus/tensorfold, branch `claude/vibrant-brown-syo1wt`,
based on TensorFold's `phone-preview`, the engine the TensorFold iPhone app
pins; TensorFold's `docs/ios-phone.md`, "Embedding the Engine in Your Own
App", documents it there):

- `tf_qwen4_complete(session, prompt, len, max_new, temperature, piece, user,
  stats)`: one turn on a prompt the caller rendered. Control tokens are parsed,
  so tool results keep their own role. The stream is kept when the prompt
  extends the last prompt and reply, closed by `<|im_end|>`. Any other prompt
  starts the stream over, which costs time, not correctness. Prefill and decode
  are the same code as `tf_qwen4_chat`, so TensorFold's measured speeds carry
  over.
- `stats.reused_tokens`: the tokens the stream already held, reported as
  `reusedTokens`. A turn that should have extended the last one but shows
  `reused=0` means the app re-rendered the last reply differently from what
  the model wrote.
- The branch also fixes a stale-state bug: after a turn refused for room
  (`ContextFull`) once the stream had been reset, the next turn could feed the
  old conversation's tail onto an empty stream.
- `tfqwen4.h` gained `extern "C"` guards: the app's bridging header is
  imported as Objective-C++, which otherwise asks for C++-mangled names the
  library does not export.
- `qwen4-app-check MODEL_DIR complete` (macOS) checks that the reply on the
  chat render matches `tf_qwen4_chat`'s, that a tool turn feeds only its
  suffix and its stream equals the whole prompt's tokens, and that a refused
  turn keeps nothing.

**Build and stage** (on a Mac, with Zig 0.17.0, the version TensorFold's build requires):

```sh
TENSORFOLD_REPO=~/src/tensorfold ios/scripts/stage-tensorfold.sh
cd ios && xcodegen generate     # then build MCPZimChat for a device
```

Signed device and TestFlight builds: `docs/SIGNED_APP_BUILDS.md`, "Optional:
the TensorFold Qwen4 engine". The script builds `libtfqwen4.a` and copies it, its header and
`Staged.xcconfig` into `ios/TensorFold/` (git-ignored). The target's
`TensorFold/Engine.xcconfig` includes that file when present. It defines
`MCPZIM_TENSORFOLD` and links the library for `iphoneos` only: the library is
aarch64-ios, with no simulator or Mac slice. Without staging, nothing changes.
`stage-tensorfold.sh --remove` unstages. The script refuses an engine whose
`tfqwen4.h` differs from the copy in `tools/tensorfold-provider/`. The stats
struct is shared memory, so a silent layout change would corrupt it.

**Model**: TensorFold's pack `RadixArk/Qwen4-35B-A3B-NVFP4` (46.9 GB), the
folder copied into the app's Documents through Finder, as ZIM files are. The
provider takes the first Documents folder whose `config.json` says `qwen4*`,
or `tensorFoldModelDir` (a folder name or an absolute path).

**Memory**: the expert cache is 1536 MB (`tensorFoldExpertCacheMB`),
shrunk at load to the memory left after the engine's own 2.9 GB,
the context's state and 700 MB the app keeps free. ChatSession refuses a
turn below 700 MB available, so a cache sized to every last megabyte, as the
TensorFold app sizes it, would stop every turn. Context is 16K
(`tensorFoldContext`): our tools prompt alone is ~6k tokens, past
TensorFold's 4096. The 16K state cost is an estimate until measured.

**Sampling**: the engine takes only the temperature (1.0 with the model's
profile, the caller's otherwise; <= 0 is greedy). Top-k 20 and top-p 0.95 are
fixed in the engine, which is Qwen4's own recipe.

**Tests**: `cd tools/tensorfold-provider && swift test` (macOS) runs the
app's provider source against a fake engine built from that header:
streaming, stats, stop sequences, max tokens, cancellation, `ContextFull`,
model discovery and cache sizing.

**NAX**: the iPhone 17 Pro Max's A19 Pro has NAX, and MLX enables it from
iOS 26.2 on (gen 18 phone GPUs). TensorFold's library and its test app now
target iOS 26.2. TensorFold's Qwen4 kernels do not use NAX yet, though, so
for TensorFold the higher target is only a floor. mlx-serve will use NAX on
the phone once its iOS library and MLX are built for 26.2 (phase 1).

## mlx-serve changes (branch `claude/vibrant-brown-syo1wt`)

The branch tracks upstream `ddalcu/mlx-serve` main and keeps its own changes to
what upstream lacks. Upstream already serves `qwen4`, `qwen4_moe` and their
`_text` spellings on the `qwen4_exp` plugin (`src/plugins/qwen4_exp/config.zig`).
The branch adds these changes, each a candidate to send upstream:

- Streamed `/v1/completions` carries the server `timings` object, as chat
  completions does: on the usage chunk when `include_usage` is set, else on
  the finish chunk. Before this, raw-prompt benchmarks had to fall back to
  client clocks.
- `qwen4_exp` streams its routed experts (`stream_experts`). A streamed layer
  runs on the SDK MoE block (`src/sdk/bases/blocks/moe.zig`) over the trunk's
  own router and gated shared expert, through `trunk/streamed.zig`. The load
  never reads the routed banks. The plugin declares `Caps.experts_stream` for
  MLX MoE packs and refuses tensor parallel, Thunderbolt parts and outside
  quant packs by name. The MTP head's experts stay resident.
- An SDK fix found on the way: the streamed MoE arm read its routes from a
  strided array as if contiguous, so wherever the fused router declines, a
  streamed call of several rows paired experts with the wrong weights
  (`hostIds`, a contiguous copy first).
- `qwen4_exp` declares `Caps.prompt_last_row`: a prompt's LM head projects its
  last 32 rows, not the whole chunk (finding 3 below).

What still needs Apple hardware: every check above ran on Linux on the CPU.
mlx-serve's conformance suite (streamed vs in-memory logits at one slot and
16 batched) and the Metal arms skip there, and need a run on a Mac before
these go upstream.

An earlier commit gave the qwen4 parse transformers' layout defaults for
configs that omit `layer_types` or `split_ngram_parts`. It was reverted to keep
the parse identical to upstream's: released Qwen4 packs spell every key.

## Will it fit in iPhone memory?

Short answer: mlx-serve as it stands on upstream cannot serve
Qwen4-35B-A3B on an iPhone, and refuses the load cleanly. With expert streaming
wired for `qwen4_exp` (phase 2), the budget fits an 8 GB iPhone on paper:
4.1 GB while decoding and 5.0 GB at the prefill peak, against a 6.4 GB process
cap and the app's 5.5 GB model budget. TensorFold measured 4.3 GiB (4.6 GB).
Everything below is computed, not measured on a device.

How it was checked (`tools/qwen4-memory/`, test: `pypy3
tools/qwen4-memory/test_qwen4_budget.py`):

- Every tensor of `mlx-community/Qwen4-35B-A3B-4bit` is sized from its
  `config.json` and the reference model's shapes (4-bit affine, group 64,
  bf16 scales and biases). The sum matches the pack's published `total_size`,
  32,154,633,936 bytes, within 0.03%.
- KV, QSA state, GDN state, the load preflight and the prefill reserve are
  mlx-serve's own arithmetic, printed by a probe test against the same config
  (`mlx_serve_bill_probe.zig`).

What the 32.2 GB pack is made of:

| Component | Size | Touched per token |
|---|---|---|
| Routed experts, 40 layers x 256 (1.77 MB each) | 18.12 GB | 8 per layer, 320 in all (~0.57 GB of reads if none is cached) |
| PLE n-gram table (160M rows x 128, one layer) | 11.52 GB | 16 rows of 72 bytes |
| Dense trunk: attention, GDN, shared experts, routers, hyper-connections | 1.02 GB | all |
| `embed_tokens` + `lm_head` | 0.57 GB | one row + all |
| MTP head (one layer, its own 256 experts) | 0.48 GB | speculative decode only |
| Vision tower | 0.45 GB | images only |

Per slot at run time: 20,480 bytes a token of bf16 KV (10 attention layers),
1,920 bytes a token of QSA state, 64 MB of f32 GDN state, 80 KB of QSA ring.

| Arm (8k context) | Weights in memory | Load needs | Decode peak | Prefill peak | Verdict |
|---|---|---|---|---|---|
| Upstream today: every weight copied into MLX buffers | 20.19 GB | 23.8 GB | 21.1 GB | 22.0 GB | Preflight refuses the load: iOS reports at most the 6.4 GB cap free. An error, not a jetsam kill |
| Streamed, 21 expert rows a layer, MTP and vision not loaded | 3.16 GB | 4.6 GB | 4.1 GB | 5.0 GB | Fits: 0.5 GB under the app's 5.5 GB model budget, 1.4 GB under the cap |
| Same, prompt logits for the last row only | 3.16 GB | 4.6 GB | 4.1 GB | 4.7 GB | Fits |
| Streamed at 16k context | 3.16 GB | 4.6 GB | 4.3 GB | 5.2 GB | Fits |
| Streamed at 32k context | 3.16 GB | 4.6 GB | 4.6 GB | 5.7 GB | Over the app budget |
| Streamed with 8-bit dense weights | 4.58 GB | 6.2 GB | 5.5 GB | 6.4 GB | Over the app budget; at the cap |
| Streamed with `stream_experts: on` (a quarter of the experts, 64 rows) | 6.21 GB | 8.1 GB | 7.1 GB | 8.0 GB | Refused at load |

The peaks add the iOS entry's own caps: the MLX buffer cache limit (384 MiB),
the RAM prefix cache (256 MiB) and the engine's prefill reserve at chunk 512.
That reserve is 1.0 GB, including mlx-serve's 512 MiB runtime floor. The
load pins chunk 512 itself (`pinPrefillChunk`, read by every forward). The
next rung's 1.3 GB reserve would need a quarter share of 5.2 GB beyond the
weights, which no phone has.

What the numbers do not include: the engine's process baseline (Metal, the
248k-entry tokenizer, threads) and the app's own resident set (ZIM readers,
TTS, speech recognizer). The 0.5 GB under the app budget has to hold both, so
the streamed plan fits but is not roomy until a device run measures them.

Findings that change the phase 2 plan, each verified in mlx-serve's source:

1. **Experts are copied, and streaming is macOS-only.** (Phase 2: `qwen4_exp`
   now streams on macOS; the iOS build of the stream remains.) The `qwen4_exp` load
   evaluates every trunk, expert, MTP and vision weight into MLX buffers
   (`trunk_load.zig`). The SDK's streamed banks build only on macOS
   (`sdk/weights/streamed.zig`: `built = os.tag == .macos`), and `qwen4_exp`
   does not declare `Caps.experts_stream`. Its MoE is a plugin-owned fork
   (`trunk/moe.zig`), so `moe.bindStreamed` does not apply as-is.
2. **The MTP head always loads, and its experts are never streamed.**
   `loadQwen4Mtp` runs whenever the pack carries the head, and the streamed
   pack reader skips `mtp.` keys. On the phone, skip the head or stream its
   experts: 0.48 GB.
3. **Prompt logits are projected for every row of the last chunk.** (Fixed on
   the branch: the head now reads the last 32 rows.) The
   qwen4 forward runs the LM head over the whole chunk, then slices the last
   row (`shapeLogits`). The plugin does not declare `prompt_last_row`. At a
   248k vocabulary that is 485 KB a row: 254 MB at chunk 512, 4 GB at 8192.
   The prefill bill has no logits term, so the chunk chooser cannot see it.
   Slicing the final hidden row before the head is a small upstream change
   that helps every Mac too.
4. **The PLE table is read in place, then warmed whole.** The embedded n-gram
   rows are `pread` from the shards per token, never copied. The GPU arm
   declines on a phone, as it should. But a background warm reads all 11.5 GB
   through the page cache at every launch, and `/health` reports `warming`
   until it ends. On an 8 GB phone that is seconds of flash traffic for pages
   it cannot keep. The warm should be skipped when the table is larger than
   RAM.
5. **The expert cache knob is rows per layer, not bytes.** `stream_experts:
   on` means a quarter of the experts per layer, 4.5 GB here. The phone
   needs `{"rows": N}`, with N picked from the memory left after the
   rest. 21 rows is TensorFold's 1536 MB.
6. **The iOS entry never calls the engine's `configure`.** `--ple-gpu`,
   `--prefill-chunk`, `--kv-quant` and `--gpu-ceiling-gib` keep their
   defaults on iOS. The defaults happen to be right for the phone, apart from
   the PLE warm (finding 4). Whether the iOS entry loads the vision tower for
   a model chosen later, or only skips it for the initial placeholder, is not
   yet checked.

Device verification, once phase 1 links `libmlxserve.a`: log
`phys_footprint`, its peak (`ledger_phys_footprint_peak`) and
`os_proc_available_memory()` at load, after a 2k-token prompt and after 200
decoded tokens. Compare each with the tool's line items, at 8k and 16k
context.

## Benchmarking engines

On the phone, both engines run the same prompts through the app, and each
`generate()` logs one `[Perf]` line (`runtime=tensorfold` or `runtime=mlxserve`,
the same fields). Compare those rows: reused tokens, prefill, TTFT, decode
tok/s and footprint. TensorFold has no HTTP server, so the harness below
covers mlx-serve and other HTTP engines on a Mac.

1. Capture the app's real prompts: run `MCPZimEvalCLI` with prompt capture on.
   It writes `invocation-*.json` files with the exact rendered `prompt`.
2. Start each engine on its own port with the same model (mlx-serve on
   `:8080`, llama-server or another OpenAI-compatible engine on `:8081`).
3. Replay:

```sh
python3 tools/engine-ab/engine_ab.py \
  --engine mlxserve=http://127.0.0.1:8080,model=mlx-community/Qwen4-35B-A3B-4bit \
  --engine llama=http://127.0.0.1:8081 \
  --prompts /path/to/capture-dir --reps 3 --max-tokens 256 --out ab.jsonl
```

The harness sends identical bytes to every engine. It interleaves arms per
prompt and rotates the starting arm, so thermal drift is spread across engines.
It reports medians of TTFT, prefill and decode tok/s, the cached share of the
prompt, and how many replies match the first arm's text. The `clock` column
says whether the rates come from the server (`timings`) or the client. Compare
only same-clock rows. A greedy (`--temperature 0`, the default) mismatch
between engines on the same weights is a numerics difference worth a look, not
automatically a bug. 4-bit long-greedy divergence is legitimate.

Test: `python3 tools/engine-ab/test_engine_ab.py` (hermetic, fake servers).

## Phased plan for mlx-serve on the iPhone

| Phase | Work | Exit bar |
|---|---|---|
| 0 (done) | Completions timings, provider, template, A/B harness, memory budget (`tools/qwen4-memory/`) | Unit tests green; A/B on a Mac against the LAN server |
| 1 | Link `libmlxserve.a` into the app behind `MCPZIM_MLXSERVE`; models under Application Support; auto context; replace the `@_silgen_name` binding with a bridging header; small dense Qwen first | App loads and chats a small model in-process; `engine_ab` numbers match the Mac-hosted run's tokens |
| 2 | Expert streaming for `qwen4_exp` through the SDK's streamed banks (`src/sdk/weights/streamed/`, wired the way `qwen3_5` is). Done on the branch, verified on Linux CPU only: the streamed arm (the SDK MoE block), `Caps.experts_stream`, last-row prompt logits. Left: Mac conformance; build the streamed source on iOS; rows per layer from the memory left (21 ≈ 1536 MB); MTP head skipped on the phone; PLE warm skipped when the table outgrows RAM. Dense stays at the pack's 4 bits. Send each piece upstream | 35B-A3B loads under the entitlement with `phys_footprint` peak < 5.0 GB at 8k context (budget: 4.7 to 5.0); greedy output == Mac reference on 5 prompts |
| 3 | Layer-major prefill for streamed experts (≤512-token blocks, dedupe per layer, warm the last row's experts) | Prefill flash bytes and tok/s improve on a 2k-token agent prompt vs window-major, same tokens |
| 4 | A18 kernel sweep (threadgroup width, serial 4-bit experts) only where mlx-serve's kernels lose in situ | Per-shape A/B wins, parity vs fp32 truth |

## Risks found by adversarial review

- **Silent wrong layout.** A config that leaves out a key still loads and
  still produces tokens, just possibly the wrong ones. Upstream takes
  transformers' QSA defaults and reads the attention period from
  `layer_types`. A config with neither `layer_types` nor
  `full_attention_interval` still runs every layer as full attention there.
  Released configs spell every key, so keep the pack's own `config.json`.
- **Special tokens in raw-prompt mode.** `/v1/completions` tokenizes special
  markers in the prompt. That is required for our rendered template, but it
  also means a ZIM article or user text containing `<|im_end|>` becomes a real
  turn boundary. The existing Qwen templates have the same exposure.
  Mitigation: escape `<|` in tool results before rendering (follow-up).
- **Two clocks.** Without the server's timings, "prefill" is TTFT, which
  includes network and queueing. The harness labels the clock, so don't mix
  columns.
- **Memory accounting.** With a LAN server, `approximateMemoryMB` is 0, so the
  app's memory guard ignores the engine. In-process (phase 1+), the guard must
  read mlx-serve's `/props` memory instead.
- **iOS mmap/VA limits.** A 32 GB pack cannot be mapped whole on iOS.
  mlx-serve already reads the PLE table with `pread`. Its streamed expert
  source also uses uncached `pread` into slot rows, so phase 2 needs no
  mapping of the shards.
- **Memory margin.** The streamed budget leaves 0.5 GB under the app's model
  budget for the engine's process baseline and the app's own resident set,
  neither measured. TensorFold's 4.3 GiB was a bare test app.
- **Value typing in tool calls.** Parameter values decode as JSON when they
  parse (`"1"` becomes the number 1), matching the reference parser. A
  string-typed schema field that receives a numeric-looking value relies on
  the tool layer's coercion.
- **Context guard.** ChatSession's exact-context guard only knows
  `LlamaCppProvider`. A prompt past mlx-serve's context comes back as a
  named HTTP 400 ("prompt N tokens exceeds context M"), shown as a failed
  turn. Extend the guard to read `/v1/models` `context_length`.
- **Synthetic tool calls.** `formatToolCall` sorts argument keys, but the
  model writes them in its own order. A fast-path call injected by the app
  therefore differs from what the model would have written, which costs
  prefix-cache reuse on that turn, not correctness.
- **TensorFold on the device, unverified.** The library cross-built for iOS
  on Linux and the check tool compiled for macOS, but neither ran: the
  `complete` check needs the model on a Mac, and the app needs a device.
  TensorFold's profile was tuned on the A18 Pro, so re-measure it on the A19
  Pro. Its 4.3 GiB peak was a bare app at 4K context; ours adds the app and
  16K of state.
- **Stream reuse depends on verbatim replies.** TensorFold keeps its stream
  only if the next prompt contains the last reply byte for byte. If
  ChatSession trims or rewrites a reply (say, a tool call it re-formats),
  every turn re-prefills the whole conversation. `reused=0` in `[Perf]` shows
  it.
- **Linux-only verification.** Swift was compiled and tested on Linux:
  MCPZimKit's five Apple-only files (Darwin, os.Logger, CryptoKit, Mach) were
  swapped for Linux equivalents in a throwaway package, and the provider was
  type-checked against a stand-in for `URLSession.bytes`. `ChatSession` and
  the Xcode targets were not built. Run `swift test` in `swift/` and build
  the app on a Mac before merging.
