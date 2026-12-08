# Qwen4-35B-A3B on device: engines, switching, benchmarking

Status: provider, template, stream parser and A/B harness landed; the
in-process mlx-serve iPhone build is a phased plan (below). MCPZimKit and its
872 tests (the new template and stream tests included) pass under Swift 6.4.3
on Linux; the provider type-checks there with and without `MCPZIM_MLXSERVE`.
The app target itself still needs a Mac build.

## What TensorFold learned running Qwen4 on an 8 GB iPhone

TensorFold's phone preview runs `RadixArk/Qwen4-35B-A3B-NVFP4` (46.9 GB on
disk) on an iPhone 16 Pro Max in about 4.3 GiB peak, at roughly 6 tok/s for
short answers and 4.2 to 5.8 tok/s in long spoken chats. These are the measured
points that carry over to any engine:

| Learning | Why it matters | Where it lands for us |
|---|---|---|
| Routed experts are **streamed from flash** through a bounded LRU cache (1536 MB), with read-ahead of at most 2 predicted next-layer experts | 256 experts x 40 layers cannot be resident; a phone has ~5 GB usable | mlx-serve already streams experts for other MoE plugins (`src/sdk/weights/streamed/`, opted into with `Streamed.forLoad`, `moe.bindStreamed` and `Caps.experts_stream`, as `qwen3_5` does). `qwen4_exp` does not yet: Phase 2 |
| Dense/shared matrices stay **resident at 8-bit** | Shared weights are touched every token; flash reads would dominate | 8-bit dense mirror of the pack, or a mixed pack (4-bit experts, 8-bit dense) |
| **Layer-major prefill** in blocks of ≤512 tokens: each layer runs over the whole prompt so its experts are fetched once, deduplicated | 163-token prompt: 11.9 vs 6.7 tok/s, 8.3 vs 24.1 GB of flash reads | The single largest win for a tool-heavy agent like ours (long system prompt + tool results). Phase 3 |
| Warm the experts the last prompt token routed to | The first reply token finds its experts in memory | Phase 3, same pass |
| **Prime the system prompt** right after load | Our system prompt + tool schema is ~2-3k tokens; at phone prefill rates that is minutes | mlx-serve's prefix cache (+ SSD tier) does this once and keeps it across launches; the app sends the system turn at load |
| `com.apple.developer.kernel.increased-memory-limit`; expert cache = available − 2.9 GB | Without it the app is jetsam-killed | Our signed builds need the entitlement on the App ID (see `docs/SIGNED_APP_BUILDS.md`; do not change team or bundle id) |
| A18 Pro kernels: 32-thread threadgroups for 4/8-bit expert GEMVs, serial per-column 4-bit experts, split expert execution, keep the GPU warm | Phone GPUs are occupancy-starved at decode width | Measure mlx-serve's `moe_affine4` / `gatherQmv` on A18 first; port only what loses |
| Greedy reference check after every change | Phone kernels drift silently | `engine_ab.py --temperature 0` reports "same text as" the reference arm |
| Context 4096 | Memory and prefill time, not the model | Too small for us: our tools prompt alone is ~6k tokens. The provider starts mlx-serve with ctx 0 (auto: the largest context whose KV fits) |

TensorFold's C API (`tf_qwen4_chat`) takes user text only and keeps its own
chat template, so it cannot run our tool loop. It is a decode-speed reference,
not a drop-in engine for MCPZim.

## Engine architecture in MCPZim

```
ChatSession ── ModelProvider ──┬─ LlamaCppProvider / MLX providers (existing)
                               └─ MLXServeProvider ── HTTP /v1/completions ── mlx-serve
                                        │                                  (Mac on LAN today,
                                        │                                   in-process on iPhone: phase 1)
                                        └─ Qwen4Template (MCPZimKit) renders the prompt + parses tool calls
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
- **Engine switch** = pick "Qwen4 35B-A3B (mlx-serve)" in the model picker.
  It never becomes the default model.
- The in-process server compiles only with `MCPZIM_MLXSERVE` defined and
  `libmlxserve.a` linked (`mlxserve_start` from mlx-serve's `src/ios_lib.zig`).
  Without it the provider talks to whatever `mlxServeBaseURL` points at.

New Swift files are not in `ios/MCPZimChat.xcodeproj` until someone runs
`xcodegen generate` in `ios/` on a Mac. Then check the Mac target's team is
still `A6G8H8NGAM`.

## mlx-serve changes (branch `claude/vibrant-brown-syo1wt`)

The branch is merged with upstream `ddalcu/mlx-serve` main. Upstream already
serves `qwen4`, `qwen4_moe` and their `_text` spellings on the `qwen4_exp`
plugin (`src/plugins/qwen4_exp/config.zig`). Its parse takes transformers' QSA
defaults (MoE: 4 heads, hd 256, budget 2048, ratio 4), reads the attention
period from `layer_types`, and refuses a multi-head indexer key by name. The
branch adds only what upstream lacks:

- A Qwen4 or Qwen4-MoE config that omits both `layer_types` and
  `full_attention_interval` takes the reference's period of 4. Before this,
  every layer ran as full attention. Qwen4-MoE also takes the reference
  class's 512 n-gram parts when `split_ngram_parts` is omitted (upstream
  defaulted to 128). Both the plugin parse and the engine's own parse apply
  the defaults, and a test pins the two parses equal. Released packs are
  unaffected: `Qwen/Qwen4-35B-A3B` and its MLX conversions spell every key,
  and their values are not the class defaults (`split_ngram_parts` 128,
  `indexer_head_dim` 128). Only a trimmed or hand-written config reaches
  these defaults, and it now parses as transformers would parse it.
- Streamed `/v1/completions` carries the server `timings` object, as chat
  completions does: on the usage chunk when `include_usage` is set, else on
  the finish chunk. Before this, raw-prompt benchmarks had to fall back to
  client clocks.

## Benchmarking engines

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
| 0 (done) | Qwen4 layout defaults, completions timings, provider, template, A/B harness | Unit tests green; A/B on a Mac against the LAN server |
| 1 | Link `libmlxserve.a` into the app behind `MCPZIM_MLXSERVE`; models under Application Support; auto context; replace the `@_silgen_name` binding with a bridging header; small dense Qwen first | App loads and chats a small model in-process; `engine_ab` numbers match the Mac-hosted run's tokens |
| 2 | Expert streaming for `qwen4_exp` through the SDK's streamed banks (`src/sdk/weights/streamed/`, wired the way `qwen3_5` is; its trunk is a plugin-owned copy, so the bind goes in `trunk_load.zig`; LRU byte cap = available − 2.9 GB; forecast 2); dense at 8-bit | 35B-A3B loads under the entitlement with peak < 4.5 GiB; greedy output == Mac reference on 5 prompts |
| 3 | Layer-major prefill for streamed experts (≤512-token blocks, dedupe per layer, warm the last row's experts) | Prefill flash bytes and tok/s improve on a 2k-token agent prompt vs window-major, same tokens |
| 4 | A18 kernel sweep (threadgroup width, serial 4-bit experts) only where mlx-serve's kernels lose in situ | Per-shape A/B wins, parity vs fp32 truth |

## Risks found by adversarial review

- **Silent wrong layout.** A config that leaves out a key still loads and
  still produces tokens, just possibly the wrong ones. Without the QSA
  defaults, attention ran dense past 2048 tokens (upstream fixed this);
  without the period of 4, every layer ran as full attention (fixed on the
  branch). Released configs spell every key, and their values differ from
  the class defaults, so a trimmed config can still be wrong. Keep the
  pack's own `config.json`.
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
- **iOS mmap/VA limits.** A 47 GB pack cannot be mapped whole on iOS. Expert
  streaming has to use pread into a bounded arena (TensorFold does this), not
  mmap.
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
- **Linux-only verification.** Swift was compiled and tested on Linux:
  MCPZimKit's five Apple-only files (Darwin, os.Logger, CryptoKit, Mach) were
  swapped for Linux equivalents in a throwaway package, and the provider was
  type-checked against a stand-in for `URLSession.bytes`. `ChatSession` and
  the Xcode targets were not built. Run `swift test` in `swift/` and build
  the app on a Mac before merging.
