# MLX stack upgrade 2026-11 — before/after evidence

mlx-swift-lm 3.31.3(+local fork) → **3.33.0**, mlx-swift 0.31.3 → **0.33.0**,
swift-transformers 1.3.0 → **1.4.0**, swift-huggingface 0.9.0 → **1.0.1**,
swift-syntax 600.0.1 → 603.0.2, swift-jinja 2.3.5 → 3.2.1, yyjson 0.12.0 → 0.13.0.
Patch triage: `ios/LocalPackages/mlx-swift-lm/MCPZIM_PATCHES.md`.

## Layout

| Path | What |
|---|---|
| `baseline/`, `after/` | `kokoro/` renders (`sN.wav`, raw `sN.wav.f32`, bench logs) and `llm/` (Debug) / `llm-Release/` smoke logs + JSON |
| `logs/` | xcodebuild logs (`baseline-*`, `after-*`) and test logs |
| `run-kokoro.sh <phase>` | 3 fixed sentences through `MCPZimTTSBenchCLI --output` (app `KokoroTTSService`, MLXRandom seed 42) |
| `run-llm-smoke.sh <phase>` | `MCPZimEvalCLI --mlx-smoke` (greedy, fixed prompts, app `Gemma4Provider` path) with FP16 KV and with `--quant-kv` (iPhone `.balanced` profile). `CONFIG=Release` for throughput numbers |
| `compare_kokoro.py A B` | duration / RMS / peak / max-diff / correlation / log-spectral distance |
| `compare_llm.py A B` | per-case identical-or-first-divergence + tok/s |
| `python_reference.py` | replays the smoke's exact prompts through Python mlx-lm (greedy) as an independent reference |

Kokoro assets are not in the repo: point `MCPZIM_KOKORO_MODEL_DIR` at a dir
holding `kokoro-v1_0.safetensors` + `voices.npz` (URLs in
`ios/MCPZimChat/Voice/KokoroAssets.swift`). Build the TTS bench in its own
derived-data dir (`-derivedDataPath ios/build/tts-dd -clonedSourcePackagesDirPath
ios/build/SourcePackages`): in the shared `ios/build` products dir, once the
Mac app has been built, `canImport(FluidAudio)` turns true for
`TTSService.swift` and the bench (which doesn't compile the Supertonic sources)
fails to build. The Python reference needs a venv with `mlx-lm`
(`uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx-lm`).

## Results (M1 Ultra, 2026-11-26; GPU shared with another MLX process — use the interleaved A/B, not single runs)

**Builds**: MCPZimChat (generic/platform=iOS), MCPZimChatMac, MCPZimEvalCLI (Debug + Release),
MCPZimTTSBenchCLI, MCPZimChatMacTests — all `BUILD SUCCEEDED` (`logs/after-*`).

**Mac tests**: 103 executed / 25 skipped / 0 failures, identical to baseline
(skips: 20 ConversationalEval need `ZIMBLE_TEST_STREETZIM`; 2 Siri + 2 ZimfoIntent need
window focus / a streetzim; 1 opt-in Core ML Supertonic). `GemmaToolEmissionTests` excluded
in both runs: in the sandboxed test host HubClient never sees `~/.cache` and sits at
"download 0%" (waitsForConnectivity, 1 h timeout).

**LLM (greedy smoke)**
- Gemma 4 E2B 4-bit: did **not load** on the old fork (`incompatibleItems … layers.15.self_attn.k_proj`);
  loads and generates on 3.33.0 in FP16 and quantized-KV mode; Swift and Python mlx-lm get identical
  token IDs, and the remaining greedy divergences are exact-tie flips (e.g. "The"/"Please" both 15.562).
- Qwen 3.5 4B 4-bit: 3/7 outputs byte-identical; the rest diverge mid-answer (upstream GDN numerics:
  #633 L2-norm eps fix, #572/#573 fused projections). Against Python mlx-lm both stacks match on 4/6
  single-prompt cases → flips at near-tie logits, not a regression.
- Interleaved Release A/B (`ab/`, 3 rounds × 6 cases): Qwen 3.5 decode median
  FP16 20.3 → 32.8 tok/s, quantized-KV profile 20.0 → 34.2 tok/s; prefill unchanged (~0.25 s).
- Quantized-KV multi-turn reuse: crashed on 3.33 in Debug ("Attention cache offsets diverged before
  storage adoption") until `Gemma4Provider` stopped letting `TokenIterator` quantize a private copy
  of the cache; now every turn publishes `QuantizedKVCache/RotatingKVCache` with aligned offsets and
  the next turn reuses it (Gemma 88/105, Qwen 135/156 prompt tokens).
- swift-transformers 1.4.0 decode round-trips (spaces before punctuation, JSON, Unicode) lossless on both models.

**Kokoro** (`compare_kokoro.py baseline/kokoro after/kokoro`): same duration and RMS for all three
sentences, waveform correlation 0.9997–0.9999, log-spectral distance 0.32–0.51 dB (not bit-identical —
new MLX kernels; renders are bit-deterministic within one stack). Warm synthesis 2.32/1.59/1.33 s →
1.54/1.28/1.10 s; peak memory unchanged (±3%).
