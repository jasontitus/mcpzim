# Bonsai 2.5 27B vs current Bonsai 27B — Mac llama.cpp grid (2026-11-25)

Engine: PrismML llama.cpp `prism-b12220-41c86f7` (same build for every leg).
Server flags mirror the app's Bonsai provider: `-c 32768 -fa on -ctk q4_0 -ctv q4_0
--jinja --chat-template-kwargs '{"enable_thinking":false}' --temp 0.7 --top-p 0.8
--top-k 20 --min-p 0 --presence-penalty 1.5`. 16 scenarios × 2 seeds (42, 7),
legs in ABBA order (A B C / C B A). Script + raw scorecards: `bonsai25_grid/`.

| model | file | size | pass s42 | pass s7 | total | decode tok/s (median) | grid wall s (avg) |
|---|---|---|---|---|---|---|---|
| **Ternary Bonsai 2.5 27B** | `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` | 7.25 GB | 13/16 | 14/16 | **27/32** | 19.1 | 328 |
| Ternary Bonsai 27B (v1, current Mac) | `Ternary-Bonsai-27B-PQ2_0.gguf` | 7.17 GB | 12/16 | 12/16 | 24/32 | 19.1 | 292 |
| Bonsai 27B 1-bit (v1, current phone) | `Bonsai-27B-Q1_0.gguf` | 3.80 GB | 13/16 | 12/16 | 25/32 | 25.2 | 228 |

`sky_is_blue_chain` and `crispr_chain` fail for every model: turn 1 expects a fresh
tool call and every model answers from already-fetched context (harness strictness).
Excluding them: 2.5 = 27/28, v1 ternary = 24/28, v1 1-bit = 25/28.

Qualitative (diagnostic reruns, seed 42):
- sky_is_blue turn 0: v1 ternary answers ungrounded (no tool); 2.5 does search → article_overview.
- wwi_vs_wwii turn 1: v1 ternary answers with no tool and states "WWI ≈ 100 million
  casualties" (hallucination); 2.5 fetches the Casualties section → ~17 M (correct).
- 2.5 makes more tool calls / longer answers → ~12% more wall time at identical decode speed.

Compatibility notes:
- This engine REJECTS the app's pinned `Ternary-Bonsai-27B-Q2_0.gguf` (legacy Prism
  type id 42); Prism republished the same weights as `Ternary-Bonsai-27B-PQ2_0.gguf`
  (sha256 e4781999…). `Bonsai-27B-Q1_0.gguf` still loads and works.
- Bonsai 2.5 needs the Hadamard activation runtime; the app's current pin (62061f9 /
  prism-b9591) predates it. No 1-bit 2.5 exists; smallest is PTQ1_0 at 5.99 GB, which is
  over the iPhone 6144 MB per-process budget, so 2.5 is a Mac-only option.
