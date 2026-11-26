# MCPZim patches on vendored mlx-swift-lm

Upstream: https://github.com/ml-explore/mlx-swift-lm tag **3.33.0** (released
2026-11-17), vendored 2026-11-26. Copied with

```sh
rsync -a --exclude .git --exclude .build --exclude .swiftpm \
  --exclude AGENTS.md --exclude CLAUDE.md <checkout-of-3.33.0>/ ios/LocalPackages/mlx-swift-lm/
```

`AGENTS.md` / `CLAUDE.md` are upstream's own coding-agent instructions; they
are left out so they don't get picked up as instructions for this repo.

## Carried patches (diff against pristine 3.33.0: `MCPZIM_PATCHES.patch`)

| File | Why it is still needed |
|---|---|
| `Libraries/MLXLMCommon/Tokenizer.swift` — `NaiveStreamingDetokenizer.maxSegmentTokens = 32` | Every `next()` re-decodes the whole current segment, and upstream only starts a new segment at a newline, so decode cost is quadratic in paragraph length. `Gemma4Provider.generate()` drives this detokenizer once per generated token. Rolling the segment forward (keeping one token of context — the same thing upstream does at a newline) bounds the window. Still unfixed upstream in 3.33.0. |
| `Tests/MLXLMTests/MCPZimBoundedDetokenizerTests.swift` | Test for the patch above (upstream now ships its own `StreamingDetokenizerTests.swift`, so ours uses a separate name). Verified 2026-11-26 with `swift test --filter 'MCPZimBoundedDetokenizerTests\|StreamingDetokenizerTests'`: 14/14 pass with the patch; on pristine 3.33.0 ours fails (largest decode window 200 tokens vs bound 33). |

## Patches dropped in the 3.31.3 → 3.33.0 upgrade

The previous fork (3.31.3 + local patches) is recorded in
`MCPZIM_PATCHES-3.31.3.patch`.

| Old patch | Decision | Evidence |
|---|---|---|
| Gemma4Text quantized-KV attention + quantized donor tuple for KV-shared layers + no `k_proj`/`v_proj`/`k_norm` on KV-shared layers | Dropped — upstream | #237 (`Gemma4SharedKVState.regular/.quantized`, `updateQuantized` → `quantizedScaledDotProductAttention`; shared layers receive the donor's full-history quantized tuple, no FP16 dequant) and #342 (KV-shared layers own no k_proj/v_proj/k_norm **and `sanitize` drops those tensors from PTQ checkpoints**). Our fork lacked the sanitize half, so `mlx-community/gemma-4-e2b-it-4bit` failed to load at all on the old fork (`incompatibleItems … layers.15.self_attn.k_proj`). |
| KVCache: restore `groupSize`/`bits` from `metaState`; validate on load | Dropped — upstream | #453/#475: `QuantizedKVCache.restore` builds the cache from `metaState[2]`/`[3]`, `groupSize`/`bits` are `private(set) var`, metadata validated (fail closed). |
| KVCache: `initQuant(… dtype: values.dtype)` for values | Dropped — parity | Upstream (and Python mlx-lm) use `keys.dtype`; only differs if K and V dtypes differ, which no supported model does. |
| CacheList.trim returns the smallest child trim | Dropped — upstream | #622: `trimPromptCache` clamps the count to the smallest leaf offset and checks `canTrimPromptCache` first, so children trim equally. |
| Load.swift `WeightLoadingError` instead of force-unwrapped enumerator | Dropped — upstream | Weight discovery rewritten (#562 `topLevelSafetensorURLs`): `contentsOfDirectory` with `try?`, no force unwrap. |
| Qwen35 text: rewrite `model.language_model.*` keys | Dropped — upstream | #679 `Qwen35CheckpointPolicy.prepareTarget(layout: .text)` excludes vision namespaces and maps `model.language_model` → `model`. |
| Qwen35MoE: append `.weight` to expert keys | Dropped — **our patch was wrong** | The raw HF checkpoint (`Qwen/Qwen3.5-35B-A3B` `model.safetensors.index.json`) stores `…mlp.experts.gate_up_proj` / `…experts.down_proj` with **no** `.weight` suffix; upstream matches. Our 2026-08-03 "fix" made the rewrite no-op on real checkpoints. |
| SmolLM3: invert NoPE condition | Dropped — **our patch was wrong** | `HuggingFaceTB/SmolLM3-3B` config: `no_rope_layers` is `[1,1,1,0,…]` with `no_rope_layer_interval: 4` — 1 = use RoPE, 0 = NoPE (every 4th layer). Upstream's `useRope == 0 → NoPE` is correct. |
| OpenELM untied `lm_head` sized `modelDim` | Dropped — dead path | Every published OpenELM checkpoint sets `share_input_output_layers: true`, so the untied head is never built; upstream mirrors Python mlx-lm. Not a model we ship. |
| Gemma3Text bounds-checked cache indexing | Dropped — not reachable | `newCache` always returns one cache per layer; no app path hands Gemma 3 a short cache array (MLX Gemma 3 is eval-only). |
| Evaluate `collect` in-place append; WiredMemoryUtils encode-once; LoraTrain token cache; GLM4MoELite score cast; NanoChat fused RMSNorm; FalconH1 mask arg; VLM MediaProcessing CIContext cache / Idefics3 / Paligemma hidden states | Dropped — unused or superseded | Not on any app path (the app never uses `throttle`/`collect`, wired-memory tickets, Swift LoRA training, VLM factories, or those model families). GLM4MoELite now uses the shared `weightedExpertSum`; FalconH1 mask call and MediaProcessing CIContext handling were rewritten upstream (#226, #268). |
| `Package.resolved` inside the vendored package | Dropped | Ignored when consumed as a dependency; the app's resolution lives in `MCPZimChat.xcodeproj/…/Package.resolved`. |
