#!/usr/bin/env python3
"""Memory budget for mlx-serve serving Qwen4-35B-A3B (an MLX affine pack) on an iPhone.

Sizes every component of the pack from its config.json (the tensor shapes of transformers'
Qwen4MoE), then adds what mlx-serve holds at run time: KV and QSA state, the GDN state, the
prefill transient, the MLX buffer cache and the prefix cache. Two arms:

  upstream  mlx-serve as it is: every trunk, expert and MTP weight copied into MLX buffers.
  streamed  the phase-2 plan: routed experts streamed through `rows` slots per layer, dense
            weights resident, MTP head and vision tower not loaded.

The engine's per-token and prefill figures follow mlx-serve's own arithmetic (named per line);
`ENGINE_PREFILL_RESERVE` was printed by that arithmetic for this config (see README.md).
Stdlib only: runs under pypy3 or python3.

  pypy3 qwen4_budget.py qwen4-35b-a3b-4bit.config.json --rows 21 --ctx 8192
"""
import argparse
import json
import math
import sys

MiB = 1 << 20
GiB = 1 << 30

# iOS facts the budget is held to.
IOS_PROCESS_CAP = 6144 * MiB       # with com.apple.developer.kernel.increased-memory-limit, any RAM size
APP_MODEL_BUDGET = 5_500_000_000   # mcpzim ModelCatalog.modelFitsDevice on an 8 GB+ phone
TENSORFOLD_PEAK = 4.3 * GiB        # TensorFold measured peak, iPhone 16 Pro Max, 1536 MB expert cache

# mlx-serve's iOS entry (src/ios_lib.zig): MLX buffer cache limit and the RAM prefix cache.
IOS_MLX_CACHE_LIMIT = 384 * MiB
IOS_PREFIX_CACHE = 256 * MiB

# mlx-serve's prefill reserve for this config, bf16 KV, non-NAX GPU (A18):
# bills.prefillTransientReserveAtKv(cfg, 16, chunk, kv) at kv = 4096 and kv = 32768.
# It already carries the 512 MiB runtime floor and the 5/4 margin. Linear in kv between them.
ENGINE_PREFILL_RESERVE = {
    512: (1_006_735_360, 1_182_896_128),
    1024: (1_342_279_680, 1_694_601_216),
    2048: (2_084_147_200, 2_788_790_272),
    4096: (3_426_324_480, 4_030_304_256),
    8192: (6_513_332_224, 6_513_332_224),
}
STREAM_ROUTE_IDS = 48  # mlx_pack.zig: staging rows per expert geometry beside the slots


def _q(rows, cols, group, bits):
    """Bytes of an MLX affine [rows, cols] weight: packed codes + bf16 scales and biases."""
    if cols % group:
        return rows * cols * 2
    n = rows * cols
    return n * bits // 8 + 4 * (n // group)


def _is_prime(n):
    if n < 2 or n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def _nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def pack_components(cfg, bits=None):
    """Bytes per component of the pack. `bits` re-sizes every quantized weight at another width."""
    t, v = cfg["text_config"], cfg["vision_config"]
    group = cfg["quantization"]["group_size"]
    width = bits or cfg["quantization"]["bits"]

    def q(r, c):
        return _q(r, c, group, width)

    def dense(*shape, b=2):
        return math.prod(shape) * b

    H, L = t["hidden_size"], t["num_hidden_layers"]
    hc = t["hc_count"] * H
    E, I, SI = t["num_experts"], t["moe_intermediate_size"], t["shared_expert_intermediate_size"]
    nh, hd, kvh = t["num_attention_heads"], t["head_dim"], t["num_key_value_heads"]
    kd = t["linear_num_key_heads"] * t["linear_key_head_dim"]
    vd = t["linear_num_value_heads"] * t["linear_value_head_dim"]
    nvh = t["linear_num_value_heads"]
    full = {i for i, x in enumerate(t["layer_types"]) if x == "full_attention"}

    expert = q(2 * I, H) + q(H, I)
    moe_rest = q(E, H) + 2 * q(SI, H) + q(H, SI) + q(1, H)

    def residual(combine=True):
        return dense(hc) + q(t["hc_lowrank"], hc) + q(hc, t["hc_lowrank"]) + (q(t["hc_count"], hc) if combine else 0)

    ix = (t["indexer_n_heads"] + t["indexer_kv_heads"]) * t["indexer_head_dim"]
    attention = (q(nh * hd * 2, H) + 2 * q(kvh * hd, H) + q(H, nh * hd) + 2 * dense(hd)
                 + q(ix, H) + 2 * dense(t["indexer_head_dim"]))
    conv = 2 * kd + vd
    gdn = (q(conv, H) + q(vd, H) + 2 * q(nvh, H) + dense(conv, t["linear_conv_kernel_dim"])
           + 2 * dense(nvh, b=4) + dense(t["linear_value_head_dim"]) + q(H, vd))

    heads = (t["ngram_size"] - 1) * t["heads_per_ngram"]
    ple_dim = t["ple_embed_dim"]
    ple_bytes = 0
    for idx, _layer in enumerate(t["ple_layer_ids"]):
        rows = sum(_nth_prime_after(t["ngram_vocab_size_base"] - 1, idx * heads + h + 1) for h in range(heads))
        d = t["make_ngram_vocab_size_divisible_by"]
        ple_bytes += _q(-(-rows // d) * d, ple_dim // heads, group, cfg["quantization"]["bits"])
    ple_proj = len(t["ple_layer_ids"]) * (q(hc, ple_dim) + q(H, ple_dim) + 3 * dense(hc) + dense(hc, t["ple_conv_kernel_size"]))

    trunk = sum((attention if i in full else gdn) + moe_rest + 2 * residual() + 2 * dense(H) for i in range(L))
    n_mtp = t.get("mtp_num_hidden_layers", 0)

    D, F = v["hidden_size"], v["intermediate_size"]
    block = 4 * D * D + 2 * D * F  # qkv + proj + fc1 + fc2 weights
    merge = 4 * D
    vision = (v["depth"] * (q(3 * D, D) + q(D, D) + q(F, D) + q(D, F) + dense(3 * D + 3 * D + F))
              + 2 * dense(merge) + q(merge, merge) + q(v["out_hidden_size"], merge) + dense(merge + v["out_hidden_size"])
              + dense(D, v["in_channels"] * v["temporal_patch_size"] * v["patch_size"] ** 2) + dense(D)
              + dense(v["num_position_embeddings"], D))
    del block

    return {
        "expert_bytes": expert,
        "routed_experts": L * E * expert,
        "ple_table": ple_bytes,
        "embed_tokens": q(t["vocab_size"], H),
        "lm_head": 0 if t.get("tie_word_embeddings") else q(t["vocab_size"], H),
        "trunk_dense": trunk + ple_proj + residual(False) + dense(H),
        "mtp_experts": n_mtp * E * expert,
        "mtp_dense": n_mtp * (attention + moe_rest + 2 * residual() + q(H, 2 * H) + 4 * dense(H)),
        "vision": vision,
    }


def pack_total(c):
    return sum(v for k, v in c.items() if k != "expert_bytes")


def engine_state(cfg):
    """mlx-serve's per-slot terms for this config (bf16 KV, non-NAX GPU)."""
    t = cfg["text_config"]
    attn = sum(1 for x in t["layer_types"] if x == "full_attention")
    linear = t["num_hidden_layers"] - attn
    ratio = max(t["indexer_compress_ratio"], 1)
    ihd = t["indexer_head_dim"]
    conv = 2 * t["linear_num_key_heads"] * t["linear_key_head_dim"] + t["linear_num_value_heads"] * t["linear_value_head_dim"]
    return {
        # ModelConfig.kvBytesPerToken: K and V, bf16, attention layers only.
        "kv_per_token": attn * t["num_key_value_heads"] * t["head_dim"] * 2 * 2,
        # bills.statePerTokenBilled: QSA key history (one copy) + f32 score bank (no fused NAX sheet).
        "qsa_per_token": attn * ihd * 2 // ratio + attn * ihd * 4 // ratio,
        # ModelConfig.qsaRingBytes: QSA_RING_ROWS (32) raw indexer keys per attention layer.
        "qsa_ring": attn * 32 * ihd * 2,
        # ModelConfig.ssmCheckpointBytes: f32 GDN state + bf16 conv window per linear layer.
        "gdn_state": linear * (t["linear_num_value_heads"] * t["linear_value_head_dim"] * t["linear_key_head_dim"] * 4
                               + (t["linear_conv_kernel_dim"] - 1) * conv * 2),
    }


def load_requirement(weights):
    """mlx-serve preflight.loadRequirementBytes: what a load must find free."""
    return weights + min(weights // 8, 6 * GiB) + GiB


def prefill_reserve(chunk, ctx):
    lo, hi = ENGINE_PREFILL_RESERVE[chunk]
    f = min(max((ctx - 4096) / (32768 - 4096), 0.0), 1.0)
    return int(lo + (hi - lo) * f)


def budget(cfg, arm, ctx=8192, rows=21, chunk=512, dense_bits=None, mtp=None, vision=False, last_row_logits=False):
    """Line items (name, bytes, note) and the peaks. `mtp` defaults to loaded upstream, skipped streamed."""
    c = pack_components(cfg)
    d = pack_components(cfg, dense_bits) if dense_bits else c
    s = engine_state(cfg)
    t = cfg["text_config"]
    mtp = (arm == "upstream") if mtp is None else mtp
    items = [
        ("dense trunk (attn, GDN, shared expert, router, hc, PLE projections)", d["trunk_dense"], "copied"),
        ("embed_tokens", d["embed_tokens"], "copied"),
        ("lm_head", d["lm_head"], "copied"),
    ]
    if arm == "upstream":
        items.append(("routed experts, all of them", c["routed_experts"], "copied"))
    else:
        slots = rows * t["num_hidden_layers"] * c["expert_bytes"]
        items.append((f"expert slots: {rows} rows x {t['num_hidden_layers']} layers", slots, "streamed"))
        items.append((f"expert staging: {STREAM_ROUTE_IDS} route ids", STREAM_ROUTE_IDS * c["expert_bytes"], "streamed"))
    if mtp:
        items.append(("MTP head dense", d["mtp_dense"], "copied"))
        items.append(("MTP head experts (not streamed: routedOf skips mtp.)", c["mtp_experts"], "copied"))
    if vision:
        items.append(("vision tower", c["vision"], "copied"))
    weights = sum(b for _, b, _ in items)
    items.append(("PLE n-gram table (pread from the shards, page cache)", 0, f"{c['ple_table'] / 1e9:.2f} GB on flash"))
    state = ctx * (s["kv_per_token"] + s["qsa_per_token"]) + s["qsa_ring"] + s["gdn_state"]
    items.append((f"KV + QSA state at {ctx} tokens, GDN state", state, "1 slot"))
    items.append(("prefix cache (RAM tier, iOS entry)", IOS_PREFIX_CACHE, "upper bound"))
    steady = weights + state + IOS_PREFIX_CACHE
    reserve = prefill_reserve(chunk, ctx)
    logits = 0 if last_row_logits else min(chunk, ctx) * t["vocab_size"] * 2
    return {
        "items": items,
        "weights": weights,
        "load_requirement": load_requirement(weights),
        "decode_peak": steady + IOS_MLX_CACHE_LIMIT,
        "prefill_peak": steady + max(reserve + logits, IOS_MLX_CACHE_LIMIT),
        "prefill_reserve": reserve,
        "unbilled_logits": logits,
    }


def verdict(b):
    if b["load_requirement"] > IOS_PROCESS_CAP:
        return "refused at load: preflight needs {:.1f} GB, the process cap is {:.1f} GB".format(
            b["load_requirement"] / 1e9, IOS_PROCESS_CAP / 1e9)
    if b["prefill_peak"] > IOS_PROCESS_CAP:
        return "jetsam risk: the prefill peak passes the process cap"
    if b["prefill_peak"] > APP_MODEL_BUDGET:
        return "fits the process cap, over the app's 5.5 GB model budget"
    return "fits"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--arm", choices=["upstream", "streamed"], default="streamed")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--rows", type=int, default=21, help="expert slot rows per layer (streamed arm)")
    ap.add_argument("--chunk", type=int, default=512, choices=sorted(ENGINE_PREFILL_RESERVE))
    ap.add_argument("--dense-bits", type=int, choices=[4, 8], help="re-size dense weights at this width")
    ap.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--last-row-logits", action="store_true", help="the prompt forward projects only its last row")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    c = pack_components(cfg)
    print(f"pack: {pack_total(c) / 1e9:.3f} GB modelled (experts {c['routed_experts'] / 1e9:.2f}, "
          f"PLE table {c['ple_table'] / 1e9:.2f}, dense {(c['trunk_dense'] + c['embed_tokens'] + c['lm_head']) / 1e9:.2f}, "
          f"MTP {(c['mtp_dense'] + c['mtp_experts']) / 1e9:.2f}, vision {c['vision'] / 1e9:.2f})")
    b = budget(cfg, a.arm, a.ctx, a.rows, a.chunk, a.dense_bits, a.mtp, a.vision, a.last_row_logits)
    for name, n, note in b["items"]:
        print(f"  {n / 1e9:7.3f} GB  {name}  [{note}]")
    print(f"  {b['prefill_reserve'] / 1e9:7.3f} GB  prefill reserve at chunk {a.chunk} (engine bill)")
    print(f"  {b['unbilled_logits'] / 1e9:7.3f} GB  prompt logits over the chunk (not in the bill)")
    print(f"weights {b['weights'] / 1e9:.2f} GB, load requirement {b['load_requirement'] / 1e9:.2f} GB")
    print(f"decode peak {b['decode_peak'] / 1e9:.2f} GB, prefill peak {b['prefill_peak'] / 1e9:.2f} GB "
          f"(cap {IOS_PROCESS_CAP / 1e9:.2f}, app budget {APP_MODEL_BUDGET / 1e9:.2f}, TensorFold {TENSORFOLD_PEAK / 1e9:.2f})")
    print("verdict:", verdict(b))


if __name__ == "__main__":
    sys.exit(main())
