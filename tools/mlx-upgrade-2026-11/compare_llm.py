#!/usr/bin/env python3
"""Diff two `MCPZimEvalCLI --mlx-smoke --json` result sets.

Usage: compare_llm.py <dirA> <dirB>     (each holding smoke-fp16.json / smoke-quant.json)
Prints, per variant × KV mode × case: identical / differs (with the first
divergence), token counts, cache reuse and decode tok/s on both sides.
"""
import json
import os
import sys


def load(d, mode):
    p = os.path.join(d, f"smoke-{mode}.json")
    if not os.path.exists(p):
        return {}
    return {v["variant"]: v for v in json.load(open(p))}


def first_diff(a, b):
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), n)
    return i, a[max(0, i - 20) : i + 40], b[max(0, i - 20) : i + 40]


def main(da, db):
    for mode in ("fp16", "quant"):
        A, B = load(da, mode), load(db, mode)
        for variant in sorted(set(A) | set(B)):
            va, vb = A.get(variant), B.get(variant)
            if not va or not vb:
                print(f"[{mode}] {variant}: only in {'B' if vb else 'A'}")
                continue
            ca = {c["name"]: c for c in va["cases"]}
            cb = {c["name"]: c for c in vb["cases"]}
            same = 0
            for name in ca:
                a, b = ca[name], cb.get(name)
                if b is None:
                    print(f"[{mode}] {variant} {name}: missing in B")
                    continue
                ident = a["output"] == b["output"]
                same += ident
                line = (
                    f"[{mode}] {variant} {name:15s} {'IDENTICAL' if ident else 'DIFFERS  '} "
                    f"out {a['outputTokens']}→{b['outputTokens']} reused {a['reusedTokens']}→{b['reusedTokens']} "
                    f"decode {a['decodeTokensPerSecond']:.1f}→{b['decodeTokensPerSecond']:.1f} tok/s "
                    f"prefill {a['prefillSeconds']:.3f}→{b['prefillSeconds']:.3f}s"
                )
                print(line)
                if not ident:
                    i, sa, sb = first_diff(a["output"], b["output"])
                    print(f"      @char {i}: A={sa!r}")
                    print(f"               B={sb!r}")
            print(f"[{mode}] {variant}: {same}/{len(ca)} identical")
            rta = {r["input"]: r for r in va.get("roundTrips", [])}
            for r in vb.get("roundTrips", []):
                before = rta.get(r["input"], {})
                print(
                    f"[{mode}] {variant} round-trip lossless {before.get('lossless')}→{r['lossless']} "
                    f"tokens {before.get('tokenCount')}→{r['tokenCount']}: {r['decoded'][:60]!r}"
                )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
