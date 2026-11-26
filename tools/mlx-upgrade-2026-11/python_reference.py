#!/usr/bin/env python3
"""Replay the smoke's exact prompts through Python mlx-lm (greedy) as an
independent reference, and report which Swift run (baseline/after) agrees.

Usage: python_reference.py <repo> <swift-smoke.json-with-prompts> <baseline.json> <after.json>
Needs a venv with `mlx-lm` (see README). Weights come from the HF cache.
"""
import json
import sys

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


def cases(path, variant):
    for v in json.load(open(path)):
        if v["variant"] == variant:
            return {c["name"]: c for c in v["cases"]}
    return {}


def main(repo, prompts_json, base_json, after_json, variant):
    model, tok = load(repo)
    with_prompts = cases(prompts_json, variant)
    base, after = cases(base_json, variant), cases(after_json, variant)
    agree = {"baseline": 0, "after": 0}
    for name, c in with_prompts.items():
        if name.startswith("multiturn_2"):
            continue  # depends on the side's own turn-1 output
        ids = tok.encode(c["prompt"], add_special_tokens=False)
        max_tokens = c["outputTokens"]
        text = generate(model, tok, prompt=ids, max_tokens=max_tokens,
                        sampler=make_sampler(temp=0.0), verbose=False)
        def prefix_len(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n
        line = [f"{name:15s} python={text[:60]!r}"]
        for side, d in (("baseline", base), ("after", after)):
            if name in d:
                out = d[name]["output"]
                same = out.strip() == text.strip()
                agree[side] += same
                line.append(f"{side}: {'MATCH' if same else 'diverge@' + str(prefix_len(out, text))}")
        print("  ".join(line))
    print("exact matches with Python mlx-lm:", agree)


if __name__ == "__main__":
    main(*sys.argv[1:5], variant=sys.argv[5] if len(sys.argv) > 5 else "qwen35-4b-4bit")
