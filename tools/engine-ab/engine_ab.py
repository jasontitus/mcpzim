#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Engine A/B: replay the SAME rendered prompts against several engines.

Every engine gets byte-identical prompts (the app's own renderings, captured
by MCPZimEvalCLI's ModelInputCapture, or a JSONL file), so a difference is the
engine's, never the template's. Arms are interleaved per prompt with a rotating
start so thermal drift cannot land on one engine. Rates come from the SERVER's
`timings` block when it sends one (mlx-serve, llama-server); the client
stopwatch is reported beside them and used only where the server is silent.

  engine_ab.py --engine mlxserve=http://127.0.0.1:8080,model=mlx-community/Qwen4-35B-A3B-4bit \
               --engine llama=http://127.0.0.1:8081 \
               --prompts /tmp/capture-qwen4 --reps 3 --max-tokens 256

Prompts: a ModelInputCapture directory (invocation-*.json with a "prompt"
field) or a .jsonl file with one {"id": ..., "prompt": ...} per line.
"""
import argparse
import glob
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.request


def load_prompts(path):
    out = []
    if os.path.isdir(path):
        for f in sorted(glob.glob(os.path.join(path, "invocation-*.json"))):
            with open(f, encoding="utf-8") as fh:
                rec = json.load(fh)
            out.append((os.path.basename(f), rec["prompt"]))
    else:
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if line.strip():
                    rec = json.loads(line)
                    out.append((str(rec.get("id", i)), rec["prompt"]))
    if not out:
        sys.exit(f"no prompts found in {path}")
    return out


def parse_engine(spec):
    name, _, rest = spec.partition("=")
    parts = rest.split(",")
    eng = {"name": name, "url": parts[0].rstrip("/"), "model": None}
    for p in parts[1:]:
        k, _, v = p.partition("=")
        eng[k] = v
    if not name or not eng["url"]:
        sys.exit(f"bad --engine {spec!r}: want name=URL[,model=ID]")
    return eng


def run_one(eng, prompt, args):
    body = {
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.stop:
        body["stop"] = args.stop
    if eng.get("model"):
        body["model"] = eng["model"]
    req = urllib.request.Request(
        eng["url"] + "/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    text, timings, usage, finish = [], None, {}, None
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            for ch in obj.get("choices") or []:
                if ch.get("text"):
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    text.append(ch["text"])
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
            timings = obj.get("timings") or timings
            usage = obj.get("usage") or usage
    total = time.monotonic() - t0
    out = "".join(text)
    t = timings or {}
    details = usage.get("prompt_tokens_details") or {}
    n_out = t.get("predicted_n") or usage.get("completion_tokens") or 0
    client_decode = (n_out - 1) / (total - ttft) if ttft and n_out > 1 and total > ttft else None
    return {
        "ttft": ttft if ttft is not None else total,
        "total": total,
        "prompt_tokens": usage.get("prompt_tokens") or t.get("prompt_n", 0) + t.get("cache_n", 0),
        # mlx-serve names it cached_n; llama-server cache_n (and its prompt_n excludes them).
        "cached": t.get("cached_n", t.get("cache_n", details.get("cached_tokens", 0))),
        "prefill_tps": t.get("prompt_per_second"),
        "decode_tps": t.get("predicted_per_second") or client_decode,
        "server_clock": timings is not None,
        "out_tokens": n_out,
        "finish": finish,
        "hash": hashlib.sha256(out.encode()).hexdigest()[:12],
        "text": out,
    }


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def fmt(x, nd=1):
    return "—" if x is None else f"{x:.{nd}f}"


def report(engines, results, n_prompts):
    lines = [
        "| engine | n | TTFT s (median) | prefill tok/s | decode tok/s | cached/prompt | out tok | same text as "
        + engines[0]["name"] + " | clock |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    base = {}
    for (eng_name, pid, rep), r in results.items():
        if eng_name == engines[0]["name"]:
            base[(pid, rep)] = r["hash"]
    for eng in engines:
        rs = [(k, r) for k, r in results.items() if k[0] == eng["name"]]
        if not rs:
            continue
        rows = [r for _, r in rs]
        same = sum(1 for (k, r) in rs if base.get((k[1], k[2])) == r["hash"])
        cached = sum(r["cached"] for r in rows)
        prompt = sum(r["prompt_tokens"] for r in rows)
        clock = "server" if all(r["server_clock"] for r in rows) else "client"
        lines.append(
            f"| {eng['name']} | {len(rows)} | {fmt(med(r['ttft'] for r in rows), 3)} "
            f"| {fmt(med(r['prefill_tps'] for r in rows))} | {fmt(med(r['decode_tps'] for r in rows))} "
            f"| {cached}/{prompt} | {fmt(med(r['out_tokens'] for r in rows), 0)} "
            f"| {same}/{len(rows)} | {clock} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", action="append", required=True, type=parse_engine)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--stop", action="append", help="stop string (repeatable; default <|im_end|>)")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", help="write per-request JSONL here")
    args = ap.parse_args(argv)
    args.stop = args.stop or ["<|im_end|>"]

    prompts = load_prompts(args.prompts)
    engines = args.engine
    results = {}
    log = open(args.out, "w", encoding="utf-8") if args.out else None
    for rep in range(args.reps):
        for pi, (pid, prompt) in enumerate(prompts):
            k = (rep + pi) % len(engines)
            for eng in engines[k:] + engines[:k]:
                r = run_one(eng, prompt, args)
                results[(eng["name"], pid, rep)] = r
                print(f"[{eng['name']}] {pid} rep{rep}: ttft={r['ttft']:.3f}s "
                      f"cached={r['cached']}/{r['prompt_tokens']} decode={fmt(r['decode_tps'])} "
                      f"finish={r['finish']}", file=sys.stderr)
                if log:
                    log.write(json.dumps({"engine": eng["name"], "prompt": pid, "rep": rep, **r}) + "\n")
    if log:
        log.close()
    table = report(engines, results, len(prompts))
    print(table)
    return table


if __name__ == "__main__":
    main()
