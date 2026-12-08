# Qwen4-35B-A3B on an iPhone: memory budget

`qwen4_budget.py` sizes every component of an MLX affine Qwen4-MoE pack from its
`config.json`, then adds what mlx-serve holds at run time. It prints the load
requirement, the decode and prefill peaks, and a verdict against the iOS process cap
(6144 MiB with `increased-memory-limit`) and the app's 5.5 GB model budget. Stdlib only.

```sh
pypy3 qwen4_budget.py qwen4-35b-a3b-4bit.config.json --arm upstream
pypy3 qwen4_budget.py qwen4-35b-a3b-4bit.config.json --arm streamed --rows 21 --ctx 8192
pypy3 test_qwen4_budget.py   # hermetic; python3 works too
```

Findings and the plan they feed: `docs/QWEN4_ON_DEVICE_ENGINES.md`, "Will it fit in
iPhone memory?".

## What is checked, and what is not

- The size model reproduces the published pack's `total_size` (32,154,633,936 bytes)
  within 0.03%. The same model with a bf16 vision tower misses by 1.4%, so the tower
  is 4-bit.
- The per-slot terms (KV, QSA state, GDN state) and the preflight formula equal
  mlx-serve's own arithmetic. The prefill reserve per chunk is mlx-serve's bill,
  printed for this config.
- Not measured: the engine's process baseline (Metal, tokenizer, threads), the app's
  own resident set (ZIM readers, TTS, speech), and the real prefill peak against the
  bill. Only a device run measures those (`phys_footprint`, as TensorFold's
  `EngineMemory` reads it).

## Re-deriving the engine numbers

`mlx_serve_bill_probe.zig` prints every engine term this tool pins. When mlx-serve
moves, append it to mlx-serve's `src/plugins/qwen4_exp/bill.zig`, run
`zig build test -Dtest-filter="iphone budget probe" --summary all 2>&1 | grep PROBE`,
restore the file, and update `ENGINE_PREFILL_RESERVE` and the engine test if they changed.
