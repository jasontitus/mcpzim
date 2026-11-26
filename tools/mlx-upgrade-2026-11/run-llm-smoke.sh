#!/bin/bash
# Deterministic (greedy) MLX LLM smoke through the app's Gemma4Provider path:
# `MCPZimEvalCLI --mlx-smoke` (ios/MCPZimEval/MLXSmokeCLI.swift), FP16 KV (Mac
# profile) and 4-bit quantized KV (iPhone `.balanced` profile override).
#
#   tools/mlx-upgrade-2026-11/run-llm-smoke.sh <phase>   # baseline | after
set -euo pipefail

phase="${1:?usage: run-llm-smoke.sh <phase>}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
config="${CONFIG:-Debug}"
bin="$repo/ios/build/Build/Products/$config/MCPZimEvalCLI"
out="$here/$phase/llm"
[ "$config" = Debug ] || out="$out-$config"
[ -x "$bin" ] || { echo "missing $bin" >&2; exit 2; }
mkdir -p "$out"

# Run from the products dir so MLX finds its metallib bundle; llama.framework
# (LlamaCppSwift) is only found via @rpath in Debug, so point dyld at it.
cd "$(dirname "$bin")"
export DYLD_FRAMEWORK_PATH="$(dirname "$bin")"
for mode in fp16 quant; do
  flag=""
  [ "$mode" = quant ] && flag="--quant-kv"
  echo "== smoke $mode"
  # $flag intentionally unquoted: empty for fp16.
  # A variant that fails to load is reported in the log (and the exit code)
  # but must not hide the other variant's results.
  rc=0
  # shellcheck disable=SC2086
  "$bin" --mlx-smoke $flag --json "$out/smoke-$mode.json" > "$out/smoke-$mode.log" 2>&1 || rc=$?
  echo "smoke $mode exit=$rc" | tee "$out/smoke-$mode.exit"
  grep -E '^\[smoke\]' "$out/smoke-$mode.log" || true
done
echo "done: $out"
