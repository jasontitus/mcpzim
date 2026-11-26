#!/usr/bin/env bash
# Bonsai 2.5 vs current Bonsai 27B — same Prism llama-server build, same flags,
# ABBA order across two seeds. Each leg = fresh server process.
set -uo pipefail
SRV=~/experiments/prism-llama-latest/build/bin/llama-server
M=~/models/bonsai
REPO=~/experiments/mcpzim/tools/llama-smoke
OUT=${OUT:-$(cd "$(dirname "$0")" && pwd)/b25}
mkdir -p "$OUT"
PORT=8091

file_for() {
  case $1 in
    bonsai25-ternary-pq2) echo $M/Ternary-Bonsai-2.5-27B-PQ2_0.gguf ;;
    bonsai1-ternary-pq2)   echo $M/Ternary-Bonsai-27B-PQ2_0.gguf ;;
    bonsai1-1bit-q1)      echo $M/Bonsai-27B-Q1_0.gguf ;;
  esac
}

run_leg() {  # key seed
  local key=$1 seed=$2
  "$SRV" -m "$(file_for $key)" --port $PORT -ngl 99 -c 32768 -np 1 -fa on \
    -ctk q4_0 -ctv q4_0 --jinja --chat-template-kwargs '{"enable_thinking":false}' \
    --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 \
    > "$OUT/server_${key}_s${seed}.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 180); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 2; done
  (cd "$REPO" && .venv/bin/python grid.py --server-url http://127.0.0.1:$PORT \
     --server-model "$key" --seed "$seed" --out "$OUT/GRID_${key}_s${seed}.md") \
     > "$OUT/grid_${key}_s${seed}.log" 2>&1
  /usr/bin/vmmap --summary $pid 2>/dev/null | grep -i "Physical footprint" > "$OUT/footprint_${key}_s${seed}.txt"
  kill $pid; wait $pid 2>/dev/null
  echo "done $key seed=$seed"
}

LEGS=${LEGS:-"bonsai1-ternary-pq2 bonsai25-ternary-pq2 bonsai1-1bit-q1"}
REV=$(echo $LEGS | tr ' ' '\n' | tail -r | tr '\n' ' ')
for k in $LEGS; do run_leg $k 42; done   # A B C
for k in $REV;  do run_leg $k 7;  done   # C B A
