#!/bin/bash
# Interleaved A/B decode-throughput check between two MCPZimEvalCLI builds
# (e.g. the pre-upgrade stack rebuilt in a scratch tree vs this tree). The
# GPU on the dev Mac is often shared with other MLX processes, so single
# before/after runs are noise; alternating A,B,A,B... and comparing medians
# is not.
#
#   tools/mlx-upgrade-2026-11/ab-throughput.sh <binA> <binB> <outdir> [rounds] [variant] [extra smoke args...]
set -euo pipefail

binA="${1:?binA}"; binB="${2:?binB}"; out="${3:?outdir}"
rounds="${4:-3}"; variant="${5:-qwen35}"
shift 5 2>/dev/null || shift $#
mkdir -p "$out"

run() {  # label bin round
  local label="$1" bin="$2" r="$3" rc=0
  shift 3   # the rest are extra smoke args
  ( cd "$(dirname "$bin")" && DYLD_FRAMEWORK_PATH="$(dirname "$bin")" \
      "$bin" --mlx-smoke --variant "$variant" ${1+"$@"} --json "$out/$label-$r.json" \
      > "$out/$label-$r.log" 2>&1 ) || rc=$?
  echo "$label round $r exit=$rc"
}

r=1
while [ "$r" -le "$rounds" ]; do
  run A "$binA" "$r" ${1+"$@"}
  run B "$binB" "$r" ${1+"$@"}
  r=$((r + 1))
done

python3 -I - "$out" <<'EOF'
import glob, json, os, statistics, sys
out = sys.argv[1]
for side in ("A", "B"):
    dec, pre = [], []
    for f in sorted(glob.glob(os.path.join(out, f"{side}-*.json"))):
        for v in json.load(open(f)):
            for c in v["cases"]:
                if c["outputTokens"] >= 16:
                    dec.append(c["decodeTokensPerSecond"])
                pre.append(c["prefillSeconds"])
    if dec:
        print(f"{side}: decode median {statistics.median(dec):.1f} tok/s "
              f"(p25 {statistics.quantiles(dec, n=4)[0]:.1f}, p75 {statistics.quantiles(dec, n=4)[2]:.1f}, n={len(dec)}) "
              f"· prefill median {statistics.median(pre):.3f}s")
    else:
        print(f"{side}: no results")
EOF
