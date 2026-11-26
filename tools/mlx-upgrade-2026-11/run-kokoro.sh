#!/bin/bash
# Render fixed sentences through MCPZimTTSBenchCLI (the app's KokoroTTSService)
# and keep WAV + raw float32 PCM + the bench log for a before/after diff.
#
#   tools/mlx-upgrade-2026-11/run-kokoro.sh <phase>      # phase = baseline | after
#
# Needs: MCPZimTTSBenchCLI built with -derivedDataPath ios/build/tts-dd
# -clonedSourcePackagesDirPath ios/build/SourcePackages (or TTSBENCH_BIN) and the Kokoro
# assets in $MCPZIM_KOKORO_MODEL_DIR (kokoro-v1_0.safetensors + voices.npz).
set -euo pipefail

phase="${1:?usage: run-kokoro.sh <phase>}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
# Default: the isolated derived-data dir. Building the bench in the shared
# ios/build products dir after the Mac app makes `canImport(FluidAudio)` true
# for TTSService.swift (FluidAudio.swiftmodule is lying next to it), and the
# bench does not compile the Supertonic sources -> build failure.
bin="${TTSBENCH_BIN:-$repo/ios/build/tts-dd/Build/Products/Debug/MCPZimTTSBenchCLI}"
out="$here/$phase/kokoro"
: "${MCPZIM_KOKORO_MODEL_DIR:?set MCPZIM_KOKORO_MODEL_DIR to the kokoro_mlx asset dir}"
export MCPZIM_KOKORO_MODEL_DIR

[ -x "$bin" ] || { echo "missing $bin" >&2; exit 2; }
mkdir -p "$out"

names="s1 s2 s3"
text_for() {
  case "$1" in
    s1) echo "Dr. Vladimir V. Putin attended Leningrad State University; later, he joined the KGB in 1975." ;;
    s2) echo "Vilnius is the capital of Lithuania and sits where the Vilnia river meets the Neris." ;;
    s3) echo "Turn left in two hundred meters, then continue for three point five kilometers." ;;
  esac
}

for n in $names; do
  t="$(text_for "$n")"
  echo "== $n: $t"
  # Separate cold process per sentence; the bench seeds MLXRandom(42).
  "$bin" --voice af_heart --text "$t" --output "$out/$n.wav" > "$out/$n.log" 2>&1
  cat "$out/$n.log"
  [ -s "$out/$n.wav" ] || { echo "no WAV for $n" >&2; exit 1; }
done
echo "done: $out"
