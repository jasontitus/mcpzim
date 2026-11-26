#!/usr/bin/env python3
"""Compare Kokoro renders (raw float32 PCM written by MCPZimTTSBenchCLI --output)
between two phases, e.g. `baseline` and `after`.

Usage: compare_kokoro.py <dirA> <dirB>
Reports per file: duration, RMS, peak, max |diff|, waveform correlation and
log-magnitude spectral distance (dB) — bit-identity is not required, but the
audio must not be silent, garbage or materially different.
"""
import os
import sys

import numpy as np

SR = 24000


def load(path):
    return np.fromfile(path, dtype="<f4")


def logspec(x, n=1024, hop=256):
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    mag = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))
    return 20 * np.log10(mag + 1e-6)


def main(a, b):
    names = sorted(f for f in os.listdir(a) if f.endswith(".f32"))
    worst = 0.0
    for f in names:
        pa, pb = os.path.join(a, f), os.path.join(b, f)
        if not os.path.exists(pb):
            print(f"{f}: MISSING in {b}")
            worst = float("inf")
            continue
        x, y = load(pa), load(pb)
        n = min(len(x), len(y))
        rms = lambda v: float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))
        diff = float(np.max(np.abs(x[:n] - y[:n]))) if n else float("nan")
        corr = float(np.corrcoef(x[:n], y[:n])[0, 1]) if n else float("nan")
        sa, sb = logspec(x[:n]), logspec(y[:n])
        lsd = float(np.mean(np.sqrt(np.mean((sa - sb) ** 2, axis=1))))
        identical = len(x) == len(y) and diff == 0.0
        print(
            f"{f}: dur {len(x)/SR:.3f}s→{len(y)/SR:.3f}s  rms {rms(x):.4f}→{rms(y):.4f}  "
            f"peak {np.max(np.abs(x)):.3f}→{np.max(np.abs(y)):.3f}  max|Δ| {diff:.2e}  "
            f"corr {corr:.5f}  LSD {lsd:.3f} dB  {'BIT-IDENTICAL' if identical else ''}"
        )
        worst = max(worst, lsd)
    print(f"worst LSD: {worst:.3f} dB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
