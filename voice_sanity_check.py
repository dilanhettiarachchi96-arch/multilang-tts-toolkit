#!/usr/bin/env python3
"""Sanity-check a wav: is there actual SPEECH or just noise/silence?

Metrics per file:
  rms_db    - overall level (dBFS)
  zcr       - zero-crossing rate (voiced speech low ~0.02-0.12; noise ~0.3+)
  flatness  - spectral flatness 0..1 (lower = tonal/structured = speech-like)
  pitch     - best autocorrelation peak in 60-400 Hz lag band (speech: >0.25)
  syl       - envelope modulation peak in 2-8 Hz (syllable rate; speech present if notable)

Usage: python3 voice_sanity_check.py file1.wav [file2.wav ...]
"""
import sys
import numpy as np
import soundfile as sf


def analyze(path: str) -> None:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = len(x)
    if n < 256:  # too short to analyse (< ~16 ms)
        print(f"{path.split('/')[-1]:42s} {n/sr:6.2f}s -> TOO SHORT TO ANALYSE")
        return
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    rms_db = 20 * np.log10(rms)
    zc = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))
    # spectral flatness (geometric vs arithmetic mean of power spectrum)
    f = np.abs(np.fft.rfft(x * np.hanning(n)))[1:]
    if f.size:
        p = f ** 2 + 1e-12
        flat = float(np.exp(np.mean(np.log(p))) / np.mean(p))
    else:
        flat = 0.0
    # pitch strength via autocorrelation in 60-400 Hz band
    seg = x[int(sr * 0.5): int(sr * 0.5) + sr]  # 1s from 0.5s
    if len(seg) < sr // 2:
        seg = x[: min(n, sr)]
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(sr / 400), min(int(sr / 60), len(ac))
    pitch = float(np.max(ac[lo:hi])) if hi > lo else 0.0
    # syllable-rate: envelope modulation (skip 1s lead-in; short clips use the whole file)
    env = np.abs(x[int(sr):]) if n > int(sr) + 8 else np.abs(x)
    env = env - env.mean()
    if env.size >= 8:
        fm = np.abs(np.fft.rfft(env * np.hanning(len(env))))
        freqs = np.fft.rfftfreq(len(env), 1 / sr)
        band = (freqs >= 2) & (freqs <= 8)
        syl = float(np.max(fm[band]) / (np.mean(fm) + 1e-12)) if band.any() else 0.0
    else:
        syl = 0.0
    verdict = "SPEECH-LIKE" if (zc < 0.20 and flat < 0.35 and pitch > 0.2) else "SUSPECT/NOISE?"
    print(f"{path.split('/')[-1]:42s} {len(x)/sr:6.2f}s rms={rms_db:6.1f}dB zcr={zc:.3f} "
          f"flat={flat:.3f} pitch={pitch:.2f} syl={syl:5.1f} -> {verdict}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            analyze(p)
        except Exception as e:  # noqa: BLE001
            print(f"{p}: ERROR {e}")
