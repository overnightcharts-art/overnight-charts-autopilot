"""Soft whooshes on scene cuts, synthesised here (no downloads, no licences)."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 44100


def _whoosh(seconds: float = 0.55, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    noise = rng.standard_normal(n).astype(np.float32)
    t = np.linspace(0, 1, n, dtype=np.float32)
    cutoff = 300 + 5200 * np.sin(np.pi * t) ** 2           # sweeps up to the cut and back down
    alpha = 1 - np.exp(-2 * np.pi * cutoff / SR)
    out = np.empty_like(noise)
    acc = 0.0
    for i in range(n):                                       # one-pole low-pass with a moving cutoff
        acc += alpha[i] * (noise[i] - acc)
        out[i] = acc
    env = np.sin(np.pi * np.clip(t / 0.62, 0, 1) / 2) ** 2 * np.clip((1 - t) / 0.38, 0, 1) ** 1.5
    out *= env
    return out / (np.abs(out).max() + 1e-9)


def track(cuts: list[float], total: float, out: Path, volume: float = 0.35) -> Path:
    """A WAV as long as the video with a whoosh cresting at each cut time (seconds)."""
    buf = np.zeros(int(total * SR) + SR, np.float32)
    for k, c in enumerate(cuts):
        w = _whoosh(seed=k)
        start = int((c - 0.34) * SR)                          # the sweep peaks just at the cut
        if start < 0:
            w, start = w[-start:], 0
        end = min(start + len(w), len(buf))
        buf[start:end] += w[: end - start] * volume
    pcm = (np.clip(buf[: int(total * SR)], -1, 1) * 32767).astype(np.int16)
    with wave.open(str(out), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())
    return out
