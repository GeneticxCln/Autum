"""Pure-NumPy LPC-10 formant tracker for real-time lip-sync articulation.

Inspired by Uvi's MIT-licensed DSP formant analyzer (`src/main/speech/formants.ts`).
Computes 8 kHz, 240-sample (30 ms) Hann-windowed, pre-emphasized LPC-10 spectral
envelopes via Levinson–Durbin recursion, tracks F1/F2 vowel formant peaks against
5 canonical vowel anchors (a, i, u, e, o), and outputs normalized mouth
articulation targets (`open`, `spread`, `round`) with zero ML models or VRAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TARGET_RATE = 8_000
WINDOW_SIZE = 240  # 30 ms at 8 kHz
HOP_SIZE = 160     # 20 ms hop (50 Hz update grid)
LPC_ORDER = 10
SPECTRUM_BINS = 65
BIN_BASE_HZ = 180.0
BIN_STEP_HZ = 45.0

# Canonical (F1, F2) Hz anchors for vowels: a, i, u, e, o
_ANCHORS = np.array(
    [
        [760.0, 1380.0],  # a (wide open)
        [300.0, 2350.0],  # i (spread)
        [360.0, 880.0],   # u (rounded/puckered)
        [500.0, 2050.0],  # e (mid-spread)
        [525.0, 1030.0],  # o (mid-open rounded)
    ],
    dtype=np.float64,
)

_HANN = 0.5 - 0.5 * np.cos((2.0 * np.pi * np.arange(WINDOW_SIZE, dtype=np.float64)) / (WINDOW_SIZE - 1))

# Precomputed DFT cosine/sine matrices for evaluating 1 / |A(e^jw)|^2 at 65 bins.
_FREQS = BIN_BASE_HZ + BIN_STEP_HZ * np.arange(SPECTRUM_BINS, dtype=np.float64)
_ANGLES = (2.0 * np.pi * _FREQS[:, None] * np.arange(LPC_ORDER + 1, dtype=np.float64)[None, :]) / TARGET_RATE
_COS_MAT = np.cos(_ANGLES)
_SIN_MAT = np.sin(_ANGLES)


@dataclass(frozen=True)
class MouthShape:
    """Normalized mouth articulation parameters derived from speech formants."""

    open: float = 0.0
    spread: float = 0.0
    round: float = 0.0


def _peak_hz(env: np.ndarray, lo_hz: float, hi_hz: float) -> float:
    first = max(1, int(math.ceil((lo_hz - BIN_BASE_HZ) / BIN_STEP_HZ)))
    last = min(SPECTRUM_BINS - 2, int(math.floor((hi_hz - BIN_BASE_HZ) / BIN_STEP_HZ)))
    if first > last:
        return lo_hz
    sub = env[first : last + 1]
    best_rel = int(np.argmax(sub))
    # Local maxima inside [first, last]
    is_local = (env[first : last + 1] >= env[first - 1 : last]) & (
        env[first : last + 1] >= env[first + 1 : last + 2]
    )
    if np.any(is_local):
        highest = float(np.max(sub[is_local]))
        strong = np.flatnonzero(is_local & (sub >= highest * 0.1))
        if strong.size > 0:
            return BIN_BASE_HZ + BIN_STEP_HZ * (first + int(strong[0]))
    return BIN_BASE_HZ + BIN_STEP_HZ * (first + best_rel)


def _weights_to_mouth(weights: np.ndarray) -> MouthShape:
    a, i, u, e, o = (float(weights[0]), float(weights[1]), float(weights[2]), float(weights[3]), float(weights[4]))
    open_v = min(1.0, max(0.0, 1.0 * a + 0.72 * o + 0.45 * e + 0.25 * u + 0.20 * i))
    spread_v = min(1.0, max(0.0, 1.0 * i + 0.75 * e))
    round_v = min(1.0, max(0.0, 1.0 * u + 0.65 * o))
    return MouthShape(open=open_v, spread=spread_v, round=round_v)


class FormantTracker:
    """Streaming LPC-10 formant tracker for 16-bit signed mono PCM."""

    def __init__(self, sample_rate: int = 24_000) -> None:
        self.sample_rate = max(TARGET_RATE, int(sample_rate))
        self._window = np.zeros(WINDOW_SIZE, dtype=np.float64)
        self._filled = WINDOW_SIZE // 2
        self._carry = b""
        self._last_shape = MouthShape()

    def reset(self) -> None:
        self._window.fill(0.0)
        self._filled = WINDOW_SIZE // 2
        self._carry = b""
        self._last_shape = MouthShape()

    def _downsample_to_8k(self, pcm: bytes) -> np.ndarray:
        n_samples = len(pcm) // 2
        if n_samples <= 0:
            return np.empty(0, dtype=np.float64)
        samples = np.frombuffer(pcm[: n_samples * 2], dtype=np.int16).astype(np.float64) / 32768.0
        if self.sample_rate == TARGET_RATE:
            return samples
        if self.sample_rate % TARGET_RATE == 0:
            factor = self.sample_rate // TARGET_RATE
            usable = (samples.size // factor) * factor
            if usable <= 0:
                return np.empty(0, dtype=np.float64)
            return samples[:usable].reshape(-1, factor).mean(axis=1)
        out_len = int(round(samples.size * TARGET_RATE / self.sample_rate))
        if out_len <= 0:
            return np.empty(0, dtype=np.float64)
        src_x = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        dst_x = np.linspace(0.0, 1.0, out_len, endpoint=False)
        return np.interp(dst_x, src_x, samples)

    def push_pcm16(self, pcm: bytes) -> MouthShape:
        """Feed a 16-bit mono PCM chunk and return the latest `MouthShape`."""
        if not pcm:
            return self._last_shape
        buf = self._carry + pcm
        usable_bytes = (len(buf) // 2) * 2
        self._carry = buf[usable_bytes:]
        if usable_bytes < 2:
            return self._last_shape
        samples = self._downsample_to_8k(buf[:usable_bytes])
        if samples.size == 0:
            return self._last_shape

        offset = 0
        emitted: list[MouthShape] = []
        while offset < samples.size:
            take = min(WINDOW_SIZE - self._filled, samples.size - offset)
            self._window[self._filled : self._filled + take] = samples[offset : offset + take]
            offset += take
            self._filled += take
            if self._filled == WINDOW_SIZE:
                emitted.append(self._analyze_window())
                self._window[: WINDOW_SIZE - HOP_SIZE] = self._window[HOP_SIZE:]
                self._filled -= HOP_SIZE

        if emitted:
            if len(emitted) == 1:
                self._last_shape = emitted[0]
            else:
                self._last_shape = MouthShape(
                    open=float(np.mean([s.open for s in emitted])),
                    spread=float(np.mean([s.spread for s in emitted])),
                    round=float(np.mean([s.round for s in emitted])),
                )
        return self._last_shape

    def _analyze_window(self) -> MouthShape:
        w = self._window
        power = float(np.dot(w * w, _HANN))
        rms = math.sqrt(max(0.0, power / (WINDOW_SIZE / 2.0)))
        gain = min(1.0, math.sqrt(max(0.0, rms - 0.0025) * 8.0))
        if gain <= 0.0 or not math.isfinite(gain):
            return MouthShape()

        # Pre-emphasis + Hann window
        prev = np.empty_like(w)
        prev[0] = 0.0
        prev[1:] = w[:-1]
        sig = (w - 0.94 * prev) * _HANN

        # Autocorrelation lags 0..LPC_ORDER
        r = np.empty(LPC_ORDER + 1, dtype=np.float64)
        r[0] = float(np.dot(sig, sig))
        for lag in range(1, LPC_ORDER + 1):
            r[lag] = float(np.dot(sig[lag:], sig[:-lag]))

        # Levinson-Durbin recursion with clamped reflection coefficients
        lpc = np.zeros(LPC_ORDER + 1, dtype=np.float64)
        lpc[0] = 1.0
        err = r[0] * 1.001 + 1e-10
        for i in range(1, LPC_ORDER + 1):
            acc = r[i]
            for j in range(1, i):
                acc += lpc[j] * r[i - j]
            k = max(-0.98, min(0.98, -acc / err))
            prev_lpc = lpc.copy()
            for j in range(1, i):
                lpc[j] = prev_lpc[j] + k * prev_lpc[i - j]
            lpc[i] = k
            err = max(err * (1.0 - k * k), 1e-10)

        re = _COS_MAT @ lpc
        im = _SIN_MAT @ lpc
        env = 1.0 / (re * re + im * im + 1e-8)

        f1 = _peak_hz(env, 225.0, 935.0)
        f2 = _peak_hz(env, max(720.0, f1 + 170.0), 2950.0)

        low = np.log(f1 / _ANCHORS[:, 0]) / 0.24
        high = np.log(f2 / _ANCHORS[:, 1]) / 0.21
        weights = np.exp(-0.5 * (low * low + high * high))
        total = float(np.sum(weights))
        if total <= 1e-12 or not math.isfinite(total):
            return MouthShape()
        weights = weights * (gain / total)
        return _weights_to_mouth(weights)
