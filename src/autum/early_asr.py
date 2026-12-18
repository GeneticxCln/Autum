"""Early / speculative speech-to-text transcription during trailing pauses.

Speakers typically pause 200-400 ms before releasing Push-to-Talk, and hands-free
VAD waits `silence_ms` (700-1100 ms) of quiet before closing an utterance. Because
Autum's ASR runs 100% locally (`speech.cpp` or local Ollama), starting transcription
speculatively once trailing silence reaches `pause_ms` costs zero API fees and often
finishes before the turn even closes.

Safety / accuracy invariants:
- Only triggers once real speech has been observed (`min_speech_ms`) followed by
  `pause_ms` of quiet audio.
- Uses a stricter post-snapshot quiet ceiling (`after_rms_mult` / `after_rms_floor`)
  so even a quiet trailing word ("...and close it") immediately invalidates the
  speculative task and falls back to transcribing the full recording.
- Empty/whitespace speculative transcripts are treated as misses so callers always
  fall back to full-audio ASR (never auto-denying approvals or dropping turns).
- Discarded or cancelled tasks are always cancelled and drained of exceptions so
  no orphan tasks or unretrieved-exception warnings occur.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

MIC_RATE = 16_000
WINDOW_MS = 32
WINDOW_SAMPLES = (MIC_RATE * WINDOW_MS) // 1000  # 512 samples (matches Silero VAD)
WINDOW_BYTES = WINDOW_SAMPLES * 2


class AsyncTranscriber(Protocol):
    async def transcribe(self, wav: bytes) -> str: ...


def pcm_rms(pcm: bytes) -> float:
    """Normalized RMS amplitude (0.0 .. 1.0) for 16-bit signed mono PCM."""
    if not pcm:
        return 0.0
    n = len(pcm) // 2
    if n <= 0:
        return 0.0
    samples = np.frombuffer(pcm[: n * 2], dtype=np.int16).astype(np.float32) / 32768.0
    return float(math.sqrt(float(np.mean(samples * samples))))


def _consume_task_exc(task: asyncio.Task[str]) -> None:
    if task.cancelled():
        return
    try:
        task.exception()
    except Exception:
        pass


def _discard_task(task: asyncio.Task[str] | None) -> None:
    """Cancel an in-flight task (if still running) and ensure any exception is retrieved."""
    if task is None:
        return
    if not task.done():
        task.cancel()
        task.add_done_callback(_consume_task_exc)
    else:
        _consume_task_exc(task)


@dataclass
class EarlyAsrStats:
    """Counters for observing early transcription hit rate and latency savings."""

    started: int = 0
    used: int = 0
    discarded: int = 0
    failed: int = 0
    last_wait_ms: float = 0.0
    last_headstart_ms: float = 0.0


@dataclass
class EarlyTranscriber:
    """Watches a single utterance's PCM stream and transcribes during trailing silence.

    Lifecycle for one utterance:
    1. Call `feed(chunk, full_pcm)` as each PCM chunk arrives.
    2. Call `await take()` (or synchronous `detach()` + `await collect(...)`) when
       the utterance ends:
       - Returns `(text, True)` if the speculative transcript is valid and non-empty.
       - Returns `(None, False)` if no valid speculative transcript exists, telling
         the caller to run full-utterance transcription as usual.
    3. Call `reset()` on abort or before reusing for a new utterance.
    """

    transcriber: AsyncTranscriber
    wav_encoder: Callable[[bytes], bytes]
    rate: int = MIC_RATE
    pause_ms: int = 240
    min_speech_ms: int = 160
    speech_rms_floor: float = 0.015
    speech_rms_mult: float = 2.6
    after_rms_floor: float = 0.011
    after_rms_mult: float = 1.8
    stats: EarlyAsrStats = field(default_factory=EarlyAsrStats)

    _noise_rms: float = field(default=0.004, init=False)
    _speech_ms: float = field(default=0.0, init=False)
    _quiet_ms: float = field(default=0.0, init=False)
    _rest: bytearray = field(default_factory=bytearray, init=False)
    _task: asyncio.Task[str] | None = field(default=None, init=False)
    _valid: bool = field(default=False, init=False)
    _started_at: float = field(default=0.0, init=False)
    _snap_len: int = field(default=0, init=False)

    @property
    def active(self) -> bool:
        return self._task is not None and self._valid

    def peek_ready(self) -> str | None:
        """Return the finished speculative transcript without detaching, or `None` if not ready."""
        task = self._task
        if not self._valid or task is None or not task.done() or task.cancelled():
            return None
        try:
            if task.exception() is not None:
                return None
            text = (task.result() or "").strip()
            return text or None
        except Exception:
            return None

    def reset(self) -> None:
        """Cancel any in-flight speculative transcription and clear per-turn state."""
        task, self._task = self._task, None
        _discard_task(task)
        self._valid = False
        self._speech_ms = 0.0
        self._quiet_ms = 0.0
        self._started_at = 0.0
        self._snap_len = 0
        self._rest.clear()

    def _invalidate(self) -> None:
        if self._task is not None:
            if self._valid:
                self.stats.discarded += 1
            task, self._task = self._task, None
            _discard_task(task)
        self._valid = False
        self._started_at = 0.0
        self._snap_len = 0

    def feed(self, chunk: bytes, full_pcm: bytes | bytearray) -> bool:
        """Process a newly captured PCM chunk. Returns True if a speculative run started and remains active."""
        if not chunk:
            return False
        self._rest.extend(chunk)
        win_bytes = max(2, int(round(self.rate * WINDOW_MS / 1000.0)) * 2)
        should_start = False

        # Inspect every complete window before launching any speculative task so
        # multi-window chunks never start ASR on audio followed immediately by speech.
        while len(self._rest) >= win_bytes:
            window = bytes(self._rest[:win_bytes])
            del self._rest[:win_bytes]
            level = pcm_rms(window)
            speech_thresh = max(self.speech_rms_floor, self._noise_rms * self.speech_rms_mult)
            after_thresh = max(self.after_rms_floor, self._noise_rms * self.after_rms_mult)

            # Update ambient noise floor only before speech starts.
            if self._speech_ms <= 0.0 and level < speech_thresh:
                self._noise_rms = 0.90 * self._noise_rms + 0.10 * max(0.001, min(0.015, level))

            if self._task is not None:
                # Strict post-snapshot check: any sound above quiet ceiling invalidates immediately.
                if level >= after_thresh:
                    self._invalidate()
                    self._speech_ms += WINDOW_MS
                    self._quiet_ms = 0.0
                    should_start = False
                else:
                    self._quiet_ms += WINDOW_MS
                continue

            if level >= speech_thresh:
                self._speech_ms += WINDOW_MS
                self._quiet_ms = 0.0
                should_start = False
            elif self._speech_ms >= self.min_speech_ms:
                if level < after_thresh:
                    self._quiet_ms += WINDOW_MS
                    if self._quiet_ms >= self.pause_ms:
                        should_start = True
                else:
                    self._quiet_ms = 0.0
                    should_start = False
            else:
                self._quiet_ms = 0.0
                should_start = False

        if should_start and self._task is None:
            processed_len = max(0, len(full_pcm) - len(self._rest))
            return self._start_speculative(full_pcm, processed_len)
        return False

    def _start_speculative(self, full_pcm: bytes | bytearray, processed_len: int) -> bool:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        # Trim most trailing silence (keep 120 ms tail so final consonant isn't clipped).
        trim_ms = max(0.0, self._quiet_ms - 120.0)
        trim_bytes = (int(self.rate * trim_ms / 1000.0)) * 2
        total_len = min(len(full_pcm), max(0, processed_len))
        snap_end = max(int(self.rate * self.min_speech_ms / 1000.0) * 2, total_len - trim_bytes)
        snap_end = min(total_len, snap_end)
        if snap_end <= 0:
            return False
        snapshot = bytes(full_pcm[:snap_end])
        wav = self.wav_encoder(snapshot)
        self._snap_len = snap_end
        self._started_at = time.monotonic()
        self._valid = True
        self.stats.started += 1
        self._task = loop.create_task(self.transcriber.transcribe(wav))
        return True

    def detach(self) -> tuple[asyncio.Task[str] | None, float]:
        """Synchronously detach any valid in-flight speculative task and reset state.

        Safe to call from synchronous event loops (such as `HandsFreeInput._handle_frame`)
        so a subsequent utterance calling `reset()` cannot cancel or race with the detached task.
        """
        task = self._task if self._valid else None
        started_at = self._started_at if self._valid else 0.0
        old_task = self._task
        self._task = None
        self._valid = False
        self._started_at = 0.0
        self._snap_len = 0
        self._speech_ms = 0.0
        self._quiet_ms = 0.0
        self._rest.clear()
        if old_task is not None and old_task is not task:
            _discard_task(old_task)
        return task, started_at

    async def collect(self, task: asyncio.Task[str] | None, started_at: float) -> tuple[str | None, bool]:
        """Await a previously detached speculative task and update stats."""
        if task is None:
            return None, False
        wait_start = time.monotonic()
        try:
            text = (await task).strip()
        except asyncio.CancelledError:
            _discard_task(task)
            raise
        except Exception:
            self.stats.failed += 1
            return None, False
        if not text:
            # Never suppress full-audio fallback when a trimmed early snapshot came back empty.
            self.stats.discarded += 1
            return None, False
        now = time.monotonic()
        self.stats.used += 1
        self.stats.last_wait_ms = round((now - wait_start) * 1000.0, 2)
        self.stats.last_headstart_ms = round((wait_start - started_at) * 1000.0, 2)
        return text, True

    async def take(self) -> tuple[str | None, bool]:
        """Collect the speculative transcript if still valid, else return `(None, False)`."""
        task, started_at = self.detach()
        return await self.collect(task, started_at)
