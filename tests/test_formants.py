"""Tests for pure-NumPy LPC formant lip-sync and FaceCloud mouth articulation."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np

from autum.audio import SPEECH_RATE, SpeechPlayer
from autum.bus import EventBus
from autum.events import Event
from autum.formants import FormantTracker, MouthShape


def _synth_vowel_pcm16(f1: float, f2: float, *, rate: int = SPEECH_RATE, duration_s: float = 0.20) -> bytes:
    """Synthesize a clean dual-formant vowel PCM-16 stream for deterministic formant tracking tests."""
    n = int(rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(rate)
    # Pulse-like harmonic glottal excitation shaped around F1 and F2 resonances
    sig = (
        0.55 * np.sin(2.0 * math.pi * f1 * t)
        + 0.35 * np.sin(2.0 * math.pi * f2 * t)
        + 0.08 * np.sin(2.0 * math.pi * (f1 * 0.5) * t)
    )
    pcm = np.clip(sig * 18000.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


def test_formant_tracker_silence_and_short_chunks_return_zero() -> None:
    tracker = FormantTracker(SPEECH_RATE)
    assert tracker.push_pcm16(b"") == MouthShape(0.0, 0.0, 0.0)
    assert tracker.push_pcm16(b"\x00" * 10) == MouthShape(0.0, 0.0, 0.0)
    silent = np.zeros(int(SPEECH_RATE * 0.08), dtype=np.int16).tobytes()
    out = tracker.push_pcm16(silent)
    assert out == MouthShape(0.0, 0.0, 0.0)
    assert all(math.isfinite(v) for v in (out.open, out.spread, out.round))


def test_formant_tracker_distinguishes_open_aa_from_spread_ee_and_round_oo() -> None:
    aa_tracker = FormantTracker(SPEECH_RATE)
    aa = aa_tracker.push_pcm16(_synth_vowel_pcm16(760.0, 1380.0))

    ee_tracker = FormantTracker(SPEECH_RATE)
    ee = ee_tracker.push_pcm16(_synth_vowel_pcm16(300.0, 2350.0))

    oo_tracker = FormantTracker(SPEECH_RATE)
    oo = oo_tracker.push_pcm16(_synth_vowel_pcm16(360.0, 880.0))

    for shape in (aa, ee, oo):
        assert 0.0 <= shape.open <= 1.0
        assert 0.0 <= shape.spread <= 1.0
        assert 0.0 <= shape.round <= 1.0

    assert aa.open > ee.open
    assert aa.open > oo.open
    assert ee.spread > oo.spread
    assert oo.round > ee.round


def test_speech_player_emits_formant_fields_in_output_level() -> None:
    class _FakeStdin:
        def write(self, data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdin()
            self.returncode: int | None = None

        def kill(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            await asyncio.sleep(0.05)
            self.returncode = 0
            return 0

    class _FakeSynth:
        async def stream(self, text: str):
            pcm = _synth_vowel_pcm16(760.0, 1380.0, duration_s=0.12)
            yield pcm[: len(pcm) // 2]
            yield pcm[len(pcm) // 2 :]

    async def _run() -> list[Event]:
        bus = EventBus("test-session")
        bus.fence.open("op1")
        levels: list[Event] = []
        bus.subscribe(lambda ev: levels.append(ev) if ev.type == "speech.output_level" else None)

        async def _spawn(*args, **kwargs):
            return _FakeProc()

        player = SpeechPlayer(bus, _FakeSynth(), spawn_=_spawn)
        player.enqueue("ahhh", operation_id="op1", turn_id="t1")
        await player.drain("op1")
        await asyncio.sleep(0.05)
        return levels

    levels = asyncio.run(_run())
    assert levels, "Expected at least one speech.output_level event"
    payload = levels[0].payload
    for key in ("rms", "open", "spread", "round"):
        assert key in payload
        assert 0.0 <= float(payload[key]) <= 1.0


def test_presence_model_updates_and_resets_mouth_properties() -> None:
    from PySide6.QtGui import QGuiApplication

    from autum.presence.model import PresenceModel

    app = QGuiApplication.instance() or QGuiApplication([])
    assert app is not None
    model = PresenceModel(Path("/tmp/nonexistent-autum-test.sock"))
    bus = EventBus("s1")
    bus.fence.open("op1")
    model.apply(
        bus.emit(
            "speech.output_level",
            {"rms": 0.2, "open": 0.82, "spread": 0.25, "round": 0.14},
            operation_id="op1",
        )
    )
    assert model.mouthOpen == 0.82
    assert model.mouthSpread == 0.25
    assert model.mouthRound == 0.14

    model.apply(bus.emit("speech.playback_finished", {"reason": "completed"}, operation_id="op1"))
    assert model.mouthOpen == 0.0
    assert model.mouthSpread == 0.0
    assert model.mouthRound == 0.0


def test_face_cloud_item_accepts_mouth_properties_and_renders() -> None:
    from PySide6.QtGui import QGuiApplication, QImage, QPainter

    from autum.presence.cloud_item import FaceCloudItem

    app = QGuiApplication.instance() or QGuiApplication([])
    assert app is not None
    item = FaceCloudItem()
    item.setWidth(200)
    item.setHeight(200)
    item.setProperty("orbRadius", 80.0)
    item.setProperty("voice", 0.6)
    item.setProperty("mouthOpen", 0.85)
    item.setProperty("mouthSpread", 0.35)
    item.setProperty("mouthRound", 0.15)
    assert abs(float(item.property("mouthOpen")) - 0.85) < 1e-4
    assert abs(float(item.property("mouthSpread")) - 0.35) < 1e-4
    assert abs(float(item.property("mouthRound")) - 0.15) < 1e-4

    img = QImage(200, 200, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    painter = QPainter(img)
    try:
        item.paint(painter)
    finally:
        painter.end()
    # Verify non-empty rendered alpha
    raw = bytes(img.constBits())
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(200, 200, 4)
    assert int(arr[:, :, 3].max()) > 50


# ----- Review fix regression tests (sub-hop flicker & odd-byte alignment) -----


def test_formant_tracker_holds_shape_across_sub_hop_chunks_and_odd_bytes() -> None:
    tracker = FormantTracker(SPEECH_RATE)
    pcm = _synth_vowel_pcm16(760.0, 1380.0, duration_s=0.12)
    # Prime tracker with initial 35 ms so a full window completes
    prime_bytes = int(SPEECH_RATE * 0.035) * 2
    first = tracker.push_pcm16(pcm[:prime_bytes])
    assert first.open > 0.2

    # Feed 5 ms sub-hop chunks (including an odd byte split across two chunks!)
    sub_bytes = int(SPEECH_RATE * 0.005) * 2  # 240 bytes = 5 ms
    rest = pcm[prime_bytes:]
    s1 = tracker.push_pcm16(rest[: sub_bytes - 1])  # odd length!
    s2 = tracker.push_pcm16(rest[sub_bytes - 1 : sub_bytes * 2])
    assert s1.open > 0.2, "Sub-hop chunk must not flicker to zero"
    assert s2.open > 0.2, "Odd-byte carry must preserve sample alignment"
