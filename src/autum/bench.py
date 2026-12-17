"""Offline reproducible latency benchmark harness (`autum bench` / `python3 -m autum bench`).

Runs Autum's real EventBus, EarlyTranscriber, InstantDispatcher, ToolRegistry,
and Runtime against seeded simulated ASR / LLM / TTS timings with zero network,
microphone, or GPU dependencies.

Measures 6 clocks in milliseconds from end-of-speech:
- `asr_ms`         : end-of-speech -> final `audio.transcribed`
- `first_token_ms` : end-of-speech -> first `conversation.response_chunk`
- `action_ms`      : end-of-speech -> `agent.tool_completed` (tool scenarios)
- `first_audio_ms` : end-of-speech -> `speech.playback_started`
- `done_ms`        : end-of-speech -> `conversation.response_finished`
- `cancel_ms`      : cancel request -> `operation.cancelled` (`barge_in` scenario)
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import random
import struct
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from autum.audio import MIC_RATE, highpass_pcm, wav_bytes
from autum.bus import EventBus
from autum.capabilities import build_default_registry
from autum.early_asr import EarlyTranscriber
from autum.events import Event, Provenance, new_id
from autum.instant import InstantDispatcher
from autum.runtime import Mode, Runtime
from autum.tools import ToolCall

ALL_SCENARIOS: tuple[str, ...] = (
    "instant_time",
    "instant_timer",
    "early_asr_chat",
    "baseline_asr_chat",
    "tool_turn",
    "barge_in",
)


@dataclass(frozen=True)
class BenchConfig:
    runs: int = 8
    seed: int = 1
    asr_ms: float = 65.0
    llm_ttft_ms: float = 180.0
    llm_tail_ms: float = 25.0
    tts_first_ms: float = 40.0
    trail_pause_ms: float = 340.0
    early_pause_ms: int = 220
    jitter: float = 0.12
    scenarios: tuple[str, ...] = ALL_SCENARIOS


@dataclass
class RunMeasurement:
    scenario: str
    run_index: int
    ok: bool
    asr_ms: float | None = None
    first_token_ms: float | None = None
    action_ms: float | None = None
    first_audio_ms: float | None = None
    done_ms: float | None = None
    cancel_ms: float | None = None
    llm_calls: int = 0
    early_hit: bool = False


def _jittered_s(rng: random.Random, base_ms: float, jitter: float) -> float:
    if base_ms <= 0:
        return 0.0
    factor = 1.0 + rng.uniform(-jitter, jitter)
    return max(0.0, (base_ms * factor) / 1000.0)


def _synth_pcm_tone(duration_ms: float, amplitude: int = 4000, freq_hz: float = 220.0) -> bytes:
    n = max(1, int(MIC_RATE * duration_ms / 1000.0))
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / MIC_RATE))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


def _synth_pcm_silence(duration_ms: float) -> bytes:
    n = max(1, int(MIC_RATE * duration_ms / 1000.0))
    return b"\x00\x00" * n


class _SimTranscriber:
    def __init__(self, text: str, rng: random.Random, asr_ms: float, jitter: float) -> None:
        self.text = text
        self.rng = rng
        self.asr_ms = asr_ms
        self.jitter = jitter
        self.calls = 0

    async def transcribe(self, _wav: bytes) -> str:
        self.calls += 1
        await asyncio.sleep(_jittered_s(self.rng, self.asr_ms, self.jitter))
        return self.text


class _SimInference:
    def __init__(
        self,
        rng: random.Random,
        ttft_ms: float,
        tail_ms: float,
        jitter: float,
        *,
        tool_call: ToolCall | None = None,
        reply_chunks: Sequence[str] = ("Everything is ready. ", "How can I help next?"),
        slow_stream: bool = False,
    ) -> None:
        self.rng = rng
        self.ttft_ms = ttft_ms
        self.tail_ms = tail_ms
        self.jitter = jitter
        self.tool_call = tool_call
        self.reply_chunks = list(reply_chunks)
        self.slow_stream = slow_stream
        self.calls = 0

    async def stream(
        self,
        messages: Sequence[Any],
        *,
        operation_id: str,
        tools: Any = None,
        reasoning_effort_override: Any = None,
    ) -> AsyncIterator[Any]:
        self.calls += 1
        await asyncio.sleep(_jittered_s(self.rng, self.ttft_ms, self.jitter))
        if self.tool_call is not None and self.calls == 1:
            yield self.tool_call
            return
        for chunk in self.reply_chunks:
            yield chunk
            if self.slow_stream:
                await asyncio.sleep(0.5)
            else:
                await asyncio.sleep(_jittered_s(self.rng, self.tail_ms, self.jitter))


class _SimSpeech:
    def __init__(self, bus: EventBus, rng: random.Random, first_ms: float, jitter: float) -> None:
        self.bus = bus
        self.rng = rng
        self.first_ms = first_ms
        self.jitter = jitter
        self._op: str | None = None
        self._turn: str | None = None
        self._started = False
        self._start_task: asyncio.Task[None] | None = None
        self._queued: list[str] = []
        self._played: list[str] = []
        self._drain_event = asyncio.Event()

    def enqueue(self, text: str, *, operation_id: str, turn_id: str | None) -> None:
        if operation_id != self._op:
            if self._start_task is not None and not self._start_task.done():
                self._start_task.cancel()
            self._start_task = None
            self._op = operation_id
            self._turn = turn_id
            self._started = False
            self._queued = []
            self._played = []
            self._drain_event = asyncio.Event()
        self._queued.append(text)
        if not self._started:
            self._started = True
            self._start_task = asyncio.get_running_loop().create_task(self._emit_start(operation_id, turn_id))

    async def _emit_start(self, op_id: str, turn_id: str | None) -> None:
        await asyncio.sleep(_jittered_s(self.rng, self.first_ms, self.jitter))
        if self._op == op_id:
            self._played.extend(self._queued)
            self.bus.emit("speech.playback_started", turn_id=turn_id, operation_id=op_id)
            self._drain_event.set()

    async def drain(self, operation_id: str) -> None:
        if self._op != operation_id:
            return
        await self._drain_event.wait()
        if self._op == operation_id:
            self.bus.emit(
                "speech.playback_finished",
                {"reason": "completed"},
                turn_id=self._turn,
                operation_id=operation_id,
            )

    def stop(self) -> str:
        op, turn = self._op, self._turn
        heard = " ".join(self._played)
        if self._start_task is not None and not self._start_task.done():
            self._start_task.cancel()
        self._start_task = None
        self._op = None
        self._turn = None
        self._drain_event.set()
        if op is not None and self._started:
            self.bus.emit(
                "speech.playback_finished",
                {"reason": "cancelled"},
                turn_id=turn,
                operation_id=op,
            )
        return heard


def _scenario_timeout_s(cfg: BenchConfig) -> float:
    worst_ms = (
        cfg.asr_ms
        + 3.0 * cfg.llm_ttft_ms
        + 4.0 * cfg.llm_tail_ms
        + cfg.tts_first_ms
    ) * (1.0 + max(0.0, cfg.jitter))
    return max(5.0, (worst_ms / 1000.0) + 5.0)


async def _run_single(scenario: str, run_index: int, cfg: BenchConfig, rng: random.Random) -> RunMeasurement:
    bus = EventBus(f"bench-{new_id()[:8]}")
    events: list[Event] = []
    bus.subscribe(events.append)
    run_timeout_s = _scenario_timeout_s(cfg)

    with tempfile.TemporaryDirectory(prefix="autum_bench_") as tmpdir:
        registry, timers, _notes = build_default_registry(data_dir=Path(tmpdir))
        try:
            if scenario == "barge_in":
                speech = _SimSpeech(bus, rng, cfg.tts_first_ms, cfg.jitter)
                inf = _SimInference(
                    rng,
                    ttft_ms=min(cfg.llm_ttft_ms, 25.0),
                    tail_ms=cfg.llm_tail_ms,
                    jitter=cfg.jitter,
                    reply_chunks=("First spoken sentence here.", "Second sentence that should be cut off."),
                    slow_stream=True,
                )
                rt = Runtime(bus, inf, speech, mode=Mode.HANDS_FREE, direct_audio=False, tools=registry)
                playback_ready = asyncio.Event()
                bus.subscribe(lambda ev: playback_ready.set() if ev.type == "speech.playback_started" else None)
                rt.submit_text("Tell me a long story")
                await asyncio.wait_for(playback_ready.wait(), timeout=run_timeout_s)
                t0_ns = time.monotonic_ns()
                cancelled = await rt.cancel("barge_in")
                await rt.wait_until_settled()
                cancel_ev = next((e for e in events if e.type == "operation.cancelled"), None)
                cancel_ms = (
                    round((cancel_ev.mono_ns - t0_ns) / 1e6, 2)
                    if cancel_ev is not None
                    else round((time.monotonic_ns() - t0_ns) / 1e6, 2)
                )
                return RunMeasurement(
                    scenario=scenario,
                    run_index=run_index,
                    ok=bool(cancelled and cancel_ev is not None),
                    cancel_ms=cancel_ms,
                    llm_calls=inf.calls,
                )

            utterance_map = {
                "instant_time": "what time is it",
                "instant_timer": "set a timer for 5 minutes",
                "early_asr_chat": "Explain why PipeWire is low latency",
                "baseline_asr_chat": "Explain why PipeWire is low latency",
                "tool_turn": "Check my active timers right now",
            }
            utterance = utterance_map[scenario]
            use_early = scenario in ("early_asr_chat", "instant_time", "instant_timer")
            use_instant = scenario in ("instant_time", "instant_timer")
            tool_call = (
                ToolCall(id="tc_bench_1", name="list_timers", arguments={})
                if scenario == "tool_turn"
                else None
            )

            tx = _SimTranscriber(utterance, rng, cfg.asr_ms, cfg.jitter)
            inf = _SimInference(rng, cfg.llm_ttft_ms, cfg.llm_tail_ms, cfg.jitter, tool_call=tool_call)
            speech = _SimSpeech(bus, rng, cfg.tts_first_ms, cfg.jitter)
            dispatcher = InstantDispatcher(
                now_fn=lambda: dt.datetime(2026, 12, 17, 9, 30, tzinfo=dt.timezone.utc),
            )
            rt = Runtime(
                bus,
                inf,
                speech,
                mode=Mode.PUSH_TO_TALK,
                direct_audio=False,
                transcriber=tx,
                tools=registry,
                instant_commands=use_instant,
                instant_dispatcher=dispatcher,
            )

            # Build synthetic utterance PCM: 224 ms speech + trailing pause.
            speech_pcm = _synth_pcm_tone(224.0)
            pause_pcm = _synth_pcm_silence(cfg.trail_pause_ms)
            full_pcm = speech_pcm + pause_pcm
            wav = wav_bytes(highpass_pcm(full_pcm, MIC_RATE), MIC_RATE)

            turn_id = new_id()
            bus.emit("audio.speech_started", {"mode": "push_to_talk"}, provenance=Provenance.USER, turn_id=turn_id)

            early_text: str | None = None
            early_hit = False
            if use_early:
                early = EarlyTranscriber(
                    transcriber=tx,
                    wav_encoder=lambda raw: wav_bytes(highpass_pcm(raw, MIC_RATE), MIC_RATE),
                    rate=MIC_RATE,
                    pause_ms=cfg.early_pause_ms,
                )
                buf = bytearray()
                # Feed speech frames, then pause frames; sleep the post-trigger remainder
                # of the trailing pause so speculative ASR runs concurrently just like live mic capture!
                chunk_bytes = 1024  # 32 ms
                buf.extend(speech_pcm)
                early.feed(speech_pcm, buf)
                triggered_at_ms: float | None = None
                fed_pause_ms = 0.0
                for off in range(0, len(pause_pcm), chunk_bytes):
                    piece = pause_pcm[off : off + chunk_bytes]
                    buf.extend(piece)
                    fed_pause_ms += (len(piece) / (MIC_RATE * 2)) * 1000.0
                    if early.feed(piece, buf) and triggered_at_ms is None:
                        triggered_at_ms = fed_pause_ms
                if triggered_at_ms is not None:
                    rem_ms = max(0.0, cfg.trail_pause_ms - triggered_at_ms)
                    if rem_ms > 0:
                        await asyncio.sleep(rem_ms / 1000.0)
                eos_ns = time.monotonic_ns()
                ended = bus.emit("audio.speech_ended", {"confidence": 1.0}, provenance=Provenance.USER, turn_id=turn_id)
                early_text, early_hit = await early.take()
            else:
                eos_ns = time.monotonic_ns()
                ended = bus.emit("audio.speech_ended", {"confidence": 1.0}, provenance=Provenance.USER, turn_id=turn_id)

            rt.submit_speech(turn_id, wav, ended, early_text=early_text if early_hit else None)
            await asyncio.wait_for(rt.wait_until_settled(), timeout=run_timeout_s)

            tx_ev = next((e for e in events if e.type == "audio.transcribed" and e.payload.get("final")), None)
            chunk_ev = next((e for e in events if e.type == "conversation.response_chunk"), None)
            tool_ev = next((e for e in events if e.type == "agent.tool_completed"), None)
            audio_ev = next((e for e in events if e.type == "speech.playback_started"), None)
            done_ev = next((e for e in events if e.type == "conversation.response_finished"), None)

            def _delta(ev: Event | None) -> float | None:
                return round(max(0.0, (ev.mono_ns - eos_ns) / 1e6), 2) if ev is not None else None

            ok = done_ev is not None and bool(done_ev.payload.get("text"))
            if scenario in ("instant_time", "instant_timer"):
                ok = ok and inf.calls == 0
            if scenario in ("instant_timer", "tool_turn"):
                ok = ok and tool_ev is not None

            return RunMeasurement(
                scenario=scenario,
                run_index=run_index,
                ok=ok,
                asr_ms=_delta(tx_ev),
                first_token_ms=_delta(chunk_ev),
                action_ms=_delta(tool_ev),
                first_audio_ms=_delta(audio_ev),
                done_ms=_delta(done_ev),
                llm_calls=inf.calls,
                early_hit=early_hit,
            )
        finally:
            timers.stop_all()


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def summarize_results(measurements: Sequence[RunMeasurement]) -> dict[str, dict[str, Any]]:
    by_scenario: dict[str, list[RunMeasurement]] = {}
    for m in measurements:
        by_scenario.setdefault(m.scenario, []).append(m)

    summary: dict[str, dict[str, Any]] = {}
    for name, items in by_scenario.items():
        row: dict[str, Any] = {
            "runs": len(items),
            "success": sum(1 for x in items if x.ok),
            "avg_llm_calls": round(sum(x.llm_calls for x in items) / max(1, len(items)), 2),
            "early_hits": sum(1 for x in items if x.early_hit),
        }
        for field in ("asr_ms", "first_token_ms", "action_ms", "first_audio_ms", "done_ms", "cancel_ms"):
            vals = [getattr(x, field) for x in items if getattr(x, field) is not None]
            row[field] = {
                "p50": _percentile(vals, 0.50),
                "p95": _percentile(vals, 0.95),
            }
        summary[name] = row
    return summary


def format_markdown_table(summary: dict[str, dict[str, Any]], cfg: BenchConfig) -> str:
    def _fmt(entry: dict[str, Any], key: str) -> str:
        d = entry.get(key) or {}
        p50, p95 = d.get("p50"), d.get("p95")
        if p50 is None:
            return "-"
        return f"{p50:.1f} / {p95:.1f}"

    lines = [
        f"Autum offline latency benchmark (runs={cfg.runs}, seed={cfg.seed}, "
        f"sim_asr={cfg.asr_ms:.0f}ms, sim_llm={cfg.llm_ttft_ms:.0f}ms, sim_tts={cfg.tts_first_ms:.0f}ms)",
        "",
        "| scenario | asr p50/p95 (ms) | 1st token p50/p95 | action p50/p95 | 1st audio p50/p95 | done p50/p95 | cancel p50/p95 | llm calls | ok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary.items():
        lines.append(
            f"| {name} | {_fmt(row, 'asr_ms')} | {_fmt(row, 'first_token_ms')} | {_fmt(row, 'action_ms')} "
            f"| {_fmt(row, 'first_audio_ms')} | {_fmt(row, 'done_ms')} | {_fmt(row, 'cancel_ms')} "
            f"| {row['avg_llm_calls']:.1f} | {row['success']}/{row['runs']} |"
        )
    return "\n".join(lines)


async def run_benchmark(cfg: BenchConfig) -> tuple[list[RunMeasurement], dict[str, dict[str, Any]]]:
    rng = random.Random(cfg.seed)
    measurements: list[RunMeasurement] = []
    for scenario in cfg.scenarios:
        if scenario not in ALL_SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(ALL_SCENARIOS)}")
        for i in range(cfg.runs):
            measurements.append(await _run_single(scenario, i, cfg, rng))
    return measurements, summarize_results(measurements)


def _finite_nonneg(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite non-negative number (got {raw!r})")
    return val


def parse_bench_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="autum bench", description="Offline reproducible latency benchmark harness")
    parser.add_argument("--runs", type=int, default=8, help="Runs per scenario (default: 8)")
    parser.add_argument("--seed", type=int, default=1, help="RNG seed for deterministic jitter (default: 1)")
    parser.add_argument("--asr-ms", type=_finite_nonneg, default=65.0, help="Simulated local ASR latency in ms")
    parser.add_argument("--llm-ms", type=_finite_nonneg, default=180.0, help="Simulated LLM first-token latency in ms")
    parser.add_argument("--tts-ms", type=_finite_nonneg, default=40.0, help="Simulated TTS first-audio latency in ms")
    parser.add_argument("--pause-ms", type=_finite_nonneg, default=340.0, help="Trailing pause before end-of-speech in ms")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=",".join(ALL_SCENARIOS),
        help=f"Comma-separated scenarios ({', '.join(ALL_SCENARIOS)})",
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write full JSON benchmark report")
    args = parser.parse_args(argv)
    chosen = tuple(s.strip() for s in args.scenarios.split(",") if s.strip())
    unknown = [s for s in chosen if s not in ALL_SCENARIOS]
    if unknown:
        parser.error(f"unknown scenario(s): {', '.join(unknown)}; valid: {', '.join(ALL_SCENARIOS)}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_bench_args(argv)
    scenarios = tuple(s.strip() for s in args.scenarios.split(",") if s.strip())
    cfg = BenchConfig(
        runs=max(1, args.runs),
        seed=args.seed,
        asr_ms=max(0.0, args.asr_ms),
        llm_ttft_ms=max(0.0, args.llm_ms),
        tts_first_ms=max(0.0, args.tts_ms),
        trail_pause_ms=max(0.0, args.pause_ms),
        scenarios=scenarios or ALL_SCENARIOS,
    )
    measurements, summary = asyncio.run(run_benchmark(cfg))
    print(format_markdown_table(summary, cfg))
    if args.json is not None:
        report = {
            "config": asdict(cfg),
            "summary": summary,
            "runs": [asdict(m) for m in measurements],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    all_ok = all(m.ok for m in measurements)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
