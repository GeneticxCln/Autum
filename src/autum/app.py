"""Run Autum in the background: a bubble in the screen corner is her only face.

    PYTHONPATH=src python3 -m autum

Hold the talk key (KDE asks you to confirm it the first time) or hold the
bubble, speak, and let go. Pressing it while Autum speaks interrupts her.
Everything runs locally: Ollama on localhost and PipeWire for audio.
Nothing is recorded to disk. Stop Autum with Ctrl+C or by ending the process.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import importlib.util
import logging
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

import httpx

from autum import __version__
from autum.audio import (
    MIC_HELP,
    EchoCanceller,
    HandsFreeInput,
    MuteMonitor,
    SpeechPlayer,
    VoiceInput,
    check_microphone,
    read_source_muted,
)
from autum.bus import EventBus
from autum.capabilities import build_default_registry, default_data_dir
from autum.config import Config
from autum.diagnostics import (
    DiagnosticsLog,
    SelfDiagnostics,
    TranscriptLog,
    gpu_vram_gb,
    query_ollama_models,
    register_diagnostic_capabilities,
)
from autum.events import Provenance, new_id
from autum.grounding import register_web_search_capabilities
from autum.hotkey import PushToTalkKey
from autum.integrations import IntegrationContext, IntegrationManager
from autum.integrations.linux_desktop import LinuxDesktopIntegration
from autum.logging import configure_logging
from autum.memory import (
    CONSOLIDATION_SYSTEM_PROMPT,
    MemoryStore,
    build_consolidation_prompt,
    consolidate_extracted_facts,
    parse_extracted_facts,
    register_memory_capabilities,
    should_consolidate_turn,
)
from autum.ollama import (
    ModelSwapper,
    OmniChat,
    OmniSpeech,
    OmniTranscriber,
    check_ready,
    model_candidates,
    preload,
    release_models,
    resolve_reasoning_effort,
    resolve_speech_model,
    unload,
)
from autum.perception import OllamaVision, register_perception_capabilities
from autum.personas import (
    CORE_INVARIANTS,
    DEFAULT_PERSONA,
    Persona,
    PersonaStore,
    StylePreferences,
    compose_persona_layer,
    compose_system_prompt,
)
from autum.runtime import Mode, Runtime, State
from autum.speech_cpp import (
    DEFAULT_ASR_PROMPT,
    RoutedSpeech,
    RoutedTranscriber,
    SpeechCppSpeech,
    SpeechCppTranscriber,
    check_speech_cpp_ready,
)
from autum.tools import ApprovalGate
from autum.transport import EventServer
from autum.vad import SileroVad, TurnDetector

_logger = logging.getLogger("autum.app")

# Backwards-compatible default persona prompt (composed from DEFAULT_PERSONA + CORE_INVARIANTS).
PERSONA = f"{compose_persona_layer(DEFAULT_PERSONA, DEFAULT_PERSONA.default_style())} {CORE_INVARIANTS}"


async def run_turn_consolidation(
    memory: MemoryStore,
    chat: Any,
    user_text: str,
    assistant_text: str,
    *,
    stop: asyncio.Event | None = None,
) -> list[str]:
    """Run one background post-turn memory consolidation with a fresh transactional snapshot
    and privacy-safe structured exception logging (never logs raw user utterances or personal facts)."""
    memory_modified = False
    persistence_failed = False
    phase = "snapshot"
    try:
        prompt_existing = memory.list_all()
        phase = "extract"
        raw = await chat.complete_json(
            CONSOLIDATION_SYSTEM_PROMPT,
            build_consolidation_prompt(user_text, assistant_text, prompt_existing),
        )
        if stop is not None and stop.is_set():
            return []
        phase = "parse"
        parsed = parse_extracted_facts(raw)
        if not parsed:
            return []
        phase = "commit"
        applied = consolidate_extracted_facts(
            memory,
            parsed,
            user_text=user_text,
            assistant_text=assistant_text,
        )
        memory_modified = bool(applied)
        if memory.backup_stale:
            _logger.warning(
                "memory consolidation committed primary state with stale backup "
                "(subsystem=memory.consolidation operation=consolidate_turn "
                "memory_modified=%s persistence_failed=%s backup_stale=%s)",
                memory_modified,
                False,
                True,
            )
        return applied
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        persistence_failed = phase == "commit" and isinstance(exc, OSError)
        _logger.warning(
            "background memory consolidation failed "
            "(subsystem=memory.consolidation operation=consolidate_turn phase=%s "
            "exc_type=%s memory_modified=%s persistence_failed=%s backup_stale=%s)",
            phase,
            type(exc).__name__,
            memory_modified,
            persistence_failed,
            memory.backup_stale,
            exc_info=True,
        )
        return []


def log(message: str) -> None:
    _logger.info("%s", message)


def system_prompt(
    persona: Persona | None = None,
    style: StylePreferences | None = None,
    *,
    awareness: str = "",
) -> str:
    """Built per turn with stable prefix so Ollama's tool-schema KV cache stays hot."""
    return compose_system_prompt(persona or DEFAULT_PERSONA, style, awareness=awareness)


def command_handler(
    runtime: Runtime,
    voice: VoiceInput,
    hands_free: HandsFreeInput | Callable[[], HandsFreeInput] | None = None,
    on_reload: Callable[[], asyncio.Future | Any] | None = None,
    on_reload_bubble: Callable[[], asyncio.Future | Any] | None = None,
    on_close_bubble: Callable[[], asyncio.Future | Any] | None = None,
    peek_hands_free: Callable[[], HandsFreeInput | None] | None = None,
    on_emergency_stop: Callable[[], Any] | None = None,
    on_set_control_mode: Callable[[str], Any] | None = None,
):
    """User actions from the bubble (validated by the transport)."""
    hf_instance: HandsFreeInput | None = hands_free if not callable(hands_free) else None

    def get_hands_free() -> HandsFreeInput | None:
        nonlocal hf_instance
        if hf_instance is None and callable(hands_free):
            hf_instance = hands_free()
        return hf_instance

    def existing_hands_free() -> HandsFreeInput | None:
        nonlocal hf_instance
        if hf_instance is None and peek_hands_free is not None:
            hf_instance = peek_hands_free()
        return hf_instance

    async def handle(command: dict) -> None:
        waiting = getattr(runtime, "state", None) is State.WAITING_FOR_APPROVAL
        match command["command"]:
            case "talk_start":
                if getattr(runtime, "mode", Mode.PUSH_TO_TALK) in (Mode.HANDS_FREE, Mode.WAKE_WORD) and not waiting:
                    await runtime.cancel("push_to_talk")
                else:
                    await voice.start()
            case "talk_finish":
                if getattr(voice, "capturing", False) or getattr(runtime, "mode", Mode.PUSH_TO_TALK) is Mode.PUSH_TO_TALK or waiting:
                    await voice.finish()
            case "talk_auto_finish":
                enable_fn = getattr(voice, "enable_auto_finish", None)
                if callable(enable_fn) and getattr(voice, "capturing", False):
                    enable_fn()
            case "talk_abort":
                await voice.abort()
            case "stop":
                if on_emergency_stop is not None:
                    on_emergency_stop()
                await voice.abort()
                await runtime.cancel()
            case "text":
                await voice.abort()
                runtime.submit_text(command["text"])
            case "approve":
                runtime.resolve_approval("yes", provenance=Provenance.USER, source="command")
            case "deny":
                runtime.resolve_approval("no", provenance=Provenance.USER, source="command")
            case "observe":
                await voice.abort()
                path = command["path"]
                question = command.get("question")
                prompt = (
                    f"Inspect the user-supplied file at {path} and answer: {question}"
                    if question
                    else f"Inspect the user-supplied file at {path} and tell me what you observe."
                )
                runtime.submit_text(prompt)
            case "set_mode":
                target_mode = Mode(command["mode"])
                if target_mode in (Mode.HANDS_FREE, Mode.WAKE_WORD):
                    hf = get_hands_free()
                    if hf is not None:
                        await voice.abort()
                        runtime.set_mode(target_mode)
                        await hf.start()
                elif target_mode is Mode.PUSH_TO_TALK:
                    hf = existing_hands_free()
                    if hf is not None:
                        await hf.stop()
                    runtime.set_mode(Mode.PUSH_TO_TALK)
            case "set_control_mode":
                if on_set_control_mode is not None:
                    res_cm = on_set_control_mode(str(command["mode"]))
                    if asyncio.iscoroutine(res_cm):
                        await res_cm
            case "reload_config":
                if on_reload is not None:
                    res = on_reload()
                    if asyncio.iscoroutine(res):
                        await res
            case "reload_bubble":
                if on_reload is not None:
                    res = on_reload()
                    if asyncio.iscoroutine(res):
                        await res
                if on_reload_bubble is not None:
                    res_b = on_reload_bubble()
                    if asyncio.iscoroutine(res_b):
                        await res_b
            case "close_bubble":
                await voice.abort()
                await runtime.cancel()
                if on_close_bubble is not None:
                    res_c = on_close_bubble()
                    if asyncio.iscoroutine(res_c):
                        await res_c

    return handle


async def wait_for_startup_preload(
    preload_models: Awaitable[None], stop: asyncio.Event
) -> tuple[bool, Exception | None]:
    """Run the startup model load until it ends or Autum is asked to stop.

    Returns (stopped, error). A failed load is returned rather than raised, so
    Autum keeps running and reports it, as a failed settings reload does.
    """
    preload_task = asyncio.ensure_future(preload_models)
    stop_waiter = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({preload_task, stop_waiter}, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        preload_task.cancel()
        raise
    finally:
        stop_waiter.cancel()
    if stop.is_set():
        preload_task.cancel()
        try:
            await preload_task
        except (asyncio.CancelledError, Exception):
            pass
        return True, None
    try:
        await preload_task
    except Exception as exc:
        return False, exc
    return False, None


async def start_bubble(config_path: Path | None = None) -> asyncio.subprocess.Process | None:
    """The bubble runs as its own process; Autum keeps working without it."""
    if importlib.util.find_spec("PySide6") is None:
        log("the bubble needs PySide6, which is not installed")
        return None
    env = dict(os.environ)
    from autum.presence import has_layer_shell

    if env.get("WAYLAND_DISPLAY") and has_layer_shell():
        # Native Wayland with wlr-layer-shell pins the cloud to the corner
        # across all virtual desktops and windows without taskbar entries.
        env["QT_QPA_PLATFORM"] = "wayland"
    elif env.get("DISPLAY"):
        # Fallback for X11 or Wayland compositors without layer-shell-qt.
        env["QT_QPA_PLATFORM"] = "xcb"
    cmd = [sys.executable, "-m", "autum.presence"]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, env=env,
    )
    try:
        await asyncio.wait_for(proc.wait(), 1.5)
        log("the bubble could not start")
        return None
    except asyncio.TimeoutError:
        return proc  # still running: it started
    except asyncio.CancelledError:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 1.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        raise


class BubbleSupervisor:
    """Keeps the optional visual presence alive without coupling runtime stability to it."""

    def __init__(
        self,
        bus: EventBus,
        starter: Callable[[], asyncio.Future] = start_bubble,
        *,
        restart_delay_s: float = 2.0,
        max_restarts: int = 5,
    ) -> None:
        self.bus = bus
        self.starter = starter
        self.restart_delay_s = restart_delay_s
        self.max_restarts = max_restarts
        self.proc: asyncio.subprocess.Process | None = None
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._op_lock = asyncio.Lock()

    async def start(self) -> None:
        async with self._op_lock:
            await self._start_unlocked()

    async def _start_unlocked(self) -> None:
        self.proc = await self.starter()
        if self.proc is not None:
            self._task = asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        restarts = 0
        while not self._stop.is_set():
            if self.proc is not None:
                waiter = asyncio.create_task(self.proc.wait())
                stopper = asyncio.create_task(self._stop.wait())
                done, pending = await asyncio.wait({waiter, stopper}, return_when=asyncio.FIRST_COMPLETED)
                for p in pending:
                    p.cancel()
                if self._stop.is_set():
                    return
                code = waiter.result()
                self.proc = None
                restarts += 1
                self.bus.emit(
                    "runtime.component_error",
                    {"component": "presence", "error": f"visual presence exited unexpectedly (code {code})"},
                )
            else:
                restarts += 1
            if restarts > self.max_restarts:
                log("visual presence crashed repeatedly; continuing without it")
                return
            await asyncio.sleep(self.restart_delay_s)
            if self._stop.is_set():
                return
            self.proc = await self.starter()
            if self.proc is not None:
                self.bus.emit("runtime.component_recovered", {"component": "presence"})

    async def reload(self) -> None:
        """Restart the visual presence process cleanly without logging a crash."""
        async with self._op_lock:
            await self._stop_unlocked()
            self._stop.clear()
            await self._start_unlocked()

    async def stop(self) -> None:
        async with self._op_lock:
            await self._stop_unlocked()

    async def _stop_unlocked(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self.proc is not None and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 3.0)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.proc = None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python3 -m autum")
    parser.add_argument(
        "--version",
        action="version",
        version=f"Autum {__version__}",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to TOML configuration file (default: ~/.config/autum/config.toml)",
    )
    parser.add_argument(
        "--hands-free",
        action="store_true",
        default=None,
        help="Start in hands-free mode with Silero VAD turn detection and voice barge-in",
    )
    parser.add_argument(
        "--wake-word",
        action="store_true",
        default=None,
        help="Start in wake-word mode (only responds when you say 'Autum' / 'Hey Autum')",
    )
    parser.add_argument(
        "--aec",
        action="store_true",
        default=None,
        help="Load PipeWire WebRTC echo cancellation for speaker use in hands-free mode",
    )
    parser.add_argument(
        "--silence-ms",
        type=int,
        default=None,
        help="Hands-free end-of-turn silence threshold in milliseconds",
    )
    parser.add_argument(
        "--barge-in-ms",
        type=int,
        default=None,
        help="Hands-free speech duration in milliseconds required to interrupt Autum",
    )
    parser.add_argument(
        "--hotkey",
        action="store_true",
        default=False,
        help="Optional: register a desktop global push-to-talk shortcut via XDG GlobalShortcuts",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        default=False,
        help="Send an immediate stop / emergency-stop command to a running Autum instance and exit",
    )
    return parser.parse_args(argv)


async def setup_audio_targets(
    *,
    use_aec: bool,
    in_target: str | None,
    out_target: str | None,
    make_aec: Callable[[], EchoCanceller] = EchoCanceller,
    check_mic: Callable[..., Awaitable[bool]] = check_microphone,
    log_fn: Callable[[str], None] = log,
) -> tuple[EchoCanceller | None, str | None, str | None, bool]:
    """Validate microphone capture before loading PipeWire AEC and roll back AEC if it stalls.

    Prevents `module-echo-cancel` from coupling a dead/stalled microphone into the same
    PipeWire clock group as the user's speakers (which would otherwise stall browser/desktop playback).
    """
    raw_mic_ok = await check_mic(target=in_target)
    if not use_aec:
        if not raw_mic_ok:
            log_fn(f"WARNING: {MIC_HELP}")
        return None, in_target, out_target, raw_mic_ok

    if not raw_mic_ok:
        log_fn(f"WARNING: {MIC_HELP}")
        log_fn("skipping PipeWire AEC because the microphone is not streaming (avoids stalling speaker playback).")
        return None, in_target, out_target, False

    try:
        aec = make_aec(source_master=in_target, sink_master=out_target)  # type: ignore[call-arg]
    except TypeError:
        aec = make_aec()
    if not await aec.start():
        log_fn("could not start PipeWire echo cancellation; continuing without AEC")
        return None, in_target, out_target, True

    try:
        aec_mic_ok = await check_mic(target=aec.source)
    except BaseException:
        try:
            await aec.stop()
        except Exception:
            pass
        raise
    if not aec_mic_ok:
        log_fn("PipeWire AEC source stalled during startup check; unloading AEC to protect speaker playback.")
        await aec.stop()
        return None, in_target, out_target, True

    log_fn("PipeWire WebRTC echo cancellation active.")
    return aec, aec.source, aec.sink, True


async def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stop:
        from autum.__main__ import _send_cli_stop

        return _send_cli_stop()
    try:
        cfg = Config.load(args.config)
    except (OSError, ValueError) as exc:
        configure_logging()
        log(f"configuration error: {exc}")
        return 1
    configure_logging(cfg.log_level)

    if args.hands_free:
        start_mode = Mode.HANDS_FREE
    elif args.wake_word:
        start_mode = Mode.WAKE_WORD
    else:
        start_mode = cfg.mode
    use_continuous = start_mode in (Mode.HANDS_FREE, Mode.WAKE_WORD)
    use_aec = cfg.aec if args.aec is None else bool(args.aec)
    silence_ms = cfg.silence_ms if args.silence_ms is None else args.silence_ms
    barge_in_ms = cfg.barge_in_ms if args.barge_in_ms is None else args.barge_in_ms

    missing = [tool for tool in ("pw-record", "pw-play", "wpctl") if not shutil.which(tool)]
    if use_aec and not shutil.which("pactl"):
        missing.append("pactl")
    if missing:
        log(f"missing PipeWire tools: {', '.join(missing)}")
        return 1
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    aec, in_target, out_target, mic_ok = await setup_audio_targets(
        use_aec=use_aec,
        in_target=cfg.audio_input.strip() or None,
        out_target=cfg.audio_output.strip() or None,
    )

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=3.0)) as client:
            chat_model = cfg.resolved_chat_model()
            vision_model = cfg.resolved_vision_model()
            use_speech_cpp = cfg.voice_backend == "speech_cpp"
            missing_startup_models: list[str] = []
            req_ollama = (chat_model, vision_model) if use_speech_cpp else (cfg.model, chat_model, vision_model)
            for req_model in dict.fromkeys(req_ollama):
                problem = await check_ready(client, model=req_model, base_url=cfg.ollama_url)
                if problem:
                    if problem.startswith("Ollama does not have "):
                        missing_startup_models.append(req_model)
                        log(f"WARNING: {problem}")
                    else:
                        log(problem)
                        return 1

            speech_cpp_problem: str | None = None
            if use_speech_cpp:
                voice_model = cfg.speech_tts_model
                speech_cpp_problem = await check_speech_cpp_ready(
                    client,
                    base_url=cfg.speech_url,
                    tts_model=cfg.speech_tts_model,
                    asr_model=cfg.speech_asr_model,
                    denoise=cfg.speech_denoise,
                )
                if speech_cpp_problem:
                    log(f"WARNING: {speech_cpp_problem}")
            else:
                voice_model = await resolve_speech_model(client, cfg.model, base_url=cfg.ollama_url)
                if voice_model != cfg.model:
                    fallback_problem = await check_ready(client, model=voice_model, base_url=cfg.ollama_url)
                    if fallback_problem:
                        if fallback_problem.startswith("Ollama does not have "):
                            if voice_model not in missing_startup_models:
                                missing_startup_models.append(voice_model)
                            log(f"WARNING: {cfg.model} has no TTS speech weights in Ollama and fallback {voice_model} is not pulled yet.")
                        else:
                            log(f"{cfg.model} has no TTS speech weights in Ollama and fallback {voice_model} is missing: {fallback_problem}")
                            return 1
                    else:
                        log(f"{cfg.model} has no TTS speech weights in Ollama; using {voice_model} for voice audio I/O.")

            chat_effort = await resolve_reasoning_effort(
                client, chat_model, cfg.chat_think, base_url=cfg.ollama_url
            )
            vision_effort = await resolve_reasoning_effort(
                client, vision_model, cfg.chat_think, base_url=cfg.ollama_url
            )
            # Only send raw WAV directly into chat when the omni voice model itself is the chat model;
            # otherwise transcribe speech cleanly into text for the chat model.
            direct_audio = (not use_speech_cpp) and chat_model == voice_model and "omni" in chat_model.lower()

            pinned_models = () if use_speech_cpp else (voice_model,)
            swapper: ModelSwapper | None = None
            if cfg.dynamic_swap and len({m for m in (chat_model, vision_model, cfg.resolved_grounding_model()) if m not in pinned_models}) > 1:
                swapper = ModelSwapper(
                    client,
                    base_url=cfg.ollama_url,
                    pinned=pinned_models,
                    on_swap=lambda new, old: log(f"swapped GPU model {old} -> {new}"),
                )

            bus = EventBus(new_id())
            bus.subscribe(
                lambda e: log(f"{e.payload['component']}: {e.payload['error']}"),
                {"runtime.component_error"},
            )
            bus.subscribe(
                lambda e: log(f"{e.payload['component']}: recovered"),
                {"runtime.component_recovered"},
            )
            mode = start_mode
            runtime_ref: list[Runtime] = []
            memory_ref: list[MemoryStore] = []
            data_dir = cfg.resolved_data_dir() or default_data_dir()
            persona_store = PersonaStore(data_dir / "personas.json")
            active_persona: list[Persona] = [persona_store.resolve(cfg.persona)]
            active_style: list[StylePreferences] = [StylePreferences.from_config(cfg)]

            def build_dynamic_asr_prompt() -> str:
                cur_p = active_persona[0]
                persona_terms = [cur_p.name, *(a.capitalize() for a in cur_p.wake_aliases)]
                base_terms = [t.strip() for t in DEFAULT_ASR_PROMPT.split(",") if t.strip()]
                mem_terms = memory_ref[0].vocabulary_hints(18) if memory_ref else []
                hist_terms = runtime_ref[0].vocabulary_hints(12) if runtime_ref else []
                merged = list(dict.fromkeys([*persona_terms, *base_terms, *mem_terms, *hist_terms]))
                return ", ".join(merged)[:280]

            ollama_voice_init = cfg.model if use_speech_cpp else voice_model
            init_ollama_voice = cfg.voice
            init_speech_voice = cfg.speech_voice
            init_speech_instructions = cfg.speech_instructions
            if cfg.persona_auto_voice and active_persona[0].id != "autum":
                if cfg.voice == Config.voice:
                    init_ollama_voice = active_persona[0].ollama_voice
                if cfg.speech_voice == Config.speech_voice and cfg.speech_instructions == Config.speech_instructions:
                    init_speech_voice = active_persona[0].speech_voice
                    init_speech_instructions = active_persona[0].speech_instructions
            ollama_transcriber = OmniTranscriber(client, model=ollama_voice_init, base_url=cfg.ollama_url)
            ollama_speech = OmniSpeech(
                client,
                model=ollama_voice_init,
                voice=init_ollama_voice,
                base_url=cfg.ollama_url,
                on_fallback=lambda m: setattr(ollama_transcriber, "model", m),
            )
            cpp_transcriber = SpeechCppTranscriber(
                client,
                base_url=cfg.speech_url,
                asr_model=cfg.speech_asr_model,
                prompt_provider=build_dynamic_asr_prompt,
                language=cfg.speech_asr_language,
                denoise=cfg.speech_denoise,
            )
            cpp_speech = SpeechCppSpeech(
                client,
                base_url=cfg.speech_url,
                tts_model=cfg.speech_tts_model,
                voice=init_speech_voice,
                instructions=init_speech_instructions,
            )
            transcriber = RoutedTranscriber(cpp_transcriber if use_speech_cpp else ollama_transcriber)
            speech_synth = RoutedSpeech(cpp_speech if use_speech_cpp else ollama_speech)
            speech = SpeechPlayer(bus, speech_synth, target=out_target)
            registry, timers, _notes = build_default_registry(
                data_dir,
                on_timer_fired=lambda t: runtime_ref[0].announce(f"Your {t.label} timer is done.")
                if runtime_ref
                else None,
            )
            from autum.scheduler import SchedulerEngine, SchedulerStore, register_scheduler_capabilities

            scheduler = SchedulerEngine(
                SchedulerStore(data_dir / "scheduler.json"),
                on_live_reminder=lambda t: runtime_ref[0].announce(f"Reminder: {t.title}.")
                if runtime_ref
                else None,
                on_live_task=lambda t: runtime_ref[0].submit_scheduled_task(t.title, t.instructions)
                if runtime_ref
                else None,
                on_overdue_summary=lambda titles: runtime_ref[0].announce(
                    f"While Autum was closed, you missed scheduled reminders: {', '.join(titles)}."
                )
                if runtime_ref and titles
                else None,
            )
            register_scheduler_capabilities(
                registry,
                scheduler,
                is_observed_turn=lambda val="": runtime_ref[0].is_observed_content(val) if runtime_ref else False,
            )
            from autum.compaction import register_compaction_capability

            register_compaction_capability(
                registry,
                lambda: runtime_ref[0].request_compaction()
                if runtime_ref
                else {"scheduled": False, "turns_to_compact": 0},
            )
            memory = MemoryStore(data_dir / "memory.json")
            memory_ref.append(memory)
            register_memory_capabilities(
                registry,
                memory,
                is_observed_turn=lambda val="": runtime_ref[0].is_observed_content(val) if runtime_ref else False,
            )
            live_allowed_dirs: list[Path] = list(cfg.resolved_allowed_read_dirs())
            live_excluded_windows: list[str] = list(cfg.excluded_windows)
            vision = OllamaVision(
                client,
                model=vision_model,
                base_url=cfg.ollama_url,
                reasoning_effort=vision_effort,
                swapper=swapper,
            )
            set_obs = lambda src: runtime_ref[0].set_observation(src) if runtime_ref else None  # noqa: E731
            end_obs = lambda src: runtime_ref[0].end_observation(src) if runtime_ref else None  # noqa: E731
            register_perception_capabilities(
                registry,
                vision=vision,
                allowed_dirs=live_allowed_dirs,
                set_observation=set_obs,
            )
            active_cfg: list[Config] = [cfg]
            live_control_mode: list[str] = [cfg.control_mode]
            approval_gate = ApprovalGate(
                require_reversible=cfg.require_reversible_approval,
                timeout_s=cfg.approval_timeout_s,
            )

            async def _screen_agent_approval(action_name: str, target: str, level: Any, _op_id: str) -> str:
                req_op = f"sa_ap_{new_id()[:8]}"
                tc_id = f"tc_{req_op}"
                outcome = "denied"
                rt = runtime_ref[0] if runtime_ref else None
                entered_waiting = False
                bus.fence.open(req_op)
                try:
                    registry.audit.record("approval_required", tool=action_name, tool_call_id=tc_id, target=target, level=level.value)
                    bus.emit(
                        "agent.approval_required",
                        {"action": action_name, "target": target, "level": level.value},
                        operation_id=req_op,
                        tool_call_id=tc_id,
                    )
                    pending = approval_gate.open(action=action_name, target=target, level=level, operation_id=req_op, tool_call_id=tc_id)
                    approval_gate.mark_prompt_finished()
                    if rt is not None and rt.state is State.THINKING:
                        rt._set_state(State.WAITING_FOR_APPROVAL, "approval_required")
                        entered_waiting = True
                    outcome = await approval_gate.wait(pending)
                    return outcome
                finally:
                    if rt is not None:
                        rt._approval_turn = None
                        if entered_waiting and rt.state is State.WAITING_FOR_APPROVAL and rt._op is not None:
                            rt._set_state(State.THINKING, f"approval_{outcome}")
                    registry.audit.record("approval_resolved", tool=action_name, tool_call_id=tc_id, outcome=outcome)
                    bus.emit(
                        "agent.approval_resolved",
                        {"outcome": outcome},
                        provenance=Provenance.USER if outcome == "granted" else Provenance.SYSTEM,
                        operation_id=req_op,
                        tool_call_id=tc_id,
                    )
                    bus.fence.close(req_op)

            def _screen_agent_say(txt: str) -> None:
                # Never queue into _pending_announcements (would replay stale updates after cancel).
                log(f"screen_agent: {txt}")

            integrations = IntegrationManager()
            linux_desktop = LinuxDesktopIntegration()
            integrations.add(linux_desktop)
            integrations.load_enabled(
                registry,
                IntegrationContext(
                    vision=vision,
                    allowed_read_dirs=live_allowed_dirs,  # type: ignore[arg-type]
                    excluded_windows=live_excluded_windows,  # type: ignore[arg-type]
                    set_observation=set_obs,
                    end_observation=end_obs,
                    bus=bus,
                    desktop_control_enabled=lambda: active_cfg[0].desktop_control,
                    remote_desktop_enabled=lambda: active_cfg[0].remote_desktop_control,
                    get_control_mode=lambda: live_control_mode[0],
                    approval_gate=approval_gate,
                    request_approval=_screen_agent_approval,
                    on_say=_screen_agent_say,
                    get_grounding_model=lambda: active_cfg[0].grounding_model.strip(),
                    persist_portal_session=lambda: active_cfg[0].persist_portal_session,
                    portal_token_path=data_dir / "portal_restore_token",
                    human_takeover_pause=lambda: active_cfg[0].human_takeover_pause,
                ),
                cfg.enabled_integrations,
            )
            chat = OmniChat(
                client,
                model=chat_model,
                base_url=cfg.ollama_url,
                reasoning_effort=chat_effort,
                swapper=swapper,
                temperature=0.35,
                num_ctx=cfg.chat_num_ctx,
            )
            register_web_search_capabilities(
                registry,
                client=client,
                get_config=lambda: active_cfg[0],
            )

            def live_state_snapshot() -> dict:
                rt = runtime_ref[0] if runtime_ref else None
                cur_cfg = active_cfg[0]
                return {
                    "chat_model": chat.model,
                    "vision_model": vision.model,
                    "grounding_model": cur_cfg.resolved_grounding_model(),
                    "voice_backend": cur_cfg.voice_backend,
                    "voice_model": speech_synth.model,
                    "dynamic_swap": swapper is not None,
                    "mode": rt.mode.value if rt is not None else mode.value,
                    "persona": active_persona[0].id,
                    "state": rt.state.value if rt is not None else "idle",
                    "microphone": rt.microphone if rt is not None else "off",
                    "observation": rt.observation if rt is not None else "none",
                    "allowed_read_dirs": [str(p) for p in live_allowed_dirs],
                }

            diag_log = DiagnosticsLog(data_dir / "diagnostics.jsonl", state_snapshot=live_state_snapshot)
            diag_log.attach_bus(bus)
            transcript_log = TranscriptLog(data_dir / "transcript.jsonl")
            transcript_log.attach_bus(bus)
            if not mic_ok:
                bus.emit("runtime.component_error", {"component": "microphone", "error": MIC_HELP})
            if missing_startup_models:
                bus.emit(
                    "runtime.component_error",
                    {
                        "component": "models",
                        "error": f"Missing Ollama model(s): {', '.join(missing_startup_models)}. Open Settings to pull or pick installed models.",
                    },
                )
            if speech_cpp_problem:
                bus.emit("runtime.component_error", {"component": "speech_cpp", "error": speech_cpp_problem})
            self_diag = SelfDiagnostics(
                diag_log,
                get_config=lambda: active_cfg[0],
                get_live_state=live_state_snapshot,
            )
            register_diagnostic_capabilities(registry, self_diag)

            bg_tasks: set[asyncio.Task[None]] = set()

            async def _consolidate_turn_bg(u_text: str, a_text: str) -> None:
                await asyncio.sleep(0.2)
                if stop.is_set():
                    return
                rt = runtime_ref[0] if runtime_ref else None
                if rt is not None and rt.state not in (State.IDLE, State.LISTENING):
                    return
                await run_turn_consolidation(memory, chat, u_text, a_text, stop=stop)

            def on_turn_completed(u_text: str, a_text: str, was_observed: bool) -> None:
                # Strict §5.1 security: never auto-promote facts from observed turns into USER memory.
                if was_observed or not active_cfg[0].auto_memory:
                    return
                if not should_consolidate_turn(u_text, a_text):
                    return
                t = asyncio.get_running_loop().create_task(_consolidate_turn_bg(u_text, a_text))
                bg_tasks.add(t)
                t.add_done_callback(bg_tasks.discard)

            from autum.instant import InstantDispatcher
            from autum.workflows import WorkflowStore

            instant_dispatcher = InstantDispatcher(workflows=WorkflowStore(data_dir / "workflows.json"))
            runtime = Runtime(
                bus,
                chat,
                speech,
                mode=mode,
                system_prompt=lambda: system_prompt(
                    active_persona[0],
                    active_style[0],
                    awareness=self_diag.awareness_prompt(),
                ),
                max_history=cfg.max_history,
                max_context_chars=cfg.max_context_chars,
                tools=registry,
                approval_gate=approval_gate,
                transcriber=transcriber,
                memory=memory,
                direct_audio=direct_audio,
                on_turn_completed=on_turn_completed,
                wake_aliases=active_persona[0].wake_aliases,
                instant_commands=cfg.instant_commands,
                instant_dispatcher=instant_dispatcher,
            )
            runtime_ref.append(runtime)
            runtime.seed_history(transcript_log.recent(8))
            voice = VoiceInput(bus, runtime, transcriber, target=in_target, early_asr=cfg.early_asr)

            hands_free: HandsFreeInput | None = None

            def make_hands_free() -> HandsFreeInput:
                nonlocal hands_free
                if hands_free is None:
                    detector = TurnDetector(
                        SileroVad(),
                        silence_ms=silence_ms,
                        barge_in_ms=barge_in_ms,
                    )
                    hands_free = HandsFreeInput(
                        bus,
                        runtime,
                        transcriber,
                        detector,
                        target=voice.target,
                        voice_barge_in=False,
                        smart_barge_in=True,
                        post_speech_cooldown_s=0.45,
                        early_asr=active_cfg[0].early_asr,
                        instant_silence_ms=active_cfg[0].instant_silence_ms,
                        is_instant_command=lambda t: active_cfg[0].instant_commands and instant_dispatcher.is_fast_endpoint_match(t),
                    )
                    hands_free.muted = runtime.muted
                return hands_free

            reload_lock = asyncio.Lock()
            startup_preload_pending = bool(missing_startup_models)
            models_errored = bool(missing_startup_models)
            speech_cpp_errored = bool(speech_cpp_problem)
            config_errored = False

            async def reload_live_config() -> None:
                async with reload_lock:
                    await _reload_live_config_locked()

            async def _reload_live_config_locked() -> None:
                nonlocal swapper, silence_ms, barge_in_ms, startup_preload_pending, models_errored, speech_cpp_errored, config_errored
                try:
                    new_cfg = Config.load(args.config)
                except (OSError, ValueError) as exc:
                    config_errored = True
                    bus.emit("runtime.component_error", {"component": "config", "error": str(exc)})
                    return
                configure_logging(new_cfg.log_level)
                old_cfg = active_cfg[0]
                old_base = old_cfg.ollama_url.rstrip("/")
                base = new_cfg.ollama_url.rstrip("/")
                url_changed = base != old_base
                old_use_cpp = old_cfg.voice_backend == "speech_cpp"
                new_use_cpp = new_cfg.voice_backend == "speech_cpp"
                old_chat, old_vis = chat.model, vision.model
                old_ollama_voice = "" if old_use_cpp else ollama_speech.model

                new_chat = new_cfg.resolved_chat_model()
                new_vis = new_cfg.resolved_vision_model()
                chat_changed = (new_chat != old_chat) or url_changed or startup_preload_pending
                vis_changed = (new_vis != old_vis) or url_changed
                voice_backend_changed = new_use_cpp != old_use_cpp
                ollama_voice_changed = (not new_use_cpp) and (
                    voice_backend_changed or new_cfg.model != old_cfg.model or url_changed or startup_preload_pending
                )
                speech_cpp_changed = new_use_cpp and (
                    voice_backend_changed
                    or new_cfg.speech_url != old_cfg.speech_url
                    or new_cfg.speech_tts_model != old_cfg.speech_tts_model
                    or new_cfg.speech_asr_model != old_cfg.speech_asr_model
                    or new_cfg.speech_denoise != old_cfg.speech_denoise
                )

                # Only block reload on missing chat/voice models that actually changed (or on startup retry);
                # an offline optional vision model or stopped speech.cpp server must not abort unrelated edits.
                req_models: list[str] = []
                if chat_changed:
                    req_models.append(new_chat)
                if ollama_voice_changed:
                    req_models.append(new_cfg.model)
                if vis_changed and new_vis not in req_models:
                    req_models.append(new_vis)
                for req_m in dict.fromkeys(req_models):
                    prob = await check_ready(client, model=req_m, base_url=new_cfg.ollama_url)
                    if prob:
                        if req_m == new_vis and new_vis != new_chat and not prob.startswith("Ollama is not running"):
                            log(f"WARNING: optional vision model issue during reload: {prob}")
                            continue
                        config_errored = True
                        bus.emit("runtime.component_error", {"component": "config", "error": prob})
                        return

                speech_cpp_ok = not new_use_cpp
                if new_use_cpp:
                    new_voice = new_cfg.speech_tts_model
                    if speech_cpp_changed or speech_cpp_errored:
                        sc_prob = await check_speech_cpp_ready(
                            client,
                            base_url=new_cfg.speech_url,
                            tts_model=new_cfg.speech_tts_model,
                            asr_model=new_cfg.speech_asr_model,
                            denoise=new_cfg.speech_denoise,
                        )
                        if sc_prob:
                            speech_cpp_errored = True
                            bus.emit("runtime.component_error", {"component": "speech_cpp", "error": sc_prob})
                            if voice_backend_changed:
                                return
                        else:
                            speech_cpp_ok = True
                    else:
                        speech_cpp_ok = True
                else:
                    new_voice = new_cfg.model
                    if ollama_voice_changed or not old_ollama_voice:
                        resolved_voice = await resolve_speech_model(client, new_voice, base_url=base)
                        if resolved_voice != new_voice:
                            fb_prob = await check_ready(client, model=resolved_voice, base_url=base)
                            if fb_prob:
                                config_errored = True
                                bus.emit("runtime.component_error", {"component": "config", "error": fb_prob})
                                return
                            log(f"{new_voice} has no TTS speech weights in Ollama; using {resolved_voice} for voice audio I/O.")
                        new_voice = resolved_voice
                    else:
                        new_voice = old_ollama_voice

                c_eff = (
                    await resolve_reasoning_effort(client, new_chat, new_cfg.chat_think, base_url=base)
                    if (chat_changed or new_cfg.chat_think != old_cfg.chat_think)
                    else chat.reasoning_effort
                )
                v_eff = (
                    await resolve_reasoning_effort(client, new_vis, new_cfg.chat_think, base_url=base)
                    if (vis_changed or new_cfg.chat_think != old_cfg.chat_think)
                    else vision.reasoning_effort
                )

                new_ollama_voice = "" if new_use_cpp else new_voice
                models_changed = (
                    startup_preload_pending
                    or url_changed
                    or (new_chat, new_vis, new_ollama_voice) != (old_chat, old_vis, old_ollama_voice)
                )
                swap_enabled_changed = new_cfg.dynamic_swap != old_cfg.dynamic_swap
                need_runtime_quiesce = models_changed or voice_backend_changed or swap_enabled_changed

                if need_runtime_quiesce:
                    await voice.abort()
                    await runtime.cancel()
                    speech.stop()
                    try:
                        await asyncio.wait_for(runtime.wait_until_settled(), 3.0)
                    except asyncio.TimeoutError:
                        pass

                new_pinned = () if new_use_cpp else (new_voice,)
                need_swap = new_cfg.dynamic_swap and len({m for m in (new_chat, new_vis, new_cfg.resolved_grounding_model()) if m not in new_pinned}) > 1
                prev_swapper = swapper

                async with contextlib.AsyncExitStack() as stack:
                    if prev_swapper is not None and need_runtime_quiesce:
                        await stack.enter_async_context(prev_swapper._lock)

                    if need_swap:
                        if swapper is None:
                            swapper = ModelSwapper(
                                client,
                                base_url=base,
                                pinned=new_pinned,
                                on_swap=lambda new, old: log(f"swapped GPU model {old} -> {new}"),
                            )
                            # Enabling dynamic_swap live: evict already-loaded vision model so VRAM stays managed.
                            if old_vis and old_vis not in (new_chat, *new_pinned):
                                await unload(client, model=old_vis, base_url=old_base)
                            swapper.active = new_chat
                        else:
                            swapper.base_url = base
                            swapper.pinned = frozenset(new_pinned)
                    else:
                        if prev_swapper is not None and prev_swapper.active and prev_swapper.active not in (new_chat, *new_pinned):
                            await unload(client, model=prev_swapper.active, base_url=prev_swapper.base_url)
                        swapper = None

                    chat.model = new_chat
                    chat.base_url = base
                    chat.reasoning_effort = c_eff
                    chat.swapper = swapper
                    chat.num_ctx = new_cfg.chat_num_ctx

                    vision.model = new_vis
                    vision.base_url = base
                    vision.reasoning_effort = v_eff
                    vision.swapper = swapper

                    new_persona = persona_store.resolve(new_cfg.persona)
                    new_style = StylePreferences.from_config(new_cfg)
                    persona_switched = new_persona.id != active_persona[0].id
                    eff_speech_voice = new_cfg.speech_voice
                    eff_speech_instructions = new_cfg.speech_instructions
                    eff_ollama_voice = new_cfg.voice
                    if new_cfg.persona_auto_voice:
                        if persona_switched:
                            if (
                                new_cfg.speech_voice == old_cfg.speech_voice
                                and new_cfg.speech_instructions == old_cfg.speech_instructions
                            ):
                                eff_speech_voice = new_persona.speech_voice
                                eff_speech_instructions = new_persona.speech_instructions
                            if new_cfg.voice == old_cfg.voice:
                                eff_ollama_voice = new_persona.ollama_voice
                        else:
                            # Preserve previously auto-paired persona voice across unrelated reloads
                            if (
                                new_cfg.speech_voice == old_cfg.speech_voice
                                and new_cfg.speech_instructions == old_cfg.speech_instructions
                            ):
                                eff_speech_voice = cpp_speech.voice
                                eff_speech_instructions = cpp_speech.instructions
                            if new_cfg.voice == old_cfg.voice:
                                eff_ollama_voice = ollama_speech.voice

                    # Keep BOTH backend synthesizers synced with effective persona voice so switching backends never picks up a stale persona's voice.
                    cpp_speech.voice = eff_speech_voice
                    cpp_speech.instructions = eff_speech_instructions
                    ollama_speech.voice = eff_ollama_voice
                    if new_use_cpp:
                        cpp_speech.base_url = new_cfg.speech_url.rstrip("/")
                        cpp_speech.model = new_cfg.speech_tts_model
                        cpp_transcriber.base_url = new_cfg.speech_url.rstrip("/")
                        cpp_transcriber.model = new_cfg.speech_asr_model
                        cpp_transcriber.language = new_cfg.speech_asr_language
                        cpp_transcriber.denoise = new_cfg.speech_denoise
                        speech_synth.inner = cpp_speech
                        transcriber.inner = cpp_transcriber
                    else:
                        ollama_speech.model = new_voice
                        ollama_speech.base_url = base
                        ollama_transcriber.model = new_voice
                        ollama_transcriber.base_url = base
                        speech_synth.inner = ollama_speech
                        transcriber.inner = ollama_transcriber

                    active_persona[0] = new_persona
                    active_style[0] = new_style
                    runtime.set_persona(new_persona)

                    runtime.direct_audio = (not new_use_cpp) and new_chat == new_voice and "omni" in new_chat.lower()
                    runtime.instant_commands = new_cfg.instant_commands
                    runtime.max_history = new_cfg.max_history
                    runtime.max_context_chars = new_cfg.max_context_chars
                    approval_gate.require_reversible = new_cfg.require_reversible_approval
                    approval_gate.timeout_s = new_cfg.approval_timeout_s
                    live_allowed_dirs[:] = new_cfg.resolved_allowed_read_dirs()
                    live_excluded_windows[:] = new_cfg.excluded_windows
                    silence_ms = new_cfg.silence_ms
                    barge_in_ms = new_cfg.barge_in_ms
                    new_in = aec.source if aec is not None else (new_cfg.audio_input.strip() or None)
                    new_out = aec.sink if aec is not None else (new_cfg.audio_output.strip() or None)
                    voice.target = new_in
                    voice.early_asr = new_cfg.early_asr
                    speech.target = new_out
                    if hands_free is not None:
                        hands_free.early_asr = new_cfg.early_asr
                        hands_free.instant_silence_ms = max(80, min(2000, int(new_cfg.instant_silence_ms)))
                        hands_free._early.pause_ms = min(240, max(120, hands_free.instant_silence_ms - 40))
                        hands_free.detector.update_thresholds(silence_ms=silence_ms, barge_in_ms=barge_in_ms)
                        if hands_free.target != new_in:
                            was_active = hands_free.active
                            if was_active:
                                await hands_free.stop()
                            hands_free.target = new_in
                            if was_active:
                                await hands_free.start()

                    active_cfg[0] = new_cfg
                    if new_cfg.control_mode != old_cfg.control_mode and new_cfg.control_mode != live_control_mode[0]:
                        if live_control_mode[0] == "drive" and new_cfg.control_mode != "drive":
                            linux_desktop.emergency_stop()
                        live_control_mode[0] = new_cfg.control_mode
                        bus.emit("runtime.control_mode_changed", {"mode": new_cfg.control_mode})
                    if old_cfg.remote_desktop_control and not new_cfg.remote_desktop_control:
                        if linux_desktop.remote_desktop_controller is not None:
                            await asyncio.to_thread(linux_desktop.remote_desktop_controller.emergency_stop)
                    if old_cfg.persist_portal_session and not new_cfg.persist_portal_session:
                        if linux_desktop.remote_desktop_controller is not None:
                            linux_desktop.remote_desktop_controller.clear_restore_token()
                    if old_cfg.desktop_control and not new_cfg.desktop_control:
                        if linux_desktop.screen_agent is not None:
                            linux_desktop.screen_agent.stop()
                        bus.emit("guide.cleared", {})
                        if linux_desktop.atspi_controller is not None:
                            linux_desktop.atspi_controller.clear_cache()
                    if new_cfg.mode is not runtime.mode:
                        await handle_command({"command": "set_mode", "mode": new_cfg.mode.value})
                    reload_preload_failed = False
                    if models_changed:
                        runtime.begin_model_load(new_chat)
                        t_rel = time.monotonic()
                        try:
                            keep_ollama = set() if url_changed else ({new_chat} if new_use_cpp else {new_voice, new_chat})
                            old_ground = old_cfg.resolved_grounding_model()
                            for old_m in dict.fromkeys((old_chat, old_vis, old_ground, old_ollama_voice)):
                                if old_m and old_m not in keep_ollama:
                                    await unload(client, model=old_m, base_url=old_base)
                            if not new_use_cpp:
                                if (url_changed or new_ollama_voice != old_ollama_voice) and new_chat != new_voice:
                                    await unload(client, model=new_chat, base_url=base)
                                await preload(client, model=new_voice, base_url=base)
                            if swapper is not None:
                                swapper.active = new_chat
                            if new_use_cpp or new_chat != new_voice:
                                await preload(client, model=new_chat, base_url=base, num_ctx=new_cfg.chat_num_ctx)
                            startup_preload_pending = False
                        except Exception as exc:
                            reload_preload_failed = True
                            startup_preload_pending = True
                            models_errored = True
                            config_errored = True
                            bus.emit("runtime.component_error", {"component": "config", "error": f"model preload failed: {exc}"})
                        finally:
                            runtime.finish_model_load(new_chat, (time.monotonic() - t_rel) * 1000.0)
                if not reload_preload_failed:
                    if models_errored and not startup_preload_pending:
                        models_errored = False
                        bus.emit("runtime.component_recovered", {"component": "models"})
                    if speech_cpp_errored and speech_cpp_ok:
                        speech_cpp_errored = False
                        bus.emit("runtime.component_recovered", {"component": "speech_cpp"})
                    if config_errored:
                        config_errored = False
                        bus.emit("runtime.component_recovered", {"component": "config"})
                log(
                    f"reloaded settings (persona={new_persona.id}, mode={new_cfg.mode.value}, backend={new_cfg.voice_backend}, chat={new_chat}, "
                    f"vision={new_vis}, voice={new_voice}, swap={bool(swapper)})."
                )

            def _set_control_mode(new_mode: str) -> None:
                if new_mode not in ("dry_run", "background", "drive", "guide"):
                    return
                if live_control_mode[0] != new_mode:
                    if live_control_mode[0] == "drive" and new_mode != "drive":
                        linux_desktop.emergency_stop()
                    live_control_mode[0] = new_mode
                    bus.emit("runtime.control_mode_changed", {"mode": new_mode})

            def _emergency_stop_all() -> None:
                approval_gate.cancel()
                linux_desktop.emergency_stop()

            bubble = BubbleSupervisor(bus, starter=lambda: start_bubble(args.config))
            handle_command = command_handler(
                runtime,
                voice,
                make_hands_free,
                on_reload=reload_live_config,
                on_reload_bubble=bubble.reload,
                on_close_bubble=stop.set,
                peek_hands_free=lambda: hands_free,
                on_emergency_stop=_emergency_stop_all,
                on_set_control_mode=_set_control_mode,
            )
            server = EventServer(bus, handle_command)
            runtime.set_persona(active_persona[0])
            bus.emit("runtime.control_mode_changed", {"mode": live_control_mode[0]})
            try:
                await server.start()
            except RuntimeError as exc:
                log(str(exc))
                return 1
            mute: asyncio.Task[None] | None = None
            hotkey: PushToTalkKey | None = None
            try:
                mute = asyncio.create_task(MuteMonitor(bus, read=lambda: read_source_muted(voice.target)).run())
                await bubble.start()

                async def _preload_startup() -> None:
                    if missing_startup_models:
                        return
                    # Check GPU VRAM headroom (read-only) and warn clearly if selected models
                    # leave too little VRAM for desktop + voice engine.
                    total_vram = await asyncio.to_thread(gpu_vram_gb)
                    if total_vram is not None and (use_speech_cpp or chat_model != voice_model):
                        installed = await asyncio.to_thread(query_ollama_models, cfg.ollama_url, 2.0)
                        sizes = {m["name"]: float(m.get("size_gb") or 0.0) for m in installed}
                        c_gb = next((sizes[c] for c in model_candidates(chat_model) if c in sizes), 0.0)
                        v_gb = (
                            (3.1 if "1.7b" in cfg.speech_tts_model.lower() else 2.4)
                            if use_speech_cpp
                            else next((sizes[c] for c in model_candidates(voice_model) if c in sizes), 0.0)
                        )
                        if c_gb + v_gb + 2.5 > total_vram:
                            log(
                                f"WARNING: {chat_model} ({c_gb:.1f} GB) + {voice_model} ({v_gb:.1f} GB) + desktop (~2.5 GB) "
                                f"exceed {total_vram:.1f} GB GPU VRAM; this can stall the desktop or push voice onto CPU. "
                                "Pick a smaller quantization (e.g. gemma4:12b at 8.0 GB) in Settings for smooth 100% GPU speed."
                            )
                    if use_speech_cpp:
                        if vision_model != chat_model:
                            await unload(client, model=vision_model, base_url=cfg.ollama_url)
                        if swapper is not None:
                            await swapper.ensure_active(chat_model)
                        await preload(client, model=chat_model, base_url=cfg.ollama_url, num_ctx=cfg.chat_num_ctx)
                        return
                    voice_hot_gpu = False
                    try:
                        ps_resp = await client.get(f"{cfg.ollama_url.rstrip('/')}/api/ps", timeout=2.0)
                        if ps_resp.status_code == 200:
                            voice_cands = model_candidates(voice_model)
                            for entry in (ps_resp.json() or {}).get("models") or ():
                                if not isinstance(entry, dict):
                                    continue
                                name = str(entry.get("name") or "")
                                sz = int(entry.get("size") or 0)
                                vram = int(entry.get("size_vram") or 0)
                                if name in voice_cands and vram > 0 and (sz == 0 or vram >= sz * 0.9):
                                    voice_hot_gpu = True
                                    break
                    except (httpx.HTTPError, ValueError):
                        pass
                    # Only unload chat_model before preloading voice_model if voice_model
                    # is not already resident in GPU VRAM, avoiding unnecessary cold reloads.
                    if not voice_hot_gpu and chat_model != voice_model:
                        await unload(client, model=chat_model, base_url=cfg.ollama_url)
                    if vision_model not in (voice_model, chat_model):
                        await unload(client, model=vision_model, base_url=cfg.ollama_url)
                    await preload(client, model=voice_model, base_url=cfg.ollama_url)
                    if chat_model != voice_model:
                        if swapper is not None:
                            await swapper.ensure_active(chat_model)
                        await preload(client, model=chat_model, base_url=cfg.ollama_url, num_ctx=cfg.chat_num_ctx)

                runtime.begin_model_load(chat_model)
                t_load = time.monotonic()
                try:
                    stopped, load_error = await wait_for_startup_preload(_preload_startup(), stop)
                finally:
                    runtime.finish_model_load(chat_model, (time.monotonic() - t_load) * 1000.0)
                if stopped:
                    return 0
                if load_error is not None:
                    # Keep running: Ollama loads models on first use, and a settings
                    # reload retries the preload (startup_preload_pending).
                    startup_preload_pending = True
                    models_errored = True
                    log(f"WARNING: model preload failed: {load_error}")
                    bus.emit(
                        "runtime.component_error",
                        {"component": "models", "error": f"model preload failed: {load_error}"},
                    )

                if use_continuous:
                    await handle_command({"command": "set_mode", "mode": mode.value})
                    if aec is None:
                        log(f"{mode.value} mode active (use headphones or enable AEC when using speakers).")
                scheduler.start()
                if args.hotkey or cfg.remote_desktop_control:
                    def on_hotkey_status(msg: str) -> None:
                        log(msg)
                        if "unavailable" in msg.lower():
                            diag_log.record_problem(
                                component="hotkey",
                                summary=msg,
                                severity="warning",
                                source="startup",
                            )

                    def _spawn_tracked(coro: Any) -> None:
                        t = loop.create_task(coro)
                        bg_tasks.add(t)
                        t.add_done_callback(bg_tasks.discard)

                    hotkey = PushToTalkKey(
                        loop,
                        on_press=lambda: _spawn_tracked(handle_command({"command": "talk_start"})),
                        on_release=lambda: _spawn_tracked(handle_command({"command": "talk_finish"})),
                        on_status=on_hotkey_status,
                        on_emergency_stop=lambda: _spawn_tracked(handle_command({"command": "stop"})),
                        bind_ptt=bool(args.hotkey),
                    )
                    hotkey.start()
                swap_note = ", dynamic VRAM swap" if swapper is not None else ""
                log(f"running ({mode.value}, chat={chat_model}, vision={vision_model}, voice={voice_model}{swap_note}). Stop with Ctrl+C.")
                await stop.wait()
            finally:
                async def _safe_cleanup(label: str, coro: Any) -> None:
                    try:
                        await coro
                    except Exception:
                        logging.getLogger("autum.app").exception("shutdown step %s failed", label)

                if hotkey is not None:
                    try:
                        hotkey.stop()
                    except Exception:
                        logging.getLogger("autum.app").exception("shutdown step hotkey.stop failed")
                await _safe_cleanup("bubble.stop", bubble.stop())
                await _safe_cleanup("integrations.shutdown", integrations.shutdown())
                await _safe_cleanup("server.close", server.close())
                if mute is not None:
                    mute.cancel()
                    try:
                        await asyncio.wait_for(mute, 1.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                        pass
                timers.stop_all()
                scheduler.stop()
                if hands_free is not None:
                    await _safe_cleanup("hands_free.stop", hands_free.stop())
                await _safe_cleanup("voice.abort", voice.abort())
                await _safe_cleanup("runtime.cancel", runtime.cancel())
                speech.stop()
                try:
                    await asyncio.wait_for(runtime.wait_until_settled(), 3)
                except (asyncio.TimeoutError, Exception):
                    pass
                for bg in list(bg_tasks):
                    bg.cancel()
                if bg_tasks:
                    try:
                        await asyncio.wait_for(asyncio.gather(*list(bg_tasks), return_exceptions=True), 2.0)
                    except (asyncio.TimeoutError, Exception):
                        pass
                # Models are pinned with keep_alive -1 while Autum runs; release them
                # so they do not hold GPU memory after Autum exits.
                ground_m = active_cfg[0].resolved_grounding_model()
                ollama_to_release = (
                    (chat.model, vision.model, ground_m)
                    if active_cfg[0].voice_backend == "speech_cpp"
                    else (chat.model, vision.model, ground_m, ollama_speech.model, ollama_transcriber.model)
                )
                await _safe_cleanup(
                    "release_models",
                    release_models(
                        client,
                        ollama_to_release,
                        base_url=chat.base_url,
                    ),
                )
    finally:
        if aec is not None:
            try:
                await aec.stop()
            except Exception:
                logging.getLogger("autum.app").exception("shutdown step aec.stop failed")
    return 0
