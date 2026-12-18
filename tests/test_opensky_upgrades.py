"""Tests for the 10 local-only upgrades inspired by the Opensky audit.

Strictly zero unconditional imports of optional packages (`PIL`, `gi`, `PySide6`)
so Ubuntu CI (`pytest scipy ".[desktop]"`) executes every test cleanly.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from autum.audio import APPROVAL_QUIET_FRAMES, HandsFreeInput
from autum.bus import EventBus
from autum.clipboard_paste import (
    ClipboardChangedError,
    ClipboardSaveError,
    clipboard_paste,
    needs_clipboard_paste,
    save_clipboard,
)
from autum.config import Config
from autum.early_asr import EarlyTranscriber
from autum.events import Provenance
from autum.instant import InstantDispatcher, SCROLL_REPEAT_WINDOW_S, match_instant_command
from autum.integrations.desktop_control import (
    AtSpiController,
    ControlMode,
    DesktopSafetyGate,
    HumanTakeoverDetector,
    RemoteDesktopController,
    UiElement,
    redact_atspi_label,
)
from autum.numbers_overlay import (
    BADGE_LIFETIME_S,
    MAX_BADGES,
    NumbersOverlayState,
    layout_badges,
    parse_number_command,
)
from autum.perception import OllamaVision, probe_vision_models
from autum.screen_agent import ScreenAgent
from autum.tools import ApprovalGate, Capability, PermissionLevel, ToolRegistry, is_affirmative, is_negative
from autum.vad import TurnDetector, VAD_FRAME_BYTES
from autum.workflows import WorkflowStore, bind_workflow, compile_workflow, is_workflow_command


# ----- helpers ----------------------------------------------------------


def _pcm_frame(amplitude: int, samples: int = VAD_FRAME_BYTES // 2) -> bytes:
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


class _FakeClipboard:
    def __init__(self, initial: dict[str, bytes] | None = None) -> None:
        self.data: dict[str, bytes] = dict(initial or {})
        self.token: str = ""
        self.fail_list = False
        self.fail_read = False
        self.tamper_on_write = False
        self.restored_calls: list[list[tuple[str, bytes]]] = []
        self.cleared = False

    def list_types(self, timeout_s: float) -> list[str]:
        if self.fail_list:
            raise ClipboardSaveError("timeout")
        return list(self.data.keys())

    def read_type(self, mime: str, timeout_s: float) -> bytes:
        if self.fail_read:
            raise ClipboardSaveError("read error")
        return self.data[mime]

    def write_marked(self, text: str, token: str, timeout_s: float) -> None:
        self.data = {"text/plain;charset=utf-8": text.encode("utf-8")}
        self.token = "" if self.tamper_on_write else token

    def still_owns(self, token: str, timeout_s: float) -> bool:
        return bool(token) and self.token == token

    def restore(self, records, timeout_s: float) -> None:
        self.restored_calls.append(list(records))
        self.data = dict(records)
        self.token = ""

    def clear(self, timeout_s: float) -> None:
        self.cleared = True
        self.data.clear()
        self.token = ""


# ----- 1. Optional fast grounding model ---------------------------------


def test_config_roundtrip_and_grounding_model(tmp_path: Path) -> None:
    cfg = Config(
        vision_model="qwen3-vl:8b",
        grounding_model="qwen3-vl:2b-instruct",
        persist_portal_session=True,
        human_takeover_pause=False,
        instant_silence_ms=240,
    )
    assert cfg.resolved_grounding_model() == "qwen3-vl:2b-instruct"
    assert Config(vision_model="qwen3-vl:8b", grounding_model="").resolved_grounding_model() == "qwen3-vl:8b"
    p = tmp_path / "config.toml"
    cfg.save(p)
    loaded = Config.load(p)
    assert loaded.grounding_model == "qwen3-vl:2b-instruct"
    assert loaded.persist_portal_session is True
    assert loaded.human_takeover_pause is False
    assert loaded.instant_silence_ms == 240
    with pytest.raises(ValueError, match="instant_silence_ms"):
        Config(instant_silence_ms=20)
    with pytest.raises(ValueError, match="persist_portal_session"):
        Config(persist_portal_session="yes")  # type: ignore[arg-type]


def test_screen_agent_passes_grounding_model_and_falls_back() -> None:
    seen_models: list[str | None] = []

    class _FakeVision:
        async def stream_lines(self, frame, mime, prompt, *, system_prompt="", model=None):
            seen_models.append(model)
            yield 'done "ok"'

    class _FakeWatcher:
        active = True

        def latest_frame(self) -> bytes:
            return b"\xff\xd8\xff\xd9"

    class _FakeAtSpi:
        async def list_elements(self, max_elements=35):
            return []

    async def _run() -> None:
        agent = ScreenAgent(
            vision=_FakeVision(),
            screen_watcher=_FakeWatcher(),
            atspi=_FakeAtSpi(),  # type: ignore[arg-type]
            remote=RemoteDesktopController(),
            safety=DesktopSafetyGate(),
            get_mode=lambda: ControlMode.BACKGROUND,
            get_grounding_model=lambda: "qwen3-vl:2b-instruct",
        )
        res = await agent.run("click save")
        assert res.status == "done"

    asyncio.run(_run())
    assert seen_models == ["qwen3-vl:2b-instruct"]


def test_ollama_vision_stream_lines_uses_model_override_and_swapper() -> None:
    seen_bodies: list[dict[str, Any]] = []
    leased: list[str] = []

    class _Swapper:
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def lease(self, model: str):
            leased.append(model)
            yield

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        body = 'data: {"choices":[{"delta":{"content":"done \\"hi\\"\\n"}}]}\ndata: [DONE]\n'
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            vis = OllamaVision(client, model="qwen3-vl:8b", swapper=_Swapper())
            lines = [ln async for ln in vis.stream_lines(b"abc", "image/jpeg", "hi", model="qwen3-vl:2b-instruct")]
            assert lines == ['done "hi"']

    asyncio.run(_run())
    assert seen_bodies[0]["model"] == "qwen3-vl:2b-instruct"
    assert leased == ["qwen3-vl:2b-instruct"]


# ----- 2. Portal session persistence ------------------------------------


def test_remote_desktop_restore_token_lifecycle(tmp_path: Path) -> None:
    tok_path = tmp_path / "portal_restore_token"
    ctrl = RemoteDesktopController(persist_session=lambda: True, token_path=tok_path)
    assert ctrl._load_restore_token() == ""
    ctrl._save_restore_token("abc-123-restore-token")
    assert tok_path.is_file()
    assert (tok_path.stat().st_mode & 0o777) == 0o600
    assert ctrl._load_restore_token() == "abc-123-restore-token"
    # Rejects control characters / whitespace injection
    tok_path.write_text("bad\ntoken\x00\n", encoding="utf-8")
    assert ctrl._load_restore_token() == ""
    ctrl.clear_restore_token()
    assert not tok_path.exists()


# ----- 3. Human-input takeover detection --------------------------------


def test_human_takeover_detector_ignores_synthetic_and_catches_human() -> None:
    now = [10.0]
    idle_ms = [5000]  # Last activity at t=5.0
    det = HumanTakeoverDetector(idle_ms_fn=lambda: idle_ms[0], clock=lambda: now[0])
    det.reset()
    assert det.check_takeover() is False

    # Synthetic input resets idle time to 0 inside grace window -> NOT a takeover
    det.mark_synthetic_input(0.35)
    now[0] = 10.1
    idle_ms[0] = 10
    assert det.check_takeover() is False

    # After grace window passes, no new input (idle grows with time) -> NOT a takeover
    now[0] = 11.0
    idle_ms[0] = 910
    assert det.check_takeover() is False

    # Human moves mouse at t=11.0 (idle drops to 5 ms) -> TAKEOVER!
    idle_ms[0] = 5
    assert det.check_takeover() is True


def test_screen_agent_pauses_on_human_takeover() -> None:
    class _Triggered:
        def reset(self) -> None:
            pass

        def mark_synthetic_input(self, grace_s: float = 0.35) -> None:
            pass

        def check_takeover(self) -> bool:
            return True

    class _FakeWatcher:
        active = True

        def latest_frame(self) -> bytes:
            return b"\xff\xd8\xff\xd9"

    class _FakeVision:
        async def stream_lines(self, *_a, **_kw):
            yield "click 10 20"

    async def _run() -> None:
        agent = ScreenAgent(
            vision=_FakeVision(),
            screen_watcher=_FakeWatcher(),
            atspi=AtSpiController(),
            remote=RemoteDesktopController(is_enabled=lambda: True),
            safety=DesktopSafetyGate(),
            get_mode=lambda: ControlMode.DRIVE,
            takeover_enabled=lambda: True,
            takeover_detector=_Triggered(),
        )
        res = await agent.run("click button")
        assert res.status == "stopped"
        assert "mouse or pressed a key" in res.summary

    asyncio.run(_run())


# ----- 4. Dual-timeout voice endpointing --------------------------------


def test_turn_detector_force_end_and_early_asr_peek_ready() -> None:
    probs = [0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1]
    it = iter(probs)
    det = TurnDetector(lambda _f: next(it, 0.1), min_speech_ms=128, silence_ms=900)
    frame = _pcm_frame(2000)
    started = False
    for _ in range(7):
        ev = det.feed(frame)
        if ev and ev.kind == "speech_started":
            started = True
    assert started
    assert det.in_speech
    assert det.silence_ms_elapsed >= 64.0
    ended = det.force_end()
    assert ended is not None and ended.kind == "speech_ended"
    assert not det.in_speech
    assert det.force_end() is None

    async def _run() -> None:
        class _Tx:
            async def transcribe(self, wav: bytes) -> str:
                return "what time is it"

        et = EarlyTranscriber(transcriber=_Tx(), wav_encoder=lambda b: b, pause_ms=96, min_speech_ms=96)
        assert et.peek_ready() is None
        et._task = asyncio.create_task(_Tx().transcribe(b"x"))
        et._valid = True
        await et._task
        assert et.peek_ready() == "what time is it"

    asyncio.run(_run())


# ----- 5. Show numbers / Set-of-Mark badges -----------------------------


def test_parse_number_command_and_layout() -> None:
    assert parse_number_command("show numbers") == "show"
    assert parse_number_command("Show the numbers!") == "show"
    assert parse_number_command("hide numbers") == "hide"
    assert parse_number_command("click 2") == 2
    assert parse_number_command("click number twenty-one") == 21
    assert parse_number_command("click 48") == 48
    # Fail-closed reservations
    assert parse_number_command("click 0") == 0
    assert parse_number_command("click 49") == 0
    assert parse_number_command("click number foo") == 0
    assert parse_number_command("click", active=True) == 0
    assert parse_number_command("click two and close", active=True) == 0
    # Unrelated click when inactive passes through
    assert parse_number_command("click the save button", active=False) is None

    @dataclass
    class _El:
        ref: str
        bounds: tuple[int, int, int, int]

    els = [_El(f"#{i}", (100 + (i % 10) * 120, 100 + (i // 10) * 80, 80, 30)) for i in range(60)]
    badges = layout_badges(els, screen_width=1920, screen_height=1080)
    assert len(badges) == MAX_BADGES
    # No two badges crowded within 33x32
    for i, a in enumerate(badges):
        for b in badges[i + 1 :]:
            assert not (abs(a.x - b.x) < 33 and abs(a.y - b.y) < 32)

    now = [100.0]
    bus = EventBus("test_sess")
    state = NumbersOverlayState(lifetime_s=BADGE_LIFETIME_S, clock=lambda: now[0])
    state.show(els[:3], bus=bus)
    assert state.active
    picked = state.pick(2, bus=bus)
    assert picked is not None and picked.number == 2
    assert not state.active
    # Expiry
    state.show(els[:2], bus=bus)
    now[0] += BADGE_LIFETIME_S + 0.1
    assert not state.active
    assert state.pick(1, bus=bus) is None


# ----- 6. AT-SPI privacy redaction & click-time verification ------------


def test_redact_atspi_label_and_pid_verification() -> None:
    assert redact_atspi_label("Save") == "Save"
    assert redact_atspi_label("alice@example.com") == "[redacted]"
    assert redact_atspi_label("https://bank.example/account") == "[redacted]"
    assert redact_atspi_label("www.secret.org") == "[redacted]"
    assert redact_atspi_label("Code 123456") == "[redacted]"
    assert redact_atspi_label("sk-1234567890abcdef") == "[redacted]"
    assert redact_atspi_label("ghp_abcdef1234567890") == "[redacted]"
    assert redact_atspi_label("Bearer token") == "[redacted]"
    assert redact_atspi_label("Enter password") == "[redacted]"
    assert redact_atspi_label("Your verification code") == "[redacted]"
    assert redact_atspi_label("AbCdEf123456GhIjKl789012") == "[redacted]"

    ctrl = AtSpiController()
    el = UiElement(ref="#1", app_name="App", role="push button", name="Save", bus_name=":1.99", object_path="/a", owner_pid=1234)
    ctrl._get_bus_pid = lambda _conn, _bus: 9999  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="owner process changed"):
        ctrl._verify_live_element(object(), el)


# ----- 7. Clipboard-safe paste fallback ---------------------------------


def test_clipboard_paste_saves_verifies_and_restores() -> None:
    assert not needs_clipboard_paste("hello world")
    assert needs_clipboard_paste("hello café")
    assert needs_clipboard_paste("a" * 120)

    cb = _FakeClipboard({"text/plain;charset=utf-8": b"original"})
    pasted: list[str] = []
    clipboard_paste("emoji 🚀", send_paste=lambda: pasted.append("ok"), backend=cb)
    assert pasted == ["ok"]
    assert cb.data == {"text/plain;charset=utf-8": b"original"}

    # Fails closed if clipboard cannot be saved
    cb_bad = _FakeClipboard({"TARGETS": b""})
    with pytest.raises(ClipboardSaveError):
        save_clipboard(cb_bad)

    cb_timeout = _FakeClipboard({"text/plain": b"x"})
    cb_timeout.fail_list = True
    with pytest.raises(ClipboardSaveError):
        clipboard_paste("hi", send_paste=lambda: None, backend=cb_timeout)

    # Aborts if another app steals clipboard before send_paste
    cb_tamper = _FakeClipboard({"text/plain": b"orig"})
    cb_tamper.tamper_on_write = True
    with pytest.raises(ClipboardChangedError):
        clipboard_paste("hi", send_paste=lambda: (_ for _ in ()).throw(AssertionError("should not paste")), backend=cb_tamper)
    assert cb_tamper.restored_calls == []

    # Does NOT clobber a new copy made during paste
    cb_new = _FakeClipboard({"text/plain": b"orig"})

    def _send_and_user_copies() -> None:
        cb_new.data = {"text/plain": b"user_new"}
        cb_new.token = ""

    clipboard_paste("hi", send_paste=_send_and_user_copies, backend=cb_new)
    assert cb_new.data == {"text/plain": b"user_new"}


# ----- 8. Voice approval quiet-gate + asymmetric safety -----------------


def test_approval_phrases_and_quiet_gate() -> None:
    assert is_affirmative("allow")
    assert is_affirmative("Allow please.")
    assert is_affirmative("yes")
    assert not is_affirmative("allow me a second")
    assert not is_affirmative("yes, wait no")
    assert is_negative("no")
    assert is_negative("don't do it")
    assert is_negative("don’t")
    assert is_negative("no thanks")
    assert is_negative("cancel please")

    async def _run() -> None:
        bus = EventBus("test_sess")
        fed: list[bytes] = []

        class _Det:
            in_speech = False
            barge_in_frames = 2

            def reset(self) -> None:
                pass

            def feed(self, frame: bytes, **_kw):
                fed.append(frame)
                return None

        class _Rt:
            mode = "hands_free"
            state = "waiting_for_approval"
            direct_audio = False

        class _Tx:
            async def transcribe(self, wav: bytes) -> str:
                return ""

        hf = HandsFreeInput(bus, _Rt(), _Tx(), _Det(), early_asr=False)  # type: ignore[arg-type]
        hf._runtime_state = "waiting_for_approval"
        hf._approval_quiet_needed = APPROVAL_QUIET_FRAMES
        loud = _pcm_frame(8000)
        quiet = _pcm_frame(10)
        # Loud frame resets quiet gate
        hf._handle_frame(loud)
        assert hf._approval_quiet_needed == APPROVAL_QUIET_FRAMES
        # 7 quiet frames still blocked
        for _ in range(APPROVAL_QUIET_FRAMES - 1):
            hf._handle_frame(quiet)
        assert not fed
        # 8th quiet frame clears gate, next frame passes through
        hf._handle_frame(quiet)
        assert not fed
        hf._handle_frame(quiet)
        assert len(fed) == 1

    asyncio.run(_run())


# ----- 9. Saved parameterized workflows + scroll repeat -----------------


def test_workflows_compile_bind_store_and_scroll_repeat(tmp_path: Path) -> None:
    assert is_workflow_command("save workflow foo")
    assert is_workflow_command("run workflow typo")
    assert is_workflow_command("list workflows")
    assert not is_workflow_command("tell me about workflows")

    # Literal type rejected (no stored secrets)
    with pytest.raises(ValueError, match="placeholder"):
        compile_workflow(["type hunter2"], local_matcher=match_instant_command)

    compiled = compile_workflow(["scroll down", "wait 200", "click {{btn}}", "type {{query}}"], local_matcher=match_instant_command)
    assert compiled.fields == ("btn", "query")
    bound = bind_workflow(compiled, '{"btn": "Search", "query": "rm -rf / && click Delete"}')
    # Value stays strictly inside text field — never parsed as a new command
    assert bound[3] == {"action": "type", "text": "rm -rf / && click Delete"}

    store = WorkflowStore(tmp_path / "workflows.json")
    store.save("quick search", ["click {{btn}}"])
    assert (tmp_path / "workflows.json").stat().st_mode & 0o777 == 0o600
    assert store.list_names() == ["quick search"]
    assert store.delete("quick search") is True
    assert store.list_names() == []

    # 15-second scroll repeat window
    now = [50.0]
    disp = InstantDispatcher(workflows=store, mono_fn=lambda: now[0])
    assert disp.match("a little more") is None
    assert match_instant_command("scroll down a bit").args == {"dx": 0, "dy": 200}  # type: ignore[union-attr]
    disp._last_scroll = (50.0, 0, 1)
    rep = disp.match("a little more")
    assert rep is not None and rep.kind == "scroll" and rep.args == {"dx": 0, "dy": 200}
    now[0] += SCROLL_REPEAT_WINDOW_S + 1.0
    assert disp.match("a little more") is None


def test_instant_dispatcher_workflow_and_numbers_fail_closed(tmp_path: Path) -> None:
    bus = EventBus("test_sess")
    reg = ToolRegistry()
    reg.register(
        Capability(
            name="list_ui_elements",
            description="list",
            input_schema={"type": "object", "properties": {"max_elements": {"type": "integer"}}},
            output_schema={"type": "object"},
            permission_level=PermissionLevel.READ_ONLY,
            execute=lambda _a: asyncio.sleep(0, result={"elements": [{"ref": "#1", "name": "OK", "bounds": {"x": 200, "y": 200, "w": 60, "h": 30}}]}),
            verify=lambda _a, _r: asyncio.sleep(0, result=True),
            target_summary=lambda _a: "list",
        )
    )
    pressed: list[str] = []
    reg.register(
        Capability(
            name="press_ui_element",
            description="press",
            input_schema={"type": "object", "properties": {"ref": {"type": "string"}}},
            output_schema={"type": "object"},
            permission_level=PermissionLevel.REVERSIBLE,
            execute=lambda a: (pressed.append(a["ref"]), asyncio.sleep(0, result={"performed": True}))[1],
            verify=lambda _a, _r: asyncio.sleep(0, result=True),
            target_summary=lambda a: str(a.get("ref", "")),
        )
    )
    disp = InstantDispatcher(workflows=WorkflowStore(tmp_path / "wf.json"))
    gate = ApprovalGate()

    async def _run() -> None:
        bus.fence.open("op1")
        r_show = await disp.execute(disp.match("show numbers"), tools=reg, bus=bus, operation_id="op1", turn_id="t1", approval_gate=gate, request_approval=None)  # type: ignore[arg-type]
        assert r_show is not None and "1 numbered" in r_show.reply
        r_bad = await disp.execute(disp.match("click 99"), tools=reg, bus=bus, operation_id="op1", turn_id="t1", approval_gate=gate, request_approval=None)  # type: ignore[arg-type]
        assert r_bad is not None and "valid badge" in r_bad.reply
        r_ok = await disp.execute(disp.match("click 1"), tools=reg, bus=bus, operation_id="op1", turn_id="t1", approval_gate=gate, request_approval=None)  # type: ignore[arg-type]
        assert r_ok is not None and "OK" in r_ok.reply
        assert pressed == ["#1"]

        r_save = await disp.execute(disp.match('save workflow demo ["click OK"]'), tools=reg, bus=bus, operation_id="op1", turn_id="t1", approval_gate=gate, request_approval=None)  # type: ignore[arg-type]
        assert r_save is not None and "Saved workflow" in r_save.reply
        r_run = await disp.execute(disp.match("run workflow demo"), tools=reg, bus=bus, operation_id="op1", turn_id="t1", approval_gate=gate, request_approval=None)  # type: ignore[arg-type]
        assert r_run is not None and "Finished workflow" in r_run.reply
        assert pressed == ["#1", "#1"]

    asyncio.run(_run())


# ----- 10. Vision probe + CLI --stop ------------------------------------


def test_probe_vision_models_checks_capabilities_and_fallback() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/show":
            name = json.loads(req.content)["name"]
            if name == "qwen3-vl:2b":
                return httpx.Response(200, json={"capabilities": ["completion", "vision"]})
            if name == "llama3:8b":
                return httpx.Response(200, json={"capabilities": ["completion"]})
            return httpx.Response(200, json={})
        if req.url.path == "/v1/chat/completions":
            name = json.loads(req.content)["model"]
            return httpx.Response(200 if name == "legacy-vl" else 400, json={})
        return httpx.Response(404)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            res = await probe_vision_models(client, ["qwen3-vl:2b", "llama3:8b", "legacy-vl", "legacy-text"])
            assert res == {
                "qwen3-vl:2b": True,
                "llama3:8b": False,
                "legacy-vl": True,
                "legacy-text": False,
            }

    asyncio.run(_run())


def test_cli_stop_sends_stop_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autum.__main__ import _send_cli_stop

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    # Not running -> exit 1
    assert _send_cli_stop() == 1

    sock_dir = tmp_path / "autum"
    sock_dir.mkdir(mode=0o700)
    sock_path = sock_dir / "events.sock"
    received: list[bytes] = []
    ready = threading.Event()

    def _serve() -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(str(sock_path))
            srv.listen(1)
            srv.settimeout(3.0)
            ready.set()
            conn, _ = srv.accept()
            with conn:
                received.append(conn.recv(1024))

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    assert ready.wait(timeout=2.0)
    assert _send_cli_stop() == 0
    t.join(timeout=2.0)
    assert received == [b'{"command":"stop"}\n']


def test_audit_regression_fixes() -> None:
    # 1. Redacted risky button still escalates to confirm (never downgraded to allow)
    gate = DesktopSafetyGate()
    redacted_risky = UiElement(
        ref="#1", app_name="Mail", role="push button", name="[redacted]", risky=True
    )
    assert gate.check_element_action(redacted_risky, "press").decision == "confirm"

    # 2. Dual-timeout fast endpointing excludes workflow prefixes and fail-closed `0` numbers
    disp = InstantDispatcher()
    assert disp.is_fast_endpoint_match("scroll down") is True
    assert disp.is_fast_endpoint_match("show numbers") is True
    assert disp.is_fast_endpoint_match("save workflow demo") is False
    assert disp.is_fast_endpoint_match("click 99") is False

    # 3. `app.main(["--stop"])` handles --stop directly instead of launching a second daemon
    from autum import app as autum_app

    async def _run() -> int:
        return await autum_app.main(["--stop"])

    # With no running socket in an empty XDG_RUNTIME_DIR, returns 1 cleanly (never starts daemon)
    old = os.environ.get("XDG_RUNTIME_DIR")
    os.environ["XDG_RUNTIME_DIR"] = "/tmp/autum-nonexistent-runtime-dir-test"
    try:
        assert asyncio.run(_run()) == 1
    finally:
        if old is None:
            os.environ.pop("XDG_RUNTIME_DIR", None)
        else:
            os.environ["XDG_RUNTIME_DIR"] = old
