"""What the bubble shows, taken only from runtime events (plan §3.2).

The bubble never guesses a state: it displays the last
runtime.state_changed it received, the microphone indicator, the voice
level from speech.output_level, and a red tint for a few seconds after a
component error. Holding the bubble sends talk commands to the runtime.
"""

from __future__ import annotations

from collections import deque
import json
import statistics
import time
from pathlib import Path

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtNetwork import QLocalSocket

from autum.events import Event
from autum.personas import DEFAULT_PERSONA

LABELS = {
    "idle": "Idle",
    "loading": "Loading",
    "listening": "Listening",
    "speech_detected": "Hearing you",
    "processing": "Processing",
    "thinking": "Thinking",
    "speaking": "Speaking",
    "interrupted": "Interrupted",
    "waiting_for_approval": "Needs your approval",
    "error": "Something went wrong",
}
ERROR_SHOWN_MS = 4000


class PresenceModel(QObject):
    changed = Signal()
    levelChanged = Signal()
    guideChanged = Signal()
    approvalChanged = Signal()

    def __init__(self, socket_path: Path, measure: int = 0) -> None:
        super().__init__()
        self.socket_path = socket_path
        self.measure = measure
        self._state = "idle"
        self._microphone = "off"
        self._observation = "none"
        self._mode = "push_to_talk"
        self._control_mode = "background"
        self._level = 0.0
        self._mouth_open = 0.0
        self._mouth_spread = 0.0
        self._mouth_round = 0.0
        self._error = ""
        self._error_component = ""
        self._connected = False
        self._persona_id = DEFAULT_PERSONA.id
        self._persona_name = DEFAULT_PERSONA.name
        self._persona_archetype = DEFAULT_PERSONA.archetype
        self._bubble_design: dict = DEFAULT_PERSONA.bubble.to_dict()
        self._guide_items: list[dict] = []
        self._cursor_item: dict = {}
        self._pending_approval: dict = {}
        self._buffer = b""
        cap = max(256, int(measure)) if measure else 256
        self._pending: deque[int] = deque(maxlen=cap)  # mono_ns of state changes not yet on screen
        self.applied_ms: deque[float] = deque(maxlen=cap)  # event -> model updated
        self.shown_ms: deque[float] = deque(maxlen=cap)  # event -> next frame on screen
        self._socket = QLocalSocket(self)
        self._socket.readyRead.connect(self._read)
        self._socket.connected.connect(self._on_connected)
        self._socket.disconnected.connect(self._on_disconnected)
        self._socket.errorOccurred.connect(lambda *_: self._on_disconnected())
        self._retry = QTimer(self, interval=1000, singleShot=True)
        self._retry.timeout.connect(self.start)
        self._error_timer = QTimer(self, interval=ERROR_SHOWN_MS, singleShot=True)
        self._error_timer.timeout.connect(self._clear_error)
        self._guide_timer = QTimer(self, interval=8000, singleShot=True)
        self._guide_timer.timeout.connect(self._clear_guide)

    # ----- properties for QML ------------------------------------------

    state = Property(str, lambda self: self._state, notify=changed)
    stateLabel = Property(str, lambda self: LABELS.get(self._state, self._state), notify=changed)
    microphone = Property(str, lambda self: self._microphone, notify=changed)
    observation = Property(str, lambda self: self._observation, notify=changed)
    mode = Property(str, lambda self: self._mode, notify=changed)
    controlMode = Property(str, lambda self: self._control_mode, notify=changed)
    level = Property(float, lambda self: self._level, notify=levelChanged)
    mouthOpen = Property(float, lambda self: self._mouth_open, notify=levelChanged)
    mouthSpread = Property(float, lambda self: self._mouth_spread, notify=levelChanged)
    mouthRound = Property(float, lambda self: self._mouth_round, notify=levelChanged)
    error = Property(str, lambda self: self._error, notify=changed)
    connected = Property(bool, lambda self: self._connected, notify=changed)
    personaId = Property(str, lambda self: self._persona_id, notify=changed)
    personaName = Property(str, lambda self: self._persona_name, notify=changed)
    personaArchetype = Property(str, lambda self: self._persona_archetype, notify=changed)
    bubbleDesign = Property("QVariantMap", lambda self: dict(self._bubble_design), notify=changed)
    guideItems = Property("QVariantList", lambda self: list(self._guide_items), notify=guideChanged)
    guideActive = Property(bool, lambda self: bool(self._guide_items), notify=guideChanged)
    cursorItem = Property("QVariantMap", lambda self: dict(self._cursor_item), notify=guideChanged)
    cursorActive = Property(bool, lambda self: bool(self._cursor_item), notify=guideChanged)
    pendingApproval = Property("QVariantMap", lambda self: dict(self._pending_approval), notify=approvalChanged)
    hasPendingApproval = Property(bool, lambda self: bool(self._pending_approval), notify=approvalChanged)

    def set_local_persona(self, persona: dict) -> None:
        """Apply a persona snapshot locally (e.g. immediately on Settings save or offline boot)."""
        if not isinstance(persona, dict):
            return
        self._persona_id = str(persona.get("id") or self._persona_id)
        self._persona_name = str(persona.get("name") or self._persona_name)
        self._persona_archetype = str(persona.get("archetype") or "")
        bubble = persona.get("bubble")
        if isinstance(bubble, dict):
            self._bubble_design = dict(bubble)
        self.changed.emit()

    # ----- events -> display -------------------------------------------

    def apply(self, event: Event) -> None:
        p = event.payload
        match event.type:
            case "runtime.state_changed":
                if p["to"] != self._state:
                    self._pending.append(event.mono_ns)
                self._state, self._microphone, self._observation = p["to"], p["microphone"], p["observation"]
                if "mode" in p and p["mode"] in ("push_to_talk", "wake_word", "hands_free"):
                    self._mode = str(p["mode"])
                if self._state != "speaking":
                    self._set_level(0.0)
            case "speech.output_level":
                self._set_level(
                    min(1.0, float(p["rms"]) * 4.0),
                    mouth_open=float(p.get("open", 0.0)),
                    mouth_spread=float(p.get("spread", 0.0)),
                    mouth_round=float(p.get("round", 0.0)),
                )
                return
            case "speech.playback_finished":
                self._set_level(0.0)
                return
            case "runtime.component_error":
                self._error_component = str(p.get("component") or "")
                self._error = f"{p['component']}: {p['error']}"
                self._error_timer.start()
            case "runtime.persona_changed":
                self._persona_id = str(p.get("id") or DEFAULT_PERSONA.id)
                self._persona_name = str(p.get("name") or DEFAULT_PERSONA.name)
                self._persona_archetype = str(p.get("archetype") or "")
                bubble = p.get("bubble")
                if isinstance(bubble, dict):
                    self._bubble_design = dict(bubble)
            case "runtime.component_recovered":
                comp = str(p.get("component") or "")
                if self._error and (not comp or comp == self._error_component):
                    self._error_timer.stop()
                    self._error = ""
                    self._error_component = ""
                else:
                    return
            case "runtime.control_mode_changed":
                cm = str(p.get("mode") or "background")
                if cm in ("dry_run", "background", "drive", "guide"):
                    self._control_mode = cm
            case "agent.approval_required":
                self._pending_approval = {
                    "action": str(p.get("action") or ""),
                    "target": str(p.get("target") or ""),
                    "level": str(p.get("level") or "irreversible"),
                    "operation_id": str(event.operation_id or ""),
                }
                self.approvalChanged.emit()
                return
            case "agent.approval_resolved":
                if self._pending_approval:
                    self._pending_approval = {}
                    self.approvalChanged.emit()
                return
            case "operation.cancel_requested" | "operation.cancelled":
                if self._pending_approval:
                    pend_op = str(self._pending_approval.get("operation_id") or "")
                    ev_op = str(event.operation_id or "")
                    if not pend_op or not ev_op or pend_op == ev_op or pend_op.startswith("sa_ap_"):
                        self._pending_approval = {}
                        self.approvalChanged.emit()
                return
            case "guide.annotation":
                try:
                    ttl = int(p.get("ttl_ms") if p.get("ttl_ms") is not None else 8000)
                except (TypeError, ValueError):
                    ttl = 8000
                ttl = max(1500, min(30_000, ttl))
                raw_items = p.get("items")
                if isinstance(raw_items, list):
                    self._guide_items = [dict(it) for it in raw_items if isinstance(it, dict)][:48]
                else:
                    self._guide_items = []
                cursors = [it for it in self._guide_items if str(it.get("kind") or "") == "cursor"]
                self._cursor_item = dict(cursors[-1]) if cursors else {}
                if self._guide_items:
                    self._guide_timer.start(ttl)
                else:
                    self._guide_timer.stop()
                self.guideChanged.emit()
                return
            case "guide.cleared":
                self._clear_guide()
                return
            case _:
                return
        self.applied_ms.append((time.monotonic_ns() - event.mono_ns) / 1e6)
        self.changed.emit()

    def _set_level(
        self,
        value: float,
        *,
        mouth_open: float = 0.0,
        mouth_spread: float = 0.0,
        mouth_round: float = 0.0,
    ) -> None:
        m_open = max(0.0, min(1.0, float(mouth_open)))
        m_spread = max(0.0, min(1.0, float(mouth_spread)))
        m_round = max(0.0, min(1.0, float(mouth_round)))
        if (
            value != self._level
            or m_open != self._mouth_open
            or m_spread != self._mouth_spread
            or m_round != self._mouth_round
        ):
            self._level = value
            self._mouth_open = m_open
            self._mouth_spread = m_spread
            self._mouth_round = m_round
            self.levelChanged.emit()

    def _clear_error(self) -> None:
        self._error = ""
        self._error_component = ""
        self.changed.emit()

    def _clear_guide(self) -> None:
        self._guide_timer.stop()
        if self._guide_items or self._cursor_item:
            self._guide_items = []
            self._cursor_item = {}
            self.guideChanged.emit()

    # ----- socket ------------------------------------------------------

    @Slot()
    def start(self) -> None:
        if self._socket.state() == QLocalSocket.LocalSocketState.UnconnectedState:
            self._socket.connectToServer(str(self.socket_path))

    def _on_connected(self) -> None:
        self._connected = True
        self.changed.emit()

    def _on_disconnected(self) -> None:
        if self._connected:
            self._connected = False
            self._state, self._microphone, self._observation = "idle", "off", "none"
            self._error = ""
            self._error_component = ""
            self._set_level(0.0)
            self._clear_guide()
            if self._pending_approval:
                self._pending_approval = {}
                self.approvalChanged.emit()
            self.changed.emit()
        self._buffer = b""
        self._retry.start()

    def _read(self) -> None:
        self._buffer += bytes(self._socket.readAll())
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            try:
                self.apply(Event.from_json(line))
            except (ValueError, TypeError, KeyError):
                continue  # malformed line or incomplete payload: ignore it, keep the connection

    def _send(self, command: dict) -> None:
        if self._connected:
            self._socket.write(json.dumps(command).encode() + b"\n")
            self._socket.flush()

    @Slot()
    def talkStart(self) -> None:
        self._send({"command": "talk_start"})

    @Slot()
    def talkFinish(self) -> None:
        self._send({"command": "talk_finish"})

    @Slot()
    def talkAutoFinish(self) -> None:
        self._send({"command": "talk_auto_finish"})

    @Slot()
    def talkAbort(self) -> None:
        self._send({"command": "talk_abort"})

    @Slot(str)
    def setMode(self, mode: str) -> None:
        if mode in ("push_to_talk", "wake_word", "hands_free"):
            self._send({"command": "set_mode", "mode": mode})

    @Slot(str)
    def setControlMode(self, mode: str) -> None:
        if mode in ("dry_run", "background", "drive", "guide"):
            self._control_mode = mode
            self.changed.emit()
            self._send({"command": "set_control_mode", "mode": mode})

    @Slot()
    def approveAction(self) -> None:
        self._send({"command": "approve"})

    @Slot()
    def denyAction(self) -> None:
        self._send({"command": "deny"})

    @Slot()
    def stopSpeaking(self) -> None:
        self._send({"command": "stop"})

    @Slot(str)
    def sendText(self, text: str) -> None:
        clean = (text or "").strip()
        if clean:
            self._send({"command": "text", "text": clean[:2000]})

    @Slot()
    def reloadConfig(self) -> None:
        self._send({"command": "reload_config"})

    @Slot()
    def reloadBubble(self) -> None:
        if self._connected:
            self._send({"command": "reload_bubble"})
        else:
            import os
            import sys

            os.execv(sys.executable, [sys.executable, "-m", "autum.presence", *sys.argv[1:]])

    @Slot()
    def closeBubble(self) -> None:
        if self._connected:
            self._send({"command": "close_bubble"})
        QTimer.singleShot(80, QGuiApplication.quit)

    # ----- measurement (WP4 acceptance: state lag) ----------------------

    @Slot()
    def frame_swapped(self) -> None:
        if not self._pending:
            return
        now = time.monotonic_ns()
        self.shown_ms.extend((now - ns) / 1e6 for ns in self._pending)
        self._pending.clear()
        if self.measure and len(self.shown_ms) >= self.measure:
            print(json.dumps(self.lag_report()), flush=True)
            QGuiApplication.quit()

    def lag_report(self) -> dict:
        def stats(values: list[float]) -> dict:
            ordered = sorted(values)
            return {
                "n": len(values),
                "median_ms": round(statistics.median(values), 1),
                "p95_ms": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 1),
                "max_ms": round(max(values), 1),
            }

        return {"event_to_screen": stats(self.shown_ms), "event_to_model": stats(self.applied_ms)}
