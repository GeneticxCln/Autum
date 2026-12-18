"""1 ms instant-command fast path — zero-LLM dispatch for unambiguous local actions.

Matches a strict, conservative English grammar for common single-intent desktop
and utility commands (clock, timers, speaker volume, media playback, window
focus, app launch, and Guide overlay clearing). Anything compound, conversational,
or ambiguous returns `None` so it flows normally to the local LLM.

Safety invariants:
- Tool-backed instant actions (`set_timer`, `cancel_timer`, `list_timers`,
  `focus_window`, `open_application`, `guide_clear`) execute through `ToolRegistry`
  and `ApprovalGate`, keeping full audit logging and permission enforcement.
- Speaker volume commands target `@DEFAULT_AUDIO_SINK@` only; microphone mute
  (`@DEFAULT_AUDIO_SOURCE@`) is never modified (plan §5.4).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import shutil
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from autum.bus import EventBus
from autum.events import new_id
from autum.numbers_overlay import NumbersOverlayState, parse_number_command
from autum.tools import ApprovalGate, ToolCall, ToolOutcome, ToolRegistry
from autum.workflows import WorkflowStore, bind_workflow, compile_workflow, is_workflow_command

LocalCmdRunner = Callable[[list[str], float], Awaitable[tuple[int, str, str]]]

# Words or punctuation that signal a multi-step or conversational request -> send to LLM.
_COMPLEX_RE = re.compile(
    r"\b(?:and|then|because|after|before|until|unless|while|when|if|but|also|instead|explain|why|how)\b|[;:]",
    re.IGNORECASE,
)
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay)\s+(?:autum|autumn|nova|vesper|sage|cleo)[,\s]+|"
    r"(?:please|can\s+you|could\s+you|would\s+you)\s+)+",
    re.IGNORECASE,
)
_MODAL_POLITE_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay)\s+(?:autum|autumn|nova|vesper|sage|cleo)[,\s]+)?"
    r"(?:can|could|would)\s+you\s+",
    re.IGNORECASE,
)
_POLITE_SUFFIX_RE = re.compile(r"(?:[,\s]+please)?[.!?]*$", re.IGNORECASE)

_TIME_RE = re.compile(
    r"^(?:what(?:'s|\s+is)\s+the\s+(?:current\s+)?time|what\s+time\s+is\s+it|current\s+time|tell\s+me\s+the\s+time)$",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"^(?:what(?:'s|\s+is)\s+(?:today(?:'s)?\s+)?(?:the\s+)?date|what\s+day\s+is\s+(?:it|today))$",
    re.IGNORECASE,
)

_NUMBER_WORDS: dict[str, int] = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "sixty": 60,
}

_SET_TIMER_RE = re.compile(
    r"^(?:set|start|create)\s+(?:a\s+)?(?:(?P<pre_num>\d{1,4}|[a-z-]+)\s+"
    r"(?P<pre_unit>seconds?|secs?|minutes?|mins?|hours?|hrs?)\s+timer|"
    r"timer\s+(?:for\s+)?(?P<post_num>\d{1,4}|[a-z-]+)\s+"
    r"(?P<post_unit>seconds?|secs?|minutes?|mins?|hours?|hrs?))"
    r"(?:\s+(?:called|named|for|labeled)\s+(?P<label>[a-z0-9][a-z0-9 _-]{0,36}))?$",
    re.IGNORECASE,
)
_CANCEL_TIMER_RE = re.compile(
    r"^(?:cancel|stop|delete|clear)\s+(?:the\s+|my\s+)?timer(?:\s+(?:called|named|for)?\s*(?P<label>[a-z0-9][a-z0-9 _-]{0,36}))?$",
    re.IGNORECASE,
)
_LIST_TIMERS_RE = re.compile(
    r"^(?:list|show|check)\s+(?:my\s+|active\s+|all\s+)?timers?$",
    re.IGNORECASE,
)

_VOL_STEP_RE = re.compile(
    r"^(?:(?:turn|put)\s+(?:the\s+)?volume\s+(?P<dir1>up|down)|"
    r"volume\s+(?P<dir2>up|down)|"
    r"(?P<dir3>increase|decrease|raise|lower)\s+(?:the\s+)?volume)"
    r"(?:\s+(?:by\s+)?(?P<pct>\d{1,2})\s*%?)?$",
    re.IGNORECASE,
)
_VOL_SET_RE = re.compile(
    r"^(?:set\s+(?:the\s+)?volume\s+(?:to\s+)?|volume\s+(?:to\s+)?)(?P<pct>\d{1,3})\s*%?$",
    re.IGNORECASE,
)
_VOL_MUTE_RE = re.compile(
    r"^(?P<action>mute|unmute)\s+(?:the\s+)?(?:volume|speakers?|audio|sound)$",
    re.IGNORECASE,
)

_MEDIA_RE = re.compile(
    r"^(?:"
    r"(?P<pause>pause(?:\s+(?:the\s+)?(?:music|media|audio|playback|song|track|video))?)|"
    r"(?P<play>(?:play|resume)(?:\s+(?:the\s+)?(?:music|media|audio|playback|song|track|video))?)|"
    r"(?P<next>(?:next|skip)\s+(?:track|song|video|media))|"
    r"(?P<prev>(?:previous|prev|last)\s+(?:track|song|video|media))"
    r")$",
    re.IGNORECASE,
)

_FOCUS_RE = re.compile(
    r"^(?:switch\s+to|focus|bring\s+up)\s+(?P<target>[a-z0-9][a-z0-9 ._+&-]{0,42})$",
    re.IGNORECASE,
)
_OPEN_APP_RE = re.compile(
    r"^(?:open|launch)\s+(?P<target>[a-z0-9][a-z0-9 ._+&-]{0,42})$",
    re.IGNORECASE,
)
_GUIDE_CLEAR_RE = re.compile(
    r"^(?:clear|hide|dismiss|remove)\s+(?:the\s+)?(?:guide|overlay|highlights?|annotations?)$",
    re.IGNORECASE,
)
_SCROLL_RE = re.compile(
    r"^scroll\s+(?P<dir>up|down|left|right)(?:\s+(?P<amt>a\s+bit|a\s+little|half\s+a\s+page|a\s+lot))?$",
    re.IGNORECASE,
)
_SCROLL_REPEAT_RE = re.compile(
    r"^(?:(?:scroll\s+)?a\s+(?:little|bit)\s+more|again)$",
    re.IGNORECASE,
)
SCROLL_REPEAT_WINDOW_S = 15.0

_NON_APP_OPEN_PREFIXES = frozenset({"a", "an", "the", "my", "this", "that", "new", "some", "on", "to"})
_NON_WINDOW_TARGETS_RE = re.compile(
    r"^(?:desktop\s+\d+|workspace\s+\d+|screen\s+\d+|monitor\s+\d+|"
    r"hands[\s-]free(?:\s+mode)?|wake[\s-]word(?:\s+mode)?|push[\s-]to[\s-]talk(?:\s+mode)?|"
    r"settings|notes?|memory|memories|history|timers?|dark\s+mode|light\s+mode|work|it|up|down)$",
    re.IGNORECASE,
)
_FILE_OR_URL_TARGET_RE = re.compile(
    r"(?:https?://|\.[a-z]{2,5}(?:/|$))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InstantCommand:
    """A matched zero-LLM command ready for immediate execution."""

    kind: str  # "clock", "tool", "volume", "media"
    name: str
    args: dict[str, Any]
    tool_name: str | None = None


def _clean_phrase(text: str) -> str:
    s = (text or "").strip()
    if not s or len(s) > 120:
        return ""
    s = _POLITE_PREFIX_RE.sub("", s).strip()
    s = _POLITE_SUFFIX_RE.sub("", s).strip()
    return re.sub(r"\s+", " ", s)


def _parse_int_word(raw: str) -> int | None:
    tok = raw.strip().lower()
    if tok.isdigit():
        return int(tok)
    return _NUMBER_WORDS.get(tok)


def _unit_seconds(unit: str) -> int:
    u = unit.lower()
    if u.startswith("h"):
        return 3600
    if u.startswith("m"):
        return 60
    return 1


def match_instant_command(text: str) -> InstantCommand | None:
    """Parse an unambiguous single-intent local command, or return `None` to use the LLM."""
    phrase = _clean_phrase(text)
    if not phrase:
        return None

    # Allow clock questions even though they contain "?" in original text.
    if _TIME_RE.match(phrase):
        return InstantCommand(kind="clock", name="time", args={})
    if _DATE_RE.match(phrase):
        return InstantCommand(kind="clock", name="date", args={})

    # Reject anything conversational / multi-clause / question-like, except polite modal
    # requests ("Can you set a timer for 5 minutes?") that naturally end with "?".
    raw_text = (text or "").strip()
    has_question = "?" in raw_text
    if has_question and not (_MODAL_POLITE_RE.match(raw_text) and raw_text.count("?") == 1 and raw_text.endswith("?")):
        return None
    if _COMPLEX_RE.search(phrase):
        return None

    m = _SET_TIMER_RE.match(phrase)
    if m:
        raw_num = m.group("pre_num") or m.group("post_num") or ""
        raw_unit = m.group("pre_unit") or m.group("post_unit") or ""
        qty = _parse_int_word(raw_num)
        if qty is not None and qty > 0:
            seconds = qty * _unit_seconds(raw_unit)
            if 1 <= seconds <= 86_400:
                label = (m.group("label") or "timer").strip()
                return InstantCommand(
                    kind="tool",
                    name="set_timer",
                    tool_name="set_timer",
                    args={"seconds": seconds, "label": label},
                )
        return None

    m = _CANCEL_TIMER_RE.match(phrase)
    if m:
        label = (m.group("label") or "").strip()
        return InstantCommand(
            kind="tool",
            name="cancel_timer",
            tool_name="cancel_timer",
            args={"identifier": label} if label else {},
        )

    if _LIST_TIMERS_RE.match(phrase):
        return InstantCommand(kind="tool", name="list_timers", tool_name="list_timers", args={})

    m = _VOL_STEP_RE.match(phrase)
    if m:
        direction = (m.group("dir1") or m.group("dir2") or m.group("dir3") or "").lower()
        up = direction in ("up", "increase", "raise")
        pct = int(m.group("pct")) if m.group("pct") else 10
        pct = max(1, min(50, pct))
        return InstantCommand(kind="volume", name="step", args={"delta_pct": pct if up else -pct})

    m = _VOL_SET_RE.match(phrase)
    if m:
        pct = max(0, min(150, int(m.group("pct"))))
        return InstantCommand(kind="volume", name="set", args={"level_pct": pct})

    m = _VOL_MUTE_RE.match(phrase)
    if m:
        mute = m.group("action").lower() == "mute"
        return InstantCommand(kind="volume", name="mute", args={"muted": mute})

    m = _MEDIA_RE.match(phrase)
    if m:
        if m.group("pause"):
            return InstantCommand(kind="media", name="pause", args={"action": "pause"})
        if m.group("play"):
            return InstantCommand(kind="media", name="play", args={"action": "play"})
        if m.group("next"):
            return InstantCommand(kind="media", name="next", args={"action": "next"})
        if m.group("prev"):
            return InstantCommand(kind="media", name="previous", args={"action": "previous"})

    if _GUIDE_CLEAR_RE.match(phrase):
        return InstantCommand(kind="tool", name="guide_clear", tool_name="guide_clear", args={})

    m = _SCROLL_RE.match(phrase)
    if m:
        direction = m.group("dir").lower()
        amt_raw = re.sub(r"\s+", " ", (m.group("amt") or "").lower()).strip()
        mag = 200 if amt_raw in ("a bit", "a little") else (600 if amt_raw in ("half a page", "a lot") else 400)
        dx = -mag if direction == "left" else (mag if direction == "right" else 0)
        dy = -mag if direction == "up" else (mag if direction == "down" else 0)
        return InstantCommand(kind="scroll", name=direction, args={"dx": dx, "dy": dy}, tool_name="desktop_drive_action")

    m = _FOCUS_RE.match(phrase)
    if m:
        target = m.group("target").strip()
        first = target.split()[0].lower()
        if (
            target
            and first not in _NON_APP_OPEN_PREFIXES
            and len(target.split()) <= 3
            and not _NON_WINDOW_TARGETS_RE.match(target)
            and not _FILE_OR_URL_TARGET_RE.search(target)
        ):
            return InstantCommand(
                kind="tool",
                name="focus_window",
                tool_name="focus_window",
                args={"window": target},
            )

    m = _OPEN_APP_RE.match(phrase)
    if m:
        target = m.group("target").strip()
        first = target.split()[0].lower()
        if (
            target
            and first not in _NON_APP_OPEN_PREFIXES
            and len(target.split()) <= 3
            and not _NON_WINDOW_TARGETS_RE.match(target)
            and not _FILE_OR_URL_TARGET_RE.search(target)
        ):
            return InstantCommand(
                kind="tool",
                name="open_application",
                tool_name="open_application",
                args={"app": target},
            )

    return None


async def _default_run_cmd(argv: list[str], timeout_s: float = 2.5) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        await proc.wait()
        return 124, "", "command timed out"
    except BaseException:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await proc.wait()
        except Exception:
            pass
        raise
    return (
        int(proc.returncode or 0),
        out_b.decode("utf-8", errors="replace").strip(),
        err_b.decode("utf-8", errors="replace").strip(),
    )


def _format_duration(seconds: int) -> str:
    if seconds % 3600 == 0 and seconds >= 3600:
        h = seconds // 3600
        return f"{h} hour" if h == 1 else f"{h} hours"
    if seconds % 60 == 0 and seconds >= 60:
        m = seconds // 60
        return f"{m} minute" if m == 1 else f"{m} minutes"
    return f"{seconds} second" if seconds == 1 else f"{seconds} seconds"


@dataclass(frozen=True)
class InstantResult:
    """Result of executing an instant command without calling the LLM."""

    reply: str
    outcomes: list[tuple[str, dict[str, Any], Any]]


class InstantDispatcher:
    """Executes matched `InstantCommand`s directly via tools or local PipeWire/MPRIS commands."""

    def __init__(
        self,
        *,
        run_cmd: LocalCmdRunner = _default_run_cmd,
        now_fn: Callable[[], dt.datetime] = lambda: dt.datetime.now().astimezone(),
        which_fn: Callable[[str], str | None] = shutil.which,
        numbers: NumbersOverlayState | None = None,
        workflows: WorkflowStore | None = None,
        mono_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.run_cmd = run_cmd
        self.now_fn = now_fn
        self.which_fn = which_fn
        self.numbers = numbers if numbers is not None else NumbersOverlayState(clock=mono_fn)
        self.workflows = workflows
        self.mono_fn = mono_fn
        self._last_scroll: tuple[float, int, int] | None = None  # (mono_s, sign_dx, sign_dy)

    def match(self, text: str) -> InstantCommand | None:
        """Match pure instant commands plus stateful numbers, workflows, and 15 s scroll repeat."""
        raw = (text or "").strip()
        if not raw:
            return None
        # Reserved workflow prefixes (fail closed locally even on typos or missing inputs).
        if is_workflow_command(raw):
            return InstantCommand(kind="workflow", name="workflow", args={"raw": raw})
        # Numbered overlay commands (`show numbers`, `hide numbers`, `click N`, reserved malformed `0`).
        num_cmd = parse_number_command(raw, active=self.numbers.active)
        if num_cmd is not None:
            return InstantCommand(kind="numbers", name=str(num_cmd), args={"cmd": num_cmd})
        # 15-second scroll-only repeat window (`a little more` / `a bit more` / `again`).
        phrase = _clean_phrase(raw)
        if self._last_scroll is not None and _SCROLL_REPEAT_RE.match(phrase):
            at, sdx, sdy = self._last_scroll
            if (self.mono_fn() - at) <= SCROLL_REPEAT_WINDOW_S:
                return InstantCommand(
                    kind="scroll",
                    name="repeat",
                    args={"dx": sdx * 200, "dy": sdy * 200},
                    tool_name="desktop_drive_action",
                )
            self._last_scroll = None
        return match_instant_command(raw)

    def is_fast_endpoint_match(self, text: str) -> bool:
        """True only for complete, unambiguous single-shot instant commands safe for short-pause endpointing.

        Excludes workflow definitions (which can be multi-clause) and fail-closed `0` number
        reservations so a brief pause mid-sentence never prematurely cuts off speech.
        """
        cmd = self.match(text)
        if cmd is None:
            return False
        if cmd.kind == "workflow":
            return False
        if cmd.kind == "numbers" and cmd.args.get("cmd") == 0:
            return False
        return True

    def can_handle(self, cmd: InstantCommand, tools: ToolRegistry | None) -> bool:
        if cmd.kind in ("clock", "numbers", "workflow"):
            return True
        if cmd.kind == "volume":
            return self.which_fn("wpctl") is not None
        if cmd.kind == "media":
            return self.which_fn("playerctl") is not None
        if cmd.kind in ("tool", "scroll"):
            if tools is None or cmd.tool_name is None:
                return False
            cap = tools.get(cmd.tool_name)
            return cap is not None and (cap.enabled is None or cap.enabled())
        return False

    async def execute(
        self,
        cmd: InstantCommand,
        *,
        tools: ToolRegistry | None,
        bus: EventBus,
        operation_id: str,
        turn_id: str,
        approval_gate: ApprovalGate,
        request_approval: Any,
    ) -> InstantResult | None:
        if not self.can_handle(cmd, tools):
            return None

        if cmd.kind == "clock":
            now = self.now_fn()
            if cmd.name == "time":
                hour12 = now.hour % 12 or 12
                ampm = "AM" if now.hour < 12 else "PM"
                return InstantResult(reply=f"It's {hour12}:{now.minute:02d} {ampm}.", outcomes=[])
            weekdays = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
            months = (
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
            )
            return InstantResult(
                reply=f"Today is {weekdays[now.weekday()]}, {months[now.month - 1]} {now.day}, {now.year}.",
                outcomes=[],
            )

        if cmd.kind == "volume":
            return await self._run_volume(cmd)

        if cmd.kind == "media":
            self._last_scroll = None
            return await self._run_media(cmd)

        if cmd.kind == "numbers":
            self._last_scroll = None
            return await self._run_numbers(
                cmd,
                tools=tools,
                bus=bus,
                operation_id=operation_id,
                turn_id=turn_id,
                approval_gate=approval_gate,
                request_approval=request_approval,
            )

        if cmd.kind == "workflow":
            self._last_scroll = None
            return await self._run_workflow(
                cmd,
                tools=tools,
                bus=bus,
                operation_id=operation_id,
                turn_id=turn_id,
                approval_gate=approval_gate,
                request_approval=request_approval,
            )

        if cmd.kind == "scroll" and tools is not None:
            dx = int(cmd.args.get("dx", 0))
            dy = int(cmd.args.get("dy", 0))
            tc = ToolCall(
                id=f"inst_{new_id()[:8]}",
                name="desktop_drive_action",
                arguments={"action": "scroll", "dx": dx, "dy": dy},
            )
            outcome = await tools.execute(
                tc,
                bus=bus,
                operation_id=operation_id,
                turn_id=turn_id,
                approval_gate=approval_gate,
                request_approval=request_approval,
            )
            if outcome.succeeded:
                sdx = 1 if dx > 0 else (-1 if dx < 0 else 0)
                sdy = 1 if dy > 0 else (-1 if dy < 0 else 0)
                self._last_scroll = (self.mono_fn(), sdx, sdy)
                return InstantResult(reply="Scrolled.", outcomes=[("desktop_drive_action", tc.arguments, outcome)])
            self._last_scroll = None
            if outcome.status == "denied":
                return InstantResult(reply="Okay, cancelled.", outcomes=[("desktop_drive_action", tc.arguments, outcome)])
            return InstantResult(reply=f"Couldn't scroll: {outcome.error or outcome.status}.", outcomes=[("desktop_drive_action", tc.arguments, outcome)])

        if cmd.kind == "tool" and tools is not None and cmd.tool_name is not None:
            self._last_scroll = None
            args = dict(cmd.args)
            if cmd.tool_name == "cancel_timer" and not args.get("identifier"):
                # Resolve the single active timer if user said bare "cancel timer".
                list_cap = tools.get("list_timers")
                if list_cap is None or (list_cap.enabled is not None and not list_cap.enabled()):
                    return None
                list_tc = ToolCall(id=f"inst_{new_id()[:8]}", name="list_timers", arguments={})
                list_out = await tools.execute(
                    list_tc,
                    bus=bus,
                    operation_id=operation_id,
                    turn_id=turn_id,
                    approval_gate=approval_gate,
                    request_approval=request_approval,
                )
                if not bus.fence.is_live(operation_id):
                    return None
                timers = (list_out.result or {}).get("timers") if isinstance(list_out.result, dict) else None
                if not timers:
                    return InstantResult(reply="No timers are running.", outcomes=[("list_timers", {}, list_out)])
                if len(timers) > 1:
                    return None  # Ambiguous -> let LLM ask which timer
                ident = str(timers[0].get("timer_id") or timers[0].get("label") or "").strip()
                if not ident:
                    return None
                args["identifier"] = ident

            if not bus.fence.is_live(operation_id):
                return None
            tc = ToolCall(id=f"inst_{new_id()[:8]}", name=cmd.tool_name, arguments=args)
            outcome = await tools.execute(
                tc,
                bus=bus,
                operation_id=operation_id,
                turn_id=turn_id,
                approval_gate=approval_gate,
                request_approval=request_approval,
            )
            return self._format_tool_outcome(cmd.tool_name, args, outcome)

        return None

    async def _run_volume(self, cmd: InstantCommand) -> InstantResult:
        if cmd.name == "step":
            delta = int(cmd.args["delta_pct"])
            arg = f"{abs(delta)}%{'+' if delta > 0 else '-'}"
            rc, _, err = await self.run_cmd(
                ["wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@", arg], 2.5
            )
            if rc != 0:
                return InstantResult(reply=f"Couldn't change volume: {err or 'wpctl failed'}.", outcomes=[])
            direction = "up" if delta > 0 else "down"
            return InstantResult(reply=f"Volume {direction} {abs(delta)} percent.", outcomes=[])
        if cmd.name == "set":
            pct = int(cmd.args["level_pct"])
            rc, _, err = await self.run_cmd(
                ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{pct}%"], 2.5
            )
            if rc != 0:
                return InstantResult(reply=f"Couldn't set volume: {err or 'wpctl failed'}.", outcomes=[])
            return InstantResult(reply=f"Volume set to {pct} percent.", outcomes=[])
        muted = bool(cmd.args["muted"])
        rc, _, err = await self.run_cmd(
            ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1" if muted else "0"], 2.5
        )
        if rc != 0:
            return InstantResult(reply=f"Couldn't change speaker mute: {err or 'wpctl failed'}.", outcomes=[])
        return InstantResult(reply="Speakers muted." if muted else "Speakers unmuted.", outcomes=[])

    async def _run_media(self, cmd: InstantCommand) -> InstantResult:
        action = str(cmd.args["action"])
        rc, _, err = await self.run_cmd(["playerctl", action], 2.5)
        if rc != 0:
            return InstantResult(reply=f"No active media player ({err or 'playerctl failed'}).", outcomes=[])
        replies = {
            "pause": "Paused.",
            "play": "Playing.",
            "next": "Next track.",
            "previous": "Previous track.",
        }
        return InstantResult(reply=replies.get(action, "Done."), outcomes=[])

    def _format_tool_outcome(
        self, name: str, args: dict[str, Any], outcome: ToolOutcome
    ) -> InstantResult | None:
        outcomes = [(name, args, outcome)]
        if outcome.status == "denied":
            return InstantResult(reply="Okay, cancelled.", outcomes=outcomes)
        if not outcome.succeeded:
            # For open_application / focus_window misses (e.g. fuzzy name), let the LLM fall back cleanly.
            if name in ("open_application", "focus_window") and outcome.status == "failed":
                return None
            return InstantResult(reply=f"Couldn't complete that: {outcome.error or outcome.status}.", outcomes=outcomes)
        res = outcome.result if isinstance(outcome.result, dict) else {}
        if name == "set_timer":
            dur = _format_duration(int(args.get("seconds", 0)))
            label = str(args.get("label") or "timer")
            suffix = f" for {label}" if label != "timer" else ""
            return InstantResult(reply=f"Timer set for {dur}{suffix}.", outcomes=outcomes)
        if name == "cancel_timer":
            return InstantResult(reply="Timer cancelled.", outcomes=outcomes)
        if name == "list_timers":
            timers = res.get("timers") or []
            if not timers:
                return InstantResult(reply="No active timers.", outcomes=outcomes)
            parts = [f"{t.get('label', 'timer')} with {t.get('remaining_seconds', 0)} seconds left" for t in timers[:4]]
            return InstantResult(reply="Active timers: " + ", ".join(parts) + ".", outcomes=outcomes)
        if name == "focus_window":
            title = str(res.get("title") or res.get("caption") or args.get("window") or "window")
            return InstantResult(reply=f"Switched to {title}.", outcomes=outcomes)
        if name == "open_application":
            app = str(res.get("app") or res.get("name") or args.get("app") or "application")
            return InstantResult(reply=f"Opened {app}.", outcomes=outcomes)
        if name == "guide_clear":
            return InstantResult(reply="Cleared the overlay.", outcomes=outcomes)
        return InstantResult(reply="Done.", outcomes=outcomes)

    async def _run_numbers(
        self,
        cmd: InstantCommand,
        *,
        tools: ToolRegistry | None,
        bus: EventBus,
        operation_id: str,
        turn_id: str,
        approval_gate: ApprovalGate,
        request_approval: Any,
    ) -> InstantResult:
        spec = cmd.args.get("cmd")
        if spec == "hide":
            self.numbers.hide(bus=bus)
            return InstantResult(reply="Hid the numbers.", outcomes=[])
        if spec == "show":
            if tools is None or tools.get("list_ui_elements") is None:
                return InstantResult(reply="Desktop element inspection is not available.", outcomes=[])
            tc = ToolCall(id=f"inst_{new_id()[:8]}", name="list_ui_elements", arguments={"max_elements": 60})
            out = await tools.execute(
                tc,
                bus=bus,
                operation_id=operation_id,
                turn_id=turn_id,
                approval_gate=approval_gate,
                request_approval=request_approval,
            )
            if not out.succeeded or not isinstance(out.result, dict):
                return InstantResult(reply=f"Couldn't list controls: {out.error or out.status}.", outcomes=[("list_ui_elements", tc.arguments, out)])
            raw_els = out.result.get("elements") or []
            proxy_els = []
            for item in raw_els:
                if not isinstance(item, dict):
                    continue
                b = item.get("bounds") or {}
                proxy_els.append(
                    type(
                        "_El",
                        (),
                        {
                            "ref": str(item.get("ref") or ""),
                            "name": str(item.get("name") or ""),
                            "bounds": (int(b.get("x", 0)), int(b.get("y", 0)), int(b.get("w", 0)), int(b.get("h", 0))),
                        },
                    )()
                )
            placed = self.numbers.show(proxy_els, bus=bus)
            if not placed:
                return InstantResult(reply="No visible controls with coordinates found.", outcomes=[("list_ui_elements", tc.arguments, out)])
            return InstantResult(reply=f"Showing {len(placed)} numbered controls. Say 'click' and a number.", outcomes=[("list_ui_elements", tc.arguments, out)])
        if isinstance(spec, int):
            if spec == 0:
                return InstantResult(reply="Say a valid badge number between 1 and 48, or say 'show numbers' first.", outcomes=[])
            chosen = self.numbers.pick(spec, bus=bus)
            if chosen is None:
                return InstantResult(reply="That number is not active or has expired. Say 'show numbers' again.", outcomes=[])
            if tools is None or tools.get("press_ui_element") is None:
                return InstantResult(reply="Desktop control is not available.", outcomes=[])
            ref = str(getattr(chosen.element, "ref", "") or "")
            if not ref:
                return InstantResult(reply="Couldn't resolve that control.", outcomes=[])
            tc = ToolCall(id=f"inst_{new_id()[:8]}", name="press_ui_element", arguments={"ref": ref})
            out = await tools.execute(
                tc,
                bus=bus,
                operation_id=operation_id,
                turn_id=turn_id,
                approval_gate=approval_gate,
                request_approval=request_approval,
            )
            if out.status == "denied":
                return InstantResult(reply="Okay, cancelled.", outcomes=[("press_ui_element", tc.arguments, out)])
            if not out.succeeded:
                return InstantResult(reply=f"Couldn't click number {spec}: {out.error or out.status}.", outcomes=[("press_ui_element", tc.arguments, out)])
            label = str(getattr(chosen.element, "name", "") or f"number {spec}")
            return InstantResult(reply=f"Clicked {label}.", outcomes=[("press_ui_element", tc.arguments, out)])
        return InstantResult(reply="Say 'show numbers' or 'hide numbers'.", outcomes=[])

    async def _run_workflow(
        self,
        cmd: InstantCommand,
        *,
        tools: ToolRegistry | None,
        bus: EventBus,
        operation_id: str,
        turn_id: str,
        approval_gate: ApprovalGate,
        request_approval: Any,
    ) -> InstantResult:
        store = self.workflows
        if store is None:
            return InstantResult(reply="Saved workflows are not configured.", outcomes=[])
        raw = str(cmd.args.get("raw") or "").strip().rstrip(".!?").strip()
        if re.fullmatch(r"list\s+workflows", raw, re.IGNORECASE):
            names = store.list_names()
            if not names:
                return InstantResult(reply="You have no saved workflows yet.", outcomes=[])
            return InstantResult(reply="Saved workflows: " + ", ".join(names) + ".", outcomes=[])
        dm = re.match(r"^delete\s+workflow\s+(.+)$", raw, re.IGNORECASE)
        if dm:
            name = dm.group(1).strip().strip("\"'")
            try:
                removed = store.delete(name)
            except ValueError as exc:
                return InstantResult(reply=str(exc), outcomes=[])
            return InstantResult(
                reply=f"Deleted workflow '{name}'." if removed else f"No workflow named '{name}'.",
                outcomes=[],
            )
        sm = re.match(r"^save\s+workflow\s+(?:\"([^\"]+)\"|(\S+))\s+(\[[\s\S]+\])$", raw, re.IGNORECASE)
        if re.match(r"^save\s+workflow\b", raw, re.IGNORECASE):
            if not sm:
                return InstantResult(reply='Use: save workflow "name" ["step 1", "step 2"].', outcomes=[])
            name = (sm.group(1) or sm.group(2) or "").strip()
            try:
                lines = json.loads(sm.group(3))
                compiled = store.save(name, lines, local_matcher=match_instant_command)
            except (ValueError, TypeError) as exc:
                return InstantResult(reply=str(exc), outcomes=[])
            fields_note = f" (inputs: {', '.join(compiled.fields)})" if compiled.fields else ""
            return InstantResult(reply=f"Saved workflow '{name}' with {len(compiled.steps)} step(s){fields_note}.", outcomes=[])
        rm = re.match(r"^run\s+workflow\s+(?:\"([^\"]+)\"|(\S+))(?:\s+([\s\S]+))?$", raw, re.IGNORECASE)
        if not rm:
            return InstantResult(reply='Use: run workflow "name" [input].', outcomes=[])
        name = (rm.group(1) or rm.group(2) or "").strip()
        arg_str = (rm.group(3) or "").strip()
        try:
            lines = store.get(name)
        except ValueError as exc:
            return InstantResult(reply=str(exc), outcomes=[])
        if lines is None:
            return InstantResult(reply=f"No workflow named '{name}'.", outcomes=[])
        try:
            compiled = compile_workflow(lines, local_matcher=match_instant_command)
            bound = bind_workflow(compiled, arg_str)
        except ValueError as exc:
            return InstantResult(reply=str(exc), outcomes=[])

        outcomes: list[tuple[str, dict[str, Any], Any]] = []
        for step in bound:
            if not bus.fence.is_live(operation_id):
                return InstantResult(reply="Workflow stopped.", outcomes=outcomes)
            action = step["action"]
            if action == "wait":
                await asyncio.sleep(step["ms"] / 1000.0)
            elif action == "instant":
                sub = match_instant_command(step["command"])
                if sub is None:
                    return InstantResult(reply=f"Workflow failed: unknown step {step['command']!r}.", outcomes=outcomes)
                res = await self.execute(
                    sub,
                    tools=tools,
                    bus=bus,
                    operation_id=operation_id,
                    turn_id=turn_id,
                    approval_gate=approval_gate,
                    request_approval=request_approval,
                )
                if res is None:
                    return InstantResult(reply=f"Workflow failed at step {step['command']!r}.", outcomes=outcomes)
                outcomes.extend(res.outcomes)
                if res.outcomes and res.outcomes[-1][2].status == "denied":
                    return InstantResult(reply="Workflow cancelled.", outcomes=outcomes)
            elif action in ("click", "expect", "wait for"):
                if tools is None or tools.get("list_ui_elements") is None:
                    return InstantResult(reply="Desktop inspection is not available for this workflow.", outcomes=outcomes)
                needle = step["text"].lower()
                deadline = self.mono_fn() + (4.0 if action == "wait for" else 0.0)
                matched_ref: str | None = None
                while True:
                    ltc = ToolCall(id=f"inst_{new_id()[:8]}", name="list_ui_elements", arguments={"max_elements": 60})
                    lout = await tools.execute(
                        ltc,
                        bus=bus,
                        operation_id=operation_id,
                        turn_id=turn_id,
                        approval_gate=approval_gate,
                        request_approval=request_approval,
                    )
                    if lout.succeeded and isinstance(lout.result, dict):
                        for item in lout.result.get("elements") or []:
                            nm = str(item.get("name") or "").strip().lower()
                            if nm and (nm == needle or needle in nm):
                                matched_ref = str(item.get("ref") or "")
                                break
                    if matched_ref or self.mono_fn() >= deadline or not bus.fence.is_live(operation_id):
                        break
                    await asyncio.sleep(0.2)
                if not matched_ref:
                    return InstantResult(reply=f"Workflow stopped: couldn't find '{step['text']}'.", outcomes=outcomes)
                if action == "click":
                    if tools.get("press_ui_element") is None:
                        return InstantResult(reply="Desktop control is not available.", outcomes=outcomes)
                    ptc = ToolCall(id=f"inst_{new_id()[:8]}", name="press_ui_element", arguments={"ref": matched_ref})
                    pout = await tools.execute(
                        ptc,
                        bus=bus,
                        operation_id=operation_id,
                        turn_id=turn_id,
                        approval_gate=approval_gate,
                        request_approval=request_approval,
                    )
                    outcomes.append(("press_ui_element", ptc.arguments, pout))
                    if not pout.succeeded:
                        return InstantResult(reply=f"Workflow stopped at click '{step['text']}'.", outcomes=outcomes)
            elif action == "type":
                if tools is None or tools.get("desktop_drive_action") is None:
                    return InstantResult(reply="Drive typing is not available for this workflow.", outcomes=outcomes)
                ttc = ToolCall(id=f"inst_{new_id()[:8]}", name="desktop_drive_action", arguments={"action": "type", "text": step["text"]})
                tout = await tools.execute(
                    ttc,
                    bus=bus,
                    operation_id=operation_id,
                    turn_id=turn_id,
                    approval_gate=approval_gate,
                    request_approval=request_approval,
                )
                outcomes.append(("desktop_drive_action", ttc.arguments, tout))
                if not tout.succeeded:
                    return InstantResult(reply=f"Workflow stopped at typing: {tout.error or tout.status}.", outcomes=outcomes)
        return InstantResult(reply=f"Finished workflow '{name}'.", outcomes=outcomes)
