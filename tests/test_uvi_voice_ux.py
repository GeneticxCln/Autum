"""Tests for Uvi-inspired voice UX upgrades: TTS sanitization, mid-segment wake recovery, and voice_note fillers."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from autum.text import speakable


# ----- Task 1: TTS sanitization -----------------------------------------


def test_speakable_preserves_markdown_link_label_and_strips_url() -> None:
    text = "See [the docs](https://example.com/a) and ![logo](https://x.test/y.png)."
    assert speakable(text) == "See the docs and logo."


def test_speakable_strips_emojis_and_decorative_symbols() -> None:
    text = "Done ✅ 🚀 → next • item ★"
    assert speakable(text) == "Done next item"


def test_speakable_cleans_space_before_punctuation() -> None:
    text = "Hello 🎉 , world !"
    assert speakable(text) == "Hello, world!"


def test_speakable_preserves_currency_and_unicode_letters() -> None:
    text = "Costs $50 or €40 for café."
    assert speakable(text) == "Costs $50 or €40 for café."


# ----- Task 2: Mid-segment wake-word recovery ---------------------------

from autum.runtime import Runtime


def test_wake_call_recovers_after_sentence_boundary() -> None:
    called, rem, stop = Runtime.extract_wake_call("Yeah that movie was great. Autum, set a timer for 5 minutes.")
    assert (called, rem, stop) == (True, "set a timer for 5 minutes.", False)


def test_wake_call_recovers_after_clause_and_spaced_dash() -> None:
    called, rem, stop = Runtime.extract_wake_call("Wait he said - Hey Nova, what time is it?", aliases=["nova"])
    assert (called, rem, stop) == (True, "what time is it?", False)


def test_wake_call_recovers_stop_command_mid_segment() -> None:
    called, rem, stop = Runtime.extract_wake_call("blah blah, Autum stop")
    assert (called, rem, stop) == (True, "", True)


def test_wake_call_rejects_mid_sentence_mention() -> None:
    text = "I asked Autum about the weather yesterday"
    assert Runtime.extract_wake_call(text) == (False, text, False)


def test_wake_call_rejects_common_noun_after_comma() -> None:
    t1 = "I love the weather, autumn leaves are falling"
    assert Runtime.extract_wake_call(t1) == (False, t1, False)
    t2 = "Good point, sage advice really"
    assert Runtime.extract_wake_call(t2, aliases=["sage"]) == (False, t2, False)


def test_wake_call_accepts_common_noun_command_after_comma() -> None:
    called, rem, stop = Runtime.extract_wake_call("Hold on, sage what time is it?", aliases=["sage"])
    assert (called, rem, stop) == (True, "what time is it?", False)


# ----- Task 3: Spoken voice_note filler for slow tools ------------------

from autum.bus import EventBus
from autum.tools import Capability, PermissionLevel, ToolCall, ToolOutcome, ToolRegistry


def test_capability_openai_tool_injects_voice_note_only_when_enabled() -> None:
    async def _noop(args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    async def _ok(args: dict[str, Any], res: dict[str, Any]) -> bool:
        return True

    fast_cap = Capability(
        name="fast_tool",
        description="Fast.",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}, "additionalProperties": False},
        output_schema={"type": "object"},
        permission_level=PermissionLevel.READ_ONLY,
        execute=_noop,
        verify=_ok,
        target_summary=lambda _: "fast",
    )
    slow_cap = Capability(
        name="slow_tool",
        description="Slow.",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}, "additionalProperties": False},
        output_schema={"type": "object"},
        permission_level=PermissionLevel.READ_ONLY,
        execute=_noop,
        verify=_ok,
        target_summary=lambda _: "slow",
        voice_note=True,
    )
    assert "voice_note" not in fast_cap.openai_tool()["function"]["parameters"]["properties"]
    slow_props = slow_cap.openai_tool()["function"]["parameters"]["properties"]
    assert slow_props["voice_note"]["type"] == "string"
    assert "voice_note" not in slow_cap.openai_tool()["function"]["parameters"].get("required", [])


def test_tool_registry_strips_voice_note_before_validation_and_execute(tmp_path) -> None:
    seen_args: list[dict[str, Any]] = []

    async def _exec(args: dict[str, Any]) -> dict[str, Any]:
        seen_args.append(dict(args))
        return {"answer": args["q"]}

    async def _verify(args: dict[str, Any], res: dict[str, Any]) -> bool:
        return res.get("answer") == args["q"]

    registry = ToolRegistry()
    registry.register(
        Capability(
            name="slow_lookup",
            description="Lookup.",
            input_schema={
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
                "additionalProperties": False,
            },
            output_schema={"type": "object", "required": ["answer"]},
            permission_level=PermissionLevel.READ_ONLY,
            execute=_exec,
            verify=_verify,
            target_summary=lambda a: str(a["q"]),
            voice_note=True,
        )
    )
    bus = EventBus("test-session")
    outcome = asyncio.run(
        registry.execute(
            ToolCall("tc1", "slow_lookup", {"q": "linux", "voice_note": "Let me check that."}),
            bus=bus,
            operation_id="op1",
            turn_id="t1",
        )
    )
    assert outcome.succeeded is True
    assert outcome.verified is True
    assert seen_args == [{"q": "linux"}]


def test_tool_outcome_includes_voice_note_spoken_reminder() -> None:
    out = ToolOutcome(
        tool_call_id="tc1",
        tool="web_search",
        proposed=True,
        attempted=True,
        succeeded=True,
        verified=True,
        status="verified",
        result={"hits": []},
        voice_note_spoken="Let me search for that.",
    )
    payload = out.to_model_payload()
    assert "voice_note_spoken" in payload
    assert "Let me search for that." in payload["voice_note_spoken"]


def test_runtime_speaks_voice_note_once_without_preamble_and_skips_with_preamble() -> None:
    class _FakeSpeech:
        def __init__(self) -> None:
            self.enqueued: list[str] = []

        def enqueue(self, text: str, *, operation_id: str, turn_id: str | None) -> None:
            self.enqueued.append(text)

        async def drain(self, operation_id: str) -> None:
            await asyncio.sleep(0)

        def stop(self) -> str:
            return ""

    class _ScriptedInference:
        def __init__(self, steps: list[list[Any]]) -> None:
            self.steps = steps
            self.seen_messages: list[list[dict[str, Any]]] = []
            self._idx = 0

        async def stream(self, messages, *, operation_id: str, tools=None):
            self.seen_messages.append([dict(m) for m in messages])
            items = self.steps[self._idx]
            self._idx += 1
            for it in items:
                yield it

    async def _run_case(with_preamble: bool) -> tuple[list[str], list[dict[str, Any]]]:
        registry = ToolRegistry()

        async def _slow(args: dict[str, Any]) -> dict[str, Any]:
            return {"found": args["q"]}

        async def _ok(args: dict[str, Any], res: dict[str, Any]) -> bool:
            return True

        registry.register(
            Capability(
                name="slow_search",
                description="Slow search.",
                input_schema={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"], "additionalProperties": False},
                output_schema={"type": "object"},
                permission_level=PermissionLevel.READ_ONLY,
                execute=_slow,
                verify=_ok,
                target_summary=lambda a: a["q"],
                voice_note=True,
            )
        )
        step0: list[Any] = []
        if with_preamble:
            step0.append("Hold on, I am looking now. ")
        step0.append(ToolCall("tc1", "slow_search", {"q": "a", "voice_note": "Checking first."}))
        step0.append(ToolCall("tc2", "slow_search", {"q": "b", "voice_note": "Checking second."}))
        inf = _ScriptedInference([step0, ["Here is what I found."]])
        speech = _FakeSpeech()
        rt = Runtime(EventBus("test-session"), inf, speech, tools=registry, instant_commands=False)
        rt.submit_text("search stuff")
        await rt.wait_until_settled()
        return speech.enqueued, inf.seen_messages[1]

    # Case A: no preamble -> speaks first voice_note once, not second, and tells model it was spoken
    spoken_a, msgs_a = asyncio.run(_run_case(with_preamble=False))
    assert "Checking first." in spoken_a
    assert "Checking second." not in spoken_a
    tool_msgs_a = [m for m in msgs_a if m.get("role") == "tool"]
    assert "voice_note_spoken" in tool_msgs_a[0]["content"]
    assert "voice_note_spoken" not in tool_msgs_a[1]["content"]

    # Case B: preamble already spoken -> voice_note is NOT spoken and NOT in payload
    spoken_b, msgs_b = asyncio.run(_run_case(with_preamble=True))
    assert "Checking first." not in spoken_b
    tool_msgs_b = [m for m in msgs_b if m.get("role") == "tool"]
    assert all("voice_note_spoken" not in m["content"] for m in tool_msgs_b)


# ----- Review fix regression tests (TTS degree sign & mid-segment false wakes) -----


def test_speakable_preserves_degree_and_temperature_symbols() -> None:
    assert speakable("Temperature is 20°C or 68℉ and angle is 90°.") == "Temperature is 20°C or 68℉ and angle is 90°."


def test_wake_call_rejects_quoted_and_casual_clause_common_nouns() -> None:
    cases = [
        ("Well, autumn I think it might rain", None),
        ("Yeah, autumn you know it gets cold", None),
        ("Wait, autumn good morning", None),
        ("Right, sage, advice is free", ["sage"]),
        ("Really? Sage you're right!", ["sage"]),
        ("He said, 'Autum, hi' to the dog", None),
        ('He said: "Autum, what time is it?"', None),
    ]
    for text, aliases in cases:
        called, _, _ = Runtime.extract_wake_call(text, aliases=aliases)
        assert called is False, f"Unexpected wake on {text!r}"
