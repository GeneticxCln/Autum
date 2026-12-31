"""Tests for ask-first rolling structured context compaction."""

from __future__ import annotations

import asyncio
from typing import Any

from autum.bus import EventBus
from autum.compaction import (
    COMPACTION_SUGGESTION_NOTE,
    CompactionState,
    build_compaction_instruction,
    render_transcript,
    register_compaction_capability,
)
from autum.runtime import Runtime
from autum.tools import ToolCall, ToolRegistry


def test_render_transcript_caps_blobs_and_skips_system() -> None:
    big = "x" * 3000
    convo = [
        {"role": "system", "content": "Secret system prompt"},
        {"role": "user", "content": "Help me debug"},
        {"role": "assistant", "content": big, "tool_digest": "web_search -> ok"},
    ]
    out = render_transcript(convo, per_message_cap=200)
    assert "Secret system prompt" not in out
    assert "User: Help me debug" in out
    assert "Assistant: " + ("x" * 200) + "…" in out
    assert "web_search -> ok" in out


def test_build_compaction_instruction_includes_sections_and_prev_summary() -> None:
    first = build_compaction_instruction(None)
    for header in ("## Context", "## About the user", "## Decisions & actions", "## Open items", "## Recent thread"):
        assert header in first
    assert "already compacted once" not in first

    rolling = build_compaction_instruction("## Context\nDebugging Wayland.")
    assert "already compacted once" in rolling
    assert "Debugging Wayland." in rolling


def test_runtime_injects_compaction_suggestion_once_then_cools_down() -> None:
    class _FakeSpeech:
        def enqueue(self, text: str, *, operation_id: str, turn_id: str | None) -> None:
            pass

        async def drain(self, operation_id: str) -> None:
            await asyncio.sleep(0)

        def stop(self) -> str:
            return ""

    class _CaptureInference:
        def __init__(self) -> None:
            self.system_prompts: list[str] = []

        async def stream(self, messages, *, operation_id: str, tools=None):
            sys_msgs = [m["content"] for m in messages if m.get("role") == "system"]
            self.system_prompts.append("\n".join(sys_msgs))
            yield "Got it."

    async def _run() -> list[str]:
        registry = ToolRegistry()
        inf = _CaptureInference()
        rt = Runtime(
            EventBus("test-session"),
            inf,
            _FakeSpeech(),
            tools=registry,
            max_context_chars=400,
            instant_commands=False,
        )
        register_compaction_capability(registry, rt.request_compaction)
        # Seed history past 75% of 400 chars (> 300 chars)
        rt.history.append({"role": "user", "content": "a" * 180})
        rt.history.append({"role": "assistant", "content": "b" * 160})

        rt.submit_text("turn one")
        await rt.wait_until_settled()
        rt.submit_text("turn two")
        await rt.wait_until_settled()
        return inf.system_prompts

    prompts = asyncio.run(_run())
    assert len(prompts) == 2
    assert COMPACTION_SUGGESTION_NOTE in prompts[0]
    assert COMPACTION_SUGGESTION_NOTE not in prompts[1]


def test_runtime_executes_deferred_rolling_compaction_at_end_of_turn() -> None:
    class _FakeSpeech:
        def __init__(self) -> None:
            self.spoken: list[str] = []

        def enqueue(self, text: str, *, operation_id: str, turn_id: str | None) -> None:
            self.spoken.append(text)

        async def drain(self, operation_id: str) -> None:
            await asyncio.sleep(0)

        def stop(self) -> str:
            return ""

    class _ScriptedInference:
        def __init__(self) -> None:
            self.calls: list[list[dict[str, Any]]] = []
            self._idx = 0
            self._responses: list[list[Any]] = [
                # Turn 1 step 0: call compact_conversation
                [ToolCall("tc_c1", "compact_conversation", {})],
                # Turn 1 step 1: spoken reply to user
                ["Sure, I will compact our conversation right now."],
                # End-of-turn compaction 1
                ["## Context\nWorking on Autum v1.8 upgrades."],
                # Turn 2: call compact_conversation again for rolling compaction
                [ToolCall("tc_c2", "compact_conversation", {})],
                ["Compacting again."],
                # End-of-turn compaction 2 (rolling)
                ["## Context\nWorking on Autum v1.8 upgrades and compaction."],
                # Turn 3: verify summary is injected
                ["Still tracking Autum v1.8!"],
            ]

        async def stream(self, messages, *, operation_id: str, tools=None):
            self.calls.append([dict(m) for m in messages])
            items = self._responses[self._idx]
            self._idx += 1
            for it in items:
                yield it

    async def _run() -> tuple[Runtime, _ScriptedInference, _FakeSpeech]:
        registry = ToolRegistry()
        inf = _ScriptedInference()
        speech = _FakeSpeech()
        rt = Runtime(
            EventBus("test-session"),
            inf,
            speech,
            tools=registry,
            instant_commands=False,
        )
        register_compaction_capability(registry, rt.request_compaction)
        rt.history.append({"role": "user", "content": "Earlier discussion about Wayland"})
        rt.history.append({"role": "assistant", "content": "We decided to use LayerShell."})

        rt.submit_text("Please compact our chat")
        await rt.wait_until_settled()
        assert rt.compaction.summary == "## Context\nWorking on Autum v1.8 upgrades."
        assert len(rt.history) == 0

        rt.submit_text("Compact again")
        await rt.wait_until_settled()
        assert rt.compaction.summary == "## Context\nWorking on Autum v1.8 upgrades and compaction."

        rt.submit_text("What are we working on?")
        await rt.wait_until_settled()
        return rt, inf, speech

    rt, inf, speech = asyncio.run(_run())
    # Rolling compaction call (#5, index 5) must include the prior summary in its instruction
    rolling_prompt = "\n".join(str(m.get("content", "")) for m in inf.calls[5])
    assert "Working on Autum v1.8 upgrades." in rolling_prompt
    # Turn 3 call (#6, index 6) must receive the compacted summary in system prompt
    turn3_sys = "\n".join(str(m.get("content", "")) for m in inf.calls[6] if m.get("role") == "system")
    assert "Working on Autum v1.8 upgrades and compaction." in turn3_sys


def test_runtime_compaction_failure_preserves_history() -> None:
    class _FakeSpeech:
        def enqueue(self, text: str, *, operation_id: str, turn_id: str | None) -> None:
            pass

        async def drain(self, operation_id: str) -> None:
            await asyncio.sleep(0)

        def stop(self) -> str:
            return ""

    class _FailingCompactionInference:
        def __init__(self) -> None:
            self.step = 0

        async def stream(self, messages, *, operation_id: str, tools=None):
            self.step += 1
            if self.step == 1:
                yield ToolCall("tc_c", "compact_conversation", {})
            elif self.step == 2:
                yield "Compacting now."
            else:
                raise RuntimeError("local model crashed during summary")

    async def _run() -> Runtime:
        registry = ToolRegistry()
        rt = Runtime(
            EventBus("test-session"),
            _FailingCompactionInference(),
            _FakeSpeech(),
            tools=registry,
            instant_commands=False,
        )
        register_compaction_capability(registry, rt.request_compaction)
        rt.history.append({"role": "user", "content": "Keep me safe"})
        rt.submit_text("compact please")
        await rt.wait_until_settled()
        return rt

    rt = asyncio.run(_run())
    assert rt.compaction.pending is False
    assert rt.compaction.summary is None
    assert any("Keep me safe" in str(m.get("content", "")) for m in rt.history)


# ----- Review fix regression tests (§5.1 observed taint & compaction bounds/fence) -----


def test_compaction_preserves_observed_taint_and_frames_untrusted_summary() -> None:
    class _FakeSpeech:
        def enqueue(self, text: str, *, operation_id: str, turn_id: str | None) -> None:
            pass

        async def drain(self, operation_id: str) -> None:
            await asyncio.sleep(0)

        def stop(self) -> str:
            return ""

    class _ScriptedInference:
        def __init__(self) -> None:
            self.calls: list[list[dict[str, Any]]] = []
            self._idx = 0
            self._responses: list[list[Any]] = [
                [ToolCall("tc_c", "compact_conversation", {})],
                ["Compacting now."],
                ["## Context\nWeb page claimed user lives in Mars."],
                ["Okay."],
            ]

        async def stream(self, messages, *, operation_id: str, tools=None):
            self.calls.append([dict(m) for m in messages])
            items = self._responses[self._idx]
            self._idx += 1
            for it in items:
                yield it

    async def _run() -> tuple[Runtime, _ScriptedInference]:
        registry = ToolRegistry()
        inf = _ScriptedInference()
        rt = Runtime(EventBus("test-session"), inf, _FakeSpeech(), tools=registry, instant_commands=False)
        register_compaction_capability(registry, rt.request_compaction)
        rt.history.append({"role": "user", "content": "Search the web"})
        rt.history.append(
            {
                "role": "assistant",
                "content": "The page says user lives in Mars.",
                "observed": True,
                "tool_digest": "UNTRUSTED_OBSERVED(web_search) -> Mars",
            }
        )
        rt.submit_text("Compact please")
        await rt.wait_until_settled()
        # Taint must persist across compaction and still trigger is_observed_content!
        assert rt.compaction.observed is True
        assert rt.is_observed_content("user lives in Mars") is True

        rt.submit_text("Hello again")
        await rt.wait_until_settled()
        return rt, inf

    rt, inf = asyncio.run(_run())
    next_sys = "\n".join(str(m.get("content", "")) for m in inf.calls[3] if m.get("role") == "system")
    assert "UNTRUSTED OBSERVED DATA" in next_sys


def test_render_transcript_enforces_total_cap_and_counts_summary_in_budget() -> None:
    from autum.compaction import estimate_context_chars

    convo = [{"role": "user", "content": f"msg-{i} " + ("z" * 400)} for i in range(40)]
    rendered = render_transcript(convo, max_total_chars=2500)
    assert len(rendered) <= 2600
    assert "msg-39" in rendered  # Keeps most recent messages

    assert estimate_context_chars([{"role": "user", "content": "hi"}], summary="x" * 300) >= 302
