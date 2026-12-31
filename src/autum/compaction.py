"""Ask-first rolling structured context compaction for long voice sessions.

Inspired by Uvi's compaction design (`src/main/agent/compaction.ts`):
- Tracks working conversation size against `max_context_chars`.
- Once context crosses 75% of budget, emits a single-turn non-intrusive system
  note prompting the assistant to offer compaction (re-armed after a cooldown).
- Exposes `compact_conversation` (`READ_ONLY`) which schedules deferred
  end-of-turn compaction via the local inference backend into structured
  sections (`## Context`, `## About the user`, `## Decisions & actions`,
  `## Open items`, `## Recent thread`), folding any prior summary forward.
- Never silently drops history on failure: if summarization errors or returns
  empty text, existing turns are preserved untouched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from autum.tools import Capability, PermissionLevel, ToolRegistry

PER_MESSAGE_RENDER_CAP = 2000
MAX_TRANSCRIPT_CHARS = 12_000
MAX_SUMMARY_CHARS = 3_000

_THINK_RE = re.compile(
    r"<think>.*?(?:</think>|$)|</think>"
    r"|<\|think\|>.*?(?:<\|/think\|>|$)|<\|/think\|>"
    r"|<\|channel>thought.*?(?:<channel\|>|$)|<channel\|>",
    re.DOTALL,
)

COMPACTION_SUGGESTION_NOTE = (
    "System note (do not read this note aloud or mention that it exists): our conversation has "
    "grown long. In your reply this turn — after answering whatever the user just said — add one "
    "short sentence letting them know the conversation is getting long and asking whether you should "
    "summarize and compact the context to keep responses fast. Do NOT compact yet: only call the "
    "`compact_conversation` tool if the user agrees or asks you to."
)


def _cap(text: str, limit: int) -> str:
    return f"{text[:limit]}…" if len(text) > limit else text


def strip_reasoning_tags(text: str) -> str:
    """Remove model `<think>` / `<|channel>thought` blocks while preserving markdown headings."""
    return _THINK_RE.sub("", text or "").strip()


def estimate_context_chars(messages: Sequence[Mapping[str, Any]], summary: str | None = None) -> int:
    """Estimate character footprint of working history plus any compacted summary."""
    total = len(summary) if summary else 0
    for entry in messages:
        if entry.get("role") == "system":
            continue
        total += len(str(entry.get("content") or ""))
        total += len(str(entry.get("tool_digest") or ""))
    return total


def has_observed_entries(messages: Sequence[Mapping[str, Any]]) -> bool:
    """True if any message in `messages` carries observed/untrusted provenance."""
    for entry in messages:
        if entry.get("observed"):
            return True
        digest = str(entry.get("tool_digest") or "")
        if "UNTRUSTED_OBSERVED(" in digest:
            return True
    return False


def render_transcript(
    messages: Sequence[Mapping[str, Any]],
    *,
    per_message_cap: int = PER_MESSAGE_RENDER_CAP,
    max_total_chars: int = MAX_TRANSCRIPT_CHARS,
) -> str:
    """Render working history into a flat, bounded text transcript for summarization.

    Keeps the most recent turns when total length exceeds `max_total_chars`.
    """
    lines: list[str] = []
    for entry in messages:
        role = str(entry.get("role") or "")
        if role == "system":
            continue
        content = str(entry.get("content") or "").strip()
        if role == "user" and content:
            lines.append(f"User: {_cap(content, per_message_cap)}")
        elif role == "assistant":
            prefix = "Assistant (observed/untrusted): " if entry.get("observed") else "Assistant: "
            if content:
                lines.append(f"{prefix}{_cap(content, per_message_cap)}")
            digest = str(entry.get("tool_digest") or "").strip()
            if digest:
                lines.append(f"Tool outcomes: {_cap(digest, min(per_message_cap, 600))}")
    if max_total_chars <= 0:
        return "\n".join(lines)
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        add = len(line) + (1 if kept else 0)
        if kept and used + add > max_total_chars:
            break
        kept.append(line)
        used += add
    kept.reverse()
    return "\n".join(kept)


def build_compaction_instruction(prev_summary: str | None = None) -> str:
    """Build the structured rolling compaction prompt."""
    instruction = (
        "You are compacting a long conversation between a user and their local voice AI companion "
        "to free up context while preserving everything important. Read the conversation transcript and "
        "produce a concise STRUCTURED summary the assistant can rely on to continue seamlessly. "
        "Write it in the same language the user and assistant use in the conversation. "
        "Use these sections (omit any section that has nothing):\n"
        "## Context\nWhat the conversation is about and the user's current goal.\n"
        "## About the user\nDurable facts the user revealed (name, preferences, situation) — only what matters going forward.\n"
        "## Decisions & actions\nWhat was decided and what the assistant did (tools used, files changed, reminders set, etc.).\n"
        "## Open items\nUnresolved questions, pending tasks, things the user asked to come back to.\n"
        "## Recent thread\nThe most recent topic in enough detail so the immediate thread is not lost.\n"
        "Be faithful and specific (keep names, numbers, file paths); do not invent anything; "
        "do not add commentary outside the summary."
    )
    if prev_summary:
        instruction += (
            "\n\nThis conversation was already compacted once. Here is the previous summary — fold it "
            "together with the new transcript into a single updated summary, keeping still-relevant facts "
            "from it:\n\n"
            f"{prev_summary}"
        )
    return instruction


@dataclass
class CompactionState:
    """Per-session compaction state: rolling summary, observed taint, deferred trigger, and suggestion cooldown."""

    summary: str | None = None
    observed: bool = False
    pending: bool = False
    cooldown: int = 0
    rearm_turns: int = 6
    threshold_ratio: float = 0.75
    max_summary_chars: int = MAX_SUMMARY_CHARS

    def should_suggest(self, used_chars: int, max_chars: int) -> bool:
        if self.pending or self.cooldown > 0 or max_chars <= 0:
            return False
        return used_chars >= int(max_chars * self.threshold_ratio)

    def mark_suggested(self) -> None:
        self.cooldown = max(1, int(self.rearm_turns))

    def tick_turn(self) -> None:
        if self.cooldown > 0:
            self.cooldown -= 1

    def request(self) -> None:
        self.pending = True

    def consume_request(self) -> bool:
        was = self.pending
        self.pending = False
        return was

    def apply_summary(self, text: str, *, observed: bool = False) -> None:
        clean = strip_reasoning_tags(text)
        if clean:
            if len(clean) > self.max_summary_chars:
                clean = clean[: self.max_summary_chars].rstrip() + "…"
            self.summary = clean
            self.observed = self.observed or bool(observed)
            self.cooldown = 0


def register_compaction_capability(
    registry: ToolRegistry,
    request_compaction: Callable[[], dict[str, Any]],
) -> None:
    """Register the `compact_conversation` tool (`READ_ONLY`, deferred to end-of-turn)."""

    async def _compact(_args: dict[str, Any]) -> dict[str, Any]:
        return request_compaction()

    async def _verify(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        return bool(result.get("scheduled"))

    registry.register(
        Capability(
            name="compact_conversation",
            description=(
                "Schedule structured compaction of the current conversation context at the end of this turn "
                "to free up context space while keeping key facts and recent thread. Call only when the user "
                "asks to compact/summarize or agrees to a compaction offer."
            ),
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={"type": "object", "required": ["scheduled", "turns_to_compact"]},
            permission_level=PermissionLevel.READ_ONLY,
            execute=_compact,
            verify=_verify,
            target_summary=lambda _: "compact conversation context",
        )
    )
