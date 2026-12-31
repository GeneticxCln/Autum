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
