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
