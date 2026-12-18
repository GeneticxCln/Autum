"""Numbered Set-of-Mark overlay badges (`show numbers` / `click N`).

Places up to 48 non-overlapping numbered pills beside visible interactive
AT-SPI controls so their text stays readable, expires them automatically after
20 seconds, and lets the user say `click 2` (or `click number two`) with zero
LLM call. Malformed or expired selections reserve the command and fail closed
locally (`0`) instead of guessing or forwarding to the model.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

MAX_BADGES = 48
BADGE_LIFETIME_S = 20.0
BADGE_HALF = 14

_WORDS: list[str] = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
for _tens in ("twenty", "thirty", "forty"):
    _WORDS.append(_tens)
    _WORDS.extend(f"{_tens} {_one}" for _one in _WORDS[1:10])

_CLEAN_RE = re.compile(r"[^\w\s-]+", re.UNICODE)
_SHOW_RE = re.compile(r"^show\s+(?:the\s+)?numbers$", re.IGNORECASE)
_HIDE_RE = re.compile(r"^hide\s+(?:the\s+)?numbers$", re.IGNORECASE)
_CLICK_RE = re.compile(r"^click\s+(?:number\s+)?(.+)$", re.IGNORECASE)
_RESERVED_CLICK_RE = re.compile(
    r"^click\s+(?:number\b|[+\-#]?\d|(?:fifty|sixty|seventy|eighty|ninety)\b)",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    cleaned = _CLEAN_RE.sub(" ", (text or "").strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_index(value: str) -> int:
    if re.fullmatch(r"[1-9]\d?", value):
        idx = int(value)
        return idx if 1 <= idx <= MAX_BADGES else 0
    try:
        idx = _WORDS.index(value)
    except ValueError:
        return 0
    return idx if 1 <= idx <= MAX_BADGES else 0


def parse_number_command(text: str, *, active: bool = False) -> str | int | None:
    """Parse a numbered-overlay command.

    Returns:
      - `"show"` or `"hide"`
      - `1..48` for a valid selection
      - `0` when the input is a malformed/out-of-range/bare selection (fail closed
        locally — never forward to the LLM)
      - `None` when the input is not a numbered-overlay command
    """
    norm = _normalize(text)
    if not norm:
        return None
    if _SHOW_RE.match(norm):
        return "show"
    if _HIDE_RE.match(norm):
        return "hide"
    m = _CLICK_RE.match(norm)
    if not m:
        return 0 if (active and norm == "click") else None
    value = m.group(1).replace("-", " ").strip()
    idx = _parse_index(value)
    if idx:
        return idx
    if active or _RESERVED_CLICK_RE.match(norm) or (value.split(" ")[0] in _WORDS):
        return 0
    return None


@dataclass(frozen=True)
class NumberBadge:
    """One placed numbered badge tied to a `UiElement`."""

    number: int
    x: int  # Center X in screen pixels
    y: int  # Center Y in screen pixels
    element: Any

    def to_guide_item(self) -> dict[str, Any]:
        return {
            "kind": "badge",
            "x": self.x,
            "y": self.y,
            "label": str(self.number),
            "color": "#7cc7e8",
        }


def layout_badges(
    elements: Sequence[Any],
    *,
    screen_width: int = 1920,
    screen_height: int = 1080,
    limit: int = MAX_BADGES,
) -> list[NumberBadge]:
    """Place numbered badges beside controls when room allows, else on top-left corner."""
    cap = max(1, min(MAX_BADGES, int(limit)))
    width = max(100, int(screen_width))
    height = max(100, int(screen_height))

    visible: list[tuple[Any, tuple[int, int, int, int]]] = []
    for el in elements:
        bounds = getattr(el, "bounds", (0, 0, 0, 0))
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            continue
        bx, by, bw, bh = int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3])
        if bw <= 0 or bh <= 0:
            continue
        if bx + bw < 0 or by + bh < 0 or bx >= width or by >= height:
            continue
        visible.append((el, (bx, by, bx + bw, by + bh)))

    visible.sort(key=lambda pair: (pair[1][1], pair[1][0]))
    rects = [r for _, r in visible]
    points: list[tuple[int, int]] = []
    badges: list[NumberBadge] = []

    def _crowded(px: float, py: float) -> bool:
        return any(abs(ox - px) < 33 and abs(oy - py) < 32 for ox, oy in points)

    def _free(px: float, py: float) -> bool:
        if px < BADGE_HALF + 2 or py < BADGE_HALF + 2 or px > width - BADGE_HALF - 2 or py > height - BADGE_HALF - 2:
            return False
        if _crowded(px, py):
            return False
        return not any(
            px + BADGE_HALF > r[0] and px - BADGE_HALF < r[2] and py + BADGE_HALF > r[1] and py - BADGE_HALF < r[3]
            for r in rects
        )

    for el, (left, top, right, bottom) in visible:
        mid_y = (top + bottom) / 2.0
        mid_x = (left + right) / 2.0
        candidates = (
            (left - BADGE_HALF - 5, mid_y),
            (right + BADGE_HALF + 5, mid_y),
            (mid_x, bottom + BADGE_HALF + 3),
            (mid_x, top - BADGE_HALF - 3),
        )
        chosen = next(((cx, cy) for cx, cy in candidates if _free(cx, cy)), None)
        if chosen is not None:
            px, py = round(chosen[0]), round(chosen[1])
        else:
            px = round(max(BADGE_HALF + 2, min(width - BADGE_HALF - 2, left)))
            py = round(max(BADGE_HALF + 2, min(height - BADGE_HALF - 2, top)))
            if _crowded(px, py):
                continue
        points.append((px, py))
        badges.append(NumberBadge(number=len(badges) + 1, x=px, y=py, element=el))
        if len(badges) >= cap:
            break
    return badges


class NumbersOverlayState:
    """Tracks currently displayed numbered badges with strict automatic expiry."""

    def __init__(
        self,
        *,
        lifetime_s: float = BADGE_LIFETIME_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.lifetime_s = max(2.0, float(lifetime_s))
        self._clock = clock
        self._badges: list[NumberBadge] = []
        self._expires_at: float = 0.0

    @property
    def active(self) -> bool:
        if not self._badges:
            return False
        if self._clock() >= self._expires_at:
            self._badges = []
            self._expires_at = 0.0
            return False
        return True

    @property
    def badges(self) -> tuple[NumberBadge, ...]:
        return tuple(self._badges) if self.active else ()

    def show(
        self,
        elements: Sequence[Any],
        *,
        screen_width: int = 1920,
        screen_height: int = 1080,
        bus: Any = None,
    ) -> list[NumberBadge]:
        placed = layout_badges(elements, screen_width=screen_width, screen_height=screen_height)
        self._badges = placed
        self._expires_at = self._clock() + self.lifetime_s if placed else 0.0
        if bus is not None:
            try:
                if placed:
                    bus.emit(
                        "guide.annotation",
                        {
                            "items": [b.to_guide_item() for b in placed],
                            "ttl_ms": int(self.lifetime_s * 1000),
                        },
                    )
                else:
                    bus.emit("guide.cleared", {})
            except Exception:
                pass
        return placed

    def hide(self, *, bus: Any = None) -> bool:
        was_active = bool(self._badges)
        self._badges = []
        self._expires_at = 0.0
        if bus is not None and was_active:
            try:
                bus.emit("guide.cleared", {})
            except Exception:
                pass
        return was_active

    def pick(self, number: int, *, bus: Any = None) -> NumberBadge | None:
        if not self.active or number < 1 or number > len(self._badges):
            return None
        chosen = self._badges[number - 1]
        self.hide(bus=bus)
        return chosen
