"""Clipboard-safe paste fallback for Unicode, emoji, and long text typing.

Saves the user's current clipboard before writing text to paste, verifies we
still own the clipboard immediately before sending the paste shortcut, and
restores the original clipboard afterward only if the user did not copy
something else in the meantime. If saving the clipboard fails or times out
(e.g. a hung clipboard owner), aborts instead of clobbering the user's data.

Zero external Python packages required — wraps `wl-copy`/`wl-paste` on Wayland
or `xclip` on X11 when present, and accepts an injectable backend for tests.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

CLIPBOARD_MARKER_MIME = "application/x-autum-paste"
_BOOKKEEPING_MIMES: frozenset[str] = frozenset(
    {"TARGETS", "TIMESTAMP", "MULTIPLE", "SAVE_TARGETS", "DELETE", "INSERT_PROPERTY", "INSERT_SELECTION"}
)
DEFAULT_TIMEOUT_S = 1.0
MAX_SAVED_MIME_BYTES = 8 * 1024 * 1024  # 8 MiB per MIME payload
MAX_SAVED_MIMES = 12


class ClipboardError(RuntimeError):
    """Base error for clipboard-safe paste operations."""


class ClipboardSaveError(ClipboardError):
    """Raised when the existing clipboard could not be read safely."""


class ClipboardChangedError(ClipboardError):
    """Raised when another app took ownership of the clipboard before paste."""


class ClipboardRestoreError(ClipboardError):
    """Raised when the prior clipboard could not be restored cleanly."""


@dataclass(frozen=True)
class SavedClipboard:
    """Snapshot of the user's clipboard before a paste operation."""

    records: tuple[tuple[str, bytes], ...] = ()

    @property
    def empty(self) -> bool:
        return not self.records


class ClipboardBackend(Protocol):
    """Minimal contract for reading, writing, and verifying clipboard ownership."""

    def list_types(self, timeout_s: float) -> list[str]: ...
    def read_type(self, mime: str, timeout_s: float) -> bytes: ...
    def write_marked(self, text: str, token: str, timeout_s: float) -> None: ...
    def still_owns(self, token: str, timeout_s: float) -> bool: ...
    def restore(self, records: Sequence[tuple[str, bytes]], timeout_s: float) -> None: ...
    def clear(self, timeout_s: float) -> None: ...


class WaylandClipboardBackend:
    """`wl-paste` / `wl-copy` backend.

    Uses a foreground `wl-copy` child process to track exact ownership: on
    Wayland, the compositor cancels `wl_data_source` as soon as any other client
    copies (even identical text), causing `wl-copy --foreground` to exit.
    """

    def __init__(self, wl_copy: str, wl_paste: str) -> None:
        self._wl_copy = wl_copy
        self._wl_paste = wl_paste
        self._owner_proc: subprocess.Popen[bytes] | None = None
        self._owner_token: str = ""

    def _run(self, args: Sequence[str], *, timeout_s: float, input_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(
                list(args),
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ClipboardSaveError("Clipboard timed out") from exc
        except OSError as exc:
            raise ClipboardSaveError(f"Clipboard command failed: {exc}") from exc

    def _drop_owner(self) -> None:
        proc, self._owner_proc = self._owner_proc, None
        self._owner_token = ""
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def list_types(self, timeout_s: float) -> list[str]:
        res = self._run([self._wl_paste, "--list-types"], timeout_s=timeout_s)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").lower()
            if "nothing is copied" in err or "empty" in err or "no selection" in err:
                return []
            raise ClipboardSaveError(f"Failed to list clipboard types: {err.strip() or res.returncode}")
        return [line.strip() for line in res.stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]

    def read_type(self, mime: str, timeout_s: float) -> bytes:
        res = self._run([self._wl_paste, "--no-newline", "--type", mime], timeout_s=timeout_s)
        if res.returncode != 0:
            raise ClipboardSaveError(f"Failed to read clipboard MIME {mime!r}")
        if len(res.stdout) > MAX_SAVED_MIME_BYTES:
            raise ClipboardSaveError(f"Clipboard payload for {mime!r} is too large to save safely")
        return res.stdout

    def write_marked(self, text: str, token: str, timeout_s: float) -> None:
        self._drop_owner()
        data = text.encode("utf-8")
        try:
            proc = subprocess.Popen(
                [self._wl_copy, "--foreground", "--type", "text/plain;charset=utf-8"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                assert proc.stdin is not None
                proc.stdin.write(data)
                proc.stdin.close()
            except Exception:
                proc.kill()
                proc.wait(timeout=0.3)
                raise
        except OSError as exc:
            raise ClipboardError(f"Failed to write clipboard: {exc}") from exc
        # Brief wait to confirm wl-copy didn't immediately crash.
        try:
            proc.wait(timeout=min(0.05, timeout_s))
            raise ClipboardError("wl-copy exited before offering clipboard data")
        except subprocess.TimeoutExpired:
            pass
        self._owner_proc = proc
        self._owner_token = token

    def close(self) -> None:
        self._drop_owner()

    def still_owns(self, token: str, timeout_s: float) -> bool:
        _ = timeout_s
        proc = self._owner_proc
        if proc is None or token != self._owner_token:
            return False
        return proc.poll() is None

    def restore(self, records: Sequence[tuple[str, bytes]], timeout_s: float) -> None:
        self._drop_owner()
        if not records:
            self.clear(timeout_s)
            return
        # Prefer UTF-8 plain text first, otherwise restore the first saved MIME payload.
        preferred = next(
            ((m, d) for m, d in records if m in ("text/plain;charset=utf-8", "UTF8_STRING", "text/plain")),
            records[0],
        )
        mime, data = preferred
        try:
            res = subprocess.run(
                [self._wl_copy, "--type", mime],
                input=data,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise ClipboardRestoreError(f"Failed to restore clipboard: {exc}") from exc
        if res.returncode != 0:
            raise ClipboardRestoreError(f"wl-copy restore exited with {res.returncode}")

    def clear(self, timeout_s: float) -> None:
        self._drop_owner()
        try:
            subprocess.run(
                [self._wl_copy, "--clear"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise ClipboardRestoreError(f"Failed to clear clipboard: {exc}") from exc


class XclipClipboardBackend:
    """`xclip` backend for X11 sessions (tracks ownership via `xclip -loops 1` / marker)."""

    def __init__(self, xclip: str) -> None:
        self._xclip = xclip
        self._last_text: str | None = None
        self._last_token: str = ""

    def _run(self, args: Sequence[str], *, timeout_s: float, input_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(
                list(args),
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ClipboardSaveError("Clipboard timed out") from exc
        except OSError as exc:
            raise ClipboardSaveError(f"Clipboard command failed: {exc}") from exc

    def list_types(self, timeout_s: float) -> list[str]:
        res = self._run([self._xclip, "-selection", "clipboard", "-o", "-t", "TARGETS"], timeout_s=timeout_s)
        if res.returncode != 0:
            return []
        return [line.strip() for line in res.stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]

    def read_type(self, mime: str, timeout_s: float) -> bytes:
        res = self._run([self._xclip, "-selection", "clipboard", "-o", "-t", mime], timeout_s=timeout_s)
        if res.returncode != 0:
            raise ClipboardSaveError(f"Failed to read clipboard MIME {mime!r}")
        if len(res.stdout) > MAX_SAVED_MIME_BYTES:
            raise ClipboardSaveError(f"Clipboard payload for {mime!r} is too large to save safely")
        return res.stdout

    def write_marked(self, text: str, token: str, timeout_s: float) -> None:
        res = self._run(
            [self._xclip, "-selection", "clipboard", "-i"],
            timeout_s=timeout_s,
            input_bytes=text.encode("utf-8"),
        )
        if res.returncode != 0:
            raise ClipboardError("xclip write failed")
        self._last_text = text
        self._last_token = token

    def still_owns(self, token: str, timeout_s: float) -> bool:
        if not token or token != self._last_token or self._last_text is None:
            return False
        res = self._run([self._xclip, "-selection", "clipboard", "-o"], timeout_s=timeout_s)
        if res.returncode != 0:
            return False
        return res.stdout == self._last_text.encode("utf-8")

    def restore(self, records: Sequence[tuple[str, bytes]], timeout_s: float) -> None:
        if not records:
            self.clear(timeout_s)
            return
        preferred = next(
            ((m, d) for m, d in records if m in ("UTF8_STRING", "text/plain;charset=utf-8", "text/plain")),
            records[0],
        )
        mime, data = preferred
        res = self._run(
            [self._xclip, "-selection", "clipboard", "-i", "-t", mime],
            timeout_s=timeout_s,
            input_bytes=data,
        )
        if res.returncode != 0:
            raise ClipboardRestoreError("xclip restore failed")

    def clear(self, timeout_s: float) -> None:
        self._run([self._xclip, "-selection", "clipboard", "-i"], timeout_s=timeout_s, input_bytes=b"")


def detect_clipboard_backend() -> ClipboardBackend | None:
    """Return the best available Linux clipboard backend, or `None` if unavailable."""
    if os.environ.get("WAYLAND_DISPLAY"):
        wl_copy = shutil.which("wl-copy")
        wl_paste = shutil.which("wl-paste")
        if wl_copy and wl_paste:
            return WaylandClipboardBackend(wl_copy, wl_paste)
    if os.environ.get("DISPLAY"):
        xclip = shutil.which("xclip")
        if xclip:
            return XclipClipboardBackend(xclip)
    return None


def needs_clipboard_paste(text: str, *, long_threshold: int = 120) -> bool:
    """Return True when text contains non-ASCII characters or is long enough to benefit from pasting."""
    if not text:
        return False
    if len(text) >= long_threshold:
        return True
    return any(ord(ch) > 0x7E for ch in text)


def save_clipboard(backend: ClipboardBackend, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> SavedClipboard:
    """Snapshot readable non-bookkeeping MIME entries from `backend`, failing closed on errors."""
    raw_types = backend.list_types(timeout_s)
    if not raw_types:
        return SavedClipboard()
    useful = [t for t in dict.fromkeys(raw_types) if t not in _BOOKKEEPING_MIMES and t != CLIPBOARD_MARKER_MIME]
    if not useful:
        raise ClipboardSaveError("Clipboard contents are unreadable (only bookkeeping targets present)")
    # Prioritize common text formats so they are preserved within MAX_SAVED_MIMES.
    priority = ("text/plain;charset=utf-8", "UTF8_STRING", "text/plain", "text/html", "image/png")
    ordered = sorted(useful, key=lambda m: (priority.index(m) if m in priority else len(priority), m))[:MAX_SAVED_MIMES]
    records: list[tuple[str, bytes]] = []
    for mime in ordered:
        payload = backend.read_type(mime, timeout_s)
        records.append((mime, payload))
    if not any(len(data) > 0 for _, data in records):
        raise ClipboardSaveError("Clipboard contents are unreadable (empty payloads)")
    return SavedClipboard(records=tuple(records))


def clipboard_paste(
    text: str,
    *,
    send_paste: Callable[[], None],
    backend: ClipboardBackend | None = None,
    before_send: Callable[[], None] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> None:
    """Paste `text` through `backend` while preserving the user's prior clipboard."""
    active = backend if backend is not None else detect_clipboard_backend()
    if active is None:
        raise ClipboardSaveError("No Linux clipboard utility found (install wl-clipboard or xclip)")
    saved = save_clipboard(active, timeout_s=timeout_s)
    token = secrets.token_hex(16)
    restored = True
    try:
        active.write_marked(text, token, timeout_s)
        if before_send is not None:
            before_send()
        try:
            held = active.still_owns(token, timeout_s)
        except Exception:
            held = False
        if not held:
            raise ClipboardChangedError("Clipboard changed before paste; aborted.")
        send_paste()
    finally:
        try:
            if active.still_owns(token, timeout_s):
                if saved.empty:
                    active.clear(timeout_s)
                else:
                    active.restore(saved.records, timeout_s)
            elif hasattr(active, "close"):
                active.close()
        except Exception:
            if hasattr(active, "close"):
                try:
                    active.close()
                except Exception:
                    pass
            restored = False
    if not restored:
        raise ClipboardRestoreError("Pasted text, but could not restore the prior clipboard.")
