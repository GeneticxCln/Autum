"""Linux desktop UI control: AT-SPI background actions, Wayland RemoteDesktop, and safety gate.

Zero external Python packages required — talks directly to:
- AT-SPI over D-Bus (`org.a11y.Bus` / `org.a11y.atspi.*`) via `gi.repository.Gio`
  for background UI inspection, focus, button clicks, and text entry without
  moving the user's pointer or stealing focus.
- XDG Desktop Portal `org.freedesktop.portal.RemoteDesktop` + `ScreenCast` via
  `gi.repository.Gio` for opt-in Wayland pointer/keyboard Drive actions.

Security & safety invariants (Option A):
- Excluded apps/windows (KeePassXC, 1Password, Bitwarden, KWallet, Polkit, Pinentry,
  Password, GPG, Seahorse, plus live user `excluded_windows`) are hard-denied at
  both the application root AND window/frame/dialog/tab level — never read, never acted on.
- Password / secret AT-SPI roles (`password text`) are never read and never acted on.
- Dangerous shell payloads (`curl|sh`, `sudo`, `rm -rf /`, etc.) are hard-denied.
- Irreversible / risky UI targets (Send, Delete, Pay, Checkout, Submit, Sign in,
  Quit, Close, etc.) and destructive key combos (canonicalized regardless of key order
  or modifier alias) escalate to `confirm` so Autum's `ApprovalGate` requires explicit
  user approval before acting.
- Raw pointer/keyboard Drive control via RemoteDesktop is OFF by default and fails
  closed unless explicitly opted in via `remote_desktop_control = true`.
"""

from __future__ import annotations

import asyncio
import enum
import re
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence


class ControlMode(enum.StrEnum):
    """How Autum acts on the desktop during screen tasks."""

    DRY_RUN = "dry_run"        # Plan and show target reticle/labels, never inject input
    BACKGROUND = "background"  # Act via AT-SPI in the background without moving your pointer
    DRIVE = "drive"            # Opt-in full mouse/keyboard via Wayland RemoteDesktop
    GUIDE = "guide"            # Draw circles/highlights/arrows and explain, never act

PORTAL_BUS = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
REMOTE_DESKTOP_IFACE = "org.freedesktop.portal.RemoteDesktop"
SCREENCAST_IFACE = "org.freedesktop.portal.ScreenCast"
REQUEST_IFACE = "org.freedesktop.portal.Request"
SESSION_IFACE = "org.freedesktop.portal.Session"

ATSPI_BUS = "org.a11y.Bus"
ATSPI_BUS_PATH = "/org/a11y/bus"
ATSPI_REGISTRY_BUS = "org.a11y.atspi.Registry"
ATSPI_ROOT_PATH = "/org/a11y/atspi/accessible/root"
ATSPI_ACCESSIBLE = "org.a11y.atspi.Accessible"
ATSPI_COMPONENT = "org.a11y.atspi.Component"
ATSPI_ACTION = "org.a11y.atspi.Action"
ATSPI_EDITABLE = "org.a11y.atspi.EditableText"

# Interactive AT-SPI roles worth exposing as `#N` targets.
INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "push button",
        "toggle button",
        "check box",
        "radio button",
        "menu item",
        "check menu item",
        "radio menu item",
        "text",
        "entry",
        "combo box",
        "spin button",
        "link",
        "page tab",
        "list item",
        "tree item",
        "slider",
        "switch",
    }
)

CONTAINER_TITLE_ROLES: frozenset[str] = frozenset(
    {"frame", "dialog", "window", "alert", "document web", "page tab"}
)

PASSWORD_ROLES: frozenset[str] = frozenset({"password text", "password_text"})

DEFAULT_EXCLUDED_APPS: tuple[str, ...] = (
    "keepassxc",
    "1password",
    "bitwarden",
    "kwallet",
    "kwalletmanager",
    "polkit",
    "pinentry",
    "password",
    "seahorse",
    "gpg",
)

# Hard-deny patterns when typing text into any UI control or terminal.
_DANGEROUS_SHELL_RE = re.compile(
    r"(?:"
    r"\b(?:curl|wget)\b[^\n]*\|\s*(?:env\s+\S+\s+|sudo\s+)?(?:/\S*/)?(?:ba|z|da|k|a)?sh\b"
    r"|\b(?:ba|z)?sh\s+-c\s+['\"][^\n]*(?:curl|wget)\b"
    r"|\brm\s+(?:-[a-zA-Z]*[rR][a-zA-Z]*\s+-[a-zA-Z]*f[a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*\s+-[a-zA-Z]*[rR][a-zA-Z]*|"
    r"-[a-zA-Z]*[rR][a-zA-Z]*f[a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*[rR][a-zA-Z]*|"
    r"--recursive\s+--force|--force\s+--recursive)\s+(?:/(?:$|\s|;|&&|\|\||\*)|--no-preserve-root|\$HOME|~)"
    r"|(?:^|[;&|`(])\s*sudo\b"
    r"|\bdd\s+if=/dev/"
    r"|\bmkfs(?:\.\w+)?\b"
    r"|:\(\)\s*\{\s*:\|:\s*&\s*\}\s*;\s*:"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

# Risky / irreversible element names that MUST escalate to user approval.
_RISKY_LABEL_RE = re.compile(
    r"\b(?:"
    r"send|post|publish|reply\s+all|tweet|share\s+publicly"
    r"|delete|remove|erase|trash|purge|wipe|destroy|empty\s+trash|clear\s+all|reset"
    r"|pay|purchase|buy|order|checkout|place\s+order|subscribe|transfer|withdraw|donate"
    r"|submit|confirm|authorize|approve|grant|allow\s+all"
    r"|sign\s+in|log\s+in|login|authenticate|unlock"
    r"|uninstall|format|shutdown|shut\s+down|power\s+off|reboot|restart|log\s+out|logout"
    r"|quit|exit|close\s+window|close\s+all|revoke|terminate|kill"
    r")\b",
    re.IGNORECASE,
)

_PASSWORD_HINT_RE = re.compile(
    r"\b(?:password|passcode|passphrase|pin\s*code|secret\s*key|api\s*key|recovery\s*key|otp|2fa)\b",
    re.IGNORECASE,
)

_KEY_ALIASES: dict[str, str] = {
    "control": "ctrl",
    "ctl": "ctrl",
    "meta": "super",
    "win": "super",
    "cmd": "super",
    "command": "super",
    "del": "delete",
    "esc": "escape",
    "enter": "return",
    "pgup": "page_up",
    "pageup": "page_up",
    "pgdn": "page_down",
    "pagedown": "page_down",
    "ins": "insert",
}

# Canonical order-independent key sets that close, quit, or permanently delete.
_CLOSE_OR_DELETE_COMBO_SETS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"ctrl", "q"}),
        frozenset({"alt", "f4"}),
        frozenset({"ctrl", "w"}),
        frozenset({"ctrl", "shift", "q"}),
        frozenset({"ctrl", "shift", "w"}),
        frozenset({"super", "q"}),
        frozenset({"shift", "delete"}),
        frozenset({"ctrl", "alt", "delete"}),
    }
)


def parse_key_combo(combo: str) -> list[str]:
    """Parse a key combo like 'Ctrl+Shift+Q', 'ctrl++', or 'alt+f4' into canonical tokens."""
    raw = combo or ""
    if not raw.strip():
        return []
    # Preserve literal '+' key when written as 'ctrl++' or '+'
    tokens: list[str] = []
    cur = ""
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "+":
            if cur.strip():
                tokens.append(cur.strip())
                cur = ""
            elif i == n - 1 or (i + 1 < n and raw[i + 1] == "+"):
                tokens.append("plus")
            i += 1
            continue
        cur += ch
        i += 1
    if cur == " ":
        tokens.append("space")
    elif cur.strip():
        tokens.append(cur.strip())
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        out.append(_KEY_ALIASES.get(low, low))
    return out


@dataclass(frozen=True)
class UiElement:
    """One interactive accessibility element on the Linux desktop."""

    ref: str  # e.g. "#1"
    app_name: str
    role: str
    name: str
    description: str = ""
    window_title: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)
    actions: tuple[str, ...] = ()
    bus_name: str = ""
    object_path: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        x, y, w, h = self.bounds
        return {
            "ref": self.ref,
            "app": self.app_name,
            "role": self.role,
            "name": self.name,
            "bounds": {"x": x, "y": y, "w": w, "h": h},
            "actions": list(self.actions),
        }


@dataclass(frozen=True)
class SafetyVerdict:
    """Decision from `DesktopSafetyGate`: allow, confirm (requires ApprovalGate), or deny."""

    decision: str  # "allow", "confirm", "deny"
    reason: str = ""


class DesktopSafetyGate:
    """Policy evaluator for AT-SPI and RemoteDesktop actions (Option A).

    Holds a live reference to `excluded_windows` so Settings hot-reloads take
    effect immediately without restarting Autum.
    """

    def __init__(self, excluded_windows: Sequence[str] = DEFAULT_EXCLUDED_APPS) -> None:
        self._excluded_source = excluded_windows

    @property
    def excluded_tokens(self) -> frozenset[str]:
        return frozenset(
            s.strip().lower()
            for s in (*DEFAULT_EXCLUDED_APPS, *self._excluded_source)
            if s and str(s).strip()
        )

    def is_excluded_app(self, app_name: str, window_title: str = "") -> bool:
        hay = f"{app_name} {window_title}".lower()
        return any(tok in hay for tok in self.excluded_tokens)

    def is_password_element(self, role: str, name: str = "", description: str = "") -> bool:
        r = (role or "").strip().lower()
        if r in PASSWORD_ROLES:
            return True
        if r in ("text", "entry") and _PASSWORD_HINT_RE.search(f"{name} {description}"):
            return True
        return False

    def check_text_payload(self, text: str) -> SafetyVerdict:
        if _DANGEROUS_SHELL_RE.search(text or ""):
            return SafetyVerdict("deny", "blocked dangerous shell command payload")
        if "\n" in text or "\r" in text:
            return SafetyVerdict("confirm", "text contains a newline which can submit or send")
        return SafetyVerdict("allow")

    def check_key_combo(self, combo: str) -> SafetyVerdict:
        tokens = parse_key_combo(combo)
        if not tokens:
            return SafetyVerdict("deny", "empty key combination")
        key_set = frozenset(tokens)
        if key_set in _CLOSE_OR_DELETE_COMBO_SETS:
            return SafetyVerdict("confirm", f"key combo {'+'.join(tokens)!r} closes or deletes")
        return SafetyVerdict("allow")

    def check_element_action(
        self,
        element: UiElement,
        action: str,
        *,
        text: str = "",
    ) -> SafetyVerdict:
        if self.is_excluded_app(element.app_name, element.window_title):
            return SafetyVerdict("deny", f"app/window {element.app_name!r} is excluded for privacy")
        if self.is_password_element(element.role, element.name, element.description):
            return SafetyVerdict("deny", "refusing to read or interact with a password/secret field")

        if action == "type":
            txt_verdict = self.check_text_payload(text)
            if txt_verdict.decision != "allow":
                return txt_verdict

        label = f"{element.name} {element.description}".strip()
        if action in ("press", "click") and _RISKY_LABEL_RE.search(label):
            return SafetyVerdict("confirm", f"risky target {element.name!r} requires confirmation")
        if action == "type" and _RISKY_LABEL_RE.search(label):
            return SafetyVerdict("confirm", f"typing into sensitive field {element.name!r} requires confirmation")
        return SafetyVerdict("allow")


# ----- AT-SPI D-Bus client (zero extra dependencies via Gio.DBus) -------


class AtSpiController:
    """Background UI inspection and control through Linux AT-SPI over Gio.DBus."""

    def __init__(
        self,
        safety: DesktopSafetyGate | None = None,
        *,
        connect_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.safety = safety or DesktopSafetyGate()
        self._connect_fn = connect_fn
        self._lock = threading.Lock()
        self._conn_lock = threading.Lock()
        self._elements: dict[str, UiElement] = {}
        self._conn: Any = None

    def clear_cache(self) -> None:
        with self._lock:
            self._elements.clear()

    def close(self) -> None:
        self.clear_cache()
        with self._conn_lock:
            conn, self._conn = self._conn, None
        if conn is not None and hasattr(conn, "close_sync"):
            try:
                conn.close_sync(None)
            except Exception:
                pass

    def _get_connection(self) -> Any:
        with self._conn_lock:
            if self._conn is not None:
                is_closed = getattr(self._conn, "is_closed", None)
                if not (callable(is_closed) and is_closed()):
                    return self._conn
                self._conn = None
            if self._connect_fn is not None:
                self._conn = self._connect_fn()
                return self._conn
            from gi.repository import Gio

            session = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            res = session.call_sync(
                ATSPI_BUS,
                ATSPI_BUS_PATH,
                ATSPI_BUS,
                "GetAddress",
                None,
                None,
                Gio.DBusCallFlags.NONE,
                2000,
                None,
            )
            addr = res.unpack()[0]
            if not addr:
                raise RuntimeError("AT-SPI accessibility bus returned an empty address")
            self._conn = Gio.DBusConnection.new_for_address_sync(
                addr,
                Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION,
                None,
                None,
            )
            return self._conn

    @staticmethod
    def _dbus_call(
        conn: Any,
        bus: str,
        path: str,
        iface: str,
        method: str,
        params: Any = None,
        timeout_ms: int = 1200,
    ) -> Any:
        from gi.repository import Gio

        return conn.call_sync(
            bus,
            path,
            iface,
            method,
            params,
            None,
            Gio.DBusCallFlags.NONE,
            timeout_ms,
            None,
        )

    @classmethod
    def _get_prop(cls, conn: Any, bus: str, path: str, iface: str, prop: str) -> Any:
        from gi.repository import GLib

        res = cls._dbus_call(
            conn,
            bus,
            path,
            "org.freedesktop.DBus.Properties",
            "Get",
            GLib.Variant("(ss)", (iface, prop)),
        )
        return res.unpack()[0]

    def _list_elements_sync(self, app_filter: str = "", max_elements: int = 50) -> list[UiElement]:
        conn = self._get_connection()
        needle = (app_filter or "").strip().lower()
        limit = max(1, min(100, int(max_elements)))

        children_res = self._dbus_call(
            conn, ATSPI_REGISTRY_BUS, ATSPI_ROOT_PATH, ATSPI_ACCESSIBLE, "GetChildren"
        )
        apps = children_res.unpack()[0]
        found: list[UiElement] = []

        for app_bus, app_path in apps:
            if len(found) >= limit:
                break
            try:
                app_name = str(self._get_prop(conn, app_bus, app_path, ATSPI_ACCESSIBLE, "Name") or "").strip()
            except Exception:
                continue
            if not app_name or self.safety.is_excluded_app(app_name):
                continue
            if needle and needle not in app_name.lower():
                continue

            # Breadth-first bounded walk inside this application; tracks enclosing window/tab title
            # so excluded browser tabs or dialogs (e.g. "Bitwarden — Firefox") are pruned completely.
            stack: list[tuple[str, str, int, str]] = [(app_bus, app_path, 0, "")]
            visited = 0
            while stack and len(found) < limit and visited < 350:
                bus, path, depth, win_title = stack.pop(0)
                visited += 1
                try:
                    role = str(
                        self._dbus_call(conn, bus, path, ATSPI_ACCESSIBLE, "GetRoleName").unpack()[0]
                    ).strip().lower()
                except Exception:
                    continue
                if role in PASSWORD_ROLES:
                    continue
                try:
                    name = str(self._get_prop(conn, bus, path, ATSPI_ACCESSIBLE, "Name") or "").strip()
                except Exception:
                    name = ""
                try:
                    desc = str(self._get_prop(conn, bus, path, ATSPI_ACCESSIBLE, "Description") or "").strip()
                except Exception:
                    desc = ""
                if self.safety.is_password_element(role, name, desc):
                    continue

                cur_title = win_title
                if role in CONTAINER_TITLE_ROLES and name:
                    cur_title = f"{win_title} {name}".strip() if win_title else name
                    if self.safety.is_excluded_app(app_name, cur_title):
                        continue  # Prune entire excluded window/dialog/tab subtree

                if role in INTERACTIVE_ROLES and (name or desc):
                    bounds = (0, 0, 0, 0)
                    try:
                        from gi.repository import GLib

                        ext = self._dbus_call(
                            conn, bus, path, ATSPI_COMPONENT, "GetExtents", GLib.Variant("(u)", (0,))
                        ).unpack()[0]
                        bx, by, bw, bh = int(ext[0]), int(ext[1]), int(ext[2]), int(ext[3])
                        if 0 <= bx <= 32000 and 0 <= by <= 32000 and 0 < bw <= 32000 and 0 < bh <= 32000:
                            bounds = (bx, by, bw, bh)
                    except Exception:
                        pass
                    actions: list[str] = []
                    try:
                        raw_acts = self._dbus_call(conn, bus, path, ATSPI_ACTION, "GetActions").unpack()[0]
                        actions = [str(a[0]).strip() for a in raw_acts if a and a[0]]
                    except Exception:
                        pass
                    ref = f"#{len(found) + 1}"
                    found.append(
                        UiElement(
                            ref=ref,
                            app_name=app_name,
                            role=role,
                            name=name[:120],
                            description=desc[:120],
                            window_title=cur_title[:200],
                            bounds=bounds,
                            actions=tuple(actions[:6]),
                            bus_name=bus,
                            object_path=path,
                        )
                    )

                if depth < 8:
                    try:
                        kids = self._dbus_call(conn, bus, path, ATSPI_ACCESSIBLE, "GetChildren").unpack()[0]
                        for kb, kp in kids[:40]:
                            stack.append((kb, kp, depth + 1, cur_title))
                    except Exception:
                        pass

        with self._lock:
            self._elements = {el.ref: el for el in found}
        return found

    async def list_elements(self, app_filter: str = "", max_elements: int = 50) -> list[UiElement]:
        return await asyncio.to_thread(self._list_elements_sync, app_filter, max_elements)

    def lookup(self, ref: str) -> UiElement | None:
        key = ref.strip()
        if key and not key.startswith("#"):
            key = f"#{key}"
        with self._lock:
            return self._elements.get(key)

    def _verify_live_element(self, conn: Any, el: UiElement) -> None:
        live_role = str(
            self._dbus_call(conn, el.bus_name, el.object_path, ATSPI_ACCESSIBLE, "GetRoleName").unpack()[0]
        ).strip().lower()
        live_name = str(
            self._get_prop(conn, el.bus_name, el.object_path, ATSPI_ACCESSIBLE, "Name") or ""
        ).strip()
        try:
            live_desc = str(
                self._get_prop(conn, el.bus_name, el.object_path, ATSPI_ACCESSIBLE, "Description") or ""
            ).strip()
        except Exception:
            live_desc = ""
        if self.safety.is_password_element(live_role, live_name, live_desc):
            raise PermissionError("refusing to interact with a password field")
        if live_role != el.role or live_name[:120] != el.name or live_desc[:120] != el.description:
            raise RuntimeError(
                f"element {el.ref} changed on screen (expected {el.role!r} {el.name!r}, "
                f"saw {live_role!r} {live_name[:120]!r}); re-list elements first"
            )

    def _press_sync(self, el: UiElement) -> dict[str, Any]:
        from gi.repository import GLib

        conn = self._get_connection()
        self._verify_live_element(conn, el)
        ok = False
        try:
            ok = bool(
                self._dbus_call(
                    conn, el.bus_name, el.object_path, ATSPI_ACTION, "DoAction", GLib.Variant("(i)", (0,))
                ).unpack()[0]
            )
        except Exception:
            ok = False
        if not ok:
            ok = bool(self._dbus_call(conn, el.bus_name, el.object_path, ATSPI_COMPONENT, "GrabFocus").unpack()[0])
        return {"ref": el.ref, "app": el.app_name, "name": el.name, "performed": ok}

    async def press(self, el: UiElement) -> dict[str, Any]:
        return await asyncio.to_thread(self._press_sync, el)

    def _set_text_sync(self, el: UiElement, text: str) -> dict[str, Any]:
        from gi.repository import GLib

        conn = self._get_connection()
        self._verify_live_element(conn, el)
        try:
            self._dbus_call(conn, el.bus_name, el.object_path, ATSPI_COMPONENT, "GrabFocus")
        except Exception:
            pass
        ok = bool(
            self._dbus_call(
                conn, el.bus_name, el.object_path, ATSPI_EDITABLE, "SetTextContents", GLib.Variant("(s)", (text,))
            ).unpack()[0]
        )
        return {"ref": el.ref, "app": el.app_name, "name": el.name, "typed": ok, "length": len(text)}

    async def set_text(self, el: UiElement, text: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._set_text_sync, el, text)


# ----- Wayland RemoteDesktop Portal (opt-in Drive backend) --------------

# X11 keysyms used by org.freedesktop.portal.RemoteDesktop.NotifyKeyboardKeysym
_KEYSYMS: dict[str, int] = {
    "return": 0xFF0D, "enter": 0xFF0D, "tab": 0xFF09, "escape": 0xFF1B, "esc": 0xFF1B,
    "backspace": 0xFF08, "delete": 0xFFFF, "del": 0xFFFF, "insert": 0xFF63, "space": 0x0020,
    "plus": 0x002B, "minus": 0x002D, "equal": 0x003D, "equals": 0x003D,
    "left": 0xFF51, "up": 0xFF52, "right": 0xFF53, "down": 0xFF54,
    "home": 0xFF50, "end": 0xFF57,
    "page_up": 0xFF55, "pageup": 0xFF55, "page_down": 0xFF56, "pagedown": 0xFF56,
    "ctrl": 0xFFE3, "control": 0xFFE3, "shift": 0xFFE1, "alt": 0xFFE9, "super": 0xFFEB, "meta": 0xFFEB,
    "f1": 0xFFBE, "f2": 0xFFBF, "f3": 0xFFC0, "f4": 0xFFC1, "f5": 0xFFC2, "f6": 0xFFC3,
    "f7": 0xFFC4, "f8": 0xFFC5, "f9": 0xFFC6, "f10": 0xFFC7, "f11": 0xFFC8, "f12": 0xFFC9,
}

_LINUX_BUTTON_CODES: dict[str, int] = {
    "left": 0x110,    # BTN_LEFT
    "right": 0x111,   # BTN_RIGHT
    "middle": 0x112,  # BTN_MIDDLE
}


def key_to_keysym(name: str, *, shifted: bool = False) -> int:
    if name == " ":
        return 0x0020
    clean = (name or "").strip()
    low = clean.lower()
    if low in _KEYSYMS:
        return _KEYSYMS[low]
    if len(clean) == 1 and 0x20 <= ord(clean) <= 0x7E:
        if clean.isalpha():
            return ord(clean.upper() if shifted else clean.lower())
        return ord(clean)
    raise ValueError(f"unsupported key name {name!r}")


class RemoteDesktopController:
    """Opt-in Wayland RemoteDesktop portal input backend with emergency kill switch."""

    def __init__(
        self,
        *,
        is_enabled: Callable[[], bool] = lambda: False,
        safety: DesktopSafetyGate | None = None,
    ) -> None:
        self._is_enabled = is_enabled
        self.safety = safety or DesktopSafetyGate()
        self._session_handle: str | None = None
        self._stream_id: int | None = None
        self._closed_sub: int | None = None
        self._bus: Any = None
        self._lock = threading.Lock()
        self._setup_lock = threading.Lock()
        self._abort_gen: int = 0
        self._aborted = threading.Event()

    @property
    def enabled(self) -> bool:
        return bool(self._is_enabled())

    def detach_session_for_stop(self) -> tuple[Any, str | None, int | None]:
        """Atomically bump abort generation, mark aborted, and detach the current handle without blocking."""
        with self._lock:
            self._abort_gen += 1
            bus = self._bus
            handle, self._session_handle = self._session_handle, None
            self._stream_id = None
            sub_id, self._closed_sub = self._closed_sub, None
        self._aborted.set()
        return bus, handle, sub_id

    def emergency_stop(self) -> None:
        """Immediately invalidate any in-flight/future Drive work and close the detached portal session."""
        bus, handle, sub_id = self.detach_session_for_stop()
        self._close_handle_sync(bus, handle, sub_id)

    def close_if_match(self, handle: str | None) -> None:
        """Close the current portal session only if it still matches `handle` (never closes a newer session)."""
        if not handle:
            return
        with self._lock:
            if self._session_handle != handle:
                return
            bus = self._bus
            self._session_handle = None
            self._stream_id = None
            sub_id, self._closed_sub = self._closed_sub, None
        self._close_handle_sync(bus, handle, sub_id)

    def _begin_call(self) -> int:
        with self._lock:
            self._aborted.clear()
            return self._abort_gen

    def _is_aborted(self, call_gen: int, cancel_event: threading.Event | None) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        with self._lock:
            return self._abort_gen != call_gen or self._aborted.is_set()

    def _close_handle_sync(self, bus: Any, handle: str | None, sub_id: int | None = None) -> None:
        if bus is None:
            return
        if sub_id is not None:
            try:
                bus.signal_unsubscribe(sub_id)
            except Exception:
                pass
        if handle:
            try:
                from gi.repository import Gio

                bus.call_sync(
                    PORTAL_BUS, handle, SESSION_IFACE, "Close", None, None, Gio.DBusCallFlags.NONE, 1500, None
                )
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            bus = self._bus
            handle, self._session_handle = self._session_handle, None
            self._stream_id = None
            sub_id, self._closed_sub = self._closed_sub, None
        self._close_handle_sync(bus, handle, sub_id)

    def _portal_call(
        self,
        bus: Any,
        iface: str,
        method: str,
        variant: Any,
        token: str,
        *,
        call_gen: int,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 20.0,
    ) -> dict[str, Any]:
        from gi.repository import Gio, GLib

        if self._is_aborted(call_gen, cancel_event):
            raise RuntimeError("RemoteDesktop control was cancelled or stopped")
        unique = bus.get_unique_name().lstrip(":").replace(".", "_")
        req_path = f"{PORTAL_PATH}/request/{unique}/{token}"
        ctx = GLib.MainContext.new()
        ctx.push_thread_default()
        loop = GLib.MainLoop.new(ctx, False)
        outcome: dict[str, Any] = {}

        def _close_req() -> None:
            try:
                bus.call_sync(
                    PORTAL_BUS, req_path, REQUEST_IFACE, "Close", None, None, Gio.DBusCallFlags.NONE, 1500, None
                )
            except Exception:
                pass

        def on_resp(_c, _s, _p, _i, _sig, params):
            code, results = params.unpack()
            outcome["code"] = int(code)
            outcome["results"] = dict(results) if isinstance(results, dict) else {}
            loop.quit()

        sub = bus.signal_subscribe(
            PORTAL_BUS, REQUEST_IFACE, "Response", req_path, None, Gio.DBusSignalFlags.NONE, on_resp
        )
        t_src = GLib.timeout_source_new(int(timeout_s * 1000))
        t_src.set_callback(lambda *_: (outcome.__setitem__("timeout", True), _close_req(), loop.quit(), False)[-1])
        t_src.attach(ctx)

        poll_src = GLib.timeout_source_new(100)

        def _poll_abort(*_):
            if self._is_aborted(call_gen, cancel_event) or not self.enabled:
                outcome["aborted"] = True
                _close_req()
                loop.quit()
                return False
            return True

        poll_src.set_callback(_poll_abort)
        poll_src.attach(ctx)
        try:
            bus.call_sync(PORTAL_BUS, PORTAL_PATH, iface, method, variant, None, Gio.DBusCallFlags.NONE, 5000, None)
            loop.run()
        finally:
            t_src.destroy()
            poll_src.destroy()
            bus.signal_unsubscribe(sub)
            ctx.pop_thread_default()
        if outcome.get("aborted"):
            raise RuntimeError(f"RemoteDesktop.{method} was stopped before completion")
        if outcome.get("timeout"):
            raise TimeoutError(f"RemoteDesktop.{method} timed out")
        if outcome.get("code", 1) != 0:
            raise RuntimeError(f"RemoteDesktop.{method} was denied or cancelled (code={outcome.get('code')})")
        return outcome.get("results", {})

    def _ensure_session_sync(
        self,
        call_gen: int,
        cancel_event: threading.Event | None = None,
    ) -> tuple[Any, str, int | None]:
        if not self.enabled:
            raise PermissionError(
                "RemoteDesktop Drive control is disabled by default. Enable 'Wayland RemoteDesktop Drive Control' in Settings to allow pointer/keyboard injection."
            )
        if self._is_aborted(call_gen, cancel_event):
            raise RuntimeError("RemoteDesktop control was stopped by emergency abort")
        with self._setup_lock:
            if not self.enabled or self._is_aborted(call_gen, cancel_event):
                raise RuntimeError("RemoteDesktop control was stopped or disabled")
            with self._lock:
                if self._bus is not None and self._session_handle:
                    return self._bus, self._session_handle, self._stream_id
            from gi.repository import Gio, GLib

            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            tok1 = f"autum_rd_{secrets.token_hex(6)}"
            sess_tok = f"autum_rds_{secrets.token_hex(6)}"
            res1 = self._portal_call(
                bus,
                REMOTE_DESKTOP_IFACE,
                "CreateSession",
                GLib.Variant(
                    "(a{sv})",
                    ({"handle_token": GLib.Variant("s", tok1), "session_handle_token": GLib.Variant("s", sess_tok)},),
                ),
                tok1,
                call_gen=call_gen,
                cancel_event=cancel_event,
            )
            handle = str(res1.get("session_handle") or "")
            if not handle:
                raise RuntimeError("RemoteDesktop portal did not return a session handle")

            try:
                tok2 = f"autum_rd_{secrets.token_hex(6)}"
                self._portal_call(
                    bus,
                    REMOTE_DESKTOP_IFACE,
                    "SelectDevices",
                    GLib.Variant(
                        "(oa{sv})",
                        (handle, {"handle_token": GLib.Variant("s", tok2), "types": GLib.Variant("u", 3)}),
                    ),
                    tok2,
                    call_gen=call_gen,
                    cancel_event=cancel_event,
                )
                # Negotiate a ScreenCast monitor stream on the same session so
                # NotifyPointerMotionAbsolute receives a valid PipeWire stream node ID.
                tok_sc = f"autum_sc_{secrets.token_hex(6)}"
                try:
                    self._portal_call(
                        bus,
                        SCREENCAST_IFACE,
                        "SelectSources",
                        GLib.Variant(
                            "(oa{sv})",
                            (handle, {"handle_token": GLib.Variant("s", tok_sc), "types": GLib.Variant("u", 1)}),
                        ),
                        tok_sc,
                        call_gen=call_gen,
                        cancel_event=cancel_event,
                    )
                except Exception:
                    # Key-only sessions still work even if ScreenCast SelectSources is unsupported;
                    # _click_sync checks self._stream_id and fails closed if absent.
                    pass

                tok3 = f"autum_rd_{secrets.token_hex(6)}"
                res3 = self._portal_call(
                    bus,
                    REMOTE_DESKTOP_IFACE,
                    "Start",
                    GLib.Variant("(osa{sv})", (handle, "", {"handle_token": GLib.Variant("s", tok3)})),
                    tok3,
                    call_gen=call_gen,
                    cancel_event=cancel_event,
                    timeout_s=30.0,
                )
            except BaseException:
                self._close_handle_sync(bus, handle)
                raise

            if self._is_aborted(call_gen, cancel_event) or not self.enabled:
                self._close_handle_sync(bus, handle)
                raise RuntimeError("RemoteDesktop session cancelled after start")

            stream_id: int | None = None
            raw_streams = res3.get("streams")
            if isinstance(raw_streams, (list, tuple)) and raw_streams:
                first = raw_streams[0]
                if isinstance(first, (list, tuple)) and first:
                    try:
                        stream_id = int(first[0])
                    except (TypeError, ValueError):
                        stream_id = None

            def _on_closed(*_args):
                with self._lock:
                    if self._session_handle == handle:
                        self._session_handle = None
                        self._stream_id = None
                        sub_old, self._closed_sub = self._closed_sub, None
                    else:
                        sub_old = None
                if sub_old is not None:
                    try:
                        bus.signal_unsubscribe(sub_old)
                    except Exception:
                        pass

            closed_sub = bus.signal_subscribe(
                PORTAL_BUS, SESSION_IFACE, "Closed", handle, None, Gio.DBusSignalFlags.NONE, _on_closed
            )
            with self._lock:
                if (
                    self._abort_gen != call_gen
                    or self._aborted.is_set()
                    or (cancel_event is not None and cancel_event.is_set())
                    or not self.enabled
                ):
                    aborted_late = True
                else:
                    aborted_late = False
                    self._bus = bus
                    self._session_handle = handle
                    self._stream_id = stream_id
                    self._closed_sub = closed_sub
            if aborted_late:
                self._close_handle_sync(bus, handle, closed_sub)
                raise RuntimeError("RemoteDesktop session cancelled before publish")
            return bus, handle, stream_id

    def _click_sync(
        self,
        x: float,
        y: float,
        button: str = "left",
        *,
        call_gen: int,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from gi.repository import Gio, GLib

        code = _LINUX_BUTTON_CODES.get(button.lower(), _LINUX_BUTTON_CODES["left"])
        bus, handle, stream_id = self._ensure_session_sync(call_gen, cancel_event)
        if stream_id is None:
            raise RuntimeError(
                "RemoteDesktop portal did not grant a ScreenCast stream ID for absolute pointer positioning; refusing to click blindly"
            )
        if self._is_aborted(call_gen, cancel_event) or not self.enabled:
            raise RuntimeError("RemoteDesktop click aborted")
        try:
            bus.call_sync(
                PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerMotionAbsolute",
                GLib.Variant("(oa{sv}udd)", (handle, {}, int(stream_id), float(x), float(y))),
                None, Gio.DBusCallFlags.NONE, 2000, None,
            )
            for state in (1, 0):
                bus.call_sync(
                    PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerButton",
                    GLib.Variant("(oa{sv}iu)", (handle, {}, int(code), int(state))),
                    None, Gio.DBusCallFlags.NONE, 2000, None,
                )
        except Exception:
            self.close_if_match(handle)
            raise
        return {"action": "click", "x": x, "y": y, "button": button.lower()}

    def _move_sync(
        self,
        x: float,
        y: float,
        *,
        call_gen: int,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from gi.repository import Gio, GLib

        bus, handle, stream_id = self._ensure_session_sync(call_gen, cancel_event)
        if stream_id is None:
            raise RuntimeError("RemoteDesktop portal did not grant a ScreenCast stream ID for pointer motion")
        if self._is_aborted(call_gen, cancel_event) or not self.enabled:
            raise RuntimeError("RemoteDesktop move aborted")
        try:
            bus.call_sync(
                PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerMotionAbsolute",
                GLib.Variant("(oa{sv}udd)", (handle, {}, int(stream_id), float(x), float(y))),
                None, Gio.DBusCallFlags.NONE, 2000, None,
            )
        except Exception:
            self.close_if_match(handle)
            raise
        return {"action": "move", "x": x, "y": y}

    def _double_click_sync(
        self,
        x: float,
        y: float,
        button: str = "left",
        *,
        call_gen: int,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from gi.repository import Gio, GLib

        code = _LINUX_BUTTON_CODES.get(button.lower(), _LINUX_BUTTON_CODES["left"])
        bus, handle, stream_id = self._ensure_session_sync(call_gen, cancel_event)
        if stream_id is None:
            raise RuntimeError("RemoteDesktop portal did not grant a ScreenCast stream ID for pointer positioning")
        if self._is_aborted(call_gen, cancel_event) or not self.enabled:
            raise RuntimeError("RemoteDesktop double-click aborted")
        try:
            bus.call_sync(
                PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerMotionAbsolute",
                GLib.Variant("(oa{sv}udd)", (handle, {}, int(stream_id), float(x), float(y))),
                None, Gio.DBusCallFlags.NONE, 2000, None,
            )
            for click_idx in range(2):
                for state in (1, 0):
                    bus.call_sync(
                        PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerButton",
                        GLib.Variant("(oa{sv}iu)", (handle, {}, int(code), int(state))),
                        None, Gio.DBusCallFlags.NONE, 2000, None,
                    )
                if click_idx == 0:
                    time.sleep(0.05)
                    if self._is_aborted(call_gen, cancel_event) or not self.enabled:
                        raise RuntimeError("RemoteDesktop double-click aborted between clicks")
        except Exception:
            self.close_if_match(handle)
            raise
        return {"action": "double", "x": x, "y": y, "button": button.lower()}

    def _drag_sync(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        button: str = "left",
        *,
        call_gen: int,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from gi.repository import Gio, GLib

        code = _LINUX_BUTTON_CODES.get(button.lower(), _LINUX_BUTTON_CODES["left"])
        bus, handle, stream_id = self._ensure_session_sync(call_gen, cancel_event)
        if stream_id is None:
            raise RuntimeError("RemoteDesktop portal did not grant a ScreenCast stream ID for drag")
        if self._is_aborted(call_gen, cancel_event) or not self.enabled:
            raise RuntimeError("RemoteDesktop drag aborted")
        held = False
        try:
            bus.call_sync(
                PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerMotionAbsolute",
                GLib.Variant("(oa{sv}udd)", (handle, {}, int(stream_id), float(x1), float(y1))),
                None, Gio.DBusCallFlags.NONE, 2000, None,
            )
            bus.call_sync(
                PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerButton",
                GLib.Variant("(oa{sv}iu)", (handle, {}, int(code), 1)),
                None, Gio.DBusCallFlags.NONE, 2000, None,
            )
            held = True
            steps = 8
            for i in range(1, steps + 1):
                if self._is_aborted(call_gen, cancel_event) or not self.enabled:
                    raise RuntimeError("RemoteDesktop drag aborted mid-move")
                t = i / steps
                ix = x1 + (x2 - x1) * t
                iy = y1 + (y2 - y1) * t
                bus.call_sync(
                    PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerMotionAbsolute",
                    GLib.Variant("(oa{sv}udd)", (handle, {}, int(stream_id), float(ix), float(iy))),
                    None, Gio.DBusCallFlags.NONE, 2000, None,
                )
                time.sleep(0.012)
        except Exception:
            if not held:
                self.close_if_match(handle)
                raise
            try:
                bus.call_sync(
                    PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerButton",
                    GLib.Variant("(oa{sv}iu)", (handle, {}, int(code), 0)),
                    None, Gio.DBusCallFlags.NONE, 2000, None,
                )
            except Exception:
                pass
            self.close_if_match(handle)
            raise
        else:
            try:
                bus.call_sync(
                    PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerButton",
                    GLib.Variant("(oa{sv}iu)", (handle, {}, int(code), 0)),
                    None, Gio.DBusCallFlags.NONE, 2000, None,
                )
            except Exception:
                self.close_if_match(handle)
                raise
        return {"action": "drag", "x1": x1, "y1": y1, "x2": x2, "y2": y2}

    def _scroll_sync(
        self,
        x: float,
        y: float,
        dx: float,
        dy: float,
        *,
        call_gen: int,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from gi.repository import Gio, GLib

        bus, handle, stream_id = self._ensure_session_sync(call_gen, cancel_event)
        if stream_id is None:
            raise RuntimeError("RemoteDesktop portal did not grant a ScreenCast stream ID for scroll")
        if self._is_aborted(call_gen, cancel_event) or not self.enabled:
            raise RuntimeError("RemoteDesktop scroll aborted")
        try:
            bus.call_sync(
                PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerMotionAbsolute",
                GLib.Variant("(oa{sv}udd)", (handle, {}, int(stream_id), float(x), float(y))),
                None, Gio.DBusCallFlags.NONE, 2000, None,
            )
            bus.call_sync(
                PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyPointerAxis",
                GLib.Variant("(oa{sv}dd)", (handle, {"finish": GLib.Variant("b", True)}, float(dx), float(dy))),
                None, Gio.DBusCallFlags.NONE, 2000, None,
            )
        except Exception:
            self.close_if_match(handle)
            raise
        return {"action": "scroll", "x": x, "y": y, "dx": dx, "dy": dy}

    def _type_text_sync(
        self,
        text: str,
        *,
        call_gen: int,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from gi.repository import Gio, GLib

        verdict = self.safety.check_text_payload(text)
        if verdict.decision == "deny":
            raise PermissionError(verdict.reason)
        bus, handle, _ = self._ensure_session_sync(call_gen, cancel_event)
        typed = 0
        try:
            for ch in text:
                if self._is_aborted(call_gen, cancel_event) or not self.enabled:
                    raise RuntimeError("RemoteDesktop typing aborted")
                if ch == "\n":
                    sym = 0xFF0D
                elif ch == "\t":
                    sym = 0xFF09
                elif 0x20 <= ord(ch) <= 0x7E or 0xA0 <= ord(ch) <= 0xFF:
                    sym = ord(ch)
                elif ord(ch) > 0xFF:
                    sym = 0x01000000 | ord(ch)  # X11 Unicode keysym encoding
                else:
                    continue
                for state in (1, 0):
                    bus.call_sync(
                        PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyKeyboardKeysym",
                        GLib.Variant("(oa{sv}iu)", (handle, {}, int(sym), int(state))),
                        None, Gio.DBusCallFlags.NONE, 2000, None,
                    )
                typed += 1
        except Exception:
            self.close_if_match(handle)
            raise
        return {"action": "type", "length": typed}

    def _press_combo_sync(
        self,
        combo: str,
        *,
        call_gen: int,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from gi.repository import Gio, GLib

        verdict = self.safety.check_key_combo(combo)
        if verdict.decision == "deny":
            raise PermissionError(verdict.reason)
        tokens = parse_key_combo(combo)
        if not tokens:
            raise ValueError("empty key combination")
        shifted = "shift" in tokens
        keys = [key_to_keysym(tok, shifted=shifted) for tok in tokens]
        bus, handle, _ = self._ensure_session_sync(call_gen, cancel_event)
        if self._is_aborted(call_gen, cancel_event) or not self.enabled:
            raise RuntimeError("RemoteDesktop key_combo aborted")
        pressed: list[int] = []
        try:
            for sym in keys:
                bus.call_sync(
                    PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyKeyboardKeysym",
                    GLib.Variant("(oa{sv}iu)", (handle, {}, int(sym), 1)),
                    None, Gio.DBusCallFlags.NONE, 2000, None,
                )
                pressed.append(sym)
        except Exception:
            self.close_if_match(handle)
            raise
        finally:
            for sym in reversed(pressed):
                try:
                    bus.call_sync(
                        PORTAL_BUS, PORTAL_PATH, REMOTE_DESKTOP_IFACE, "NotifyKeyboardKeysym",
                        GLib.Variant("(oa{sv}iu)", (handle, {}, int(sym), 0)),
                        None, Gio.DBusCallFlags.NONE, 2000, None,
                    )
                except Exception:
                    pass
        return {"action": "key_combo", "combo": "+".join(tokens)}

    async def click(
        self,
        x: float,
        y: float,
        button: str = "left",
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        call_gen = self._begin_call()
        return await asyncio.to_thread(
            self._click_sync, x, y, button, call_gen=call_gen, cancel_event=cancel_event
        )

    async def press_combo(
        self,
        combo: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        call_gen = self._begin_call()
        return await asyncio.to_thread(
            self._press_combo_sync, combo, call_gen=call_gen, cancel_event=cancel_event
        )

    async def move(
        self, x: float, y: float, *, cancel_event: threading.Event | None = None
    ) -> dict[str, Any]:
        call_gen = self._begin_call()
        return await asyncio.to_thread(self._move_sync, x, y, call_gen=call_gen, cancel_event=cancel_event)

    async def double_click(
        self, x: float, y: float, button: str = "left", *, cancel_event: threading.Event | None = None
    ) -> dict[str, Any]:
        call_gen = self._begin_call()
        return await asyncio.to_thread(
            self._double_click_sync, x, y, button, call_gen=call_gen, cancel_event=cancel_event
        )

    async def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        button: str = "left",
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        call_gen = self._begin_call()
        return await asyncio.to_thread(
            self._drag_sync, x1, y1, x2, y2, button, call_gen=call_gen, cancel_event=cancel_event
        )

    async def scroll(
        self, x: float, y: float, dx: float, dy: float, *, cancel_event: threading.Event | None = None
    ) -> dict[str, Any]:
        call_gen = self._begin_call()
        return await asyncio.to_thread(
            self._scroll_sync, x, y, dx, dy, call_gen=call_gen, cancel_event=cancel_event
        )

    async def type_text(
        self, text: str, *, cancel_event: threading.Event | None = None
    ) -> dict[str, Any]:
        call_gen = self._begin_call()
        return await asyncio.to_thread(
            self._type_text_sync, text, call_gen=call_gen, cancel_event=cancel_event
        )
