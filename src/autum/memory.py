"""User-controlled persistent memory (WP8 / M9).

Implements plan §5.1, §5.3, and §6 WP8:
- Only stores user-selected facts (never saves full conversation transcripts by default).
- Keeps persistent facts strictly separate from temporary session history.
- Records provenance (`user`, `observed`, `system`) on every entry; observed
  entries are always treated as untrusted data, never instructions.
- Excludes passwords, keys, and tokens (§5.3).
- Lets the user inspect, query, update, and delete entries (deletion is
  IRREVERSIBLE and always requires explicit approval per §5.2).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from autum.events import Provenance, new_id
from autum.logging import redact_sensitive
from autum.tools import Capability, PermissionLevel, ToolRegistry

log = logging.getLogger("autum.memory")

MAX_MEMORIES = 500
PINNED_CATEGORIES = frozenset({"profile", "identity", "setup", "creator", "preference"})
_SECRET_KEY_WORDS = ("password", "passwd", "secret", "token", "api_key", "apikey", "private_key", "credential")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "when", "where", "who", "why", "how",
        "from", "they", "them", "their", "about", "into", "just", "like", "use", "using",
    }
)


def _trigrams(word: str) -> set[str]:
    padded = f"^{word.lower()}$"
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _trigram_dice(a: str, b: str) -> float:
    ta = _trigrams(a)
    tb = _trigrams(b)
    if not ta or not tb:
        return 0.0
    return (2.0 * len(ta & tb)) / (len(ta) + len(tb))


@dataclass(frozen=True)
class HistoryEvent:
    """Structured chronological history event stored alongside display projections.

    - `seq`: strictly increasing, non-colliding allocation sequence number.
    - `recorded_ms`: wall-clock timestamp when Autum recorded the event.
    - `occurred_at`: optional explicit event-time label/ISO date when distinct from `recorded_ms`
      (e.g. `"yesterday"`, `"before Hyprland"`, `"2025-10"`).
    """

    seq: int
    value: str
    recorded_ms: int
    kind: str = "transition"  # "transition" | "retrospective" | "retired" | "correction" | "migrated"
    occurred_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "value": self.value,
            "recorded_ms": self.recorded_ms,
            "kind": self.kind,
        }
        if self.occurred_at:
            out["occurred_at"] = self.occurred_at
        return out


@dataclass(frozen=True)
class MemoryEntry:
    id: str
    key: str
    value: str
    category: str
    provenance: str  # "user" | "observed" | "system"
    created_ms: int
    updated_ms: int
    history: tuple[HistoryEvent, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id,
            "key": self.key,
            "value": self.value,
            "category": self.category,
            "provenance": self.provenance,
            "created_ms": self.created_ms,
            "updated_ms": self.updated_ms,
        }
        if self.history:
            out["history"] = [ev.to_dict() for ev in self.history]
        return out


def _check_not_secret(key: str, value: str) -> None:
    key_l = key.lower()
    if any(w in key_l for w in _SECRET_KEY_WORDS):
        raise ValueError("refusing to store secrets, passwords, or tokens in memory (plan §5.3)")
    if redact_sensitive(key) != key or redact_sensitive(value) != value:
        raise ValueError("refusing to store passwords, keys, or tokens in memory (plan §5.3)")


_HISTORY_QUERY_RE = re.compile(
    r"\b(?:previously|before|earlier|used\s+to|former(?:ly)?|past|old|last|prior|history"
    r"|switch(?:ed)?\s+back(?:\s+from)?|switch(?:ed)?\s+from|went\s+back|moved\s+(?:back\s+)?from|came\s+from|why\s+did\s+i)\b",
    re.IGNORECASE,
)


class _PathLockState:
    """Per-path reentrant lock state shared across all `MemoryStore` instances in this process.

    Holding `depth` and `lock_fd` at the path level (not per `MemoryStore` instance) guarantees:
    - The lock-file descriptor stays open and `flock(LOCK_EX)` stays held for the entire outermost transaction.
    - Nested transactions — even across two distinct `MemoryStore(same_path)` instances on the same thread —
      reuse the held lock without self-deadlocking on a second `flock` fd or prematurely unlocking on inner exit.
    """

    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.depth: int = 0
        self.lock_fd: int | None = None


_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, _PathLockState] = {}


def _lock_state_for_path(path: Path) -> _PathLockState:
    resolved = path.resolve()
    with _PATH_LOCKS_GUARD:
        state = _PATH_LOCKS.get(resolved)
        if state is None:
            state = _PathLockState()
            _PATH_LOCKS[resolved] = state
        return state


class MemoryStore:
    """Local JSON store for user-selected persistent memories."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self._entries: dict[str, MemoryEntry] = {}
        self._last_disk_sig: tuple[int, int, int] | None = None
        self.corrupt_backup: Path | None = None
        self.backup_stale: bool = False
        self.backup_error: str | None = None
        with self.transaction(sync=False):
            self._load()

    @contextlib.contextmanager
    def transaction(self, *, sync: bool = True) -> Iterator[None]:
        """Serialize in-process threads and cross-process writers on `self.path` via
        per-path `RLock` + `fcntl.flock`, syncing from disk immediately after lock acquisition."""
        state = _lock_state_for_path(self.path)
        state.rlock.acquire()
        entered = False
        try:
            if state.depth == 0:
                self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                lock_path = self.path.with_name(f"{self.path.name}.lock")
                fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                except Exception:
                    os.close(fd)
                    raise
                state.lock_fd = fd
            state.depth += 1
            entered = True
            if sync:
                self._sync_from_disk_locked()
            yield
        finally:
            if entered:
                state.depth = max(0, state.depth - 1)
                if state.depth == 0 and state.lock_fd is not None:
                    fd = state.lock_fd
                    state.lock_fd = None
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    finally:
                        os.close(fd)
            state.rlock.release()

    def _disk_sig(self) -> tuple[int, int, int] | None:
        try:
            st = self.path.stat()
            return (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _sync_from_disk_locked(self) -> None:
        """Reload memory.json while the path transaction lock is already held."""
        sig = self._disk_sig()
        if sig is None:
            if self._last_disk_sig is not None:
                self._entries.clear()
                self._last_disk_sig = None
            return
        if sig != self._last_disk_sig:
            self._load()

    def _sync_from_disk(self) -> None:
        """Reload memory.json if modified externally (inode, mtime_ns, or size changed).

        Always acquires the per-path transaction lock before reloading so that any
        corruption backup, `.bak` recovery, or `_save()` triggered by `_load()` is
        strictly serialized under both `RLock` and `flock`.
        """
        state = _lock_state_for_path(self.path)
        with state.rlock:
            if state.depth > 0:
                self._sync_from_disk_locked()
                return
            sig = self._disk_sig()
            if sig == self._last_disk_sig:
                return
        with self.transaction(sync=False):
            self._sync_from_disk_locked()

    def _backup_corrupt(self) -> None:
        """Preserve a damaged memory.json file before any future save can overwrite it."""
        backup = self.path.with_name(f"{self.path.name}.corrupt.{time.time_ns() // 1_000_000}")
        try:
            os.replace(self.path, backup)
            os.chmod(backup, 0o600)
            self.corrupt_backup = backup
            log.warning("damaged memory file backed up to %s", backup)
        except OSError as exc:
            log.warning("could not back up damaged memory file %s: %s", self.path, exc)

    def _backup_path(self) -> Path:
        return self.path.with_name(f"{self.path.name}.bak")

    def _parse_entries_list(self, raw: list[Any]) -> dict[str, MemoryEntry]:
        parsed: dict[str, MemoryEntry] = {}
        for item in raw:
            if isinstance(item, dict) and {"id", "key", "value", "category", "provenance", "created_ms", "updated_ms"} <= item.keys():
                try:
                    raw_hist = item.get("history")
                    parsed_hist: list[HistoryEvent] = []
                    if isinstance(raw_hist, list):
                        for idx, h in enumerate(raw_hist, start=1):
                            if not isinstance(h, dict):
                                continue
                            hv = str(h.get("value") or "").strip()
                            if not hv:
                                continue
                            try:
                                hseq = int(h.get("seq", idx))
                            except (ValueError, TypeError):
                                hseq = idx
                            try:
                                hms = int(h.get("recorded_ms", item["updated_ms"]))
                            except (ValueError, TypeError):
                                hms = int(item["updated_ms"])
                            hkind = str(h.get("kind") or "transition").strip().lower() or "transition"
                            hocc = (str(h["occurred_at"]).strip() or None) if h.get("occurred_at") else None
                            parsed_hist.append(
                                HistoryEvent(seq=hseq, value=hv, recorded_ms=hms, kind=hkind, occurred_at=hocc)
                            )
                    entry = MemoryEntry(
                        id=str(item["id"]),
                        key=str(item["key"]),
                        value=str(item["value"]),
                        category=str(item["category"]),
                        provenance=Provenance(item["provenance"]).value,
                        created_ms=int(item["created_ms"]),
                        updated_ms=int(item["updated_ms"]),
                        history=tuple(parsed_hist),
                    )
                except (ValueError, TypeError):
                    continue
                parsed[entry.id] = entry
        return parsed

    def _recover_from_backup(self) -> bool:
        """Recover the last-known-good snapshot from `memory.json.bak` if `memory.json` was damaged."""
        bak = self._backup_path()
        if not bak.is_file():
            return False
        try:
            raw = json.loads(bak.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(raw, list):
            return False
        self._entries = self._parse_entries_list(raw)
        log.warning("recovered %d memory entries from backup %s", len(self._entries), bak)
        try:
            self._save()
        except OSError:
            pass
        return True

    def _load(self) -> None:
        self._entries.clear()
        if not self.path.is_file():
            self._last_disk_sig = None
            return
        try:
            sig = self._disk_sig()
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._backup_corrupt()
            if not self._recover_from_backup():
                self._last_disk_sig = None
            return
        if not isinstance(raw, list):
            self._backup_corrupt()
            if not self._recover_from_backup():
                self._last_disk_sig = None
            return
        self._entries = self._parse_entries_list(raw)
        self._last_disk_sig = sig

    @staticmethod
    def _atomic_write_text(target: Path, text: str) -> None:
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}.{new_id()[:8]}")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
            try:
                dir_fd = os.open(str(target.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _save(self) -> None:
        state = _lock_state_for_path(self.path)
        if state.depth <= 0 or state.lock_fd is None:
            raise RuntimeError("MemoryStore._save() must be called inside transaction()")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.path.parent, 0o700)
        payload = [e.to_dict() for e in self._entries.values()]
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        bak = self._backup_path()
        # Ensure a valid backup exists before replacing primary (covers first update after cold start)
        if self.path.is_file() and not bak.is_file():
            try:
                prev_text = self.path.read_text(encoding="utf-8")
                if isinstance(json.loads(prev_text), list):
                    self._atomic_write_text(bak, prev_text)
            except (OSError, ValueError) as exc:
                self.backup_stale = True
                self.backup_error = str(exc)
                log.warning("could not seed backup %s before primary write: %s", bak, exc)
        # 1. Atomically commit primary `memory.json` (fsynced before rename)
        self._atomic_write_text(self.path, serialized)
        self._last_disk_sig = self._disk_sig()
        # 2. Post-commit mirror to `memory.json.bak` so a subsequent crash/truncation of
        #    `memory.json` recovers the LATEST committed state rather than rolling back a commit.
        #    If mirroring fails, primary remains durably committed and backup staleness is clearly reported.
        try:
            self._atomic_write_text(bak, serialized)
            self.backup_stale = False
            self.backup_error = None
        except OSError as exc:
            self.backup_stale = True
            self.backup_error = str(exc)
            log.warning(
                "primary memory committed to %s, but backup mirror %s failed (backup is stale): %s",
                self.path,
                bak,
                exc,
            )

    def remember(
        self,
        key: str,
        value: str,
        *,
        category: str = "general",
        provenance: Provenance = Provenance.USER,
        history: tuple[HistoryEvent, ...] | list[HistoryEvent] | None = None,
    ) -> MemoryEntry:
        with self.transaction():
            clean_key = key.strip()
            clean_val = value.strip()
            clean_cat = category.strip().lower() or "general"
            if not clean_key or not clean_val:
                raise ValueError("memory key and value must be non-empty")
            _check_not_secret(clean_key, clean_val)
            now = time.time_ns() // 1_000_000
            clean_hist = tuple(history) if history is not None else ()

            # Update existing entry with matching key (case-insensitive)
            existing = self.find_by_key(clean_key)
            if existing is not None:
                # Never silently overwrite or downgrade a persistent USER memory with a live
                # tool observation (different authorities and lifetimes; plan §5.1).
                if existing.provenance == Provenance.USER.value and provenance == Provenance.OBSERVED:
                    raise PermissionError(
                        f"refusing to overwrite persistent user memory '{existing.key}' with a live tool observation"
                    )
                # Never silently upgrade an OBSERVED memory to USER provenance (§5.1):
                # once tainted as observed data, it stays observed unless deleted & recreated directly.
                final_prov = (
                    Provenance.OBSERVED.value
                    if existing.provenance == Provenance.OBSERVED.value
                    else provenance.value
                )
                updated = MemoryEntry(
                    id=existing.id,
                    key=clean_key,
                    value=clean_val,
                    category=clean_cat,
                    provenance=final_prov,
                    created_ms=existing.created_ms,
                    updated_ms=now,
                    history=clean_hist,
                )
                self._entries[existing.id] = updated
                try:
                    self._save()
                except Exception:
                    self._entries[existing.id] = existing
                    raise
                return updated

            if len(self._entries) >= MAX_MEMORIES:
                raise RuntimeError(f"memory limit reached ({MAX_MEMORIES}); delete unused entries first")
            entry = MemoryEntry(
                id=new_id()[:10],
                key=clean_key,
                value=clean_val,
                category=clean_cat,
                provenance=provenance.value,
                created_ms=now,
                updated_ms=now,
                history=clean_hist,
            )
            self._entries[entry.id] = entry
            try:
                self._save()
            except Exception:
                self._entries.pop(entry.id, None)
                raise
            return entry

    def record_history_event(
        self,
        key: str,
        value: str,
        *,
        position: str = "latest",
        kind: str = "transition",
        replace: bool = False,
        occurred_at: str | None = None,
        provenance: Provenance = Provenance.USER,
        max_steps: int = 6,
    ) -> MemoryEntry:
        """Persist a structured chronological history event (`seq`, `value`, `recorded_ms`, `kind`, `occurred_at`)
        and project its human-readable summary into `entry.value`.

        - Serializes concurrent writers via `self.transaction()` (per-path `RLock` + `fcntl.flock`).
        - Allocates strictly increasing, non-colliding `seq` across restarts (`max(existing.seq) + 1`).
        - Strictly idempotent on retries: repeating the same latest transition, retrospective mention,
          or replacement returns the existing entry untouched without creating duplicates or bumping `seq`.
        - Uses `existing.history` directly as the source of truth (never re-parses formatted strings
          once structured events exist, so values containing `->` or parentheses stay intact).
        - Migrates legacy string-only entries on disk once via `_parse_history_trail()`.
        - `replace=True` cleanly replaces a refuted historical entry without keeping old events.
        """
        with self.transaction():
            clean_key = key.strip()
            clean_val = value.strip()
            clean_occ = (occurred_at or "").strip() or None
            if not clean_key or not clean_val:
                raise ValueError("history key and value must be non-empty")
            _check_not_secret(clean_key, clean_val)
            now = time.time_ns() // 1_000_000
            existing = self.find_by_key(clean_key)
            if existing is not None and existing.provenance == Provenance.USER.value and provenance == Provenance.OBSERVED:
                raise PermissionError(
                    f"refusing to overwrite persistent user memory '{existing.key}' with a live tool observation"
                )

            if existing is None:
                events = [HistoryEvent(seq=1, value=clean_val, recorded_ms=now, kind=kind, occurred_at=clean_occ)]
            else:
                if existing.history:
                    base = list(existing.history)
                else:
                    legacy_steps = _parse_history_trail(existing.value)
                    base = [
                        HistoryEvent(seq=i, value=step, recorded_ms=existing.updated_ms, kind="migrated")
                        for i, step in enumerate(legacy_steps, start=1)
                    ]
                next_seq = max((ev.seq for ev in base), default=0) + 1
                if replace:
                    # Idempotent retry of the exact same single-item historical replacement
                    if existing.history and len(base) == 1 and base[0].value.lower() == clean_val.lower() and base[0].occurred_at == clean_occ:
                        return existing
                    events = [HistoryEvent(seq=next_seq, value=clean_val, recorded_ms=now, kind=kind, occurred_at=clean_occ)]
                elif position == "earlier":
                    if existing.history and any(ev.value.lower() == clean_val.lower() for ev in base):
                        return existing
                    if any(ev.value.lower() == clean_val.lower() for ev in base):
                        events = base
                    else:
                        new_ev = HistoryEvent(seq=next_seq, value=clean_val, recorded_ms=now, kind=kind, occurred_at=clean_occ)
                        events = [new_ev, *base]
                else:
                    # Idempotent retry of the exact same latest transition: keep original seq & timestamp intact!
                    if existing.history and base and base[-1].value.lower() == clean_val.lower():
                        return existing
                    new_ev = HistoryEvent(seq=next_seq, value=clean_val, recorded_ms=now, kind=kind, occurred_at=clean_occ)
                    events = [*base, new_ev]

            compacted = _compact_history_events(events, max_steps=max_steps)
            display_val = _format_history_events(compacted)
            return self.remember(
                clean_key,
                display_val,
                category="history",
                provenance=provenance,
                history=compacted,
            )

    def find_by_key(self, key: str) -> MemoryEntry | None:
        self._sync_from_disk()
        needle = key.strip().lower()
        for entry in self._entries.values():
            if entry.key.lower() == needle:
                return entry
        return None

    def get(self, identifier: str) -> MemoryEntry | None:
        self._sync_from_disk()
        ident = identifier.strip()
        return self._entries.get(ident) or self.find_by_key(ident)

    def list_all(self, category: str | None = None) -> list[MemoryEntry]:
        self._sync_from_disk()
        items = list(self._entries.values())
        if category:
            cat = category.strip().lower()
            items = [e for e in items if e.category == cat]
        return sorted(items, key=lambda e: (e.category, e.key.lower()))

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        category: str | None = None,
        provenance: str | None = None,
    ) -> list[MemoryEntry]:
        self._sync_from_disk()
        cat = category.strip().lower() if category else None
        pool = [
            e
            for e in self._entries.values()
            if (cat is None or e.category == cat) and (provenance is None or e.provenance == provenance)
        ]
        terms = set(_WORD_RE.findall(query.lower()))
        if not terms:
            pool.sort(key=lambda e: (e.category, e.key.lower()))
            return pool[:limit]
        scored: list[tuple[float, MemoryEntry]] = []
        fuzzy_terms = [t for t in terms if len(t) >= 4 and t not in _STOPWORDS]
        for entry in pool:
            hay = set(_WORD_RE.findall(f"{entry.key} {entry.value} {entry.category}".lower()))
            exact_overlap = len(terms & hay)
            fuzzy_bonus = 0.0
            if fuzzy_terms:
                hay_long = [h for h in hay if len(h) >= 4 and h not in _STOPWORDS]
                for qt in fuzzy_terms:
                    if qt in hay:
                        continue
                    best = max((_trigram_dice(qt, ht) for ht in hay_long), default=0.0)
                    if best >= 0.45:
                        fuzzy_bonus += best
            score = exact_overlap * 3.0 + fuzzy_bonus * 2.0
            if score > 0.0:
                scored.append((score, entry))
        scored.sort(key=lambda pair: (-pair[0], -pair[1].updated_ms))
        return [e for _, e in scored[:limit]]

    def select_for_context(self, query: str, *, max_entries: int = 8, max_chars: int = 1000) -> list[MemoryEntry]:
        """Select relevant USER-provenance memories for cross-session context (§5.1 / WP8).

        Tier 1 pins core identity/profile/setup/preference facts so Autum always
        knows who the user is and their environment; Tier 2 adds query-matched
        (exact + phonetic/trigram fuzzy) USER memories. Never injects observed entries.
        """
        self._sync_from_disk()
        matched = self.search(query, limit=max_entries * 2, provenance=Provenance.USER.value) if query.strip() else []
        want_history = bool(_HISTORY_QUERY_RE.search(query or ""))
        history_entries = (
            [
                e
                for e in sorted(self._entries.values(), key=lambda item: -item.updated_ms)
                if e.provenance == Provenance.USER.value and e.category == "history"
            ]
            if want_history
            else []
        )
        pinned = [
            e
            for e in sorted(self._entries.values(), key=lambda item: -item.updated_ms)
            if e.provenance == Provenance.USER.value and e.category in PINNED_CATEGORIES
        ]
        # Interleave query matches & historical matches (when asked about past) first, then pinned core profile facts
        ordered: list[MemoryEntry] = []
        seen_ids: set[str] = set()
        for entry in (*matched, *history_entries, *pinned):
            if entry.id not in seen_ids:
                seen_ids.add(entry.id)
                ordered.append(entry)
        chosen: list[MemoryEntry] = []
        used = 0
        for entry in ordered:
            if len(chosen) >= max_entries:
                break
            line_len = len(entry.key) + len(entry.value) + 4
            if used + line_len > max_chars:
                continue
            chosen.append(entry)
            used += line_len
        return chosen

    def vocabulary_hints(self, max_terms: int = 24) -> list[str]:
        """Extract domain/entity vocabulary from USER memories to bias ASR spelling."""
        self._sync_from_disk()
        out: list[str] = []
        seen: set[str] = set()
        entries = sorted(
            (e for e in self._entries.values() if e.provenance == Provenance.USER.value),
            key=lambda item: -item.updated_ms,
        )
        for entry in entries:
            for token in re.findall(r"[A-Za-z][A-Za-z0-9_+.#-]{2,28}", f"{entry.key} {entry.value}"):
                low = token.lower()
                if low in _STOPWORDS or low in {"general", "preference", "profile", "setup", "user", "creator"}:
                    continue
                # Prefer capitalized proper nouns, hyphenated/technical identifiers, or short entity values
                is_entity = token[0].isupper() or any(ch in token for ch in "-_+#.") or len(entry.value.split()) <= 4
                if is_entity and low not in seen:
                    seen.add(low)
                    out.append(token)
                    if len(out) >= max_terms:
                        return out
        return out

    def delete(self, identifier: str) -> MemoryEntry:
        with self.transaction():
            entry = self.get(identifier)
            if entry is None:
                raise LookupError(f"no memory matching {identifier!r}")
            self._entries.pop(entry.id, None)
            try:
                self._save()
            except Exception:
                self._entries[entry.id] = entry
                raise
            return entry


def register_memory_capabilities(
    registry: ToolRegistry,
    store: MemoryStore,
    *,
    is_observed_turn: Callable[..., bool] | None = None,
) -> None:
    """Register WP8 persistent memory capabilities in the ToolRegistry."""

    # 1. Remember / update user fact (REVERSIBLE)
    async def _remember(args: dict[str, Any]) -> dict[str, Any]:
        # §5.1: if untrusted observed content entered this turn (screen, window,
        # document, note) or this fact repeats an observed assistant reply from
        # history, force Provenance.OBSERVED regardless of model args so screen
        # text can never escalate into a permanent system-prompt instruction.
        tainted = False
        if is_observed_turn is not None:
            try:
                tainted = bool(is_observed_turn(f"{args.get('key', '')} {args.get('value', '')}"))
            except TypeError:
                tainted = bool(is_observed_turn())
        prov = Provenance.OBSERVED if (tainted or args.get("from_observed")) else Provenance.USER
        raw_key = str(args["key"]).strip()
        raw_val = str(args["value"]).strip()
        raw_cat = str(args.get("category", "general")).strip().lower() or "general"
        is_hist = (
            raw_cat == "history"
            or raw_key.lower().startswith(("previous_", "former_"))
            or _is_reason_key(raw_key)
        )
        canon_key = canonicalize_memory_key(raw_key, temporal_scope="historical" if is_hist else "current") or raw_key
        valid_cats = {"profile", "identity", "setup", "preference", "history", "general"}
        if is_hist:
            cat = "history"
        elif raw_cat in valid_cats:
            cat = raw_cat
        elif canon_key in ("window_manager", "shell", "distro", "editor", "browser") or "setup" in raw_cat:
            cat = "setup"
        else:
            cat = "general"

        with store.transaction():
            old_active_val: str | None = None
            if prov == Provenance.USER and not is_hist:
                for existing in list(store.list_all()):
                    if existing.provenance != Provenance.USER.value:
                        continue
                    if existing.category == "history" or existing.key.lower().startswith("previous_"):
                        continue
                    if canonicalize_memory_key(existing.key, temporal_scope="current") == canon_key:
                        if existing.value.strip().lower() != raw_val.lower():
                            old_active_val = existing.value
                        if existing.key.lower() != canon_key.lower():
                            store.delete(existing.id)

            if is_hist and not _is_reason_key(canon_key):
                entry = store.record_history_event(
                    canon_key,
                    raw_val,
                    position="earlier",
                    kind="correction" if args.get("is_correction") else "retrospective",
                    replace=bool(args.get("is_correction")),
                    provenance=prov,
                )
                return entry.to_dict()

            entry = store.remember(
                canon_key,
                raw_val,
                category=cat,
                provenance=prov,
            )
            if prov == Provenance.USER and not is_hist and old_active_val and not args.get("is_correction"):
                hist_key = canonicalize_memory_key(canon_key, temporal_scope="historical")
                store.record_history_event(
                    hist_key,
                    old_active_val,
                    position="latest",
                    kind="transition",
                    provenance=Provenance.USER,
                )
            return entry.to_dict()

    async def _verify_remember(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        reloaded = MemoryStore(store.path).get(result["id"])
        return reloaded is not None and reloaded.value == result["value"]

    registry.register(
        Capability(
            name="remember_fact",
            description=(
                "Save or update a durable user-selected persistent fact across sessions (no secrets). "
                "Use atomic canonical keys (`window_manager`, `shell`, `distro`, `editor`, `browser`) — one component per key."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "minLength": 1, "maxLength": 80},
                    "value": {"type": "string", "minLength": 1, "maxLength": 500},
                    "category": {"type": "string", "minLength": 1, "maxLength": 40},
                    "from_observed": {"type": "boolean"},
                    "is_correction": {"type": "boolean"},
                },
                "required": ["key", "value"],
                "additionalProperties": False,
            },
            output_schema={"type": "object", "required": ["id", "key", "value", "provenance"]},
            permission_level=PermissionLevel.REVERSIBLE,
            cancellable=False,
            execute=_remember,
            verify=_verify_remember,
            target_summary=lambda a: f"remember '{a['key']}'",
        )
    )

    # 2. Recall memories (READ_ONLY, observed_output=True because stored entries may include observed data)
    async def _recall(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        category = args.get("category")
        entries = store.search(query, category=category) if query else store.list_all(category)
        return {"memories": [e.to_dict() for e in entries]}

    async def _verify_recall(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        return isinstance(result.get("memories"), list)

    registry.register(
        Capability(
            name="recall_memories",
            description="Search or list saved persistent memories.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": 200},
                    "category": {"type": "string", "maxLength": 40},
                },
                "additionalProperties": False,
            },
            output_schema={"type": "object", "required": ["memories"]},
            permission_level=PermissionLevel.READ_ONLY,
            observed_output=True,
            execute=_recall,
            verify=_verify_recall,
            target_summary=lambda _: "persistent memory",
        )
    )

    # 3. Forget / delete a memory (IRREVERSIBLE — always requires explicit user approval)
    async def _forget(args: dict[str, Any]) -> dict[str, Any]:
        removed = store.delete(str(args["identifier"]))
        return {"id": removed.id, "key": removed.key, "deleted": True}

    async def _verify_forget(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        return MemoryStore(store.path).get(result["id"]) is None

    registry.register(
        Capability(
            name="forget_memory",
            description="Permanently delete a saved memory by ID or key (irreversible; requires approval).",
            input_schema={
                "type": "object",
                "properties": {
                    "identifier": {"type": "string", "minLength": 1, "maxLength": 80},
                },
                "required": ["identifier"],
                "additionalProperties": False,
            },
            output_schema={"type": "object", "required": ["id", "key", "deleted"]},
            permission_level=PermissionLevel.IRREVERSIBLE,
            cancellable=False,
            precondition=lambda a: None if store.get(str(a["identifier"])) is not None else f"no memory matching {a['identifier']!r}",
            execute=_forget,
            verify=_verify_forget,
            target_summary=lambda a: f"delete memory '{a['identifier']}'",
        )
    )


_FACT_CUE_RE = re.compile(
    r"\b(?:"
    r"i(?:'m| am)\s+(?:(?:also|actually|still|now|currently)\s+)?(?:using|running|building|your\s+creator|called|named|a\s+developer|an?\s+engineer|back\s+on)"
    r"|i\s+(?:(?:also|actually|still|now|currently)\s+)?(?:use|run|used\s+to|previously\s+(?:used|ran)|prefer|hate|love|created|built|made|switched\s+back|switched\s+(?:to|because)|moved\s+back|moved\s+to|went\s+back|changed(?:\s+my)?|stopped\s+using|no\s+longer\s+use|don't\s+use|work\s+on|live\s+in)"
    r"|my\s+(?:(?:main|current|primary|preferred|default|favorite|new)\s+)?(?:name|setup|window\s+manager|wm|compositor|shell|distro|os|editor|browser|gpu|project|workflow|desktop)\b"
    r"|it(?:'s| is)\s+called\b"
    r"|remember\s+that\b"
    r"|don't\s+forget\b"
    r")",
    re.IGNORECASE,
)
_EXPLICIT_SAVE_RE = re.compile(r"\b(?:remember\s+that|don't\s+forget|save\s+(?:this|that)\s+to\s+memory)\b", re.IGNORECASE)
_PROMISE_CUE_RE = re.compile(
    r"\b(?:i(?:'ll| will)\s+(?:make\s+sure\s+to\s+)?remember|i(?:'ll| will)\s+keep\s+(?:that\s+)?in\s+mind|noted\s+that)\b",
    re.IGNORECASE,
)
_JOKE_OR_HYPOTHETICAL_RE = re.compile(
    r"\b(?:"
    r"just\s+kidding|kidding|joking|jk|haha+|hehe+|lol|lmao|rofl"
    r"|tell\s+me\s+a\s+joke|another\s+joke|make\s+a\s+joke"
    r"|what\s+if|imagine\s+(?:if|that|i)|pretend\s+(?:that|i)|suppose\s+(?:that|i)|hypothetically|for\s+example"
    r"|yeah\s+right|as\s+if\b|obviously\s+not"
    r"|oh\s+yeah[,\s]+i\s+totally|i\s+totally\s+(?:love|use|prefer)\b.*?(?:,\s*sure|!\s*$|\.\.\.)"
    r")|/s\b",
    re.IGNORECASE,
)
_TENTATIVE_INTENT_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:might|may|could)\s+(?:switch|try|use|move|change|install|run)"
    r"|i(?:'m| am)\s+(?:thinking\s+(?:about|of)|considering|planning\s+on|tempted\s+to)\s+(?:switching|trying|using|moving|changing)"
    r"|i\s+(?:plan\s+to|want\s+to\s+try|wanna\s+try|might\s+try)\b"
    r"|maybe\s+i(?:'ll|\s+will|\s+should)\s+(?:switch|try|use)"
    r")",
    re.IGNORECASE,
)
_THIRD_PARTY_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"my\s+(?:friend|buddy|coworker|colleague|brother|sister|dad|mom|wife|husband|partner|boss|teammate|roommate|neighbor|cousin)\b"
    r"|(?:a|this|one)\s+(?:friend|guy|dev|person|colleague)\s+(?:i\s+know\s+)?(?:uses|runs|loves|prefers|likes|switched)"
    r"|(?:he|she|they)\s+(?:uses?|runs?|loves?|prefers?|likes?|switched\s+to)\b"
    r")",
    re.IGNORECASE,
)
_HISTORICAL_CUE_RE = re.compile(
    r"\b(?:i\s+used\s+to\s+(?:run|use)|i\s+previously\s+(?:ran|used)|i\s+formerly\s+(?:ran|used)|before\s+i\s+switched|back\s+when\s+i\s+(?:ran|used))\b",
    re.IGNORECASE,
)
_RETIRE_CUE_RE = re.compile(
    r"\b(?:i\s+stopped\s+using|i\s+no\s+longer\s+use|i\s+don't\s+use\b.*?\banymore|not\s+using\b.*?\banymore)\b",
    re.IGNORECASE,
)
_CORRECTION_CUE_RE = re.compile(
    r"(?:^\s*(?:no|nope|nah)[,\s]+"
    r"|\b(?:quick\s+)?correction\b"
    r"|\bnot\s+(?:the\s+)?[a-z0-9_-]+(?:\s+[a-z0-9_-]+){0,2}[.!?\s]*$"
    r"|\byou(?:'re|\s+are)\s+wrong\b"
    r"|\bi\s+(?:never|didn't\s+(?:actually\s+)?)\s*(?:used|ran|use|run)\b)",
    re.IGNORECASE,
)
_SWITCH_CUE_RE = re.compile(
    r"\b(?:switched\s+back|switched\s+to|moved\s+back|moved\s+to|changed\s+(?:my\s+)?(?:preferred\s+|main\s+)?\w+\s+to|migrated\s+to|went\s+back|back\s+on)\b",
    re.IGNORECASE,
)
_REVERT_BACK_RE = re.compile(
    r"\b(?:switched\s+back|went\s+back|moved\s+back|back\s+to\s+(?:the\s+)?(?:old|previous|other)\s+one)\b",
    re.IGNORECASE,
)
_UNCERTAIN_USER_RE = re.compile(
    r"\b(?:i\s+think|i\s+believe|maybe|probably|possibly|i\s+guess|not\s+sure|might\s+have\s+been|could\s+have\s+been|if\s+i\s+remember)\b",
    re.IGNORECASE,
)
_TEMPORARY_CUE_RE = re.compile(
    r"\b(?:"
    r"right\s+now|at\s+the\s+moment|for\s+a\s+(?:minute|second|moment|bit)|for\s+now"
    r"|today|tonight|this\s+(?:morning|afternoon|evening)|just\s+now|just\s+tried"
    r"|about\s+to|going\s+to\s+(?:grab|get|eat|sleep|check)|in\s+\d+\s+(?:seconds?|minutes?|hours?)"
    r"|temporarily|testing\s+right\s+now|i(?:'m| am)\s+(?:tired|hungry|bored|busy|sleepy|sick)"
    r")\b",
    re.IGNORECASE,
)
_UNCERTAIN_ASSISTANT_RE = re.compile(
    r"\b(?:"
    r"did\s+you\s+mean|could\s+you\s+repeat|didn't\s+catch|not\s+sure\s+(?:what|which|if)"
    r"|sounds?\s+garbled|clarify|can\s+you\s+spell|repeat\s+that"
    r")\b",
    re.IGNORECASE,
)
_HEDGE_OR_GARBLE_VALUE_RE = re.compile(
    r"\b(?:"
    r"maybe|probably|possibly|might\s+be|might\s+switch|considering|thinking\s+about|i\s+guess|i\s+think"
    r"|assumed|assumption|unclear|unsure|not\s+sure"
    r"|joking|kidding|sarcastic|sarcasm|hypothetically|pretending|whatever|something\s+like|i\s+mean|uh+|um+"
    r")\b",
    re.IGNORECASE,
)
_GENERIC_GROUNDING_WORDS = frozenset(
    {
        "user", "assistant", "autum", "system", "linux", "desktop", "setup", "uses", "using",
        "runs", "running", "prefers", "favorite", "primary", "default", "fork", "tool", "app",
        "version", "environment", "manager", "window", "compositor", "shell", "creator", "created", "role",
        "name", "called", "named", "based", "custom", "previously", "formerly", "switched", "old", "former",
    }
)

# Canonical slot aliases so updates ("I switched to Niri") cleanly supersede the canonical key
# instead of creating contradictory sibling entries (`window_manager` vs `wm_fork` vs `compositor`).
CANONICAL_KEY_ALIASES: dict[str, str] = {
    "wm": "window_manager",
    "wm_fork": "window_manager",
    "compositor": "window_manager",
    "desktop_wm": "window_manager",
    "preferred_desktop": "window_manager",
    "desktop_environment": "window_manager",
    "desktop_environment_setup": "window_manager",
    "desktop": "window_manager",
    "shell_environment": "shell",
    "desktop_shell": "shell",
    "bar": "shell",
    "code_editor": "editor",
    "ide": "editor",
    "preferred_editor": "editor",
    "web_browser": "browser",
    "preferred_browser": "browser",
    "linux_distro": "distro",
    "os": "distro",
    "operating_system": "distro",
    "assistant_creator": "creator",
    "role": "creator",
    "name": "user_name",
}

CONSOLIDATION_SYSTEM_PROMPT = (
    "You are a strict memory lifecycle gate that decides whether to ADD, UPDATE, PRESERVE AS HISTORY, or RETIRE "
    "durable facts explicitly stated by the USER about themselves or their long-term setup/preferences. "
    "Return ONLY a JSON object: "
    "{\"facts\": [{\"action\": \"upsert|retire\", \"key\": \"canonical_snake_case_key\", \"value\": \"concise fact\", "
    "\"category\": \"profile|identity|setup|preference|history|general\", "
    "\"temporal_scope\": \"current|historical\", "
    "\"confidence\": 0.0_to_1.0, \"durability\": \"permanent|long_term|temporary\", "
    "\"evidence\": \"exact short quote from the USER message\"}]}. "
    "Strict lifecycle & quality rules (when in doubt, return {\"facts\": []}; emit ONLY facts that are NEW or CHANGED — never re-emit unchanged existing memories): "
    "1) USER-ONLY: Extract ONLY facts about the USER themselves. NEVER store another person's (friend/coworker/family) preferences as user profile. "
    "2) ATOMIC SLOTS, UPDATES & CORRECTIONS: Keep distinct setup components in separate canonical keys "
    "(`window_manager` for desktop/WM like 'Kinetic WE', `shell` for bar/shell like 'Noctalia Shell', `distro` for OS like 'Arch', `editor`, `browser`) "
    "instead of combining two components into one value. When the user corrects a wrong belief or changes setup "
    "(e.g. 'I switched to Niri' or 'No, I use Kinetic WE, not Sway'), REUSE the existing canonical key "
    "(e.g. 'window_manager', 'shell', or 'previous_distro') with action='upsert' so it cleanly updates the old value. "
    "3) RETIREMENT: When the user says they stopped using something without naming a replacement, emit action='retire' with the existing key to retire it. "
    "4) HISTORICAL FACTS & REASONS: When the user says they USED TO run something ('I used to run Hyprland'), set temporal_scope='historical', category='history', "
    "and key='previous_<slot>' (e.g. 'previous_window_manager') with ONLY the newly mentioned past item as value (e.g. 'i3' or 'Hyprland') — NEVER copy or re-list existing history trails (the system merges chronological order automatically) and NEVER overwrite their current setup key with a past desktop. "
    "If the user explicitly states WHY they switched or prefer something (e.g. 'because KDE Plasma felt too heavy'), record that stated reason concisely (e.g. key='window_manager_switch_reason', category='history', temporal_scope='historical') ONLY when explicitly stated by the user. "
    "5) REJECT TENTATIVE INTENT: Reject 'I might switch to X', 'thinking about trying X', or uncertain future plans (return {\"facts\": []}). "
    "6) REJECT JOKES, SARCASM, TEMPORARY STATES & ASR GARBLE: Reject sarcasm, jokes, hypotheticals, right-now moods/activities, or garbled ASR terms. "
    "7) Only output durable facts with durability='permanent' or 'long_term' and confidence >= 0.80. Never store secrets/passwords/tokens."
)


_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|my|me|mine)\b", re.IGNORECASE)
_AMBIGUOUS_PRONOUN_START_RE = re.compile(r"^\s*(?:it|it's|that|that's|this|they|he|she)\b", re.IGNORECASE)


def canonicalize_memory_key(key: str, *, temporal_scope: str = "current") -> str:
    clean = re.sub(r"[^a-z0-9_ -]+", "", (key or "").strip().lower()).strip()
    clean = re.sub(r"\s+", "_", clean)
    if temporal_scope == "historical":
        if "reason" in clean or "rationale" in clean or clean.startswith("why_"):
            return clean
        base = clean[len("previous_") :] if clean.startswith("previous_") else (
            clean[len("former_") :] if clean.startswith("former_") else clean
        )
        mapped = CANONICAL_KEY_ALIASES.get(base, base)
        return f"previous_{mapped}" if mapped else clean
    return CANONICAL_KEY_ALIASES.get(clean, clean)


def build_consolidation_prompt(
    user_text: str,
    assistant_text: str = "",
    existing_memories: list[MemoryEntry] | tuple[MemoryEntry, ...] = (),
) -> str:
    """Format ONLY the USER message + existing USER memory keys (never passes assistant assumptions to the LLM)."""
    _ = assistant_text  # Intentionally excluded from LLM prompt so assistant hallucinations can never leak into memory.
    existing_lines = [
        f"- {m.key} ({m.category}): {m.value}"
        for m in existing_memories
        if m.provenance == Provenance.USER.value
    ][:25]
    existing_block = (
        "Existing saved user memories (reuse these exact keys when updating or retiring; do not duplicate):\n"
        + "\n".join(existing_lines)
        + "\n\n"
        if existing_lines
        else ""
    )
    return f"{existing_block}USER message (ONLY authoritative source): {user_text}"


def should_consolidate_turn(user_text: str, assistant_text: str) -> bool:
    """Fast <0.2ms pre-filter rejecting jokes, sarcasm, tentative intent, third-party preferences, temporary chatter, and uncertain ASR turns."""
    u = (user_text or "").strip()
    a = (assistant_text or "").strip()
    if len(u) < 10 or len(u.split()) < 2:
        return False
    explicit_save = bool(_EXPLICIT_SAVE_RE.search(u))
    if _JOKE_OR_HYPOTHETICAL_RE.search(u):
        return False
    if _TENTATIVE_INTENT_RE.search(u) and not explicit_save:
        return False
    # Reject third-party preference statements ("My friend Alex loves Sway") unless user also makes an explicit first-person claim ("I use ...")
    if _THIRD_PARTY_SUBJECT_RE.search(u) and not re.search(r"\b(?:i(?:'m| am)\s+(?:using|running)|i\s+(?:use|prefer|switched|created|run))\b", u, re.IGNORECASE) and not explicit_save:
        return False
    if a and _UNCERTAIN_ASSISTANT_RE.search(a) and not explicit_save:
        return False
    if u.endswith("?") and not explicit_save:
        return False
    if _TEMPORARY_CUE_RE.search(u) and not explicit_save:
        return False
    return bool(
        _FACT_CUE_RE.search(u)
        or _RETIRE_CUE_RE.search(u)
        or explicit_save
        or (_PROMISE_CUE_RE.search(a) and not _TEMPORARY_CUE_RE.search(u))
    )


def parse_extracted_facts(raw_text: str) -> list[dict[str, Any]]:
    """Parse JSON `{\"facts\": [...]}` safely from model output (tolerating markdown fences)."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return []
    if "```" in cleaned:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
        if m:
            cleaned = m.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(cleaned[start : end + 1])
    except ValueError:
        return []
    items = data.get("facts") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    valid_cats = {"profile", "identity", "setup", "preference", "history", "general"}
    for item in items[:4]:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "upsert").strip().lower()
        if action not in ("upsert", "retire"):
            action = "upsert"
        scope = str(item.get("temporal_scope") or "current").strip().lower()
        if scope not in ("current", "historical"):
            scope = "current"
        k = re.sub(r"[^a-z0-9_ -]+", "", str(item.get("key") or "").strip().lower()).strip()
        k = re.sub(r"\s+", "_", k)
        v = str(item.get("value") or "").strip()
        cat = str(item.get("category") or ("history" if scope == "historical" else "general")).strip().lower()
        if cat not in valid_cats:
            cat = "history" if scope == "historical" else "general"
        raw_conf = item.get("confidence")
        conf: float | None = None
        if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
            conf = float(raw_conf)
        dur = str(item.get("durability") or "").strip().lower()
        ev = str(item.get("evidence") or "").strip()
        if 2 <= len(k) <= 60 and (action == "retire" or 2 <= len(v) <= 180):
            if v:
                try:
                    _check_not_secret(k, v)
                except ValueError:
                    continue
            entry: dict[str, Any] = {
                "action": action,
                "key": k,
                "value": v,
                "category": cat,
                "temporal_scope": scope,
            }
            if conf is not None:
                entry["confidence"] = conf
            if dur:
                entry["durability"] = dur
            if ev:
                entry["evidence"] = ev
            out.append(entry)
    return out


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_RE.findall((text or "").lower())
        if (len(tok) >= 3 or (len(tok) == 2 and any(ch.isdigit() for ch in tok))) and tok not in _STOPWORDS
    }


def _tokens_grounded_in(candidate_tokens: set[str], source_tokens: set[str], *, min_ratio: float) -> bool:
    if not candidate_tokens or not source_tokens:
        return False
    matched = 0
    for tok in candidate_tokens:
        if tok in source_tokens:
            matched += 1
        elif len(tok) >= 4 and any(_trigram_dice(tok, st) >= 0.78 for st in source_tokens if len(st) >= 4):
            matched += 1
    return (matched / len(candidate_tokens)) >= min_ratio


def _is_reason_key(key: str) -> bool:
    k = (key or "").strip().lower()
    return "reason" in k or "rationale" in k or k.startswith("why_")


def _is_semantic_duplicate(
    key: str,
    value: str,
    existing: list[MemoryEntry] | tuple[MemoryEntry, ...],
    *,
    temporal_scope: str = "current",
) -> bool:
    """Scope- and role-aware semantic deduplication:
    - `current` facts only dedup against active non-history facts so switching back to a previously used
      desktop ("I switched back to Kinetic WE") is NEVER blocked by `previous_window_manager` (`history`).
    - Causal reason keys (`*_reason`, `*_rationale`, `why_*`) never dedup against non-reason state/history keys.
    - Same-slot refinements that add genuinely new specific tokens (e.g. "Noctalia Shell" -> "Noctalia Shell (git build)")
      are allowed through instead of being dropped as duplicates."""
    norm_val = re.sub(r"\s+", " ", value.strip().lower())
    val_tokens = _content_tokens(value)
    val_specific = val_tokens - _GENERIC_GROUNDING_WORDS
    want_history = temporal_scope == "historical"
    want_reason = _is_reason_key(key)
    for m in existing:
        if m.provenance != Provenance.USER.value:
            continue
        is_hist = m.category == "history" or m.key.lower().startswith("previous_")
        if is_hist != want_history:
            continue
        if _is_reason_key(m.key) != want_reason:
            continue
        m_val = re.sub(r"\s+", " ", m.value.strip().lower())
        if m_val == norm_val:
            return True
        m_tokens = _content_tokens(m.value)
        m_specific = m_tokens - _GENERIC_GROUNDING_WORDS
        same_slot = canonicalize_memory_key(m.key, temporal_scope=temporal_scope) == canonicalize_memory_key(
            key, temporal_scope=temporal_scope
        )
        # If the candidate introduces genuinely new specific detail for the same slot (e.g. git build vs plain),
        # let it update the slot instead of treating it as a duplicate.
        new_specific = val_specific - m_specific
        if same_slot and new_specific:
            continue
        if _trigram_dice(norm_val, m_val) >= 0.78:
            return True
        if val_specific and m_specific:
            if same_slot:
                spec_overlap = len(val_specific & m_specific) / max(1, min(len(val_specific), len(m_specific)))
                if spec_overlap >= 0.75:
                    return True
            else:
                spec_jaccard = len(val_specific & m_specific) / max(1, len(val_specific | m_specific))
                if spec_jaccard >= 0.70 and len(val_specific & m_specific) >= 2:
                    return True
        if val_tokens and m_tokens:
            if same_slot and not new_specific:
                overlap = len(val_tokens & m_tokens) / max(1, min(len(val_tokens), len(m_tokens)))
                if overlap >= 0.75 and len(val_tokens & m_tokens) >= 2:
                    return True
            elif not same_slot:
                tok_jaccard = len(val_tokens & m_tokens) / max(1, len(val_tokens | m_tokens))
                if tok_jaccard >= 0.75 and len(val_tokens & m_tokens) >= 2:
                    return True
    return False


def filter_extracted_facts(
    candidates: list[dict[str, Any]],
    *,
    user_text: str,
    assistant_text: str = "",
    existing_memories: list[MemoryEntry] | tuple[MemoryEntry, ...] = (),
    min_confidence: float = 0.80,
) -> list[dict[str, Any]]:
    """Deterministic post-extraction quality filter guarding against ASR noise, temporary states, jokes, sarcasm, tentative intent, third-party preferences, and hallucinations."""
    if not candidates:
        return []
    u = (user_text or "").strip()
    a = (assistant_text or "").strip()
    if not u or _JOKE_OR_HYPOTHETICAL_RE.search(u):
        return []
    explicit_save = bool(_EXPLICIT_SAVE_RE.search(u))
    if _TENTATIVE_INTENT_RE.search(u) and not explicit_save:
        return []
    if a and _UNCERTAIN_ASSISTANT_RE.search(a) and not explicit_save:
        return []

    user_tokens = _content_tokens(u)
    has_first_person = bool(_FIRST_PERSON_RE.search(u))
    # Distinguish genuine first-person statements ("I use X") from third-party statements ("My friend Alex uses X")
    has_i_subject = bool(re.search(r"\b(?:i|i'm|i've|i'd)\b", u, re.IGNORECASE))
    is_third_party_only = bool(_THIRD_PARTY_SUBJECT_RE.search(u)) and not has_i_subject and not explicit_save
    if is_third_party_only:
        return []

    accepted: list[dict[str, Any]] = []
    seen_vals: set[str] = set()
    existing_by_key = {m.key.lower(): m for m in existing_memories if m.provenance == Provenance.USER.value}

    for fact in candidates:
        action = str(fact.get("action") or "upsert").strip().lower()
        raw_key = str(fact.get("key") or "").strip()
        val = str(fact.get("value") or "").strip()
        conf = fact.get("confidence")
        dur = str(fact.get("durability") or "").strip().lower()
        evidence = str(fact.get("evidence") or "").strip()
        scope = str(fact.get("temporal_scope") or "current").strip().lower()
        cat = str(fact.get("category") or "general").strip().lower()

        # 1. Require high confidence & permanent/long-term durability
        if not isinstance(conf, (int, float)) or conf < min_confidence:
            log.debug("memory filter rejected %r: low/missing confidence (%r)", raw_key, conf)
            continue
        if action != "retire" and dur not in ("permanent", "long_term"):
            log.debug("memory filter rejected %r: non-durable (%r)", raw_key, dur)
            continue

        # 2. Reject temporary, tentative, hedged, sarcastic, third-party, or ASR-stutter values/evidence
        if _TEMPORARY_CUE_RE.search(val) or _TEMPORARY_CUE_RE.search(evidence):
            log.debug("memory filter rejected %r: temporary cue", raw_key)
            continue
        if _TENTATIVE_INTENT_RE.search(evidence) or _TENTATIVE_INTENT_RE.search(val):
            log.debug("memory filter rejected %r: tentative intent", raw_key)
            continue
        if _HEDGE_OR_GARBLE_VALUE_RE.search(val) or _JOKE_OR_HYPOTHETICAL_RE.search(val):
            log.debug("memory filter rejected %r: hedge/joke/garble cue", raw_key)
            continue
        if _HEDGE_OR_GARBLE_VALUE_RE.search(evidence) or _THIRD_PARTY_SUBJECT_RE.search(evidence):
            log.debug("memory filter rejected %r: uncertain or third-party evidence", raw_key)
            continue
        # Preserve epistemic uncertainty: never promote hedged guesses ("I think it was because...")
        # into settled memory entries even if the extractor trimmed the hedge out of `evidence`.
        if not explicit_save and _UNCERTAIN_USER_RE.search(u):
            log.debug("memory filter rejected %r: uncertain/hedged user statement", raw_key)
            continue

        # 3. Historical enforcement: if evidence describes past usage ("I used to run Hyprland")
        # or explicitly records a switch rationale (`*_reason`), preserve in `history` without
        # overwriting the active current slot.
        if (
            _HISTORICAL_CUE_RE.search(evidence)
            or scope == "historical"
            or cat == "history"
            or "reason" in raw_key.lower()
            or "rationale" in raw_key.lower()
            or raw_key.lower().startswith("why_")
        ):
            scope = "historical"
            cat = "history"

        # 4. Canonical key normalization so updates ("I switched to Niri") cleanly overwrite the canonical slot
        key = canonicalize_memory_key(raw_key, temporal_scope=scope)
        if not key:
            continue

        # 5. Evidence, personal-subject & core value MUST be grounded in what the USER actually said
        if cat in ("profile", "identity", "setup", "preference", "history") and not (has_first_person or explicit_save):
            log.debug("memory filter rejected %r: personal category without first-person user statement", key)
            continue
        if _AMBIGUOUS_PRONOUN_START_RE.match(u) and not (has_first_person or explicit_save):
            log.debug("memory filter rejected %r: ambiguous third-party pronoun without clear subject", key)
            continue
        ev_tokens = _content_tokens(evidence)
        if not ev_tokens or not _tokens_grounded_in(ev_tokens, user_tokens, min_ratio=0.70):
            log.debug("memory filter rejected %r: evidence not grounded in user utterance", key)
            continue

        if action == "retire":
            # Only retire if the target key exists as a USER memory and user utterance has a retirement cue
            target_key = key if key in existing_by_key else raw_key.lower()
            if target_key in existing_by_key and (_RETIRE_CUE_RE.search(u) or _RETIRE_CUE_RE.search(evidence)):
                accepted.append({"action": "retire", "key": existing_by_key[target_key].key, "value": "", "category": cat})
            continue

        specific_val_tokens = _content_tokens(val) - _GENERIC_GROUNDING_WORDS
        grounding_tokens = set(user_tokens)
        if scope == "current" and _REVERT_BACK_RE.search(u):
            prev_entry = existing_by_key.get(f"previous_{key}")
            if prev_entry is not None:
                grounding_tokens |= _content_tokens(prev_entry.value)
        if specific_val_tokens and not _tokens_grounded_in(specific_val_tokens, grounding_tokens, min_ratio=0.50):
            log.debug("memory filter rejected %r: value tokens %s not grounded in user utterance", key, specific_val_tokens)
            continue

        # 6. Deduplicate against existing USER memories in the same temporal scope and within batch
        norm_v = re.sub(r"\s+", " ", val.lower())
        if (scope, norm_v) in seen_vals or _is_semantic_duplicate(key, val, existing_memories, temporal_scope=scope):
            log.debug("memory filter skipped %r: duplicate of existing memory", key)
            continue
        seen_vals.add((scope, norm_v))
        is_correction = bool(_CORRECTION_CUE_RE.search(u)) and not bool(_SWITCH_CUE_RE.search(u))
        accepted.append(
            {
                "action": "upsert",
                "key": key,
                "value": val,
                "category": cat,
                "temporal_scope": scope,
                "preserve_previous": not is_correction,
            }
        )

    return accepted


def _parse_history_trail(existing_hist: str | None) -> list[str]:
    """One-time migration parser for legacy string-only history entries on disk.

    Handles:
      - `most_recent (chronological: oldest -> ... -> most_recent)`
      - legacy `most_recent (earlier: newer -> older)`
      - malformed / truncated legacy entries (unclosed parens, empty segments)
    Structured `HistoryEvent` lists on `MemoryEntry.history` bypass this parser completely.
    """
    raw = (existing_hist or "").strip()
    if not raw:
        return []
    for marker, is_legacy_rev in (("(chronological:", False), ("(earlier:", True)):
        idx = raw.rfind(marker)
        if idx >= 0:
            head_clean = raw[:idx].strip()
            body = raw[idx + len(marker) :].strip()
            if body.endswith(")"):
                body = body[:-1].strip()
            parts = [p.strip() for p in body.split("->") if p.strip()]
            if is_legacy_rev:
                steps = list(reversed(parts))
                if head_clean:
                    steps.append(head_clean)
            else:
                steps = parts
                if head_clean and (not steps or steps[-1].lower() != head_clean.lower()):
                    steps.append(head_clean)
            if steps:
                return steps
            return [head_clean] if head_clean else []
    return [raw]


def _compact_history_events(events: list[HistoryEvent], *, max_steps: int = 6) -> list[HistoryEvent]:
    """Compact structured chronological events while preserving monotonic `seq`, timestamps, kinds, and earliest origin."""
    out: list[HistoryEvent] = []
    for ev in events:
        clean = ev.value.strip()
        if not clean:
            continue
        norm_ev = HistoryEvent(
            seq=ev.seq,
            value=clean,
            recorded_ms=ev.recorded_ms,
            kind=ev.kind,
            occurred_at=ev.occurred_at,
        )
        # Idempotent consecutive duplicate suppression: keep the original recorded event (seq & timestamp)
        if out and out[-1].value.lower() == clean.lower():
            continue
        out.append(norm_ev)
        # Collapse repeated 2-step ping-pong cycles ([..., A, B, A, B] => [..., A, B])
        while len(out) >= 4 and [x.value.lower() for x in out[-4:-2]] == [x.value.lower() for x in out[-2:]]:
            del out[-4:-2]
    if len(out) > max_steps:
        out = [out[0], *out[-(max_steps - 1) :]]
    return out


def _format_history_events(events: list[HistoryEvent] | tuple[HistoryEvent, ...]) -> str:
    """Pure display projection from structured chronological events (`oldest -> ... -> most_recent`)."""
    if not events:
        return ""
    if len(events) == 1:
        return events[0].value
    return f"{events[-1].value} (chronological: {' -> '.join(ev.value for ev in events)})"


def _merge_history_trail(
    new_item: str,
    existing_hist: str | None,
    *,
    position: str = "latest",
    max_steps: int = 6,
) -> str:
    """Legacy string-level helper delegating to structured `HistoryEvent` compaction."""
    now = time.time_ns() // 1_000_000
    base = [
        HistoryEvent(seq=i, value=step, recorded_ms=now, kind="migrated")
        for i, step in enumerate(_parse_history_trail(existing_hist), start=1)
    ]
    clean_new = new_item.strip()
    if not clean_new:
        return _format_history_events(_compact_history_events(base, max_steps=max_steps))
    new_ev = HistoryEvent(seq=len(base) + 1, value=clean_new, recorded_ms=now, kind="transition")
    if position == "earlier":
        merged = base if any(ev.value.lower() == clean_new.lower() for ev in base) else [new_ev, *base]
    else:
        merged = [*base, new_ev]
    return _format_history_events(_compact_history_events(merged, max_steps=max_steps))


def apply_consolidation_ops(store: MemoryStore, ops: list[dict[str, Any]]) -> list[str]:
    """Apply validated upsert/update/retire consolidation ops to `MemoryStore` cleanly.

    - When updating a canonical slot on a genuine transition (e.g. `Kinetic WE` -> `KDE Plasma`
      -> `Kinetic WE`), automatically persists a structured `HistoryEvent` in `previous_<slot>`
      (`category="history"`) and retires stale sibling aliases.
    - When correcting a wrong assumption (`preserve_previous=False`, e.g. *"No, I use Kinetic WE,
      not Sway"*), overwrites the wrong belief WITHOUT archiving the false assumption into history.
    """
    applied: list[str] = []
    if not ops:
        return applied
    with store.transaction():
        for op in ops:
            action = str(op.get("action") or "upsert")
            key = str(op.get("key") or "").strip()
            if not key:
                continue
            if action == "retire":
                existing = store.find_by_key(key)
                if existing is not None and existing.provenance == Provenance.USER.value:
                    old_val = existing.value
                    store.delete(existing.id)
                    hist_key = canonicalize_memory_key(key, temporal_scope="historical")
                    store.record_history_event(
                        hist_key,
                        old_val,
                        position="latest",
                        kind="retired",
                        provenance=Provenance.USER,
                    )
                    applied.append(f"retired:{key}")
                continue
            val = str(op.get("value") or "").strip()
            cat = str(op.get("category") or "general").strip().lower()
            scope = str(op.get("temporal_scope") or "current").strip().lower()
            preserve_previous = bool(op.get("preserve_previous", True))
            if not val:
                continue
            if scope == "current":
                canon = canonicalize_memory_key(key, temporal_scope="current")
                old_active_val: str | None = None
                already_same = False
                for existing in list(store.list_all()):
                    if existing.provenance != Provenance.USER.value:
                        continue
                    if existing.category == "history" or existing.key.lower().startswith("previous_"):
                        continue
                    if canonicalize_memory_key(existing.key, temporal_scope="current") == canon:
                        if existing.value.strip().lower() != val.lower():
                            old_active_val = existing.value
                        elif existing.key.lower() == canon.lower() and existing.category == cat:
                            already_same = True
                        if existing.key.lower() != canon.lower():
                            store.delete(existing.id)
                key = canon
                if not already_same:
                    store.remember(key, val, category=cat, provenance=Provenance.USER)
                    applied.append(f"upsert:{key}")
                if preserve_previous and old_active_val:
                    hist_key = canonicalize_memory_key(canon, temporal_scope="historical")
                    store.record_history_event(
                        hist_key,
                        old_active_val,
                        position="latest",
                        kind="transition",
                        provenance=Provenance.USER,
                    )
                    applied.append(f"archived:{hist_key}")
            else:
                hist_key = canonicalize_memory_key(key, temporal_scope="historical")
                if _is_reason_key(hist_key):
                    store.remember(hist_key, val, category="history", provenance=Provenance.USER)
                elif preserve_previous:
                    # Retrospective past mention ("I used to run Hyprland") prepends as earlier history
                    # so it never clobbers the most recent transition in `previous_<slot>`.
                    store.record_history_event(
                        hist_key,
                        val,
                        position="earlier",
                        kind="retrospective",
                        provenance=Provenance.USER,
                    )
                else:
                    # Historical correction (e.g. "I never used Ubuntu, I used to run Fedora")
                    # replaces the refuted historical entry cleanly without polluting the trail,
                    # leaving unrelated history keys completely intact.
                    store.record_history_event(
                        hist_key,
                        val,
                        position="latest",
                        kind="correction",
                        replace=True,
                        provenance=Provenance.USER,
                    )
                applied.append(f"upsert:{hist_key}")
    return applied



