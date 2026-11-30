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

log = logging.getLogger("autum.memory")

MAX_MEMORIES = 500
PINNED_CATEGORIES = frozenset({"profile", "identity", "setup", "creator", "preference"})
_SECRET_KEY_WORDS = (
    "password",
    "passwd",
    "passphrase",
    "secret",
    "token",
    "api_key",
    "api-key",
    "apikey",
    "private_key",
    "private-key",
    "ssh_key",
    "ssh-key",
    "credential",
    "bearer",
    "jwt",
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "when", "where", "who", "why", "how",
        "from", "they", "them", "their", "about", "into", "just", "like", "use", "using",
        "is", "my", "me", "do", "does", "did", "can", "could", "would", "should", "am", "be",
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
        self.recovered_from_backup: bool = False
        self.backup_stale: bool = False
        self.backup_error: str | None = None
        with self.transaction(sync=False):
            self._load()

    @contextlib.contextmanager
    def transaction(self, *, sync: bool = True) -> Iterator[list[MemoryEntry]]:
        """Serialize in-process threads and cross-process writers on `self.path` via
        per-path `RLock` + `fcntl.flock`, syncing from disk immediately after lock acquisition
        and yielding a fresh sorted snapshot of all entries inside the transaction boundary."""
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
            snapshot = sorted(self._entries.values(), key=lambda e: (e.category, e.key.lower()))
            yield snapshot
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
                self._entries = {}
                self._last_disk_sig = None
            return
        if sig != self._last_disk_sig:
            self._load()

    def _snapshot_entries(self) -> dict[str, MemoryEntry]:
        """Sync from disk if modified and return a thread-safe shallow copy of `_entries`."""
        state = _lock_state_for_path(self.path)
        with state.rlock:
            if state.depth > 0:
                self._sync_from_disk_locked()
                return dict(self._entries)
            sig = self._disk_sig()
            if sig == self._last_disk_sig:
                return dict(self._entries)
        with self.transaction(sync=False):
            self._sync_from_disk_locked()
            return dict(self._entries)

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
        self.recovered_from_backup = True
        log.warning("recovered %d memory entries from backup %s", len(self._entries), bak)
        try:
            self._save()
        except OSError as exc:
            # Keep recovered entries in memory while primary disk file is still missing/unwritable.
            self._last_disk_sig = None
            self.backup_stale = True
            self.backup_error = str(exc)
        return True

    def _load(self) -> None:
        if not self.path.is_file():
            self._entries = {}
            self._last_disk_sig = None
            return
        try:
            sig = self._disk_sig()
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._backup_corrupt()
            if not self._recover_from_backup():
                self._entries = {}
                self._last_disk_sig = None
            return
        if not isinstance(raw, list):
            self._backup_corrupt()
            if not self._recover_from_backup():
                self._entries = {}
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
        replace_ids: tuple[str, ...] | list[str] = (),
    ) -> MemoryEntry:
        with self.transaction():
            clean_key = key.strip()
            clean_val = value.strip()
            clean_cat = category.strip().lower() or "general"
            if not clean_key or not clean_val:
                raise ValueError("memory key and value must be non-empty")
            _check_not_secret(clean_key, clean_val)
            now = time.time_ns() // 1_000_000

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
                final_hist = existing.history if history is None else tuple(history)
                updated = MemoryEntry(
                    id=existing.id,
                    key=clean_key,
                    value=clean_val,
                    category=clean_cat,
                    provenance=final_prov,
                    created_ms=existing.created_ms,
                    updated_ms=now,
                    history=final_hist,
                )
                removed_aliases: dict[str, MemoryEntry] = {}
                for rid in replace_ids:
                    if rid != existing.id and rid in self._entries:
                        removed_aliases[rid] = self._entries.pop(rid)
                self._entries[existing.id] = updated
                try:
                    self._save()
                except Exception:
                    self._entries[existing.id] = existing
                    self._entries.update(removed_aliases)
                    raise
                return updated

            valid_replace = [rid for rid in dict.fromkeys(replace_ids) if rid in self._entries]
            if len(self._entries) - len(valid_replace) >= MAX_MEMORIES:
                raise RuntimeError(f"memory limit reached ({MAX_MEMORIES}); delete unused entries first")
            clean_hist = tuple(history) if history is not None else ()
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
            removed_aliases = {rid: self._entries.pop(rid) for rid in valid_replace}
            self._entries[entry.id] = entry
            try:
                self._save()
            except Exception:
                self._entries.pop(entry.id, None)
                self._entries.update(removed_aliases)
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
        entries = self._snapshot_entries()
        needle = key.strip().lower()
        for entry in entries.values():
            if entry.key.lower() == needle:
                return entry
        return None

    def get(self, identifier: str) -> MemoryEntry | None:
        entries = self._snapshot_entries()
        ident = identifier.strip()
        found = entries.get(ident)
        if found is not None:
            return found
        needle = ident.lower()
        for entry in entries.values():
            if entry.key.lower() == needle:
                return entry
        return None

    def list_all(self, category: str | None = None) -> list[MemoryEntry]:
        entries = self._snapshot_entries()
        items = list(entries.values())
        if category:
            cat = category.strip().lower()
            items = [e for e in items if e.category == cat]
        return sorted(items, key=lambda e: (e.category, e.key.lower()))

    def _search_entries(
        self,
        entries: dict[str, MemoryEntry],
        query: str,
        *,
        limit: int = 10,
        category: str | None = None,
        provenance: str | None = None,
    ) -> list[MemoryEntry]:
        cat = category.strip().lower() if category else None
        pool = [
            e
            for e in entries.values()
            if (cat is None or e.category == cat) and (provenance is None or e.provenance == provenance)
        ]
        terms = set(_WORD_RE.findall(query.lower()))
        if not terms:
            pool.sort(key=lambda e: (e.category, e.key.lower()))
            return pool[:limit]
        content_terms = {t for t in terms if len(t) >= 2 and t not in _STOPWORDS}
        exact_terms = content_terms if content_terms else terms
        scored: list[tuple[float, MemoryEntry]] = []
        fuzzy_terms = [t for t in exact_terms if len(t) >= 4]
        for entry in pool:
            hay = set(_WORD_RE.findall(f"{entry.key} {entry.value} {entry.category}".lower()))
            exact_overlap = len(exact_terms & hay)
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

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        category: str | None = None,
        provenance: str | None = None,
    ) -> list[MemoryEntry]:
        entries = self._snapshot_entries()
        return self._search_entries(entries, query, limit=limit, category=category, provenance=provenance)

    def select_for_context(self, query: str, *, max_entries: int = 8, max_chars: int = 1000) -> list[MemoryEntry]:
        """Select relevant USER-provenance memories for cross-session context (§5.1 / WP8).

        Tier 1 pins core identity/profile/setup/preference facts so Autum always
        knows who the user is and their environment; Tier 2 adds query-matched
        (exact + phonetic/trigram fuzzy) USER memories. Never injects observed entries.
        """
        entries = self._snapshot_entries()
        matched = (
            self._search_entries(entries, query, limit=max_entries * 2, provenance=Provenance.USER.value)
            if query.strip()
            else []
        )
        want_history = bool(_HISTORY_QUERY_RE.search(query or ""))
        history_entries = (
            [
                e
                for e in sorted(entries.values(), key=lambda item: -item.updated_ms)
                if e.provenance == Provenance.USER.value and e.category == "history"
            ]
            if want_history
            else []
        )
        pinned = [
            e
            for e in sorted(entries.values(), key=lambda item: -item.updated_ms)
            if e.provenance == Provenance.USER.value and e.category in PINNED_CATEGORIES
        ]
        # Reserve Tier-1 pinned slots so noisy query matches can never evict all core profile facts.
        primary_pool: list[MemoryEntry] = []
        seen_primary: set[str] = set()
        for entry in (*matched, *history_entries):
            if entry.id not in seen_primary:
                seen_primary.add(entry.id)
                primary_pool.append(entry)

        pin_reserve = min(len(pinned), max(1, max_entries // 3)) if (pinned and max_entries >= 2) else 0
        pinned_ids = {p.id for p in pinned}

        chosen: list[MemoryEntry] = []
        chosen_ids: set[str] = set()
        used = 0
        pinned_chosen = 0

        def _try_add(entry: MemoryEntry) -> bool:
            nonlocal used, pinned_chosen
            if entry.id in chosen_ids or len(chosen) >= max_entries:
                return False
            line_len = len(entry.key) + len(entry.value) + 4
            if used + line_len > max_chars:
                return False
            chosen.append(entry)
            chosen_ids.add(entry.id)
            used += line_len
            if entry.id in pinned_ids:
                pinned_chosen += 1
            return True

        # 1. Take top query & history matches while keeping `pin_reserve` slots open for pinned facts
        leftover_primary: list[MemoryEntry] = []
        for entry in primary_pool:
            needed_pin_slots = max(0, pin_reserve - pinned_chosen)
            if entry.id not in pinned_ids and len(chosen) + needed_pin_slots >= max_entries:
                leftover_primary.append(entry)
                continue
            if not _try_add(entry):
                leftover_primary.append(entry)
        # 2. Fill Tier-1 pinned profile/setup/preference facts
        for entry in pinned:
            _try_add(entry)
        # 3. Backfill any remaining slots from leftover primary matches
        for entry in leftover_primary:
            _try_add(entry)
        return chosen

    def vocabulary_hints(self, max_terms: int = 24) -> list[str]:
        """Extract domain/entity vocabulary from USER memories to bias ASR spelling."""
        entries_map = self._snapshot_entries()
        out: list[str] = []
        seen: set[str] = set()
        entries = sorted(
            (e for e in entries_map.values() if e.provenance == Provenance.USER.value),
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


