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

import json
import logging
import os
import re
import time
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
class MemoryEntry:
    id: str
    key: str
    value: str
    category: str
    provenance: str  # "user" | "observed" | "system"
    created_ms: int
    updated_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_not_secret(key: str, value: str) -> None:
    key_l = key.lower()
    if any(w in key_l for w in _SECRET_KEY_WORDS):
        raise ValueError("refusing to store secrets, passwords, or tokens in memory (plan §5.3)")
    if redact_sensitive(key) != key or redact_sensitive(value) != value:
        raise ValueError("refusing to store passwords, keys, or tokens in memory (plan §5.3)")


class MemoryStore:
    """Local JSON store for user-selected persistent memories."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self._entries: dict[str, MemoryEntry] = {}
        self._last_mtime_ns: int = -1
        self.corrupt_backup: Path | None = None
        self._load()

    def _sync_from_disk(self) -> None:
        """Reload memory.json if modified externally (e.g. deleted from Settings UI)."""
        try:
            st = self.path.stat()
            mtime = st.st_mtime_ns
        except OSError:
            if self._last_mtime_ns != -1:
                self._entries.clear()
                self._last_mtime_ns = -1
            return
        if mtime != self._last_mtime_ns:
            self._load()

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

    def _load(self) -> None:
        self._entries.clear()
        if not self.path.is_file():
            self._last_mtime_ns = -1
            return
        try:
            st = self.path.stat()
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._backup_corrupt()
            self._last_mtime_ns = -1
            return
        if not isinstance(raw, list):
            self._backup_corrupt()
            self._last_mtime_ns = -1
            return
        for item in raw:
            if isinstance(item, dict) and {"id", "key", "value", "category", "provenance", "created_ms", "updated_ms"} <= item.keys():
                try:
                    entry = MemoryEntry(
                        id=str(item["id"]),
                        key=str(item["key"]),
                        value=str(item["value"]),
                        category=str(item["category"]),
                        provenance=Provenance(item["provenance"]).value,
                        created_ms=int(item["created_ms"]),
                        updated_ms=int(item["updated_ms"]),
                    )
                except (ValueError, TypeError):
                    continue
                self._entries[entry.id] = entry
        self._last_mtime_ns = st.st_mtime_ns

    def _save(self) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.path.parent, 0o700)
        payload = [e.to_dict() for e in self._entries.values()]
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True))
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)
        try:
            self._last_mtime_ns = self.path.stat().st_mtime_ns
        except OSError:
            pass

    def remember(
        self,
        key: str,
        value: str,
        *,
        category: str = "general",
        provenance: Provenance = Provenance.USER,
    ) -> MemoryEntry:
        self._sync_from_disk()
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
        )
        self._entries[entry.id] = entry
        try:
            self._save()
        except Exception:
            self._entries.pop(entry.id, None)
            raise
        return entry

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
        matched = self.search(query, limit=max_entries * 2, provenance=Provenance.USER.value) if query.strip() else []
        pinned = [
            e
            for e in sorted(self._entries.values(), key=lambda item: -item.updated_ms)
            if e.provenance == Provenance.USER.value and e.category in PINNED_CATEGORIES
        ]
        # Interleave query matches first (highest immediate relevance), then pinned core profile facts
        ordered: list[MemoryEntry] = []
        seen_ids: set[str] = set()
        for entry in (*matched, *pinned):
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
        entry = store.remember(
            str(args["key"]),
            str(args["value"]),
            category=str(args.get("category", "general")),
            provenance=prov,
        )
        return entry.to_dict()

    async def _verify_remember(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        reloaded = MemoryStore(store.path).get(result["id"])
        return reloaded is not None and reloaded.value == result["value"]

    registry.register(
        Capability(
            name="remember_fact",
            description="Save or update a user-selected persistent fact across sessions (no secrets).",
            input_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "minLength": 1, "maxLength": 80},
                    "value": {"type": "string", "minLength": 1, "maxLength": 500},
                    "category": {"type": "string", "minLength": 1, "maxLength": 40},
                    "from_observed": {"type": "boolean"},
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
    r"i(?:'m| am)\s+(?:using|running|working|building|your\s+creator|called|named)"
    r"|i\s+(?:use|prefer|like|hate|love|created|built|made|switched\s+to|work\s+on|live\s+in)"
    r"|my\s+(?:name|setup|window\s+manager|wm|shell|distro|os|editor|browser|gpu|project|workflow)\b"
    r"|it(?:'s| is)\s+called\b"
    r"|remember\s+that\b"
    r"|don't\s+forget\b"
    r")",
    re.IGNORECASE,
)
_PROMISE_CUE_RE = re.compile(
    r"\b(?:i(?:'ll| will)\s+(?:make\s+sure\s+to\s+)?remember|i(?:'ll| will)\s+keep\s+(?:that\s+)?in\s+mind|noted\s+that)\b",
    re.IGNORECASE,
)

CONSOLIDATION_SYSTEM_PROMPT = (
    "You extract durable facts about the USER or their personal setup/preferences from a single conversation turn. "
    "Return ONLY a JSON object of the form {\"facts\": [{\"key\": \"short_snake_case_key\", \"value\": \"concise fact\", "
    "\"category\": \"profile|setup|preference|general\"}]}. "
    "Rules: "
    "1) Extract ONLY explicit facts about the user (identity, role/creator, OS/WM/shell/hardware/tools, preferences, projects) "
    "or explicit user corrections of terminology. "
    "2) NEVER extract general trivia, jokes, temporary requests, or secrets/passwords/tokens. "
    "3) If there are no durable user/setup facts to save, return {\"facts\": []}."
)


def should_consolidate_turn(user_text: str, assistant_text: str) -> bool:
    """Fast <0.2ms gate so background LLM extraction only runs on turns with user facts or memory promises."""
    u = (user_text or "").strip()
    a = (assistant_text or "").strip()
    if len(u) < 6:
        return False
    return bool(_FACT_CUE_RE.search(u) or _PROMISE_CUE_RE.search(a))


def parse_extracted_facts(raw_text: str) -> list[dict[str, str]]:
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
    out: list[dict[str, str]] = []
    valid_cats = {"profile", "identity", "setup", "preference", "general"}
    for item in items[:4]:
        if not isinstance(item, dict):
            continue
        k = re.sub(r"[^a-z0-9_ -]+", "", str(item.get("key") or "").strip().lower()).strip()
        v = str(item.get("value") or "").strip()
        cat = str(item.get("category") or "general").strip().lower()
        if cat not in valid_cats:
            cat = "general"
        if 2 <= len(k) <= 60 and 1 <= len(v) <= 240:
            try:
                _check_not_secret(k, v)
            except ValueError:
                continue
            out.append({"key": k, "value": v, "category": cat})
    return out

