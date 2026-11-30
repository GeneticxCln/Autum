"""Persistent memory tool capability registration (`remember_fact`, `recall_memories`, `forget_memory`)."""

from __future__ import annotations

from typing import Any, Callable

from autum.events import Provenance
from autum.memory.consolidation import _is_reason_key, canonicalize_memory_key
from autum.memory.store import MemoryStore
from autum.tools import Capability, PermissionLevel, ToolRegistry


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
            alias_ids_to_delete: list[str] = []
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
                            alias_ids_to_delete.append(existing.id)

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

            # Atomically validate, save canonical entry, and retire sibling aliases (capacity-safe & rollback-safe).
            entry = store.remember(
                canon_key,
                raw_val,
                category=cat,
                provenance=prov,
                replace_ids=alias_ids_to_delete,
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


