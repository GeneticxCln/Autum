"""User-controlled persistent memory package (WP8 / M9).

Organized into:
- `autum.memory.store`: `MemoryStore`, `HistoryEvent`, `MemoryEntry`, transactions, locking & crash recovery.
- `autum.memory.consolidation`: extraction quality filter, canonicalization, deduplication & history transitions.
- `autum.memory.tools`: `register_memory_capabilities` (`remember_fact`, `recall_memories`, `forget_memory`).

All public APIs are re-exported here for full backward compatibility.
"""

from __future__ import annotations

from autum.memory.consolidation import (
    CANONICAL_KEY_ALIASES,
    CONSOLIDATION_SYSTEM_PROMPT,
    _content_tokens,
    _is_reason_key,
    _is_semantic_duplicate,
    _tokens_grounded_in,
    apply_consolidation_ops,
    build_consolidation_prompt,
    canonicalize_memory_key,
    consolidate_extracted_facts,
    filter_extracted_facts,
    parse_extracted_facts,
    should_consolidate_turn,
)
from autum.memory.store import (
    MAX_MEMORIES,
    PINNED_CATEGORIES,
    HistoryEvent,
    MemoryEntry,
    MemoryStore,
    _PATH_LOCKS,
    _PATH_LOCKS_GUARD,
    _PathLockState,
    _check_not_secret,
    _compact_history_events,
    _format_history_events,
    _lock_state_for_path,
    _merge_history_trail,
    _parse_history_trail,
    _trigram_dice,
    _trigrams,
)
from autum.memory.tools import register_memory_capabilities

__all__ = [
    "CANONICAL_KEY_ALIASES",
    "CONSOLIDATION_SYSTEM_PROMPT",
    "HistoryEvent",
    "MAX_MEMORIES",
    "MemoryEntry",
    "MemoryStore",
    "PINNED_CATEGORIES",
    "apply_consolidation_ops",
    "build_consolidation_prompt",
    "canonicalize_memory_key",
    "consolidate_extracted_facts",
    "filter_extracted_facts",
    "parse_extracted_facts",
    "register_memory_capabilities",
    "should_consolidate_turn",
]
