"""Memory consolidation intelligence: extraction, quality filtering, canonicalization, deduplication & transitions."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from autum.events import Provenance
from autum.memory.store import (
    MemoryEntry,
    MemoryStore,
    _STOPWORDS,
    _WORD_RE,
    _check_not_secret,
    _trigram_dice,
)

log = logging.getLogger("autum.memory")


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
    allow_narrowing: bool = False,
) -> bool:
    """Scope- and role-aware semantic deduplication:
    - `current` facts only dedup against active non-history facts so switching back to a previously used
      desktop ("I switched back to Kinetic WE") is NEVER blocked by `previous_window_manager` (`history`).
    - Causal reason keys (`*_reason`, `*_rationale`, `why_*`) never dedup against non-reason state/history keys.
    - Same-slot refinements that add genuinely new specific tokens (e.g. "Noctalia Shell" -> "Noctalia Shell (git build)")
      are allowed through instead of being dropped as duplicates.
    - Same-slot narrowing updates (e.g. "Arch Linux with Zen Kernel" -> "Arch Linux") are allowed when
      `allow_narrowing=True` (explicit switch/correction cue in `current` scope), while casual repeats
      keep existing richer detail intact."""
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
        new_specific = val_specific - m_specific
        removed_specific = m_specific - val_specific
        if same_slot and (new_specific or (allow_narrowing and not want_history and removed_specific)):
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
        allow_narrowing = bool(_SWITCH_CUE_RE.search(u) or _CORRECTION_CUE_RE.search(u))
        if (scope, norm_v) in seen_vals or _is_semantic_duplicate(
            key, val, existing_memories, temporal_scope=scope, allow_narrowing=allow_narrowing
        ):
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
                    is_hist_entry = existing.category == "history" or existing.key.lower().startswith("previous_")
                    store.delete(existing.id)
                    if not is_hist_entry:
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
                alias_ids_to_delete: list[str] = []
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
                            alias_ids_to_delete.append(existing.id)
                key = canon
                if not already_same:
                    store.remember(
                        key,
                        val,
                        category=cat,
                        provenance=Provenance.USER,
                        replace_ids=alias_ids_to_delete,
                    )
                    applied.append(f"upsert:{key}")
                else:
                    for aid in alias_ids_to_delete:
                        try:
                            store.delete(aid)
                        except LookupError:
                            pass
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


def consolidate_extracted_facts(
    store: MemoryStore,
    candidates: list[dict[str, Any]],
    *,
    user_text: str,
    assistant_text: str = "",
    min_confidence: float = 0.80,
) -> list[str]:
    """Atomically refresh a fresh snapshot, filter extracted facts against it, and apply
    consolidation operations inside a single serialized transaction boundary.

    Nested `store.transaction()` inside `apply_consolidation_ops()` reuses the outer
    per-path lock state without acquiring a second `flock` descriptor.
    """
    if not candidates:
        return []
    with store.transaction() as fresh_memories:
        accepted = filter_extracted_facts(
            candidates,
            user_text=user_text,
            assistant_text=assistant_text,
            existing_memories=fresh_memories,
            min_confidence=min_confidence,
        )
        return apply_consolidation_ops(store, accepted)



