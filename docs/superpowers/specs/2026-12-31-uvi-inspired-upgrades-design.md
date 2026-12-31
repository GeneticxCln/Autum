# Uvi-Inspired Upgrades Design Spec

**Date:** 2026-12-31  
**Status:** Approved by user  
**Target:** Autum (`v1.7.0+`)

## Intent & Goals

Adopt six high-value, 100% local improvements identified during an audit of `uviapp/uvi` (`v1.2.1`, MIT license) without compromising Autum's lean Python/Qt stack, Wayland/X11 desktop control, strict privacy model, or security invariants (§5.1 observed-content isolation, §5.2 immutable permission/approval floors, §5.3 secret exclusion).

### Six Deliverables

1. **Stricter TTS text sanitization** (`src/autum/text.py`): Convert markdown links/images (`[label](url)` → `label`) before stripping URLs, strip Unicode emojis/pictographs/variation-selectors/ZWJ and non-spoken symbols (`✓`, `→`, `•`, `★`), and remove spaces before punctuation.
2. **Mid-segment wake-word recovery** (`src/autum/runtime.py`): Preserve existing start-of-utterance matching and common-noun follower guards (`_AUTUMN_FOLLOWERS`), and when start-of-utterance fails, scan positions immediately after sentence, clause, or spaced-dash boundaries — discarding preceding room/TV bleed while still ignoring mid-sentence third-person mentions.
3. **Spoken `voice_note` filler for slow tools** (`src/autum/tools.py`, `src/autum/runtime.py`, slow capabilities): Opt-in `voice_note: bool = False` on `Capability`. When enabled, injects an optional `voice_note` string argument into the tool's OpenAI schema, strips it before validation/approval/execution, speaks it once per agent step if the LLM has not already emitted spoken preamble text (without blocking execution on playback drain unless approval follows), and attaches a `voice_note_spoken` reminder to the tool result payload so local LLMs do not repeat themselves.
4. **Pure-NumPy LPC formant lip-sync** (`src/autum/formants.py`, `src/autum/audio.py`, `src/autum/presence/model.py`, `Presence.qml`, `cloud_item.py`): Zero-ML LPC-10 Levinson–Durbin formant tracker mapping F1/F2 vowel energy to normalized `open`, `spread`, and `round` mouth articulation parameters emitted alongside `rms` in `speech.output_level` and rendered on `FaceCloud`'s existing `jaw_w` mask (no `.npz` regeneration required).
5. **Persistent recurring scheduler with safe missed-task handling** (`src/autum/scheduler.py`, `src/autum/runtime.py`, `src/autum/app.py`): Persist one-shot and recurring (`minute`/`hour`/`day`/`week`/`month`, anchor-based local calendar arithmetic) tasks in `0600` atomic JSON (`<data_dir>/scheduler.json`). Live reminders without `instructions` speak via `runtime.announce()`; live tasks with `instructions` run through the runtime with existing permission/approval gates. Overdue one-shot tasks **never** auto-execute `instructions` on startup — they mark `delivered=True, missed=True` and announce only their `title`s in a single overdue summary. Overdue recurring tasks silently advance to the next future slot.
6. **Ask-first rolling structured context compaction** (`src/autum/compaction.py`, `src/autum/runtime.py`, `src/autum/app.py`): When conversation history crosses 75% of `max_context_chars`, inject a one-turn non-intrusive system note prompting the assistant to offer compaction (with a configurable re-arm cooldown). Expose a `compact_conversation` capability (`READ_ONLY`) that schedules deferred end-of-turn compaction via the local inference backend into structured sections (`## Context`, `## About the user`, `## Decisions & actions`, `## Open items`, `## Recent thread`), folding any prior summary in rolling fashion. Existing `_trim_history()` remains as a hard overflow safety backstop.

## Approaches Considered & Decisions

- **Scheduler (#5):**
  - *Picked:* Spoken reminders + optional live-only executable `instructions` (guarded by existing `ApprovalGate` & `PermissionLevel` checks; missed one-shot tasks speak titles only).
  - *Rejected:* Spoken reminders only (too limited for recurring morning briefings or desktop checks).
- **Context Compaction (#3):**
  - *Picked:* Ask-first suggestion note + explicit `compact_conversation` tool (never silently summarizes behind the user's back; user agrees or asks explicitly, compaction runs cleanly at end-of-turn).
  - *Rejected:* Silent automatic end-of-turn compaction (less transparent to the user).
- **Lip-Sync (#4):**
  - *Picked:* Pure-NumPy LPC-10 formant math + `jaw_w` horizontal/vertical/Z modulation (zero new dependencies, zero VRAM, works on all 5 existing `.npz` face meshes).
  - *Rejected:* Neural audio-to-blendshape ONNX model (adds model downloads and CPU/VRAM overhead).

## Global Constraints

- Python `>=3.12`, zero new third-party runtime dependencies (use stdlib + existing `numpy`, `PySide6`).
- 100% local execution; no network calls or telemetry.
- All persisted files (`scheduler.json`) use atomic write + `0600` file permissions and reject secrets via `redact_sensitive()`.
- All existing tests (`QT_QPA_PLATFORM=offscreen PYTHONPATH=src python3 -m pytest -q`) must remain green.
- Backward-compatible event schemas (`speech.output_level` keeps `rms`; `open`/`spread`/`round` are optional floats).

## Non-Goals

- Full-body VRM avatars, OpenANI-1 ONNX gestures, X11 window seating, MCP client, or local HTTP server.
- Changing Autum's persistent 3-tier `MemoryStore` format or regenerating `.npz` point clouds.
