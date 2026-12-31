# Uvi-Inspired Upgrades Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement all six approved Uvi-inspired upgrades in Autum: stricter TTS sanitization, mid-segment wake-word recovery, spoken `voice_note` filler for slow tools, pure-NumPy LPC formant lip-sync on `FaceCloud`, a persistent recurring scheduler with safe missed-task handling, and ask-first rolling structured context compaction.

**Architecture:** Keep each new subsystem in a small, self-contained pure-Python/NumPy module (`formants.py`, `scheduler.py`, `compaction.py`) with clean protocol boundaries into `audio.py`, `tools.py`, `runtime.py`, `presence/`, and `app.py`. Preserve all existing event contracts, security invariants (§5.1–§5.3), and offline testability under `QT_QPA_PLATFORM=offscreen`.

**Tech Stack:** Python 3.12+, `asyncio`, `numpy`, `PySide6` (QML `FaceCloud`), `pytest`.

**Spec:** [2026-12-31-uvi-inspired-upgrades-design.md](file:///home/quinton/Projects/Autum/docs/superpowers/specs/2026-12-31-uvi-inspired-upgrades-design.md)

## Global Constraints

- Zero new third-party dependencies (stdlib + existing `numpy` and `PySide6` only).
- 100% local execution; no network requests.
- `scheduler.json` uses atomic temp-file + `os.replace`, `0600` permissions, and refuses secrets via `redact_sensitive()`.
- `speech.output_level` remains backward-compatible (`rms` always present; `open`, `spread`, `round` optional).
- Missed one-shot scheduled tasks NEVER execute `instructions` — only their `title`s are spoken in an overdue summary.
- `voice_note` is stripped before argument validation, `prepare`, approval prompts, audit logs, and tool `execute`.
- Full test suite (`QT_QPA_PLATFORM=offscreen PYTHONPATH=src python3 -m pytest -q`) must pass with 0 failures.

## Review Focus

- **Secret injection via scheduler titles/instructions:** A prompt-injected or accidental password/API key passed to `schedule_task` must be rejected by `redact_sensitive()` before writing to disk. (Pinned in Task 5.)
- **Common-noun false wakes after punctuation/clauses:** `"I love autumn, leaves are falling"` or `"Good advice, sage advice really"` must NOT false-trigger mid-segment wake recovery; `"Yeah anyway, Autum, what time is it?"` MUST trigger. (Pinned in Task 2.)
- **`voice_note` leaking into strict `additionalProperties: false` tools or repeating after execution:** A tool with `additionalProperties: False` and `voice_note=True` must validate cleanly when `voice_note` is supplied, never receive `voice_note` in `execute(args)`, and return `voice_note_spoken` in its model payload when spoken. (Pinned in Task 3.)
- **Silent or ultra-short PCM chunks in formant tracker:** Empty buffers, silence, or chunks shorter than 240 samples at 24 kHz must never produce `NaN`/`Inf` or crash `SpeechPlayer`, and must return zero articulation. (Pinned in Task 4.)
- **Compaction failure or empty summary from local LLM:** If inference fails or returns empty text during end-of-turn compaction, existing `self.history` must remain intact (no data loss) and `pending` must clear cleanly. (Pinned in Task 6.)

---

### Task 1: Stricter TTS Text Sanitization (`speakable()`)

**Files:**
- Modify: `src/autum/text.py:18-21,143-149`
- Test: `tests/test_uvi_voice_ux.py`

**Interfaces:**
- Consumes: existing `speakable(text: str) -> str` in `src/autum/text.py`.
- Produces: upgraded `speakable(text: str) -> str` preserving visible link labels and removing emojis/pictographs, arrows/bullets/symbols, and stray pre-punctuation whitespace.

- [ ] **Step 1: Write failing tests for markdown links, emojis, decorative symbols, and pre-punctuation spacing**

Create `tests/test_uvi_voice_ux.py` with tests:
- `test_speakable_preserves_markdown_link_label_and_strips_url`: `speakable("See [the docs](https://example.com/a) and ![logo](https://x/y.png).") == "See the docs and logo."`
- `test_speakable_strips_emojis_and_decorative_symbols`: `speakable("Done ✅ 🚀 → next • item ★") == "Done next item"`
- `test_speakable_cleans_space_before_punctuation`: `speakable("Hello 🎉 , world !") == "Hello, world!"`
- `test_speakable_preserves_currency_and_unicode_letters`: `speakable("Costs $50 or €40 for café.") == "Costs $50 or €40 for café."`

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python3 -m pytest tests/test_uvi_voice_ux.py -v`  
Expected: FAIL on link brackets, emoji retention, and pre-punctuation space.

- [ ] **Step 3: Update `speakable()` in `src/autum/text.py`**

Add regexes for markdown links/images (`!?\[([^\]]*)\]\([^)]*\)` → `\1`), emoji/pictograph/variation-selector/ZWJ ranges (`\U0001F000-\U0001FAFF`, `\u2600-\u27BF`, `\uFE00-\uFE0F`, `\u200D`, `\u20E3`), decorative symbols (`\u2190-\u21FF`, `•‣⁃∙·©®™▪▫●○`), and space-before-punctuation cleanup (`\s+([,.!?;:…])` → `\1`). Apply link conversion *before* `_URL.sub`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=src python3 -m pytest tests/test_uvi_voice_ux.py tests/test_runtime.py -v`  
Expected: PASS.

---

### Task 2: Mid-Segment Wake-Word Recovery

**Files:**
- Modify: `src/autum/runtime.py:442-503`
- Test: `tests/test_uvi_voice_ux.py`

**Interfaces:**
- Consumes: `Runtime.extract_wake_call(cls, transcript: str, *, aliases: Sequence[str] | None = None) -> tuple[bool, str, bool]`.
- Produces: same signature; now recovers wake calls immediately following sentence/clause/spaced-dash boundaries while discarding preceding room chatter.

- [ ] **Step 1: Write failing tests for mid-segment wake recovery & false-positive guards**

Add tests to `tests/test_uvi_voice_ux.py`:
- `test_wake_call_recovers_after_sentence_boundary`: `extract_wake_call("Yeah that movie was great. Autum, set a timer for 5 minutes.") == (True, "set a timer for 5 minutes.", False)`
- `test_wake_call_recovers_after_clause_and_spaced_dash`: `extract_wake_call("Wait he said - Hey Nova, what time is it?", aliases=["nova"]) == (True, "what time is it?", False)`
- `test_wake_call_recovers_stop_command_mid_segment`: `extract_wake_call("blah blah, Autum stop") == (True, "", True)`
- `test_wake_call_rejects_mid_sentence_mention`: `extract_wake_call("I asked Autum about the weather yesterday") == (False, "I asked Autum about the weather yesterday", False)`
- `test_wake_call_rejects_common_noun_after_comma`: `extract_wake_call("I love the weather, autumn leaves are falling") == (False, "I love the weather, autumn leaves are falling", False)` and `extract_wake_call("Good point, sage advice really", aliases=["sage"]) == (False, "Good point, sage advice really", False)`
- `test_wake_call_accepts_common_noun_command_after_comma`: `extract_wake_call("Hold on, sage what time is it?", aliases=["sage"]) == (True, "what time is it?", False)`

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python3 -m pytest tests/test_uvi_voice_ux.py -k wake_call -v`  
Expected: FAIL on mid-segment recovery cases.

- [ ] **Step 3: Refactor `Runtime.extract_wake_call()` in `src/autum/runtime.py`**

Extract helper `_match_wake_at_start(cls, text: str, alias_list: tuple[str, ...]) -> tuple[bool, str, bool]` holding the existing anchored logic (direct aliases, greeting + alias, common-noun + punctuation/end, common-noun + `_AUTUMN_FOLLOWERS` / aux). In `extract_wake_call()`, try offset `0` first; if unmatched, iterate candidate offsets right after sentence ends (`[.!?…\n]`), clause ends (`[,;:]`), or spaced dashes (` -`, `- `), returning the earliest matched tail (discarding preceding background text). If none match, fall back to the existing pure-stop check on the full transcript.

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=src python3 -m pytest tests/test_uvi_voice_ux.py tests/test_v1_1_features.py tests/test_personas.py -v`  
Expected: PASS.

---

### Task 3: Spoken `voice_note` Filler for Slow Tools

**Files:**
- Modify: `src/autum/tools.py:56-141,405-662`
- Modify: `src/autum/runtime.py:1405-1456`
- Modify: `src/autum/grounding.py:282-310` (`web_search`)
- Modify: `src/autum/perception.py:503-570` (`inspect_image`, `read_document`)
- Modify: `src/autum/diagnostics.py:912-938` (`self_diagnose`)
- Modify: `src/autum/integrations/linux_desktop.py` (`inspect_selected_window`, `run_screen_task`)
- Test: `tests/test_uvi_voice_ux.py`

**Interfaces:**
- Produces:
  - `VOICE_NOTE_PARAM = "voice_note"` in `src/autum/tools.py`
  - `Capability.voice_note: bool = False`
  - `ToolOutcome.voice_note_spoken: str | None = None`
  - `extract_voice_note(args: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]` in `src/autum/tools.py`

- [ ] **Step 1: Write failing tests for `voice_note` schema injection, stripping, speaking, deduplication, and payload reminder**

Add tests to `tests/test_uvi_voice_ux.py`:
- `test_capability_openai_tool_injects_voice_note_only_when_enabled`: `voice_note=True` adds optional `voice_note` string property; `voice_note=False` omits it.
- `test_tool_registry_strips_voice_note_before_validation_and_execute`: tool with `additionalProperties: False` and `voice_note=True` succeeds when called with `{"q": "hi", "voice_note": "Checking now."}`, and `execute` receives only `{"q": "hi"}`.
- `test_tool_outcome_includes_voice_note_spoken_reminder`: `ToolOutcome(..., voice_note_spoken="Let me check.").to_model_payload()` includes `"voice_note_spoken"` instructing not to repeat it.
- `test_runtime_speaks_voice_note_once_when_no_preamble_and_skips_if_preamble_spoken`: run `Runtime` with mock inference emitting a tool call carrying `voice_note`:
  - Case A (no preamble): `SpeechOutput` receives `"Let me check."` before tool finishes, only once even with two tool calls in the same step, and the tool message sent back to inference contains `"voice_note_spoken"`.
  - Case B (preamble already spoken): `voice_note` is NOT spoken again and `"voice_note_spoken"` is omitted.

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python3 -m pytest tests/test_uvi_voice_ux.py -k voice_note -v`  
Expected: FAIL (`voice_note` field / helper missing).

- [ ] **Step 3: Implement `voice_note` support in `tools.py`, `runtime.py`, and enable on slow capabilities**

- In `src/autum/tools.py`:
  - Add `VOICE_NOTE_PARAM = "voice_note"`, `VOICE_NOTE_DESCRIPTION`, and `extract_voice_note(args)` (returns `(cleaned_args, clean_note_or_None)`, caps note at 120 chars).
  - Add `voice_note: bool = False` to `Capability`; in `openai_tool()`, include `VOICE_NOTE_PARAM` in `compact_props` when `self.voice_note` is True.
  - Add `voice_note_spoken: str | None = None` to `ToolOutcome`; in `to_model_payload()`, include `"voice_note_spoken": f"You already said aloud before the tool ran: '{self.voice_note_spoken}'. Do not repeat or rephrase it — continue directly with the answer."` when set.
  - In `ToolRegistry.execute()`, strip `VOICE_NOTE_PARAM` from `call.arguments` before audit logging, schema validation, `precondition`, `prepare`, approval target summary, and `execute`.
- In `src/autum/runtime.py` (`_respond` tool-call loop):
  - Before executing `tool_calls`, track `note_spoken_in_step = False`.
  - For each `tc`, call `clean_args, note = extract_voice_note(tc.arguments)` and pass cleaned `ToolCall(tc.id, tc.name, clean_args)` to `self.tools.execute(...)`.
  - If `note` and not `step_spoke` and not `note_spoken_in_step` and `cap` exists and `cap.voice_note`: enqueue `note` via `self._speak([note], op_id, turn_id)` (non-blocking — do NOT `await drain` before executing the tool so speech overlaps tool latency!), set `note_spoken_in_step = True`, and attach `voice_note_spoken=note` on the returned `ToolOutcome` (via `dataclasses.replace`).
- Set `voice_note=True` on slow capabilities: `web_search` (`grounding.py`), `inspect_image` and `read_document` (`perception.py`), `self_diagnose` (`diagnostics.py`), `inspect_selected_window` and `run_screen_task` (`integrations/linux_desktop.py`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=src python3 -m pytest tests/test_uvi_voice_ux.py tests/test_agent_and_tools.py tests/test_runtime.py -v`  
Expected: PASS.

---

### Task 4: Pure-NumPy LPC Formant Lip-Sync

**Files:**
- Create: `src/autum/formants.py`
- Modify: `src/autum/audio.py:540-711`
- Modify: `src/autum/presence/model.py:45-135`
- Modify: `src/autum/presence/Presence.qml:176-260`
- Modify: `src/autum/presence/cloud_item.py:290-360,965-985`
- Test: `tests/test_formants.py`

**Interfaces:**
- Produces in `src/autum/formants.py`:
  - `@dataclass(frozen=True) class MouthShape: open: float; spread: float; round: float` (each clamped `0.0..1.0`)
  - `class FormantTracker(sample_rate: int = 24_000)` with:
    - `push_pcm16(pcm: bytes) -> MouthShape`
    - `reset() -> None`
- Consumes in `audio.py` -> `model.py` -> `Presence.qml` -> `cloud_item.py`:
  - `speech.output_level` payload: `{"rms": float, "open": float, "spread": float, "round": float}`.
  - `PresenceModel` properties: `mouthOpen`, `mouthSpread`, `mouthRound`.
  - `FaceCloudItem` properties: `mouthOpen`, `mouthSpread`, `mouthRound`.

- [ ] **Step 1: Write failing tests for LPC formant analysis, vowel discrimination, silence/edge cases, and `PresenceModel`/`FaceCloudItem` wiring**

Create `tests/test_formants.py`:
- `test_formant_tracker_silence_and_short_chunks_return_zero`: empty bytes, 10-byte chunk, and 50 ms zero PCM all return `MouthShape(0.0, 0.0, 0.0)` with finite floats.
- `test_formant_tracker_distinguishes_open_aa_from_spread_ee_and_round_oo`: synthesize 24 kHz 16-bit PCM vowel signals using resonant F1/F2 pairs (`a`: 760 Hz + 1380 Hz, `i`: 300 Hz + 2350 Hz, `u`: 360 Hz + 880 Hz) and assert:
  - `/a/` yields higher `open` than `/i/` and `/u/`
  - `/i/` yields higher `spread` than `/u/`
  - `/u/` yields higher `round` than `/i/`
- `test_speech_player_emits_formant_fields_in_output_level`: run `SpeechPlayer` with a fake synth yielding 24 kHz PCM and verify `speech.output_level` carries `rms`, `open`, `spread`, `round` in `[0.0, 1.0]`.
- `test_presence_model_updates_and_resets_mouth_properties`: apply `speech.output_level` with formant values to `PresenceModel`, check `mouthOpen`/`mouthSpread`/`mouthRound`, then apply `speech.playback_finished` and verify all reset to `0.0`.
- `test_face_cloud_item_accepts_mouth_properties_and_renders`: instantiate `FaceCloudItem` offscreen, set `voice=0.6`, `mouthOpen=0.8`, `mouthSpread=0.3`, `mouthRound=0.1`, render into a `QImage`, verify non-empty alpha and no exceptions.

- [ ] **Step 2: Run tests to verify they fail**

Run: `QT_QPA_PLATFORM=offscreen PYTHONPATH=src python3 -m pytest tests/test_formants.py -v`  
Expected: FAIL (`ModuleNotFoundError: No module named 'autum.formants'`).

- [ ] **Step 3: Implement `src/autum/formants.py` and wire through `audio.py`, `model.py`, `Presence.qml`, and `cloud_item.py`**

- `src/autum/formants.py`: Downsample incoming 16-bit mono PCM to 8 kHz (decimate by 3 with simple box-average anti-aliasing when `sample_rate == 24000`, or linear interp for other rates). Run Uvi's 240-sample Hann-windowed pre-emphasis (`x[n] - 0.94 * x[n-1]`), autocorrelation lag `0..10`, Levinson–Durbin reflection recursion clamped to `[-0.98, 0.98]`, 65-bin LPC spectral envelope (`180 + 45*i` Hz), F1 peak in `[225, 935]` Hz, F2 peak in `[max(720, F1+170), 2950]` Hz, Gaussian log-frequency distance to the 5 vowel anchors `(a, i, u, e, o)`, scaled by RMS gain. Map `(a, i, u, e, o)` weights to `MouthShape`:
  - `open = clip(1.0*a + 0.72*o + 0.45*e + 0.25*u + 0.20*i, 0, 1)`
  - `spread = clip(1.0*i + 0.75*e, 0, 1)`
  - `round = clip(1.0*u + 0.65*o, 0, 1)`
- `src/autum/audio.py`: Hold `self._formants = FormantTracker(SPEECH_RATE)` on `SpeechPlayer`, reset in `_reset()`, analyze `pcm` in `_write()`, pass `MouthShape` to `_level()` and emit `{"rms": round(level, 4), "open": round(shape.open, 3), "spread": round(shape.spread, 3), "round": round(shape.round, 3)}`.
- `src/autum/presence/model.py`: Add `_mouth_open`, `_mouth_spread`, `_mouth_round` properties with `levelChanged` notify, updated from `speech.output_level` and cleared to `0.0` alongside `_set_level(0.0)`.
- `src/autum/presence/Presence.qml`: Add smoothed `mouthOpen`, `mouthSpread`, `mouthRound` properties bound to `presence.mouthOpen/Spread/Round` and pass them to `FaceCloud`.
- `src/autum/presence/cloud_item.py`: Add `mouthOpen`, `mouthSpread`, `mouthRound` float properties (default `0.0`). In `_render_frame()`, when `voice > 0.005` or `mouth_open > 0.005`:
  - Effective jaw opening `jaw_open = max(mouth_open, voice * 0.55)` drives vertical drop `fy0 += jw * (0.075 * jaw_open)`.
  - Horizontal width modulation around mouth center: `fx0 += fx0 * jw * (0.14 * mouth_spread - 0.16 * mouth_round)`.
  - Forward lip rounding/retraction: `fz0 += jw * (0.028 * mouth_round - 0.022 * jaw_open)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `QT_QPA_PLATFORM=offscreen PYTHONPATH=src python3 -m pytest tests/test_formants.py tests/test_audio.py tests/test_personas.py -v`  
Expected: PASS.

---

### Task 5: Persistent Recurring Scheduler with Safe Missed-Task Handling

**Files:**
- Create: `src/autum/scheduler.py`
- Modify: `src/autum/runtime.py` (add `submit_scheduled_task` + pending scheduled task queue drained on rest)
- Modify: `src/autum/app.py` (wire `SchedulerEngine` into registry, startup overdue reconciliation, and shutdown)
- Test: `tests/test_scheduler.py`

**Interfaces:**
- Produces in `src/autum/scheduler.py`:
  - `RecurringSpec(unit: Literal["minute","hour","day","week","month"], interval: int, anchor_ts: float)`
  - `ScheduledTask(id: str, title: str, instructions: str, kind: Literal["once","recurring"], due_ts: float | None, recurring: RecurringSpec | None, next_run_ts: float, created_ts: float, delivered: bool = False, missed: bool = False, last_run_ts: float | None = None)`
  - `compute_next_run(task: ScheduledTask, after_ts: float) -> float`
  - `class SchedulerStore(path: Path)` — atomic `0600` JSON persistence + secret check (`redact_sensitive`), `load()`, `save()`, `add()`, `list_tasks()`, `get()`, `remove()`
  - `class SchedulerEngine(store: SchedulerStore, *, on_live_reminder: Callable[[ScheduledTask], None], on_live_task: Callable[[ScheduledTask], None], on_overdue_summary: Callable[[list[str]], None])` with `start()`, `stop()`, `reconcile_startup(now_ts: float | None = None) -> list[str]`, `schedule_once(...)`, `schedule_recurring(...)`, `cancel(identifier: str)`
  - `register_scheduler_capabilities(registry: ToolRegistry, engine: SchedulerEngine) -> None` registering `schedule_task`, `list_scheduled_tasks`, `cancel_scheduled_task`.
- Produces in `src/autum/runtime.py`:
  - `Runtime.submit_scheduled_task(self, title: str, instructions: str) -> None`

- [ ] **Step 1: Write failing tests for calendar recurrence, persistence, secret rejection, overdue safety, live execution, and capabilities**

Create `tests/test_scheduler.py`:
- `test_scheduler_store_persists_0600_and_rejects_secrets`: saves tasks atomically, reloads cleanly across instances, verifies `0o600` mode, and raises `ValueError` if `title` or `instructions` contains a token/password.
- `test_compute_next_run_calendar_and_month_clamp`: tests `minute`, `hour`, `day`, `week`, and `month` (Jan 31 → Feb 28/29 → Mar 31 clamp without skipping February).
- `test_startup_reconcile_never_executes_missed_once_instructions`: create a persisted overdue `once` task with `instructions="delete everything"` and an overdue `recurring` task. Start `SchedulerEngine`:
  - `on_live_task` is NOT called.
  - `on_overdue_summary` receives `[title]` only (no instructions).
  - The `once` task is persisted with `delivered=True, missed=True`.
  - The `recurring` task silently advances `next_run_ts > now` without firing or announcing.
- `test_live_reminder_vs_live_instruction_task`: schedule a 0.05 s reminder (no instructions) and a 0.05 s task (with instructions); verify `on_live_reminder` and `on_live_task` fire respectively.
- `test_scheduler_capabilities_crud`: execute `schedule_task`, `list_scheduled_tasks`, and `cancel_scheduled_task` through `ToolRegistry` and verify `verified=True`.
- `test_runtime_submit_scheduled_task_queues_when_busy_and_runs_when_idle`: verify `Runtime.submit_scheduled_task` waits while another turn is active, runs once idle, and still enforces `ApprovalGate` on irreversible tool calls.

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python3 -m pytest tests/test_scheduler.py -v`  
Expected: FAIL (`ModuleNotFoundError: No module named 'autum.scheduler'`).

- [ ] **Step 3: Implement `src/autum/scheduler.py`, `Runtime.submit_scheduled_task`, and `app.py` wiring**

- Implement `src/autum/scheduler.py` with:
  - `0600` atomic temp-file + `os.replace` writes, secret rejection via `redact_sensitive`, max 128 tasks.
  - Local calendar arithmetic for `day`/`week`/`month` (preserving local wall-clock hour/minute and clamping month days safely).
  - Long-delay safe `asyncio.sleep` chunking (`MAX_SLEEP_S = 86_400`) inside per-task asyncio runner tasks, cleanly cancelled in `stop()`.
  - `reconcile_startup()`: collects overdue `once` tasks (`not delivered and next_run_ts <= now`), marks `delivered=True, missed=True`, invokes `on_overdue_summary(titles)` once if non-empty; advances overdue `recurring` tasks to strictly future `next_run_ts`.
  - Capabilities:
    - `schedule_task` (`REVERSIBLE`, `cancellable=False`): supports `once` (via `delay_seconds` or `run_at` ISO timestamp) and `recurring` (`unit`, `interval`, optional `hour`/`minute`/`weekday`/`day`), plus `title` and optional `instructions`.
    - `list_scheduled_tasks` (`READ_ONLY`, `voice_note=True`): returns active and missed tasks.
    - `cancel_scheduled_task` (`REVERSIBLE`): cancels by ID or title.
- In `src/autum/runtime.py`:
  - Add `self._pending_scheduled: deque[tuple[str, str]] = deque(maxlen=16)` and `submit_scheduled_task(title, instructions)` which starts immediately when idle/listening (emitting a scheduled directive `"Scheduled task '{title}' is due now. Carry out these instructions: {instructions}"`) or queues and drains in `_drain_pending_announcements()`.
- In `src/autum/app.py`:
  - Create `SchedulerEngine(SchedulerStore(data_dir / "scheduler.json"), ...)` alongside `timers`, register capabilities, call `scheduler.start()` after `runtime` is ready, and `scheduler.stop()` in `finally`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=src python3 -m pytest tests/test_scheduler.py tests/test_startup_shutdown.py tests/test_app.py -v`  
Expected: PASS.

---

### Task 6: Ask-First Rolling Structured Context Compaction

**Files:**
- Create: `src/autum/compaction.py`
- Modify: `src/autum/runtime.py` (compaction state, suggestion note injection, deferred end-of-turn compaction, `request_compaction()`)
- Modify: `src/autum/app.py` (register `compact_conversation` capability)
- Test: `tests/test_compaction.py`

**Interfaces:**
- Produces in `src/autum/compaction.py`:
  - `COMPACTION_SUGGESTION_NOTE: str`
  - `estimate_context_chars(messages: Sequence[Mapping[str, Any]], summary: str | None = None) -> int`
  - `render_transcript(messages: Sequence[Mapping[str, Any]], per_message_cap: int = 2000) -> str`
  - `build_compaction_instruction(prev_summary: str | None = None) -> str`
  - `class CompactionState` (`summary: str | None`, `pending: bool`, `cooldown: int`, `rearm_turns: int = 6`, `threshold_ratio: float = 0.75`) with `should_suggest(used_chars: int, max_chars: int) -> bool`, `mark_suggested()`, `tick_turn()`, `request()`, `consume_request() -> bool`, `apply_summary(text: str)`.
  - `register_compaction_capability(registry: ToolRegistry, request_compaction: Callable[[], dict[str, Any]]) -> None` registering `compact_conversation` (`READ_ONLY`).

- [ ] **Step 1: Write failing tests for transcript rendering, ask-first suggestion cooldown, deferred end-of-turn rolling compaction, and failure safety**

Create `tests/test_compaction.py`:
- `test_render_transcript_caps_blobs_and_skips_system`: verifies user/assistant/tool_digest formatting, 2000-char cap, and skipping system entries.
- `test_build_compaction_instruction_includes_sections_and_prev_summary`: verifies all 5 section headers (`## Context`, `## About the user`, `## Decisions & actions`, `## Open items`, `## Recent thread`) and previous summary folding.
- `test_runtime_injects_compaction_suggestion_once_then_cools_down`: fill `runtime.history` past 75% of `max_context_chars`; verify the first turn's system prompt includes `COMPACTION_SUGGESTION_NOTE` and the immediately following turn does NOT (until `rearm_turns` elapse).
- `test_runtime_executes_deferred_rolling_compaction_at_end_of_turn`: register `compact_conversation`, have mock LLM call it; verify tool succeeds immediately (`scheduled=True`), turn finishes speaking normally, THEN end-of-turn compaction calls inference with the transcript, stores the returned summary, clears compacted history, and injects that summary into the next turn's context (and folds it into a second rolling compaction).
- `test_runtime_compaction_failure_preserves_history`: if compaction inference raises or returns empty string, `runtime.history` is preserved untouched and `pending` is cleared.

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python3 -m pytest tests/test_compaction.py -v`  
Expected: FAIL (`ModuleNotFoundError: No module named 'autum.compaction'`).

- [ ] **Step 3: Implement `src/autum/compaction.py`, wire into `runtime.py` and `app.py`**

- Implement `src/autum/compaction.py` matching the interfaces above.
- In `src/autum/runtime.py`:
  - Add `self.compaction = CompactionState()` and `request_compaction() -> dict[str, Any]` (`self.compaction.request()`, returns `{"scheduled": True, "turns_to_compact": len(self.history)}`).
  - In `_respond()`:
    - Include `self.compaction.summary` (if present) as a clearly labeled system section (`"Compacted earlier conversation summary:\n..."`) before `selected_hist`.
    - Before calling inference, check `self.compaction.should_suggest(used_chars, hist_budget)`; if True (and `compact_conversation` tool is registered), append `COMPACTION_SUGGESTION_NOTE` to that turn's system prompt and call `self.compaction.mark_suggested()`; else call `self.compaction.tick_turn()`.
    - At end of `_respond()` (after appending assistant entry and releasing `_op`), if `self.compaction.consume_request()` is True, run `await self._run_compaction()` which renders `list(self.history)`, streams `build_compaction_instruction(self.compaction.summary)` via `self.inference.stream(...)` (tools disabled), and on non-empty result calls `self.compaction.apply_summary(summary)` and clears `self.history`. On error or empty output, log warning and keep `self.history` intact.
- In `src/autum/app.py`:
  - Call `register_compaction_capability(registry, lambda: runtime_ref[0].request_compaction() if runtime_ref else {"scheduled": False, "turns_to_compact": 0})`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=src python3 -m pytest tests/test_compaction.py tests/test_runtime.py -v`  
Expected: PASS.

---

### Task 7: Final Full-Suite Verification

**Files:**
- Verify all modified and created files.

- [ ] **Step 1: Run complete Autum test suite**

Run: `QT_QPA_PLATFORM=offscreen PYTHONPATH=src python3 -m pytest -q`  
Expected: 100% pass, 0 failures, 0 unexpected warnings.

- [ ] **Step 2: Review `git status` and `git diff --stat`**

Run: `git status -s && git diff --stat`  
Expected: Clean diff limited strictly to the 6 planned features, specs/plans, and tests.
