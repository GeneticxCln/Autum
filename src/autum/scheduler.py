"""Persistent one-shot and recurring task scheduler with safe missed-task handling.

Inspired by Uvi's scheduler design (`src/main/scheduler/index.ts`):
- Persists tasks atomically to `<data_dir>/scheduler.json` with `0600` permissions.
- Refuses to store secrets/passwords/tokens in titles or instructions (§5.3).
- Live reminders (empty `instructions`) speak via `on_live_reminder`.
- Live tasks with `instructions` execute through `on_live_task` (which routes
  through Autum's normal permission/approval gates).
- Overdue one-shot tasks missed while Autum was closed NEVER auto-execute their
  `instructions`: they are marked `delivered=True, missed=True` and only their
  `title`s are spoken in a single startup overdue summary.
- Overdue recurring tasks silently advance to the next future slot without spam.
"""

from __future__ import annotations

import asyncio
import calendar
import datetime as dt
import json
import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from autum.events import new_id
from autum.logging import redact_sensitive
from autum.tools import Capability, PermissionLevel, ToolRegistry

log = logging.getLogger("autum.scheduler")

RecurringUnit = Literal["minute", "hour", "day", "week", "month"]
TaskKind = Literal["once", "recurring"]

MAX_TASKS = 128
MAX_TITLE_LEN = 120
MAX_INSTRUCTIONS_LEN = 800
MAX_SLEEP_S = 86_400.0  # Cap individual asyncio.sleep chunks to 24h for robustness


@dataclass(frozen=True)
class RecurringSpec:
    unit: RecurringUnit
    interval: int
    anchor_ts: float
    anchor_day: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "unit": self.unit,
            "interval": int(self.interval),
            "anchor_ts": float(self.anchor_ts),
        }
        if self.anchor_day is not None:
            out["anchor_day"] = int(self.anchor_day)
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RecurringSpec:
        unit = str(raw.get("unit") or "day")
        if unit not in ("minute", "hour", "day", "week", "month"):
            raise ValueError(f"invalid recurring unit: {unit!r}")
        interval = max(1, int(raw.get("interval", 1)))
        anchor_ts = float(raw["anchor_ts"])
        if not math.isfinite(anchor_ts):
            raise ValueError("anchor_ts must be finite")
        raw_day = raw.get("anchor_day")
        anchor_day = max(1, min(31, int(raw_day))) if raw_day is not None else None
        return cls(unit=unit, interval=interval, anchor_ts=anchor_ts, anchor_day=anchor_day)  # type: ignore[arg-type]


@dataclass
class ScheduledTask:
    id: str
    title: str
    instructions: str
    kind: TaskKind
    due_ts: float | None
    recurring: RecurringSpec | None
    next_run_ts: float
    created_ts: float
    delivered: bool = False
    missed: bool = False
    last_run_ts: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "instructions": self.instructions,
            "kind": self.kind,
            "due_ts": self.due_ts,
            "recurring": self.recurring.to_dict() if self.recurring is not None else None,
            "next_run_ts": self.next_run_ts,
            "created_ts": self.created_ts,
            "delivered": self.delivered,
            "missed": self.missed,
            "last_run_ts": self.last_run_ts,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ScheduledTask:
        kind = str(raw.get("kind") or "once")
        if kind not in ("once", "recurring"):
            raise ValueError(f"invalid task kind: {kind!r}")
        rec_raw = raw.get("recurring")
        rec = RecurringSpec.from_dict(rec_raw) if isinstance(rec_raw, dict) else None
        due_ts = float(raw["due_ts"]) if raw.get("due_ts") is not None else None
        next_run_ts = float(raw["next_run_ts"])
        created_ts = float(raw.get("created_ts") or time.time())
        last_run_ts = float(raw["last_run_ts"]) if raw.get("last_run_ts") is not None else None
        for name, val in (("due_ts", due_ts), ("next_run_ts", next_run_ts), ("created_ts", created_ts), ("last_run_ts", last_run_ts)):
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{name} must be finite")
        return cls(
            id=str(raw["id"]),
            title=str(raw["title"]),
            instructions=str(raw.get("instructions") or ""),
            kind=kind,  # type: ignore[arg-type]
            due_ts=due_ts,
            recurring=rec,
            next_run_ts=next_run_ts,
            created_ts=created_ts,
            delivered=bool(raw.get("delivered", False)),
            missed=bool(raw.get("missed", False)),
            last_run_ts=last_run_ts,
        )


def _check_not_secret(title: str, instructions: str) -> None:
    if redact_sensitive(title) != title or redact_sensitive(instructions) != instructions:
        raise ValueError("refusing to store passwords, keys, or tokens in scheduled tasks (plan §5.3)")


def _local_wall_datetime(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> dt.datetime:
    """Build a DST-aware local datetime preserving exact local wall-clock hour/minute."""
    return dt.datetime(year, month, day, hour, minute, second).astimezone()


def _add_months_local(base: dt.datetime, months: int, target_day: int) -> dt.datetime:
    total = (base.year * 12 + (base.month - 1)) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    last_day = calendar.monthrange(year, month)[1]
    day = min(target_day, last_day)
    return _local_wall_datetime(year, month, day, base.hour, base.minute, base.second)


def compute_next_run(task: ScheduledTask, after_ts: float) -> float:
    """Return the next scheduled run timestamp strictly after `after_ts`."""
    if task.kind == "once" or task.recurring is None:
        return task.due_ts if task.due_ts is not None else task.next_run_ts

    spec = task.recurring
    interval = max(1, int(spec.interval))
    if spec.anchor_ts > after_ts:
        return spec.anchor_ts

    if spec.unit in ("minute", "hour"):
        period = interval * (3600.0 if spec.unit == "hour" else 60.0)
        steps = int((after_ts - spec.anchor_ts) // period) + 1
        return spec.anchor_ts + steps * period

    anchor_dt = dt.datetime.fromtimestamp(spec.anchor_ts).astimezone()
    after_dt = dt.datetime.fromtimestamp(after_ts).astimezone()

    if spec.unit == "day":
        delta_days = max(0, (after_dt.date() - anchor_dt.date()).days)
        steps = max(0, delta_days // interval)
        target_date = anchor_dt.date() + dt.timedelta(days=steps * interval)
        cand = _local_wall_datetime(
            target_date.year, target_date.month, target_date.day,
            anchor_dt.hour, anchor_dt.minute, anchor_dt.second,
        )
        while cand.timestamp() <= after_ts:
            steps += 1
            target_date = anchor_dt.date() + dt.timedelta(days=steps * interval)
            cand = _local_wall_datetime(
                target_date.year, target_date.month, target_date.day,
                anchor_dt.hour, anchor_dt.minute, anchor_dt.second,
            )
        return cand.timestamp()

    if spec.unit == "week":
        period_days = 7 * interval
        delta_days = max(0, (after_dt.date() - anchor_dt.date()).days)
        steps = max(0, delta_days // period_days)
        target_date = anchor_dt.date() + dt.timedelta(days=steps * period_days)
        cand = _local_wall_datetime(
            target_date.year, target_date.month, target_date.day,
            anchor_dt.hour, anchor_dt.minute, anchor_dt.second,
        )
        while cand.timestamp() <= after_ts:
            steps += 1
            target_date = anchor_dt.date() + dt.timedelta(days=steps * period_days)
            cand = _local_wall_datetime(
                target_date.year, target_date.month, target_date.day,
                anchor_dt.hour, anchor_dt.minute, anchor_dt.second,
            )
        return cand.timestamp()

    # month — preserve local wall-clock time & clamp target day to each month's length
    target_day = spec.anchor_day if spec.anchor_day is not None else anchor_dt.day
    months_diff = (after_dt.year - anchor_dt.year) * 12 + (after_dt.month - anchor_dt.month)
    steps = max(0, months_diff // interval)
    cand = _add_months_local(anchor_dt, steps * interval, target_day)
    while cand.timestamp() <= after_ts:
        steps += 1
        cand = _add_months_local(anchor_dt, steps * interval, target_day)
    return cand.timestamp()


def build_recurring_anchor(
    unit: RecurringUnit,
    interval: int,
    *,
    now_ts: float | None = None,
    minute: int | None = None,
    hour: int | None = None,
    weekday: int | None = None,
    day: int | None = None,
) -> float:
    """Compute the initial local anchor timestamp for a recurring task."""
    now = dt.datetime.fromtimestamp(time.time() if now_ts is None else now_ts).astimezone()
    if unit == "minute":
        if hour is not None and minute is not None:
            return now.replace(hour=hour, minute=minute, second=0, microsecond=0).timestamp()
        return now.timestamp() + max(1, interval) * 60.0

    if unit == "hour":
        m = now.minute if minute is None else minute
        if hour is not None:
            return now.replace(hour=hour, minute=m, second=0, microsecond=0).timestamp()
        cand = now.replace(minute=m, second=0, microsecond=0)
        if cand <= now:
            cand += dt.timedelta(hours=1)
        return cand.timestamp()

    h = now.hour if hour is None else hour
    m = now.minute if minute is None else minute
    if unit == "day":
        cand = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if cand <= now:
            cand += dt.timedelta(days=1)
        return cand.timestamp()

    if unit == "week":
        wd = now.weekday() if weekday is None else (weekday % 7)
        delta = (wd - now.weekday()) % 7
        cand = (now + dt.timedelta(days=delta)).replace(hour=h, minute=m, second=0, microsecond=0)
        if cand <= now:
            cand += dt.timedelta(days=7)
        return cand.timestamp()

    # month
    target_day = now.day if day is None else max(1, min(31, day))
    clamped = min(target_day, calendar.monthrange(now.year, now.month)[1])
    cand = now.replace(day=clamped, hour=h, minute=m, second=0, microsecond=0)
    if cand <= now:
        cand = _add_months_local(cand, 1, target_day)
    return cand.timestamp()


class SchedulerStore:
    """Thread-safe atomic `0600` JSON store for persisted scheduled tasks."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self._lock = threading.RLock()
        self._tasks: list[ScheduledTask] = []
        self.load()

    def load(self) -> list[ScheduledTask]:
        with self._lock:
            if not self.path.is_file():
                self._tasks = []
                return []
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("failed reading scheduler store at %s; starting empty", self.path)
                self._tasks = []
                return []
            items = raw.get("tasks") if isinstance(raw, dict) else None
            loaded: list[ScheduledTask] = []
            if isinstance(items, list):
                for entry in items:
                    if not isinstance(entry, dict):
                        continue
                    try:
                        loaded.append(ScheduledTask.from_dict(entry))
                    except (KeyError, ValueError, TypeError):
                        continue
            self._tasks = loaded[:MAX_TASKS]
            return list(self._tasks)

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            payload = json.dumps({"tasks": [t.to_dict() for t in self._tasks]}, indent=2, allow_nan=False) + "\n"
            fd, tmp_name = tempfile.mkstemp(prefix=".scheduler.", suffix=".tmp", dir=str(self.path.parent))
            tmp = Path(tmp_name)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                os.replace(tmp, self.path)
                os.chmod(self.path, 0o600)
            finally:
                tmp.unlink(missing_ok=True)

    def add(self, task: ScheduledTask) -> ScheduledTask:
        _check_not_secret(task.title, task.instructions)
        with self._lock:
            if len(self._tasks) >= MAX_TASKS:
                raise ValueError(f"maximum of {MAX_TASKS} scheduled tasks reached")
            self._tasks.append(task)
            self.save()
            return task

    def list_tasks(self) -> list[ScheduledTask]:
        with self._lock:
            return list(self._tasks)

    def get(self, task_id: str) -> ScheduledTask | None:
        with self._lock:
            for t in self._tasks:
                if t.id == task_id:
                    return t
            return None

    def find(self, identifier: str) -> ScheduledTask | None:
        needle = identifier.strip().lower()
        with self._lock:
            for t in self._tasks:
                if t.id == identifier.strip():
                    return t
            for t in self._tasks:
                if t.title.lower() == needle:
                    return t
            return None

    def remove(self, identifier: str) -> ScheduledTask | None:
        with self._lock:
            target = self.find(identifier)
            if target is None:
                return None
            self._tasks = [t for t in self._tasks if t.id != target.id]
            self.save()
            return target

    def reconcile_overdue(self, now: float) -> list[str]:
        """Atomically reconcile overdue tasks under the store lock."""
        with self._lock:
            missed_titles: list[str] = []
            changed = False
            for task in self._tasks:
                if task.kind == "once":
                    if not task.delivered and task.next_run_ts <= now:
                        task.delivered = True
                        task.missed = True
                        missed_titles.append(task.title)
                        changed = True
                elif task.kind == "recurring":
                    if task.next_run_ts <= now:
                        task.next_run_ts = compute_next_run(task, now)
                        changed = True
            if changed:
                self.save()
            return missed_titles

    def mark_fired(self, task_id: str, now: float) -> tuple[ScheduledTask | None, bool]:
        """Atomically mark a fired task as delivered or advance recurring `next_run_ts`.

        Returns `(task_snapshot_or_None, should_rearm)`.
        """
        with self._lock:
            task = self.get(task_id)
            if task is None:
                return None, False
            task.last_run_ts = now
            rearm = False
            if task.kind == "once":
                task.delivered = True
            else:
                task.next_run_ts = compute_next_run(task, now)
                rearm = True
            self.save()
            return task, rearm


class SchedulerEngine:
    """Asyncio timer engine backed by `SchedulerStore`."""

    def __init__(
        self,
        store: SchedulerStore,
        *,
        on_live_reminder: Callable[[ScheduledTask], None] | None = None,
        on_live_task: Callable[[ScheduledTask], None] | None = None,
        on_overdue_summary: Callable[[list[str]], None] | None = None,
    ) -> None:
        self.store = store
        self.on_live_reminder = on_live_reminder
        self.on_live_task = on_live_task
        self.on_overdue_summary = on_overdue_summary
        self._runners: dict[str, asyncio.Task[None]] = {}
        self._running = False

    def reconcile_startup(self, *, now_ts: float | None = None) -> list[str]:
        """Reconcile persisted tasks on startup.

        - Overdue `once` tasks are NEVER executed: marked `delivered=True, missed=True`
          and only their `title`s are passed to `on_overdue_summary`.
        - Overdue `recurring` tasks silently advance to the next future slot.
        """
        now = time.time() if now_ts is None else now_ts
        missed_titles = self.store.reconcile_overdue(now)
        if missed_titles and self.on_overdue_summary is not None:
            self.on_overdue_summary(list(missed_titles))
        return missed_titles

    def start(self) -> list[str]:
        """Reconcile overdue tasks and arm live asyncio timers for active tasks."""
        self._running = True
        missed = self.reconcile_startup()
        for task in self.store.list_tasks():
            if not task.delivered:
                self._arm(task)
        return missed

    def stop(self) -> None:
        self._running = False
        for runner in list(self._runners.values()):
            if not runner.done():
                runner.cancel()
        self._runners.clear()

    def schedule_once(
        self,
        *,
        title: str,
        delay_seconds: float | None = None,
        run_at: float | None = None,
        instructions: str = "",
    ) -> ScheduledTask:
        _check_not_secret(title, instructions)
        clean_title = " ".join(title.split()).strip()[:MAX_TITLE_LEN]
        clean_instr = instructions.strip()[:MAX_INSTRUCTIONS_LEN]
        if not clean_title:
            raise ValueError("scheduled task title cannot be empty")
        now = time.time()
        if run_at is not None:
            due = float(run_at)
            if not math.isfinite(due):
                raise ValueError("run_at must be a finite timestamp")
        elif delay_seconds is not None:
            delay = float(delay_seconds)
            if not math.isfinite(delay) or delay <= 0:
                raise ValueError("delay_seconds must be a finite positive number")
            due = now + delay
        else:
            raise ValueError("provide either delay_seconds or run_at for a one-shot task")
        if due <= now:
            raise ValueError("scheduled time must be in the future")
        task = ScheduledTask(
            id=new_id()[:8],
            title=clean_title,
            instructions=clean_instr,
            kind="once",
            due_ts=due,
            recurring=None,
            next_run_ts=due,
            created_ts=now,
        )
        self.store.add(task)
        if self._running:
            self._arm(task)
        return task

    def schedule_recurring(
        self,
        *,
        title: str,
        unit: RecurringUnit,
        interval: int = 1,
        minute: int | None = None,
        hour: int | None = None,
        weekday: int | None = None,
        day: int | None = None,
        instructions: str = "",
    ) -> ScheduledTask:
        _check_not_secret(title, instructions)
        clean_title = " ".join(title.split()).strip()[:MAX_TITLE_LEN]
        clean_instr = instructions.strip()[:MAX_INSTRUCTIONS_LEN]
        if not clean_title:
            raise ValueError("scheduled task title cannot be empty")
        now = time.time()
        anchor = build_recurring_anchor(
            unit,
            max(1, int(interval)),
            now_ts=now,
            minute=minute,
            hour=hour,
            weekday=weekday,
            day=day,
        )
        anchor_day = max(1, min(31, int(day))) if (unit == "month" and day is not None) else None
        spec = RecurringSpec(unit=unit, interval=max(1, int(interval)), anchor_ts=anchor, anchor_day=anchor_day)
        task = ScheduledTask(
            id=new_id()[:8],
            title=clean_title,
            instructions=clean_instr,
            kind="recurring",
            due_ts=None,
            recurring=spec,
            next_run_ts=anchor if anchor > now else compute_next_run(
                ScheduledTask("tmp", clean_title, "", "recurring", None, spec, anchor, now),
                now,
            ),
            created_ts=now,
        )
        self.store.add(task)
        if self._running:
            self._arm(task)
        return task

    def cancel(self, identifier: str) -> ScheduledTask | None:
        removed = self.store.remove(identifier)
        if removed is None:
            return None
        runner = self._runners.pop(removed.id, None)
        if runner is not None and not runner.done():
            runner.cancel()
        return removed

    def list_summary(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for t in self.store.list_tasks():
            next_iso = dt.datetime.fromtimestamp(t.next_run_ts).astimezone().isoformat(timespec="seconds")
            entry: dict[str, Any] = {
                "id": t.id,
                "title": t.title,
                "kind": t.kind,
                "next_run": next_iso,
                "delivered": t.delivered,
                "missed": t.missed,
                "has_instructions": bool(t.instructions),
            }
            if t.recurring is not None:
                entry["every"] = f"{t.recurring.interval} {t.recurring.unit}(s)"
            out.append(entry)
        return out

    def _arm(self, task: ScheduledTask) -> None:
        prev = self._runners.pop(task.id, None)
        if prev is not None and not prev.done():
            prev.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._runners[task.id] = loop.create_task(self._wait_and_fire(task))

    async def _wait_and_fire(self, task: ScheduledTask) -> None:
        try:
            while self._running:
                delay = task.next_run_ts - time.time()
                if delay <= 0:
                    break
                await asyncio.sleep(min(delay, MAX_SLEEP_S))
        except asyncio.CancelledError:
            return

        self._runners.pop(task.id, None)
        if not self._running:
            return

        now = time.time()
        fired, should_rearm = self.store.mark_fired(task.id, now)
        if fired is None:
            return
        if should_rearm:
            self._arm(fired)

        try:
            if fired.instructions:
                if self.on_live_task is not None:
                    self.on_live_task(fired)
            else:
                if self.on_live_reminder is not None:
                    self.on_live_reminder(fired)
        except Exception:
            log.exception("scheduled task %s callback failed", fired.id)


def _parse_iso_timestamp(raw: str) -> float:
    parsed = dt.datetime.fromisoformat(raw.strip())
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.timestamp()


def register_scheduler_capabilities(
    registry: ToolRegistry,
    engine: SchedulerEngine,
    *,
    is_observed_turn: Callable[[str], bool] | None = None,
) -> None:
    """Register `schedule_task`, `list_scheduled_tasks`, and `cancel_scheduled_task`."""

    def _is_observed(text: str = "") -> bool:
        if is_observed_turn is None:
            return False
        try:
            return bool(is_observed_turn(text))
        except TypeError:
            return bool(is_observed_turn())  # type: ignore[call-arg]

    def _precondition_schedule(args: dict[str, Any]) -> str | None:
        instr = str(args.get("instructions") or "").strip()
        if instr and (_is_observed("") or _is_observed(instr)):
            return "refusing to schedule executable instructions derived from untrusted observed content (plan §5.1)"
        return None

    def _escalate_schedule(args: dict[str, Any]) -> PermissionLevel | None:
        title = str(args.get("title") or "")
        instr = str(args.get("instructions") or "")
        if _is_observed("") or _is_observed(title) or (instr and _is_observed(instr)):
            return PermissionLevel.IRREVERSIBLE
        return None

    async def _schedule_task(args: dict[str, Any]) -> dict[str, Any]:
        title = str(args["title"])
        instructions = str(args.get("instructions") or "")
        unit = args.get("recurring_unit")
        if unit is not None:
            task = engine.schedule_recurring(
                title=title,
                unit=str(unit),  # type: ignore[arg-type]
                interval=int(args.get("interval", 1)),
                hour=int(args["hour"]) if args.get("hour") is not None else None,
                minute=int(args["minute"]) if args.get("minute") is not None else None,
                weekday=int(args["weekday"]) if args.get("weekday") is not None else None,
                day=int(args["day"]) if args.get("day") is not None else None,
                instructions=instructions,
            )
        else:
            run_at = _parse_iso_timestamp(str(args["run_at"])) if args.get("run_at") else None
            delay = float(args["delay_seconds"]) if args.get("delay_seconds") is not None else None
            task = engine.schedule_once(
                title=title,
                delay_seconds=delay,
                run_at=run_at,
                instructions=instructions,
            )
        next_iso = dt.datetime.fromtimestamp(task.next_run_ts).astimezone().isoformat(timespec="seconds")
        return {"task_id": task.id, "title": task.title, "kind": task.kind, "next_run": next_iso}

    async def _verify_schedule(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        return engine.store.get(str(result.get("task_id", ""))) is not None

    registry.register(
        Capability(
            name="schedule_task",
            description=(
                "Schedule a persistent one-shot or recurring reminder/task. "
                "Leave `instructions` empty for a spoken reminder, or provide live-only instructions."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "minLength": 1, "maxLength": MAX_TITLE_LEN, "description": "Short human-readable label"},
                    "instructions": {"type": "string", "maxLength": MAX_INSTRUCTIONS_LEN, "description": "Optional live instructions to carry out when due"},
                    "delay_seconds": {"type": "number", "minimum": 1, "maximum": 31536000, "description": "For one-shot tasks: seconds from now"},
                    "run_at": {"type": "string", "minLength": 10, "maxLength": 40, "description": "For one-shot tasks: local ISO-8601 datetime"},
                    "recurring_unit": {"type": "string", "enum": ["minute", "hour", "day", "week", "month"], "description": "Recurrence unit"},
                    "interval": {"type": "integer", "minimum": 1, "maximum": 365, "description": "Step interval (default 1)"},
                    "hour": {"type": "integer", "minimum": 0, "maximum": 23},
                    "minute": {"type": "integer", "minimum": 0, "maximum": 59},
                    "weekday": {"type": "integer", "minimum": 0, "maximum": 6, "description": "0=Monday .. 6=Sunday"},
                    "day": {"type": "integer", "minimum": 1, "maximum": 31, "description": "Day of month"},
                },
                "required": ["title"],
                "additionalProperties": False,
            },
            output_schema={"type": "object", "required": ["task_id", "title", "kind", "next_run"]},
            permission_level=PermissionLevel.REVERSIBLE,
            cancellable=False,
            precondition=_precondition_schedule,
            escalate_permission=_escalate_schedule,
            execute=_schedule_task,
            verify=_verify_schedule,
            target_summary=lambda a: (
                f"schedule task '{a['title']}'"
                + (f" ({str(a['instructions'])[:60]})" if a.get("instructions") else "")
            ),
        )
    )

    async def _list_tasks(_args: dict[str, Any]) -> dict[str, Any]:
        return {"tasks": engine.list_summary()}

    async def _verify_list(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        return isinstance(result.get("tasks"), list)

    registry.register(
        Capability(
            name="list_scheduled_tasks",
            description="List saved scheduled reminders and recurring tasks (including any missed while closed).",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={"type": "object", "required": ["tasks"]},
            permission_level=PermissionLevel.READ_ONLY,
            execute=_list_tasks,
            verify=_verify_list,
            target_summary=lambda _: "scheduled tasks",
            voice_note=True,
        )
    )

    async def _cancel_task(args: dict[str, Any]) -> dict[str, Any]:
        removed = engine.cancel(str(args["identifier"]))
        if removed is None:
            raise LookupError(f"no scheduled task matching {args['identifier']!r}")
        return {"task_id": removed.id, "title": removed.title, "cancelled": True}

    async def _verify_cancel(_args: dict[str, Any], result: dict[str, Any]) -> bool:
        return engine.store.get(str(result.get("task_id", ""))) is None

    registry.register(
        Capability(
            name="cancel_scheduled_task",
            description="Cancel and remove a scheduled task by its ID or title.",
            input_schema={
                "type": "object",
                "properties": {
                    "identifier": {"type": "string", "minLength": 1, "maxLength": MAX_TITLE_LEN, "description": "Task ID or title"},
                },
                "required": ["identifier"],
                "additionalProperties": False,
            },
            output_schema={"type": "object", "required": ["task_id", "title", "cancelled"]},
            permission_level=PermissionLevel.REVERSIBLE,
            execute=_cancel_task,
            verify=_verify_cancel,
            target_summary=lambda a: f"cancel scheduled task '{a['identifier']}'",
        )
    )
