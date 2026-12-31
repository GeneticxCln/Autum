"""Tests for persistent recurring scheduler and safe missed-task handling."""

from __future__ import annotations

import asyncio
import datetime as dt
import os
import stat
import time
from typing import Any

import pytest

from autum.bus import EventBus
from autum.runtime import Runtime
from autum.scheduler import (
    RecurringSpec,
    ScheduledTask,
    SchedulerEngine,
    SchedulerStore,
    compute_next_run,
    register_scheduler_capabilities,
)
from autum.tools import ApprovalGate, Capability, PermissionLevel, ToolCall, ToolRegistry


def test_scheduler_store_persists_0600_and_rejects_secrets(tmp_path) -> None:
    path = tmp_path / "scheduler.json"
    store = SchedulerStore(path)
    now = time.time()
    task = ScheduledTask(
        id="t1",
        title="Standup reminder",
        instructions="",
        kind="once",
        due_ts=now + 3600,
        recurring=None,
        next_run_ts=now + 3600,
        created_ts=now,
    )
    store.add(task)
    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == 0o600

    reloaded = SchedulerStore(path)
    loaded = reloaded.list_tasks()
    assert len(loaded) == 1
    assert loaded[0].id == "t1"
    assert loaded[0].title == "Standup reminder"

    # Secret rejection (§5.3)
    with pytest.raises(ValueError):
        store.add(
            ScheduledTask(
                id="bad1",
                title="Use sk-1234567890abcdefghijklmnop",
                instructions="",
                kind="once",
                due_ts=now + 60,
                recurring=None,
                next_run_ts=now + 60,
                created_ts=now,
            )
        )
    with pytest.raises(ValueError):
        store.add(
            ScheduledTask(
                id="bad2",
                title="Safe title",
                instructions="password=supersecret123",
                kind="once",
                due_ts=now + 60,
                recurring=None,
                next_run_ts=now + 60,
                created_ts=now,
            )
        )


def test_compute_next_run_calendar_and_month_clamp() -> None:
    # Jan 31, 2026 at 09:00 local -> next month should clamp to Feb 28, 2026 09:00, then Mar 31 09:00
    jan31 = dt.datetime(2026, 1, 31, 9, 0, 0).astimezone()
    spec = RecurringSpec(unit="month", interval=1, anchor_ts=jan31.timestamp())
    task = ScheduledTask(
        id="m1",
        title="Pay rent",
        instructions="",
        kind="recurring",
        due_ts=None,
        recurring=spec,
        next_run_ts=jan31.timestamp(),
        created_ts=jan31.timestamp(),
    )
    after_jan = (jan31 + dt.timedelta(seconds=1)).timestamp()
    feb_ts = compute_next_run(task, after_jan)
    feb_dt = dt.datetime.fromtimestamp(feb_ts).astimezone()
    assert (feb_dt.year, feb_dt.month, feb_dt.day, feb_dt.hour, feb_dt.minute) == (2026, 2, 28, 9, 0)

    after_feb = (feb_dt + dt.timedelta(seconds=1)).timestamp()
    mar_ts = compute_next_run(task, after_feb)
    mar_dt = dt.datetime.fromtimestamp(mar_ts).astimezone()
    assert (mar_dt.year, mar_dt.month, mar_dt.day, mar_dt.hour, mar_dt.minute) == (2026, 3, 31, 9, 0)

    # Every 15 minutes
    base = dt.datetime(2026, 5, 1, 10, 0, 0).astimezone().timestamp()
    min_task = ScheduledTask(
        id="min1",
        title="Stretch",
        instructions="",
        kind="recurring",
        due_ts=None,
        recurring=RecurringSpec(unit="minute", interval=15, anchor_ts=base),
        next_run_ts=base,
        created_ts=base,
    )
    nxt = compute_next_run(min_task, base + 20 * 60)
    assert nxt == base + 30 * 60


def test_startup_reconcile_never_executes_missed_once_instructions(tmp_path) -> None:
    path = tmp_path / "scheduler.json"
    store = SchedulerStore(path)
    now = time.time()
    # Overdue one-shot WITH dangerous instructions
    store.add(
        ScheduledTask(
            id="missed1",
            title="Morning system cleanup",
            instructions="Delete all old files now.",
            kind="once",
            due_ts=now - 300,
            recurring=None,
            next_run_ts=now - 300,
            created_ts=now - 600,
        )
    )
    # Overdue recurring task
    store.add(
        ScheduledTask(
            id="rec1",
            title="Hourly water check",
            instructions="Remind me to drink water",
            kind="recurring",
            due_ts=None,
            recurring=RecurringSpec(unit="hour", interval=1, anchor_ts=now - 7200),
            next_run_ts=now - 3600,
            created_ts=now - 7200,
        )
    )

    live_reminders: list[ScheduledTask] = []
    live_tasks: list[ScheduledTask] = []
    overdue_summaries: list[list[str]] = []

    engine = SchedulerEngine(
        SchedulerStore(path),
        on_live_reminder=live_reminders.append,
        on_live_task=live_tasks.append,
        on_overdue_summary=overdue_summaries.append,
    )
    missed = engine.reconcile_startup(now_ts=now)
    assert missed == ["Morning system cleanup"]
    assert live_tasks == []
    assert live_reminders == []
    assert overdue_summaries == [["Morning system cleanup"]]

    reloaded = SchedulerStore(path)
    m_task = reloaded.get("missed1")
    assert m_task is not None
    assert m_task.delivered is True
    assert m_task.missed is True

    r_task = reloaded.get("rec1")
    assert r_task is not None
    assert r_task.delivered is False
    assert r_task.next_run_ts > now


def test_live_reminder_vs_live_instruction_task(tmp_path) -> None:
    async def _run() -> tuple[list[str], list[tuple[str, str]]]:
        rem_fired: list[str] = []
        task_fired: list[tuple[str, str]] = []
        engine = SchedulerEngine(
            SchedulerStore(tmp_path / "scheduler.json"),
            on_live_reminder=lambda t: rem_fired.append(t.title),
            on_live_task=lambda t: task_fired.append((t.title, t.instructions)),
            on_overdue_summary=lambda _: None,
        )
        engine.start()
        try:
            engine.schedule_once(title="Tea ready", delay_seconds=0.05)
            engine.schedule_once(title="Weather check", instructions="Check the weather", delay_seconds=0.06)
            await asyncio.sleep(0.25)
        finally:
            engine.stop()
        return rem_fired, task_fired

    rems, tasks = asyncio.run(_run())
    assert rems == ["Tea ready"]
    assert tasks == [("Weather check", "Check the weather")]


def test_scheduler_capabilities_crud(tmp_path) -> None:
    async def _run() -> None:
        engine = SchedulerEngine(
            SchedulerStore(tmp_path / "scheduler.json"),
            on_live_reminder=lambda _: None,
            on_live_task=lambda _: None,
            on_overdue_summary=lambda _: None,
        )
        engine.start()
        try:
            registry = ToolRegistry()
            register_scheduler_capabilities(registry, engine)
            bus = EventBus("test-session")

            add_out = await registry.execute(
                ToolCall("tc1", "schedule_task", {"title": "Call Alex", "delay_seconds": 600}),
                bus=bus,
                operation_id="op1",
                turn_id="t1",
            )
            assert add_out.succeeded and add_out.verified
            task_id = add_out.result["task_id"]

            list_out = await registry.execute(
                ToolCall("tc2", "list_scheduled_tasks", {}),
                bus=bus,
                operation_id="op1",
                turn_id="t1",
            )
            assert list_out.succeeded and list_out.verified
            assert any(t["id"] == task_id for t in list_out.result["tasks"])

            cancel_out = await registry.execute(
                ToolCall("tc3", "cancel_scheduled_task", {"identifier": task_id}),
                bus=bus,
                operation_id="op1",
                turn_id="t1",
            )
            assert cancel_out.succeeded and cancel_out.verified
        finally:
            engine.stop()

    asyncio.run(_run())


def test_runtime_submit_scheduled_task_queues_when_busy_and_enforces_approval() -> None:
    class _FakeSpeech:
        def __init__(self) -> None:
            self.enqueued: list[str] = []

        def enqueue(self, text: str, *, operation_id: str, turn_id: str | None) -> None:
            self.enqueued.append(text)

        async def drain(self, operation_id: str) -> None:
            await asyncio.sleep(0)

        def stop(self) -> str:
            return ""

    class _ScriptedInference:
        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, messages, *, operation_id: str, tools=None):
            self.calls += 1
            if self.calls == 1:
                await asyncio.sleep(0.08)
                yield "First turn done."
            elif self.calls == 2:
                # Scheduled task tries an irreversible tool -> must be blocked by approval timeout/denial
                yield ToolCall("tc_del", "nuke_thing", {"target": "demo"})
            else:
                yield "Approval was not granted."

    async def _run() -> tuple[list[str], bool]:
        executed = False

        async def _nuke(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal executed
            executed = True
            return {"ok": True}

        async def _ok(args: dict[str, Any], res: dict[str, Any]) -> bool:
            return True

        registry = ToolRegistry()
        registry.register(
            Capability(
                name="nuke_thing",
                description="Irreversible action.",
                input_schema={"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"], "additionalProperties": False},
                output_schema={"type": "object"},
                permission_level=PermissionLevel.IRREVERSIBLE,
                execute=_nuke,
                verify=_ok,
                target_summary=lambda a: f"nuke {a['target']}",
            )
        )
        speech = _FakeSpeech()
        inf = _ScriptedInference()
        gate = ApprovalGate(timeout_s=0.05)
        rt = Runtime(EventBus("test-session"), inf, speech, tools=registry, approval_gate=gate, instant_commands=False)
        rt.submit_text("hello")
        # Queue scheduled task while first turn is running
        rt.submit_scheduled_task("Nightly cleanup", "Run nuke_thing on demo")
        await asyncio.sleep(0.35)
        await rt.wait_until_settled()
        return speech.enqueued, executed

    spoken, executed = asyncio.run(_run())
    assert executed is False
    assert any("First turn done." in s for s in spoken)
    assert any("Approval was not granted." in s for s in spoken)
