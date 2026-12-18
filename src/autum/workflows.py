"""Saved parameterized local workflows (zero-LLM desktop macros).

Workflows store short sequences of local commands (`1..8` steps) with optional
`{{field}}` placeholders. Commands are compiled and validated *before* binding
arguments so runtime inputs can only fill their designated field—never inject
new actions. Literal `type` values are rejected so secrets are never stored in
workflow definitions.

Reserved prefixes (`save workflow`, `delete workflow`, `list workflows`,
`run workflow`) fail closed locally on typos or missing inputs rather than
forwarding malformed definitions to the LLM.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

MAX_WORKFLOW_STEPS = 8
MAX_WORKFLOW_NAME_LEN = 48
MAX_FIELD_LEN = 500
MAX_CONTROL_LABEL_LEN = 96
MAX_WORKFLOWS = 64

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9 _-]{0,47}$", re.IGNORECASE)
_FIELD_RE = re.compile(r"^\{\{([a-z][a-z0-9_]{0,31})\}\}$", re.IGNORECASE)
_TARGET_RE = re.compile(r"^(click|wait for|expect)\s+(.+)$", re.IGNORECASE)
_TYPE_RE = re.compile(r"^type\s+(.+)$", re.IGNORECASE)
_WAIT_RE = re.compile(r"^wait(?:\s+(\d{1,4})(?:\s*ms)?)?$", re.IGNORECASE)

_MANAGES_RE = re.compile(r"^(?:(?:save|delete)\s+workflow|list\s+workflows)\b", re.IGNORECASE)
_RUN_RE = re.compile(r"^run\s+workflow\b", re.IGNORECASE)


def is_workflow_command(text: str) -> bool:
    """True when `text` starts with a reserved workflow prefix (even if malformed)."""
    clean = (text or "").strip().rstrip(".!?").strip()
    return bool(_MANAGES_RE.match(clean) or _RUN_RE.match(clean))


@dataclass(frozen=True)
class CompiledWorkflow:
    """Validated workflow ready for safe parameter binding."""

    steps: tuple[dict[str, Any], ...]
    fields: tuple[str, ...]
    lines: tuple[str, ...]


def compile_workflow(
    lines: Sequence[str],
    *,
    local_matcher: Callable[[str], Any] | None = None,
    max_steps: int = MAX_WORKFLOW_STEPS,
) -> CompiledWorkflow:
    """Compile and validate workflow step strings prior to saving or binding."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise ValueError("Workflow steps must be a list of strings.")
    if not lines or len(lines) > max_steps:
        raise ValueError(f"Expected 1–{max_steps} workflow steps.")
    fields: list[str] = []
    seen_fields: set[str] = set()
    compiled: list[dict[str, Any]] = []
    kept_lines: list[str] = []

    for raw in lines:
        if not isinstance(raw, str) or len(raw) > 500:
            raise ValueError("Each workflow step must be a short command string.")
        cmd = raw.strip()
        if not cmd:
            raise ValueError("Workflow steps cannot be empty.")
        kept_lines.append(cmd)

        wm = _WAIT_RE.match(cmd)
        if wm:
            ms = int(wm.group(1)) if wm.group(1) else 500
            compiled.append({"action": "wait", "ms": max(50, min(5000, ms))})
            continue

        tm = _TYPE_RE.match(cmd)
        if tm:
            arg = tm.group(1).strip()
            fm = _FIELD_RE.match(arg)
            if not fm:
                raise ValueError("Use a placeholder such as `type {{query}}` instead of literal text.")
            fname = fm.group(1).lower()
            if fname not in seen_fields:
                seen_fields.add(fname)
                fields.append(fname)
            compiled.append({"action": "type", "field": fname})
            continue

        tg = _TARGET_RE.match(cmd)
        if tg:
            action = tg.group(1).lower()
            label = tg.group(2).strip()
            fm = _FIELD_RE.match(label)
            if fm:
                fname = fm.group(1).lower()
                if fname not in seen_fields:
                    seen_fields.add(fname)
                    fields.append(fname)
                compiled.append({"action": action, "field": fname})
            else:
                if "{" in cmd or "}" in cmd:
                    raise ValueError("Placeholders must be the full target, e.g. `click {{button}}`.")
                if len(label) > MAX_CONTROL_LABEL_LEN:
                    raise ValueError(f"Control name must be at most {MAX_CONTROL_LABEL_LEN} characters.")
                compiled.append({"action": action, "text": label})
            continue

        if "{" in cmd or "}" in cmd:
            raise ValueError("Placeholders are only allowed in `type`, `click`, `wait for`, and `expect`.")

        if local_matcher is not None:
            matched = local_matcher(cmd)
            if matched is None:
                raise ValueError(f"Unknown workflow step: {cmd!r}.")
        compiled.append({"action": "instant", "command": cmd})

    return CompiledWorkflow(steps=tuple(compiled), fields=tuple(fields), lines=tuple(kept_lines))


def bind_workflow(compiled: CompiledWorkflow, raw_input: str = "") -> list[dict[str, Any]]:
    """Bind caller-supplied values into a compiled workflow without re-parsing commands."""
    arg = (raw_input or "").strip()
    if not compiled.fields:
        if arg:
            raise ValueError("This workflow takes no inputs.")
        return [dict(step) for step in compiled.steps]

    if arg.startswith("{"):
        try:
            inputs = json.loads(arg)
        except ValueError as exc:
            raise ValueError("Check the workflow input JSON.") from exc
    elif len(compiled.fields) == 1 and arg:
        inputs = {compiled.fields[0]: arg}
    else:
        raise ValueError(f"Expected inputs: {', '.join(compiled.fields)}.")

    if not isinstance(inputs, dict) or set(inputs.keys()) != set(compiled.fields):
        raise ValueError(f"Expected inputs: {', '.join(compiled.fields)}.")

    bound_vals: dict[str, str] = {}
    for key in compiled.fields:
        val = inputs.get(key)
        if not isinstance(val, str) or not val.strip() or len(val) > MAX_FIELD_LEN:
            raise ValueError(f"Input {key!r} must be a non-empty string (max {MAX_FIELD_LEN} chars).")
        bound_vals[key] = val.strip()

    out: list[dict[str, Any]] = []
    for step in compiled.steps:
        copy = dict(step)
        fname = copy.pop("field", None)
        if fname is not None:
            text = bound_vals[fname]
            if copy["action"] in ("click", "wait for", "expect") and len(text) > MAX_CONTROL_LABEL_LEN:
                raise ValueError(f"Expected a control name up to {MAX_CONTROL_LABEL_LEN} characters.")
            copy["text"] = text
        out.append(copy)
    return out


class WorkflowStore:
    """Owner-only (0600) atomic JSON store for saved local workflows."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _load_raw(self) -> dict[str, list[str]]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        clean: dict[str, list[str]] = {}
        for k, v in data.items():
            if isinstance(k, str) and isinstance(v, list) and all(isinstance(s, str) for s in v):
                clean[k.lower()] = list(v)
        return clean

    def _write_raw(self, data: dict[str, list[str]]) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        fd, tmp_name = tempfile.mkstemp(prefix=".workflows.", suffix=".tmp", dir=str(self.path.parent))
        tmp = Path(tmp_name)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            tmp.replace(self.path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def _norm_name(name: str) -> str:
        clean = re.sub(r"\s+", " ", (name or "").strip().lower())
        if not clean or len(clean) > MAX_WORKFLOW_NAME_LEN or not _NAME_RE.match(clean):
            raise ValueError("Workflow name must be 1–48 letters, numbers, spaces, hyphens, or underscores.")
        return clean

    def list_names(self) -> list[str]:
        return sorted(self._load_raw().keys())

    def get(self, name: str) -> list[str] | None:
        key = self._norm_name(name)
        return self._load_raw().get(key)

    def save(
        self,
        name: str,
        lines: Sequence[str],
        *,
        local_matcher: Callable[[str], Any] | None = None,
    ) -> CompiledWorkflow:
        key = self._norm_name(name)
        compiled = compile_workflow(lines, local_matcher=local_matcher)
        data = self._load_raw()
        if key not in data and len(data) >= MAX_WORKFLOWS:
            raise ValueError(f"Workflow limit reached ({MAX_WORKFLOWS}).")
        data[key] = list(compiled.lines)
        self._write_raw(data)
        return compiled

    def delete(self, name: str) -> bool:
        key = self._norm_name(name)
        data = self._load_raw()
        if key not in data:
            return False
        del data[key]
        self._write_raw(data)
        return True
