"""
LangChain ReAct agent layer for the data cleaning agent.

Uses `langgraph.prebuilt.create_react_agent` with the ReAct
(Thought -> Action -> Observation) pattern. The LLM observes data state,
decides which tool to call next, detects when validation fails, re-plans,
and asks the user for guidance on high-risk decisions via an `ask_user` tool.

Keeps the deterministic engine (profiling, detector, planner, executor,
validator, reporting, io) intact and wraps each stage as a LangChain @tool.
"""

from __future__ import annotations

import os
import json
import queue
import sys
import threading
from pathlib import Path

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.prebuilt import create_react_agent

from .detector import detect_issues
from .duckdb_engine import DuckDBEngine
from .executor import ExecutionLog, execute_custom_code_sandbox, execute_plan
from .io import ensure_output_dir, load_dataframe, should_use_duckdb, write_cleaned_dataframe, write_report
from .models import (
    CleaningAction,
    CleaningPlan,
    CleaningReport,
    DataIssue,
    DataProfile,
    TaskContext,
    ValidationResult,
)
from .planner import build_plan
from .profiling import profile_dataframe
from .reporting import generate_report, report_to_json
from .validator import validate_result

# ---------------------------------------------------------------------------
# Per-run session state
#
# LangChain @tool functions are module-level and can't take a session argument.
# We solve cross-thread state by:
#   1. Storing each run's state in `_sessions[session_id]`.
#   2. Setting `_thread_session.session_id` on the agent thread at spawn time.
#      Tools then call `_get_session()` which reads the threading.local to
#      look up which session this thread belongs to.
# This lets multiple browser tabs (or CLI + Web) run concurrently without
# stepping on each other's state.
# ---------------------------------------------------------------------------


class AgentSession:
    """All per-run mutable state. One per agent invocation."""

    def __init__(self, task: "TaskContext") -> None:
        self.task = task
        # Cleaning state
        self.df: pd.DataFrame | None = None
        self.df_cleaned: pd.DataFrame | None = None
        self.profile: DataProfile | None = None
        self.issues: list[DataIssue] = []
        self.plan: CleaningPlan | None = None
        self.logs: list[ExecutionLog] = []
        self.validation: ValidationResult | None = None
        self.cleaned_path: str = ""
        self.report_path: str = ""
        self.report: CleaningReport | None = None
        self.engine: DuckDBEngine | None = None
        self._use_duckdb: bool = False
        self._force_duckdb: bool | None = None
        # Web bridge — None when running from CLI
        self.stream_queue: queue.Queue | None = None
        self.checkpoint_queue: queue.Queue | None = None
        self.checkpoint_event: threading.Event = threading.Event()
        self.checkpoint_response: str = ""
        self.stop_event: threading.Event = threading.Event()

    @property
    def use_duckdb(self) -> bool:
        return self._use_duckdb


_sessions: dict[str, AgentSession] = {}

# LangGraph 1.x can run @tool functions in a worker thread pool, so session
# lookup uses two explicit bindings only:
#   1. contextvars.ContextVar — propagates through asyncio.to_thread / copy_context
#   2. threading.local — works when LangGraph invokes in the same thread
#
# There is intentionally no global "last session" fallback. A fallback makes
# single-run demos convenient but can route one browser tab's tool call into
# another tab's DataFrame during concurrent runs.
import contextvars

_session_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agent_session_id", default=None
)
_thread_session = threading.local()


def _get_session() -> AgentSession | None:
    """Return the AgentSession explicitly bound to the calling tool."""
    sid = _session_ctx.get()
    if sid is None:
        sid = getattr(_thread_session, "session_id", None)
    if sid is None:
        return None
    return _sessions.get(sid)


def _set_thread_session(session_id: str) -> None:
    """Attach this execution context/thread to a session."""
    _session_ctx.set(session_id)
    _thread_session.session_id = session_id


def request_stop(session_id: str) -> None:
    """Signal a running agent to stop after its next LangGraph step."""
    s = _sessions.get(session_id)
    if s is None:
        return
    s.stop_event.set()
    # If parked waiting for a checkpoint response, unblock it.
    s.checkpoint_event.set()


def submit_checkpoint_response(session_id: str, response: str) -> bool:
    """Deliver the user's reply to a checkpoint / ask_user prompt. Returns True
    if the session existed and was waiting.
    """
    s = _sessions.get(session_id)
    if s is None:
        return False
    s.checkpoint_response = response
    s.checkpoint_event.set()
    return True


# Legacy aliases — kept so external imports keep working.
AgentState = AgentSession

# Progress tracking: map tool names to (stage_key, progress_percent)
_TOOL_PROGRESS_MAP: dict[str, dict] = {
    "load_dataset":          {"stage": "loading",     "percent": 0.10},
    "profile_dataset":       {"stage": "profiling",   "percent": 0.25},
    "detect_data_issues":    {"stage": "detecting",   "percent": 0.40},
    "build_cleaning_plan":   {"stage": "planning",    "percent": 0.55},
    "execute_cleaning_plan": {"stage": "executing",   "percent": 0.70},
    "validate_results":      {"stage": "validating",  "percent": 0.85},
    "save_outputs":          {"stage": "saving",      "percent": 0.95},
}


def _emit_progress(tool_name: str) -> None:
    """Push a progress event to the current session's stream queue (Web mode only)."""
    s = _get_session()
    if s is None or s.stream_queue is None or tool_name not in _TOOL_PROGRESS_MAP:
        return
    info = _TOOL_PROGRESS_MAP[tool_name]
    s.stream_queue.put({"type": "progress", "stage": info["stage"], "percent": info["percent"]})


def _observation(
    summary: str,
    payload: dict,
    detail_lines: list[str] | None = None,
) -> str:
    """Human-readable observation plus a machine-readable JSON payload."""
    lines = [summary]
    if detail_lines:
        lines.extend(detail_lines)
    lines.append("")
    lines.append("STRUCTURED_RESULT:")
    lines.append(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return "\n".join(lines)


def get_preview_dataframes(
    session_id: str | None = None, n: int = 10,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Return (original_head, cleaned_head) for a session, or (None, None).

    `session_id` is required from Web mode (passed via gr.State). If omitted,
    we fall back to the calling thread's session (useful for CLI).
    """
    s = _sessions.get(session_id) if session_id else _get_session()
    if s is None:
        return None, None

    original = s.df.head(n).copy() if s.df is not None else None
    cleaned = s.df_cleaned.head(n).copy() if s.df_cleaned is not None else None

    if original is None and s.task.input_path:
        try:
            original = load_dataframe(s.task.input_path).head(n).copy()
        except Exception:
            original = None

    if cleaned is None and s.cleaned_path:
        try:
            cleaned = pd.read_csv(s.cleaned_path, nrows=n)
        except Exception:
            cleaned = None

    return original, cleaned


def get_output_files(session_id: str | None = None) -> tuple[str | None, str | None]:
    """Return current-session output files, never stale files from another run."""
    s = _sessions.get(session_id) if session_id else _get_session()
    if s is None:
        return None, None

    cleaned_path = s.cleaned_path if s.cleaned_path and Path(s.cleaned_path).exists() else None
    report_path = s.report_path if s.report_path and Path(s.report_path).exists() else None
    return cleaned_path, report_path


# ---------------------------------------------------------------------------
# LangChain @tool wrappers — each wraps one stage of the pipeline
# ---------------------------------------------------------------------------


@tool
def load_dataset(input_path: str) -> str:
    """Load a CSV/Excel file into memory. Call FIRST, exactly once.

    Args:
        input_path: Absolute path to the CSV or Excel file.
    """
    s = _get_session()
    if s is None:
        return "ERROR: agent state not initialized."

    # Idempotency guard: if the dataset is already loaded, refuse to reload.
    # Reloading wipes any cleaning progress and is almost always a mistake
    # triggered by the LLM panicking over minor validation warnings.
    if s.df is not None:
        return (
            f"ALREADY LOADED — do NOT reload. Current data: {len(s.df)} rows × "
            f"{len(s.df.columns)} cols. If validation shows minor warnings "
            "(e.g. small null increase from type coercion), call save_outputs "
            "anyway — the user can review the report. Do NOT re-run the "
            "pipeline. If a specific column needs different handling, call "
            "execute_custom_code on that column."
        )

    use_duckdb = should_use_duckdb(input_path)
    if s._force_duckdb is not None:
        use_duckdb = s._force_duckdb

    if use_duckdb:
        s._use_duckdb = True
        s.engine = DuckDBEngine(input_path)
        s.engine.load()
        s.df = s.engine.to_pandas()
        return _observation(
            f"Loaded {len(s.df)} rows, {len(s.df.columns)} columns (DuckDB engine).",
            {
                "ok": True,
                "tool": "load_dataset",
                "engine": "duckdb",
                "row_count": len(s.df),
                "column_count": len(s.df.columns),
                "columns": list(s.df.columns),
                "recommended_next_tool": "profile_dataset",
            },
        )

    s.df = load_dataframe(input_path)
    return _observation(
        f"Loaded {len(s.df)} rows, {len(s.df.columns)} columns (pandas engine).",
        {
            "ok": True,
            "tool": "load_dataset",
            "engine": "pandas",
            "row_count": len(s.df),
            "column_count": len(s.df.columns),
            "columns": list(s.df.columns),
            "recommended_next_tool": "profile_dataset",
        },
    )


@tool
def profile_dataset() -> str:
    """Profile columns: type, missing%, unique%, subtype hints. Call after load_dataset."""
    s = _get_session()
    if s is None or s.df is None:
        return "ERROR: no dataset loaded — call load_dataset first."

    if s._use_duckdb and s.engine is not None:
        s.profile = s.engine.profile()
    else:
        s.profile = profile_dataframe(s.df)

    p = s.profile
    engine_note = " [DuckDB]" if s._use_duckdb else ""
    lines = [
        f"Rows: {p.row_count}{engine_note}, Cols: {p.column_count}, Dup rows: {p.duplicate_row_count}",
    ]

    # Detail only columns that need attention (missing/subtype/non-string type).
    # Clean string columns get folded into one line at the end.
    clean_cols: list[str] = []
    detailed: list[str] = []
    for c in p.columns:
        flags = []
        if c.datetime_candidate:
            flags.append("datetime?")
        if c.numeric_candidate:
            flags.append("numeric")
        if c.json_candidate:
            flags.append("json?")
        if c.email_candidate:
            flags.append("email?")
        if c.url_candidate:
            flags.append("url?")
        if c.boolean_candidate:
            flags.append("bool?")
        if c.categorical_candidate:
            flags.append("cat")

        needs_detail = bool(flags) or c.missing_ratio > 0 or c.inferred_type != "string"
        if needs_detail:
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            detailed.append(
                f"  {c.name}: {c.inferred_type}, "
                f"missing={c.missing_ratio:.1%}{flag_str}"
            )
        else:
            clean_cols.append(c.name)

    if detailed:
        lines.append("Columns of interest:")
        lines.extend(detailed)
    if clean_cols:
        lines.append(f"Clean string columns ({len(clean_cols)}): {', '.join(clean_cols)}")
    return _observation(
        "Profile complete.",
        {
            "ok": True,
            "tool": "profile_dataset",
            "row_count": p.row_count,
            "column_count": p.column_count,
            "duplicate_row_count": p.duplicate_row_count,
            "engine": "duckdb" if s._use_duckdb else "pandas",
            "columns": [c.model_dump() for c in p.columns],
            "recommended_next_tool": "detect_data_issues",
        },
        lines,
    )


@tool
def detect_data_issues() -> str:
    """Find data quality problems (missing, duplicate, outlier, format, etc.). Call after profile_dataset."""
    s = _get_session()
    if s is None or s.df is None or s.profile is None:
        return "ERROR: load and profile the dataset first."

    if s._use_duckdb and s.engine is not None:
        s.issues = s.engine.detect_issues(s.profile)
    else:
        s.issues = detect_issues(s.df, s.profile)

    if not s.issues:
        return _observation(
            "No data quality issues found. The dataset looks clean.",
            {
                "ok": True,
                "tool": "detect_data_issues",
                "issue_count": 0,
                "issues": [],
                "recommended_next_tool": "save_outputs",
            },
        )

    lines = [f"Found {len(s.issues)} issue(s):"]
    for i in s.issues:
        lines.append(
            f"  [{i.severity}] {i.issue_type}"
            + (f" on column '{i.column}'" if i.column else "")
            + f" — {i.description}"
        )
    return _observation(
        f"Found {len(s.issues)} issue(s).",
        {
            "ok": True,
            "tool": "detect_data_issues",
            "issue_count": len(s.issues),
            "issues": [i.model_dump() for i in s.issues],
            "recommended_next_tool": "build_cleaning_plan",
        },
        lines,
    )


@tool
def build_cleaning_plan() -> str:
    """Map detected issues to ordered cleaning actions. Call after detect_data_issues."""
    s = _get_session()
    if s is None:
        return "ERROR: agent state not initialized."
    if not s.issues:
        return _observation(
            "No issues to plan for — the dataset is already clean.",
            {
                "ok": True,
                "tool": "build_cleaning_plan",
                "action_count": 0,
                "plan": [],
                "recommended_next_tool": "save_outputs",
            },
        )

    s.plan = build_plan(s.issues)
    lines = [f"Cleaning plan has {len(s.plan.actions)} step(s):"]
    for a in s.plan.actions:
        col = a.column or "rows"
        lines.append(
            f"  {a.step}. {a.action_type} ({col}) [risk={a.risk}] — {a.reason}"
        )
    return _observation(
        f"Cleaning plan has {len(s.plan.actions)} step(s).",
        {
            "ok": True,
            "tool": "build_cleaning_plan",
            "action_count": len(s.plan.actions),
            "plan": [a.model_dump() for a in s.plan.actions],
            "recommended_next_tool": "execute_cleaning_plan",
        },
        lines,
    )


@tool
def modify_cleaning_plan(
    skip_steps: list[int] | None = None,
    replace_actions: list[dict] | None = None,
    reason: str = "",
) -> str:
    """Modify the current cleaning plan before execution.

    Use this after confirm_plan or ask_user when the user asks to skip,
    replace, or append actions. `skip_steps` refers to the current plan step
    numbers. Each object in `replace_actions` may include:
      - replace_step: existing step number to replace; omit to append
      - action_type, column, parameters, reason, risk

    Example replace_actions:
      [{"replace_step": 3, "action_type": "fill_missing_text_mode",
        "column": "city", "parameters": {}, "reason": "User requested mode",
        "risk": "medium"}]
    """
    s = _get_session()
    if s is None:
        return "ERROR: agent state not initialized."
    if s.plan is None:
        return "ERROR: no cleaning plan exists — call build_cleaning_plan first."

    skip_set = {int(step) for step in (skip_steps or [])}
    original_count = len(s.plan.actions)
    actions = [a for a in s.plan.actions if a.step not in skip_set]

    replaced: list[int] = []
    appended = 0
    errors: list[str] = []

    for raw in replace_actions or []:
        if not isinstance(raw, dict):
            errors.append(f"replacement must be an object, got {type(raw).__name__}")
            continue

        replace_step = raw.get("replace_step", raw.get("step"))
        action_payload = {
            "step": int(replace_step) if replace_step else 0,
            "action_type": raw.get("action_type"),
            "column": raw.get("column"),
            "parameters": raw.get("parameters") or {},
            "reason": raw.get("reason") or reason or "Plan modified per user request.",
            "risk": raw.get("risk") or "medium",
        }

        try:
            new_action = CleaningAction.model_validate(action_payload)
        except Exception as exc:
            errors.append(f"invalid replacement action {raw!r}: {exc}")
            continue

        if replace_step:
            target = int(replace_step)
            did_replace = False
            for idx, action in enumerate(actions):
                if action.step == target:
                    actions[idx] = new_action
                    replaced.append(target)
                    did_replace = True
                    break
            if not did_replace:
                errors.append(f"replace_step {target} was not found in the current plan")
        else:
            actions.append(new_action)
            appended += 1

    for idx, action in enumerate(actions, 1):
        action.step = idx

    s.plan = CleaningPlan(actions=actions)
    summary = {
        "ok": not errors,
        "tool": "modify_cleaning_plan",
        "original_action_count": original_count,
        "current_action_count": len(actions),
        "skipped_steps": sorted(skip_set),
        "replaced_steps": replaced,
        "appended_actions": appended,
        "errors": errors,
        "reason": reason,
        "plan": [a.model_dump() for a in s.plan.actions],
        "recommended_next_tool": "execute_cleaning_plan" if not errors else "ask_user",
    }

    return _observation("Cleaning plan updated.", summary)


@tool
def execute_cleaning_plan() -> str:
    """Run all planned cleaning actions. Returns per-step before/after metrics."""
    s = _get_session()
    if s is None or s.df is None or s.plan is None:
        return "ERROR: load data and build a plan first."

    # Stream per-action progress 0.70 → 0.85 so the UI can show
    # "step 3/12: fill_missing(age)" instead of jumping the bar.
    EXEC_START, EXEC_END = 0.70, 0.85

    def _on_action(idx: int, total: int, action) -> None:
        if s.stream_queue is None:
            return
        frac = (idx + 1) / max(total, 1)
        percent = EXEC_START + (EXEC_END - EXEC_START) * frac
        col = action.column or "rows"
        s.stream_queue.put({
            "type": "progress",
            "stage": "executing",
            "percent": percent,
            "detail": f"{idx + 1}/{total}: {action.action_type} ({col})",
        })

    if s._use_duckdb and s.engine is not None:
        # DuckDB engine doesn't expose per-action callbacks; emit a single mid event.
        if s.stream_queue is not None:
            s.stream_queue.put({
                "type": "progress", "stage": "executing",
                "percent": (EXEC_START + EXEC_END) / 2,
                "detail": f"executing {len(s.plan.actions)} actions via DuckDB",
            })
        df_clean, logs = s.engine.execute(s.plan)
    else:
        df_clean, logs = execute_plan(s.df, s.plan, on_action_start=_on_action)

    s.df_cleaned = df_clean
    s.logs = logs

    # If normalize_column_names ran, update issue column references
    col_map: dict[str, str] = {}
    for action in s.plan.actions:
        if action.action_type == "normalize_column_names":
            col_map = action.parameters.get("col_map", {})
            break
    if col_map:
        for issue in s.issues:
            if issue.column and issue.column in col_map:
                issue.column = col_map[issue.column]

    lines = [f"Executed {len(logs)} step(s):"]
    for lg in logs:
        status = "OK" if lg.success else "FAIL"
        col = lg.column or "rows"
        lines.append(f"  [{status}] {lg.action_type} ({col}) — {lg.message}")
    return _observation(
        f"Executed {len(logs)} step(s).",
        {
            "ok": all(lg.success for lg in logs),
            "tool": "execute_cleaning_plan",
            "step_count": len(logs),
            "logs": [lg.model_dump() for lg in logs],
            "recommended_next_tool": "validate_results",
        },
        lines,
    )


@tool
def validate_results() -> str:
    """Check cleaned vs original for regressions (row drops, null increase, dup increase)."""
    s = _get_session()
    if s is None or s.df is None or s.df_cleaned is None:
        return "ERROR: need both original and cleaned dataframes."

    s.validation = validate_result(s.df, s.df_cleaned, s.issues)
    v = s.validation

    if v.passed:
        return _observation(
            "Validation PASSED — no regressions detected.",
            {
                "ok": True,
                "tool": "validate_results",
                "passed": True,
                "problem_count": 0,
                "metrics": v.metrics_before_after,
                "recommended_next_tool": "save_outputs",
            },
        )

    lines = ["Validation found problems:"]
    for p in v.problems:
        lines.append(f"  - [{p.type}] {p.message}")
    if v.suggestions:
        lines.append("Suggestions:")
        for sug in v.suggestions:
            lines.append(f"  * {sug}")
    return _observation(
        "Validation found problems.",
        {
            "ok": False,
            "tool": "validate_results",
            "passed": False,
            "problem_count": len(v.problems),
            "problems": [p.model_dump() for p in v.problems],
            "suggestions": v.suggestions,
            "metrics": v.metrics_before_after,
            "recommended_next_tool": "save_outputs",
        },
        lines,
    )


@tool
def save_outputs() -> str:
    """Write cleaned CSV + JSON report. FINAL action. Returns saved paths."""
    s = _get_session()
    if s is None or s.task is None:
        return "ERROR: no task context."
    if s.df_cleaned is None:
        if s.df is None:
            return "ERROR: no dataframe to save. Load the dataset first."
        s.df_cleaned = s.df.copy()
    if s.plan is None:
        s.plan = CleaningPlan(actions=[])
    if s.validation is None and s.df is not None and s.df_cleaned is not None:
        s.validation = validate_result(s.df, s.df_cleaned, s.issues)

    if s._use_duckdb and s.engine is not None:
        output_dir = ensure_output_dir(s.task.output_dir)
        cleaned_path = str(output_dir / f"{Path(s.task.input_path).stem}_cleaned.csv")
        s.engine.export_csv(cleaned_path)
    else:
        cleaned_path = write_cleaned_dataframe(
            s.df_cleaned,
            s.task.input_path,
            s.task.output_dir,
        )
    s.cleaned_path = cleaned_path

    report = generate_report(
        s.task,
        s.profile,          # type: ignore[arg-type]
        s.issues,
        s.plan,             # type: ignore[arg-type]
        s.logs,
        s.validation,       # type: ignore[arg-type]
        cleaned_path,
        df_before=s.df,
        df_after=s.df_cleaned,
    )
    s.report = report
    report_path = write_report(report_to_json(report), s.task.output_dir)
    s.report_path = report_path

    return _observation(
        "Outputs saved.",
        {
            "ok": True,
            "tool": "save_outputs",
            "cleaned_output_path": cleaned_path,
            "report_path": report_path,
            "final": True,
        },
        [
            f"Cleaned data saved to: {cleaned_path}",
            f"Report saved to: {report_path}",
        ],
    )


@tool
def ask_user(question: str) -> str:
    """Ask the user for guidance on a high-risk decision (e.g. dropping >20% rows,
    dtype change, unresolved validation failure).

    Args:
        question: A clear, specific question.
    """
    s = _get_session()

    if s is not None and s.checkpoint_queue is not None:
        # Web mode: push to chat queue, block, wait for UI response
        s.checkpoint_queue.put({"type": "ask_user", "question": question})
        s.checkpoint_event.wait()
        s.checkpoint_event.clear()
        response = s.checkpoint_response
    else:
        # CLI mode
        print(f"\n{'='*60}")
        print(f"[Agent asks]: {question}")
        print(f"{'='*60}")
        try:
            response = input("Your response: ").strip()
        except (EOFError, OSError):
            response = ""

    if not response:
        return (
            "User did not reply (empty input or non-interactive mode). "
            "Proceed with the safest option: skip destructive actions, "
            "keep existing data, and save results with warnings."
        )
    return (
        f"USER REPLY: {response}\n"
        "Interpret this as binding guidance and act on it."
    )


@tool
def execute_custom_code(column: str, code: str, reason: str) -> str:
    """Run custom pandas code on one column. CLEANING only — not a viewer.

    Use only when a predefined action would clearly be wrong (e.g. fill age
    with 0 not median; regex-strip HTML before casing; drop outlier rows
    instead of cap). Variables available: df, series, column, pd. Reassigning
    df replaces the dataframe. Calls starting with print/head/info/describe
    are rejected.

    Args:
        column: Exact existing column name.
        code: Pandas cleaning code, e.g. df[column] = df[column].fillna(0)
        reason: Why the predefined action is unsuitable for this column.
    """
    s = _get_session()
    if s is None or s.df is None:
        return "ERROR: no dataset loaded."

    if column not in s.df.columns:
        return f"ERROR: column '{column}' not found. Available: {list(s.df.columns)}"

    # Detect obvious exploration abuse
    code_stripped = code.strip()
    if any(code_stripped.startswith(kw) for kw in ("print(", "print ", "display(", "head(", "info(", "describe(")):
        return (
            "REJECTED: This tool is for data CLEANING, not data viewing. "
            "Use profile_dataset or detect_data_issues to understand the data. "
            "If you need to see sample values, they were already shown in the "
            "profile output. Proceed with the cleaning plan."
        )

    before = _column_snapshot(s.df, column)

    # No `print` here — sandboxed code must not leak debug output to the agent
    # process stdout (which would clutter logs and confuse the LLM observation).
    try:
        s.df = execute_custom_code_sandbox(s.df, code, column=column, timeout=10.0)
    except Exception as exc:
        return f"ERROR executing custom code: {exc}"

    after = _column_snapshot(s.df, column)
    return (
        f"Custom code executed on column '{column}'. Reason: {reason}\n"
        f"Before: {before}\n"
        f"After: {after}"
    )


def _column_snapshot(df: pd.DataFrame, column: str | None) -> dict:
    """Lightweight column snapshot for tool display (independent copy)."""
    if column is None or column not in df.columns:
        return {"row_count": len(df)}
    series = df[column]
    return {
        "row_count": len(df),
        "dtype": str(series.dtype),
        "missing": int(series.isna().sum()),
        "unique": int(series.nunique()),
    }


# ---------------------------------------------------------------------------
# Interactive checkpoint tools (called at 3 mandatory stages in --interactive mode)
# ---------------------------------------------------------------------------


@tool
def discuss_findings() -> str:
    """Interactive checkpoint 1/3: show issues, get user feedback. Call after detect_data_issues."""
    s = _get_session()
    if s is None:
        return "ERROR: agent state not initialized."
    if not s.issues:
        return "No issues found. You can proceed directly to save_outputs."

    # Build display output
    display = [f"\n{'='*60}",
               f"=== [CHECKPOINT 1/3] Issue Detection Results ===",
               f"{'='*60}",
               f"Found {len(s.issues)} issue(s):"]
    for i, issue in enumerate(s.issues, 1):
        col = f" on '{issue.column}'" if issue.column else ""
        display.append(f"  {i}. [{issue.severity}] {issue.issue_type}{col}")
        display.append(f"     {issue.description}")
    display.append(f"{'-'*60}")
    display.append("Your input (e.g. 'ignore #3', 'for column X use approach Y', or 'ok'):")
    display_str = "\n".join(display)

    if s.checkpoint_queue is not None:
        s.checkpoint_queue.put({"type": "checkpoint", "stage": "findings", "output": display_str})
        s.checkpoint_event.wait()
        s.checkpoint_event.clear()
        response = s.checkpoint_response
    else:
        print(display_str)
        try:
            response = input("> ").strip()
        except (EOFError, OSError):
            response = ""

    if not response:
        return (
            "User did not reply (empty input). Proceed with all detected issues."
        )
    return (
        f"USER REPLY: {response}\n"
        "Interpret this as the user's intent for the findings stage and act on it. "
        "If you can't tell, call ask_user — do not fall back to defaults."
    )


@tool
def confirm_plan() -> str:
    """Interactive checkpoint 2/3: show plan, get user approval. Call after build_cleaning_plan."""
    s = _get_session()
    if s is None:
        return "ERROR: agent state not initialized."
    if not s.plan or not s.plan.actions:
        return "No plan to confirm. Proceed to save_outputs."

    display = [f"\n{'='*60}",
               f"=== [CHECKPOINT 2/3] Cleaning Plan Review ===",
               f"{'='*60}",
               f"{len(s.plan.actions)} action(s):"]
    for i, action in enumerate(s.plan.actions, 1):
        col = action.column or "rows"
        display.append(f"  {i}. {action.action_type} ({col}) [risk={action.risk}]")
        display.append(f"     {action.reason}")
    display.append(f"{'-'*60}")
    display.append("Your input (e.g. 'approve', 'skip #3', 'change #2: do X instead', or 'reject'):")
    display_str = "\n".join(display)

    if s.checkpoint_queue is not None:
        s.checkpoint_queue.put({"type": "checkpoint", "stage": "plan", "output": display_str})
        s.checkpoint_event.wait()
        s.checkpoint_event.clear()
        response = s.checkpoint_response
    else:
        print(display_str)
        try:
            response = input("> ").strip()
        except (EOFError, OSError):
            response = ""

    if not response:
        return (
            "User did not reply (empty input). Proceed with the plan as-is."
        )
    return (
        f"USER REPLY: {response}\n"
        "Interpret this naturally. If they want a different strategy "
        "(e.g. 'fill everything with mode'), call execute_custom_code on the "
        "affected columns BEFORE execute_cleaning_plan, then execute remaining "
        "actions. If unclear, call ask_user — do not fall back to defaults."
    )


@tool
def review_results() -> str:
    """Interactive checkpoint 3/3: show cleaned summary, loop until user says 'done'. Call after validate_results."""
    s = _get_session()
    if s is None:
        return "ERROR: agent state not initialized."

    display = [f"\n{'='*60}",
               f"=== [CHECKPOINT 3/3] Cleaning Results Review ===",
               f"{'='*60}"]

    if s.df is not None and s.df_cleaned is not None:
        before_rows = len(s.df)
        after_rows = len(s.df_cleaned)
        dropped = before_rows - after_rows
        drop_pct = f"{dropped} ({dropped/before_rows*100:.1f}%)" if dropped > 0 else "0"

        display.append(f"Rows: {before_rows} → {after_rows} ({drop_pct} dropped)")
        if s.validation:
            v = s.validation
            status = "PASSED" if v.passed else "FAILED"
            display.append(f"Validation: {status}")
            for p in v.problems:
                display.append(f"  - [{p.type}] {p.message}")

        display.append(f"\nColumn changes:")
        for col in s.df.columns:
            if col in s.df_cleaned.columns:
                before_miss = s.df[col].isna().mean()
                after_miss = s.df_cleaned[col].isna().mean()
                if before_miss != after_miss or str(s.df[col].dtype) != str(s.df_cleaned[col].dtype):
                    display.append(f"  {col}: missing {before_miss:.1%} → {after_miss:.1%}, "
                                   f"dtype {s.df[col].dtype} → {s.df_cleaned[col].dtype}")
    elif s.df_cleaned is not None:
        display.append(f"Rows: {len(s.df_cleaned)}")
    else:
        display.append("No cleaned data available yet.")

    display.append(f"{'-'*60}")
    display.append("Your input ('done' to save, 're-clean <col> with: <approach>', or 'show <col>'):")
    display_str = "\n".join(display)

    if s.checkpoint_queue is not None:
        s.checkpoint_queue.put({"type": "checkpoint", "stage": "results", "output": display_str})
        s.checkpoint_event.wait()
        s.checkpoint_event.clear()
        response = s.checkpoint_response
    else:
        print(display_str)
        try:
            response = input("> ").strip()
        except (EOFError, OSError):
            response = ""

    if not response:
        return (
            "User did not reply (empty input). Proceeding to save the cleaned data."
        )
    return (
        f"USER REPLY: {response}\n"
        "Interpret this naturally. If they want a column re-cleaned, call "
        "execute_custom_code, then validate_results, then review_results again. "
        "Only call save_outputs when the user is satisfied. If unclear, ask_user."
    )


# ---------------------------------------------------------------------------
# Tool list (used when constructing the agent)
# ---------------------------------------------------------------------------

ALL_TOOLS = [
    load_dataset,
    profile_dataset,
    detect_data_issues,
    build_cleaning_plan,
    modify_cleaning_plan,
    execute_cleaning_plan,
    execute_custom_code,
    validate_results,
    save_outputs,
    ask_user,
]

# Interactive mode adds the three checkpoint tools
ALL_TOOLS_INTERACTIVE = ALL_TOOLS + [
    discuss_findings,
    confirm_plan,
    review_results,
]

# ---------------------------------------------------------------------------
# ReAct system prompt — gives the LLM autonomy over tool selection & ordering
# ---------------------------------------------------------------------------

_REACT_SYSTEM_PROMPT_BASE = """\
You are an autonomous data cleaning agent. Clean the dataset, then save.

## Rules
- load_dataset: call once. NEVER reload, even after validation warnings —
  reloading wipes all cleaning progress and is the #1 way runs fail.
- ask_user before execute_cleaning_plan if any action has risk="high" or
  would drop >20% of rows.
- If ask_user returns "No user response...", proceed with the safest path
  and call save_outputs. Do not reload.
- save_outputs by step 15. Don't re-profile / re-detect — first pass suffices.
- Validation warnings are NORMAL, NOT errors. A small null increase from
  type coercion (e.g. invalid dates → NaT), or a few rows dropped from
  dedup, is expected. Call save_outputs anyway — the report records it
  and the user decides what to do. Do NOT try to "fix" warnings by
  re-running the pipeline.
- If no issues are detected, skip planning and go straight to save_outputs.
- Prefer the least destructive fix per issue.
- If the user asks to skip, replace, or append plan steps, call
  modify_cleaning_plan before execute_cleaning_plan. Do not merely describe
  the requested change.

## execute_custom_code
Use ONLY when a predefined action would be wrong for one column (e.g. fill
count column with 0 instead of median; strip HTML before title-casing; drop
outlier rows instead of capping; custom date format). Each call costs a step.
NOT a data viewer — calls starting with print/head/info/describe are rejected.
Variables available: df, series, column, pd.
"""

_INTERACTIVE_ADDENDUM = """
## Interactive mode (mandatory checkpoints)
Call these in order; never skip. The user replies in NATURAL LANGUAGE — any
non-empty reply is a real instruction. Interpret intent, do not pattern-match.

1. discuss_findings — right after detect_data_issues.
2. confirm_plan — right after build_cleaning_plan. Common user intents:
   - Approve: "ok" / "go" / "looks good" / "approve" / "yes"
   - Bulk change strategy (e.g. "用众数填充所有缺失" / "fill everything with
     mode" / "use median for numeric"): BEFORE execute_cleaning_plan, call
     modify_cleaning_plan to replace the affected actions, or call
     execute_custom_code if no predefined action fits.
   - Skip specific step: "skip 3" / "don't fill phone" → call
     modify_cleaning_plan with skip_steps.
   - Modify one step ("change #2 to drop outliers"): call
     modify_cleaning_plan with replace_actions, or execute_custom_code if no
     predefined action fits.
   - Reject / restart: ask for clarification, then re-plan.
3. review_results — right after validate_results. On "re-clean <col> with X"
   call execute_custom_code, then validate_results, then review_results
   again. Loop until the user says they're done.

Rules:
- "No response" only means literally empty input. Any text is a real reply.
- If you can't tell what the user wants, call ask_user for clarification —
  do NOT silently fall back to defaults.
"""

# Language-specific instructions for the system prompt
_LANGUAGE_INSTRUCTIONS = {
    "en": "You MUST communicate in English. All your thoughts, questions, and explanations must be in English.",
    "zh": "你必须用中文与用户沟通。所有的思考、问题、说明都必须使用中文。请用自然流畅的中文表达。",
}

# Conversational tone instructions for the Web UI (chat interface)
_CONVERSATIONAL_INSTRUCTIONS = """
## Style
Concise, colleague-tone. Bullet points for findings. Specific questions only.
Markdown supported.
"""


def _build_system_prompt(interactive: bool, language: str) -> str:
    """Build the full system prompt from composable parts.

    Order matters: stable parts first so OpenAI / DeepSeek prefix caching
    can hit on every step after the first. Variable parts (mode, language)
    go last.
    """
    parts = [_REACT_SYSTEM_PROMPT_BASE, _CONVERSATIONAL_INSTRUCTIONS]
    if interactive:
        parts.append(_INTERACTIVE_ADDENDUM)
    if language != "en" and language in _LANGUAGE_INSTRUCTIONS:
        parts.append(_LANGUAGE_INSTRUCTIONS[language])
    return "\n\n".join(parts)


# Backward-compatible aliases
REACT_SYSTEM_PROMPT = _build_system_prompt(interactive=False, language="en")
REACT_SYSTEM_PROMPT_INTERACTIVE = _build_system_prompt(interactive=True, language="en")


# ---------------------------------------------------------------------------
# Agent factory and public runner
# ---------------------------------------------------------------------------


def _build_chat_openai(
    model_name: str = "deepseek-chat", streaming: bool = True
) -> ChatDeepSeek:
    """Build a ChatDeepSeek client, respecting OPENAI_API_KEY / OPENAI_BASE_URL."""
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
    # max_tokens caps natural-language thoughts only; tool-call JSON is unaffected.

    class _NoReasoningDeepSeek(ChatDeepSeek):
        """ChatDeepSeek that strips reasoning_content from responses to avoid LangGraph errors."""
        def _create_chat_result(self, response, generation_info=None):
            chat_result = super()._create_chat_result(response, generation_info)
            for gen in chat_result.generations:
                msg = gen.message
                if isinstance(msg, AIMessage):
                    msg.additional_kwargs.pop("reasoning_content", None)
            return chat_result

        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            from langchain_core.messages import AIMessage as _AIM
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            # DeepSeek requires reasoning_content to be passed back for all assistant messages
            if isinstance(input_, list):
                for i, msg in enumerate(input_):
                    if isinstance(msg, _AIM) and 'reasoning_content' in msg.additional_kwargs:
                        payload["messages"][i]["reasoning_content"] = msg.additional_kwargs["reasoning_content"]
            return payload

    return _NoReasoningDeepSeek(
        model=model_name,
        api_key=api_key,
        api_base=base_url,
        temperature=0,
        streaming=streaming,
        max_tokens=500,
    )


def create_cleaning_agent(
    model_name: str = "deepseek-chat",
    streaming: bool = True,
    system_prompt: str | None = None,
    language: str = "en",
):
    """Build a LangGraph ReAct agent with all data-cleaning tools.

    Args:
        model_name: LLM model name.
        streaming: Whether the LLM should stream tokens.
        system_prompt: Override the default ReAct system prompt.
        language: "en" for English, "zh" for Chinese.
    """
    llm = _build_chat_openai(model_name, streaming=streaming)
    is_interactive = system_prompt is not None and "Interactive mode" in system_prompt
    tools = ALL_TOOLS_INTERACTIVE if is_interactive else ALL_TOOLS
    prompt = system_prompt or _build_system_prompt(interactive=is_interactive, language=language)
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=prompt,
        version="v2",
    )


# ANSI escape codes — disabled when stdout isn't a terminal (e.g. piped to a file
# or run from CI), so logs stay clean.
_USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
_CYAN = "\033[36m" if _USE_COLOR else ""
_GREEN = "\033[32m" if _USE_COLOR else ""
_YELLOW = "\033[33m" if _USE_COLOR else ""
_RESET = "\033[0m" if _USE_COLOR else ""
_BOLD = "\033[1m" if _USE_COLOR else ""


def _run_streaming(
    agent_graph,
    prompt: str,
) -> None:
    """Run the agent with token-level streaming output.

    Uses stream_mode="messages" to get individual message chunks
    (AIMessageChunk for tokens, ToolMessage for results) and renders
    them in real time with Thought/Action/Observation labels.
    """
    print(f"\n{_BOLD}{_CYAN}{'='*60}{_RESET}")
    print(f"{_BOLD}{_CYAN}  Data Cleaning Agent - ReAct Trace{_RESET}")
    print(f"{_BOLD}{_CYAN}{'='*60}{_RESET}\n")

    round_num = 0
    tool_count = 0
    in_thought = False

    try:
        for msg, metadata in agent_graph.stream(
            {"messages": [HumanMessage(content=prompt)]},
            config={"recursion_limit": 50},
            stream_mode="messages",
        ):
            node = metadata.get("langgraph_node", "")

            # ---- LLM token chunk (streaming thought) ----
            if node == "agent":
                content = getattr(msg, "content", "")
                tool_calls = getattr(msg, "tool_calls", [])

                # Tool call detected — LLM decided to act
                if tool_calls:
                    valid_calls = [tc for tc in tool_calls if tc.get("name")]
                    if valid_calls:
                        if in_thought:
                            sys.stdout.write("\n")
                            sys.stdout.flush()
                            in_thought = False
                        for tc in valid_calls:
                            tool_count += 1
                            tool_name = tc.get("name", "?")
                            tool_args = tc.get("args", {})
                            args_str = ", ".join(
                                f"{k}={repr(v)[:60]}" for k, v in tool_args.items()
                            )
                            print(f"\n{_YELLOW}  TOOL #{tool_count}{_RESET}  {_BOLD}{tool_name}{_RESET}({args_str})")
                        continue

                # Text content — stream token by token
                if content:
                    if not in_thought:
                        round_num += 1
                        print(f"{_GREEN}  ROUND {round_num}{_RESET}  ", end="")
                        in_thought = True
                    # Print only new content (not the full accumulated content)
                    if isinstance(content, str):
                        sys.stdout.write(content)
                        sys.stdout.flush()

            # ---- Tool result (observation) ----
            elif node == "tools":
                if in_thought:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    in_thought = False
                result_text = str(getattr(msg, "content", ""))
                # Truncate long results for display
                if len(result_text) > 300:
                    result_text = result_text[:300] + f"\n  ... ({len(result_text)} chars total)"
                # Indent multi-line results
                indented = "\n".join(f"           {line}" for line in result_text.split("\n"))
                print(f"{_CYAN}  RESULT{_RESET}   {indented}")

    except Exception as e:
        if in_thought:
            sys.stdout.write("\n")
            sys.stdout.flush()
        print(f"\n{_YELLOW}  Stream ended: {e}{_RESET}")

    # Ensure final newline
    if in_thought:
        sys.stdout.write("\n")
        sys.stdout.flush()

    print(f"\n{_BOLD}{_CYAN}{'='*60}{_RESET}\n")


def _run_non_streaming(agent_graph, prompt: str) -> dict:
    """Run the agent without streaming (fallback mode). Returns final state."""
    print("\n--- Agent execution start (non-streaming) ---\n")
    step = 0
    final_messages = None
    try:
        for chunk in agent_graph.stream(
            {"messages": [HumanMessage(content=prompt)]},
            config={"recursion_limit": 50},
            stream_mode="updates",
        ):
            step += 1
            for _node_name, node_output in chunk.items():
                messages_in_step = node_output.get("messages", [])
                final_messages = messages_in_step
                for msg in messages_in_step:
                    msg_type = getattr(msg, "type", "?")
                    if msg_type == "ai":
                        content = getattr(msg, "content", "")
                        tool_calls = getattr(msg, "tool_calls", [])
                        if content:
                            print(f"[Step {step}] {content[:200]}")
                        if tool_calls:
                            for tc in tool_calls:
                                print(f"[Step {step}] -> {tc.get('name', '?')}(...)")
                    elif msg_type == "tool":
                        print(f"[Step {step}] <- {str(msg.content)[:200]}")
    except Exception as e:
        print(f"\nStream ended: {e}")
    print(f"\n--- Agent execution end ({step} steps) ---\n")
    return final_messages or {}


def _run_web_streaming(
    agent_graph,
    prompt: str,
) -> None:
    """Run the agent and push every event to the current session's stream queue."""
    s = _get_session()
    if s is None or s.stream_queue is None:
        raise RuntimeError("_run_web_streaming requires an active session with a stream_queue.")
    q = s.stream_queue

    q.put({"type": "header", "content": "Data Cleaning Agent - ReAct Trace"})

    round_num = 0
    tool_count = 0
    in_thought = False
    thought_buffer: list[str] = []

    def _flush_thought():
        nonlocal in_thought
        if thought_buffer:
            text = "".join(thought_buffer)
            thought_buffer.clear()
            in_thought = False
            q.put({"type": "thought_content", "content": text})

    try:
        for msg, metadata in agent_graph.stream(
            {"messages": [HumanMessage(content=prompt)]},
            config={"recursion_limit": 50},
            stream_mode="messages",
        ):
            # Cooperative cancel: bail out before processing this chunk if the
            # user clicked Stop. We can't kill an in-flight LLM API call but we
            # can stop everything that comes after it.
            if s.stop_event.is_set():
                _flush_thought()
                q.put({"type": "stopped"})
                return

            node = metadata.get("langgraph_node", "")

            if node == "agent":
                content = getattr(msg, "content", "")
                tool_calls = getattr(msg, "tool_calls", [])

                if tool_calls:
                    _flush_thought()
                    valid_calls = [tc for tc in tool_calls if tc.get("name")]
                    for tc in valid_calls:
                        tool_count += 1
                        tool_name = tc.get("name", "?")
                        tool_args = tc.get("args", {})
                        q.put({
                            "type": "tool_call",
                            "count": tool_count,
                            "name": tool_name,
                            "args": tool_args,
                        })
                        _emit_progress(tool_name)

                if content and isinstance(content, str):
                    if not in_thought:
                        round_num += 1
                        q.put({"type": "thought_start", "round": round_num})
                        in_thought = True
                    thought_buffer.append(content)

            elif node == "tools":
                _flush_thought()
                result_text = str(getattr(msg, "content", ""))
                q.put({"type": "tool_result", "content": result_text})

        _flush_thought()
    except Exception as e:
        _flush_thought()
        q.put({"type": "error", "content": str(e)})
        return

    if not (s.cleaned_path and s.report_path):
        q.put({
            "type": "error",
            "content": (
                "Agent finished before saving outputs. No cleaned data was "
                "produced for this run."
            ),
        })
        return
    if not (Path(s.cleaned_path).exists() and Path(s.report_path).exists()):
        q.put({
            "type": "error",
            "content": (
                "Agent reported output paths, but the cleaned CSV or report "
                "file is missing on disk."
            ),
        })
        return
    q.put({"type": "done"})


def run_web_agent(
    task: TaskContext,
    session_id: str,
    interactive: bool = False,
    model_name: str = "deepseek-chat",
    use_duckdb: bool | str = "auto",
    language: str = "en",
) -> queue.Queue:
    """Launch the cleaning agent in a background thread, returning an event queue.

    Each call registers a fresh AgentSession keyed by `session_id`, so multiple
    browser tabs can run concurrently. The session lives until the next call
    with the same id (which overwrites it) or until process exit.
    """
    from threading import Thread

    session = AgentSession(task)
    event_queue: queue.Queue = queue.Queue()
    session.stream_queue = event_queue
    session.checkpoint_queue = event_queue
    if isinstance(use_duckdb, bool):
        session._force_duckdb = use_duckdb
    _sessions[session_id] = session

    system_prompt = _build_system_prompt(interactive=interactive, language=language)
    agent_graph = create_cleaning_agent(
        model_name=model_name, streaming=True, system_prompt=system_prompt, language=language,
    )

    if interactive:
        prompt = (
            f"Please clean the dataset at: {task.input_path}\n"
            f"User instruction: {task.user_instruction}\n"
            f"Save all outputs to the directory: {task.output_dir}\n\n"
            f"You are in INTERACTIVE mode. Start by loading the dataset, "
            f"then profile, detect issues, and call discuss_findings. "
            f"After getting user feedback, proceed to build a plan and "
            f"call confirm_plan. After execution, call review_results. "
            f"Only call save_outputs when the user says they are satisfied."
        )
    else:
        prompt = (
            f"Please clean the dataset at: {task.input_path}\n"
            f"User instruction: {task.user_instruction}\n"
            f"Save all outputs to the directory: {task.output_dir}\n\n"
            f"Start by loading the dataset, then profile it, detect issues, "
            f"build and execute a cleaning plan if needed, validate, and save."
        )

    def _agent_thread() -> None:
        _set_thread_session(session_id)
        try:
            _run_web_streaming(agent_graph, prompt)
        finally:
            if session.engine is not None:
                session.engine.close()

    t = Thread(target=_agent_thread, daemon=True)
    t.start()
    return event_queue


def run_with_langchain(
    task: TaskContext,
    model_name: str = "deepseek-chat",
    use_duckdb: bool | str = "auto",
    streaming: bool = True,
    interactive: bool = False,
) -> CleaningReport:
    """Entry point: run the full agent pipeline via LangGraph ReAct agent.

    Args:
        task: TaskContext with input_path, output_dir, user_instruction.
        model_name: LLM model name (default: deepseek-chat).
        use_duckdb: 'auto' (>=100MB CSV), True (force DuckDB), False (pandas).
        streaming: Enable token-level streaming output (default True).
        interactive: Enable 3-stage human-in-the-loop checkpoints
                     (discuss_findings, confirm_plan, review_results).

    Returns:
        CleaningReport with profile, issues, plan, logs, validation, output path.
    """
    # CLI runs in the calling thread, so wire it to a session via threading.local.
    cli_session_id = "__cli__"
    session = AgentSession(task)
    if isinstance(use_duckdb, bool):
        session._force_duckdb = use_duckdb
    _sessions[cli_session_id] = session
    _set_thread_session(cli_session_id)

    system_prompt = REACT_SYSTEM_PROMPT_INTERACTIVE if interactive else REACT_SYSTEM_PROMPT
    agent_graph = create_cleaning_agent(model_name, streaming=streaming, system_prompt=system_prompt)

    if interactive:
        prompt = (
            f"Please clean the dataset at: {task.input_path}\n"
            f"User instruction: {task.user_instruction}\n"
            f"Save all outputs to the directory: {task.output_dir}\n\n"
            f"You are in INTERACTIVE mode. Start by loading the dataset, "
            f"then profile, detect issues, and call discuss_findings. "
            f"After getting user feedback, proceed to build a plan and "
            f"call confirm_plan. After execution, call review_results. "
            f"Only call save_outputs when the user says they are satisfied."
        )
    else:
        prompt = (
            f"Please clean the dataset at: {task.input_path}\n"
            f"User instruction: {task.user_instruction}\n"
            f"Save all outputs to the directory: {task.output_dir}\n\n"
            f"Start by loading the dataset, then profile it, detect issues, "
            f"build and execute a cleaning plan if needed, validate, and save."
        )

    if streaming:
        _run_streaming(agent_graph, prompt)
    else:
        _run_non_streaming(agent_graph, prompt)

    # Print summary
    print("=" * 60)
    print("Data Cleaning Agent (LangChain ReAct) - Completed")
    print("=" * 60)
    print(f"Output dir : {task.output_dir}")
    print("=" * 60 + "\n")

    if session.report is None:
        raise RuntimeError(
            "Agent finished without producing a report. "
            "The agent may have stopped before calling save_outputs."
        )

    # Clean up DuckDB engine if used
    if session.engine is not None:
        session.engine.close()

    return session.report
