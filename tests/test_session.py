"""Tests for the session-state refactor.

Verifies that multiple AgentSession / UISession instances are isolated and that
the threading.local lookup works as expected.
"""
from __future__ import annotations

import queue
import threading
import time

import pandas as pd
import pytest

from data_cleaning_agent.agents_langchain import (
    AgentSession,
    _get_session,
    _run_web_streaming,
    _sessions,
    _set_thread_session,
    get_output_files,
    get_preview_dataframes,
    modify_cleaning_plan,
    request_stop,
    submit_checkpoint_response,
)
from data_cleaning_agent.models import CleaningAction, CleaningPlan, TaskContext
from data_cleaning_agent.web_ui import _df_for_preview


def _make_session(sid: str) -> AgentSession:
    task = TaskContext(input_path="/tmp/x.csv", output_dir="/tmp/out", user_instruction="")
    s = AgentSession(task)
    _sessions[sid] = s
    return s


class TestSessionRegistry:
    def setup_method(self):
        _sessions.clear()

    def test_two_sessions_isolated(self):
        a = _make_session("A")
        b = _make_session("B")
        a.df = "dataframe-A"
        b.df = "dataframe-B"
        assert _sessions["A"].df == "dataframe-A"
        assert _sessions["B"].df == "dataframe-B"

    def test_get_session_uses_threading_local(self):
        _make_session("X")
        _set_thread_session("X")
        assert _get_session() is _sessions["X"]

    def test_get_session_returns_none_without_binding(self):
        # Fresh thread, no _set_thread_session call → no session
        result_box: list = []

        def runner():
            result_box.append(_get_session())

        t = threading.Thread(target=runner)
        t.start()
        t.join()
        assert result_box[0] is None


class TestRequestStop:
    def setup_method(self):
        _sessions.clear()

    def test_sets_stop_event(self):
        s = _make_session("S1")
        assert not s.stop_event.is_set()
        request_stop("S1")
        assert s.stop_event.is_set()
        # Also unblocks any checkpoint wait
        assert s.checkpoint_event.is_set()

    def test_unknown_session_id_no_crash(self):
        request_stop("nonexistent")  # should silently no-op


class TestSubmitCheckpointResponse:
    def setup_method(self):
        _sessions.clear()

    def test_delivers_response_and_unblocks_event(self):
        s = _make_session("S2")
        assert s.checkpoint_response == ""
        assert not s.checkpoint_event.is_set()

        # Reader thread waits on event then reads response
        seen: list = []

        def reader():
            s.checkpoint_event.wait(timeout=1.0)
            seen.append(s.checkpoint_response)

        t = threading.Thread(target=reader)
        t.start()
        time.sleep(0.05)  # let reader park
        ok = submit_checkpoint_response("S2", "approve")
        t.join(timeout=1.0)
        assert ok is True
        assert seen == ["approve"]

    def test_unknown_session_returns_false(self):
        assert submit_checkpoint_response("ghost", "anything") is False


class TestWebSessionOutputs:
    def setup_method(self):
        _sessions.clear()

    def test_output_files_are_current_session_only(self, tmp_path):
        cleaned = tmp_path / "current_cleaned.csv"
        report = tmp_path / "cleaning_report.json"
        cleaned.write_text("x\n1\n", encoding="utf-8")
        report.write_text("{}", encoding="utf-8")

        s = _make_session("WEB")
        s.cleaned_path = str(cleaned)
        s.report_path = str(report)

        assert get_output_files("WEB") == (str(cleaned), str(report))
        assert get_output_files("MISSING") == (None, None)

    def test_preview_falls_back_to_saved_cleaned_csv(self, tmp_path):
        original = tmp_path / "dirty.csv"
        cleaned = tmp_path / "dirty_cleaned.csv"
        pd.DataFrame({"x": [" raw "]}).to_csv(original, index=False)
        pd.DataFrame({"x": ["Raw"]}).to_csv(cleaned, index=False)

        s = _make_session("PREVIEW")
        s.task.input_path = str(original)
        s.cleaned_path = str(cleaned)
        s.df = None
        s.df_cleaned = None

        before, after = get_preview_dataframes("PREVIEW", n=10)

        assert before is not None
        assert after is not None
        assert before.loc[0, "x"] == " raw "
        assert after.loc[0, "x"] == "Raw"

    def test_web_streaming_errors_if_agent_finishes_without_outputs(self):
        class EmptyGraph:
            def stream(self, *_args, **_kwargs):
                return iter(())

        s = _make_session("NO_OUTPUTS")
        s.stream_queue = queue.Queue()
        _set_thread_session("NO_OUTPUTS")

        _run_web_streaming(EmptyGraph(), "prompt")

        events = []
        while not s.stream_queue.empty():
            events.append(s.stream_queue.get_nowait()["type"])

        assert "error" in events
        assert "done" not in events

    def test_preview_marks_edits_by_id_not_row_position(self):
        before = pd.DataFrame(
            {
                "id": [1, 1, 2, 3],
                "name": ["Alice", "Alice", "Bob", "Charlie"],
                "age": [28, 28, 35, -5],
            }
        )
        after = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "name": ["Alice", "Bob", "Charlie"],
                "age": [28, 35, 17.5],
            }
        )

        preview = _df_for_preview(after, compare_to=before)

        assert preview.loc[1, "name"] == "Bob"
        assert preview.loc[2, "age"] == "▸ 17.5"

    def test_preview_normalizes_date_values_before_marking_edits(self):
        before = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "order_date": ["2024-01-15", "2024/02/20", "invalid-date"],
            }
        )
        after = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "order_date": pd.to_datetime(
                    ["2024-01-15", "2024-02-20", None],
                    format="mixed",
                ),
            }
        )

        preview = _df_for_preview(after, compare_to=before)

        assert preview.loc[0, "order_date"] == "2024-01-15"
        assert preview.loc[1, "order_date"] == "2024-02-20"
        assert preview.loc[2, "order_date"] == "▸ (missing)"


class TestModifyCleaningPlanTool:
    def setup_method(self):
        _sessions.clear()

    def test_skip_and_replace_plan_steps(self):
        s = _make_session("PLAN")
        s.plan = CleaningPlan(
            actions=[
                CleaningAction(
                    step=1,
                    action_type="drop_duplicate_rows",
                    risk="low",
                    reason="drop dupes",
                ),
                CleaningAction(
                    step=2,
                    action_type="fill_missing_text_mode",
                    column="city",
                    risk="medium",
                    reason="fill city",
                ),
            ]
        )
        _set_thread_session("PLAN")

        result = modify_cleaning_plan.invoke(
            {
                "skip_steps": [1],
                "replace_actions": [
                    {
                        "replace_step": 2,
                        "action_type": "normalize_text",
                        "column": "city",
                        "parameters": {},
                        "reason": "user wants normalization only",
                        "risk": "low",
                    }
                ],
                "reason": "user feedback",
            }
        )

        assert "STRUCTURED_RESULT" in result
        assert len(s.plan.actions) == 1
        assert s.plan.actions[0].step == 1
        assert s.plan.actions[0].action_type == "normalize_text"
