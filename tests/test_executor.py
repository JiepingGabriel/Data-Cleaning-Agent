"""Smoke tests for executor action handlers.

These exercise the deterministic pieces of the pipeline. They do NOT call any
LLM and run in <1s. Goal: catch regressions in cleaning logic when adding new
detectors / actions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_cleaning_agent.executor import (
    _exec_with_timeout,
    _EXECUTOR_REGISTRY,
    execute_custom_code_sandbox,
    execute_plan,
)
from data_cleaning_agent.models import CleaningAction, CleaningPlan


def _action(
    action_type: str,
    column: str | None = None,
    step: int = 1,
    **params,
) -> CleaningAction:
    return CleaningAction(
        step=step,
        action_type=action_type,
        column=column,
        risk="low",
        reason="test",
        parameters=params,
    )


class TestDropDuplicates:
    def test_drops_exact_duplicate_rows(self):
        df = pd.DataFrame({"x": [1, 2, 2, 3], "y": ["a", "b", "b", "c"]})
        out, _logs = execute_plan(df, CleaningPlan(actions=[_action("drop_duplicate_rows")]))
        assert len(out) == 3
        assert list(out["x"]) == [1, 2, 3]


class TestFillMissing:
    def test_fill_numeric_with_median(self):
        df = pd.DataFrame({"age": [10.0, 20.0, np.nan, 30.0]})
        out, _ = execute_plan(
            df, CleaningPlan(actions=[_action("fill_missing_numeric_median", "age")])
        )
        assert out["age"].isna().sum() == 0
        # median of [10,20,30] = 20
        assert out.loc[2, "age"] == 20.0

    def test_fill_text_with_mode(self):
        df = pd.DataFrame({"city": ["NY", "NY", None, "LA"]})
        out, _ = execute_plan(
            df, CleaningPlan(actions=[_action("fill_missing_text_mode", "city")])
        )
        assert out["city"].isna().sum() == 0
        assert out.loc[2, "city"] == "NY"

    def test_fill_text_with_constant_for_identifiers(self):
        df = pd.DataFrame({"phone": ["13800138000", None, "13800138001"]})
        out, _ = execute_plan(
            df,
            CleaningPlan(actions=[
                _action("fill_missing_text_constant", "phone", value="Unknown"),
            ]),
        )
        assert out["phone"].isna().sum() == 0
        assert out.loc[1, "phone"] == "Unknown"


class TestNormalizeText:
    def test_strips_and_title_cases(self):
        df = pd.DataFrame({"name": [" alice ", "BOB", "charlie smith"]})
        out, _ = execute_plan(
            df, CleaningPlan(actions=[_action("normalize_text", "name")])
        )
        assert list(out["name"]) == ["Alice", "Bob", "Charlie Smith"]


class TestCapOutliers:
    def test_caps_iqr_outliers(self, numeric_series_with_outliers):
        df = pd.DataFrame({"v": numeric_series_with_outliers})
        # cap_outliers_iqr expects the planner-computed bounds via parameters.
        out, _ = execute_plan(
            df,
            CleaningPlan(actions=[
                _action("cap_outliers_iqr", "v", lower_bound=0.0, upper_bound=20.0),
            ]),
        )
        # The 9999 outlier should be clipped to 20.0
        assert out["v"].max() == 20.0
        # Non-outliers unchanged
        assert out["v"].iloc[0] == 10.0

    def test_recomputes_iqr_bounds_at_execution_time(self):
        df = pd.DataFrame({"income": [50000, 60000, 150000, 80000, 60000, 60000, 30000, 75000, 999999, 55000]})
        out, _ = execute_plan(
            df,
            CleaningPlan(actions=[
                _action(
                    "cap_outliers_iqr",
                    "income",
                    lower_bound=10000.0,
                    upper_bound=120000.0,
                    recompute_bounds=True,
                ),
            ]),
        )
        assert out["income"].max() == 112500.0


class TestNormalizeColumnNames:
    def test_lowercases_and_underscores_spaces(self):
        df = pd.DataFrame({"First Name": [1], "Email Address": [2]})
        col_map = {"First Name": "first_name", "Email Address": "email_address"}
        out, _ = execute_plan(
            df,
            CleaningPlan(actions=[_action("normalize_column_names", col_map=col_map)]),
        )
        assert list(out.columns) == ["first_name", "email_address"]


class TestRegistryCoverage:
    """Guard: every action type registered must be callable with a minimal action."""

    @pytest.mark.parametrize("action_type", list(_EXECUTOR_REGISTRY.keys()))
    def test_handler_is_callable(self, action_type):
        handler = _EXECUTOR_REGISTRY[action_type]
        assert callable(handler), f"{action_type} handler is not callable"


class TestExecWithTimeout:
    def test_normal_code_runs(self):
        local_vars = {}
        _exec_with_timeout("y = 21 * 2", {}, local_vars, timeout=1.0)
        assert local_vars["y"] == 42

    def test_timeout_raises(self):
        with pytest.raises(TimeoutError):
            _exec_with_timeout("while True: pass", {}, {}, timeout=0.3)

    def test_user_exception_propagates(self):
        with pytest.raises(ZeroDivisionError):
            _exec_with_timeout("1/0", {}, {}, timeout=1.0)


class TestCustomCodeSandbox:
    def test_runs_cleaning_code_in_subprocess(self):
        df = pd.DataFrame({"city": [" ny ", None, "LA"]})
        out = execute_custom_code_sandbox(
            df,
            "df[column] = df[column].fillna('unknown').str.strip().str.upper()",
            column="city",
            timeout=3.0,
        )
        assert list(out["city"]) == ["NY", "UNKNOWN", "LA"]

    def test_rejects_imports_before_launch(self):
        df = pd.DataFrame({"x": [1]})
        with pytest.raises(ValueError, match="Import"):
            execute_custom_code_sandbox(df, "import os\ndf['x'] = 2", column="x")

    def test_rejects_file_writes(self):
        df = pd.DataFrame({"x": [1]})
        with pytest.raises(ValueError, match="to_csv"):
            execute_custom_code_sandbox(df, "df.to_csv('/tmp/leak.csv')", column="x")


class TestPerActionProgressCallback:
    def test_callback_invoked_for_each_action(self):
        df = pd.DataFrame({"x": [1, 1, 2, 2, 3]})
        plan = CleaningPlan(
            actions=[
                _action("drop_duplicate_rows", step=1),
                _action("drop_duplicate_rows", step=2),
            ]
        )
        calls: list[tuple[int, int, str]] = []
        execute_plan(
            df, plan, on_action_start=lambda i, n, a: calls.append((i, n, a.action_type))
        )
        assert len(calls) == 2
        assert calls[0] == (0, 2, "drop_duplicate_rows")
        assert calls[1] == (1, 2, "drop_duplicate_rows")

    def test_callback_exception_does_not_break_execution(self):
        df = pd.DataFrame({"x": [1, 1, 2]})
        plan = CleaningPlan(actions=[_action("drop_duplicate_rows")])

        def boom(*args, **kwargs):
            raise RuntimeError("callback failed")

        out, _ = execute_plan(df, plan, on_action_start=boom)
        # Execution should still produce a deduped result
        assert len(out) == 2
