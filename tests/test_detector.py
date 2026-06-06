"""Smoke tests for the issue detector."""
from __future__ import annotations

import pandas as pd
import pytest

from data_cleaning_agent.detector import detect_issues
from data_cleaning_agent.profiling import profile_dataframe


def _detect(df: pd.DataFrame):
    profile = profile_dataframe(df)
    return detect_issues(df, profile)


def _issue_types(issues) -> set[str]:
    return {i.issue_type for i in issues}


class TestMissingValues:
    def test_detects_missing(self):
        df = pd.DataFrame({"x": [1, None, 3, None]})
        types = _issue_types(_detect(df))
        assert "missing_values" in types

    def test_no_false_positive_when_complete(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4]})
        types = _issue_types(_detect(df))
        assert "missing_values" not in types


class TestDuplicates:
    def test_detects_duplicate_rows(self):
        df = pd.DataFrame({"x": [1, 1, 2, 2], "y": ["a", "a", "b", "b"]})
        types = _issue_types(_detect(df))
        assert "duplicate_rows" in types


class TestOutliers:
    def test_detects_iqr_outlier(self):
        df = pd.DataFrame({"v": [10.0, 11.0, 12.0, 11.5, 10.5, 9999.0]})
        types = _issue_types(_detect(df))
        # Could be reported as outliers_iqr or outliers_zscore; either is a real signal
        assert types & {"numeric_outliers", "outliers_iqr", "outliers_zscore"}


class TestTextFormat:
    def test_detects_whitespace_or_case_inconsistency(self):
        df = pd.DataFrame({"name": ["alice", " Alice ", "ALICE", "alice"]})
        issues = _detect(df)
        # Either text_format_inconsistency or similar
        msgs = [i.issue_type for i in issues if i.column == "name"]
        assert any("text" in t or "format" in t for t in msgs)


class TestKitchenSink:
    """Run the dirty_df fixture end-to-end and verify a sane issue count."""

    def test_finds_multiple_issues(self, dirty_df):
        issues = _detect(dirty_df)
        types = _issue_types(issues)
        # Smoke check: dirty fixture should flag missing + outlier + at least 1 other
        assert "missing_values" in types
        assert types & {"numeric_outliers", "outliers_iqr", "outliers_zscore"}
        assert len(issues) >= 3
