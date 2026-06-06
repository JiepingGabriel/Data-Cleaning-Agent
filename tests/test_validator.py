from __future__ import annotations

import pandas as pd

from data_cleaning_agent.models import DataIssue
from data_cleaning_agent.validator import validate_result


def test_invalid_datetime_coercion_to_missing_is_expected_not_regression():
    before = pd.DataFrame({"order_date": ["2024-01-01", "invalid-date"]})
    after = pd.DataFrame({"order_date": ["2024-01-01", pd.NA]})
    issues = [
        DataIssue(
            issue_type="invalid_datetime",
            column="order_date",
            severity="medium",
            description="invalid date",
            evidence={"invalid_count": 1, "ratio": 0.5},
        )
    ]

    validation = validate_result(before, after, issues)

    assert validation.passed is True
    assert validation.problems == []


def test_invalid_datetime_allowance_uses_after_row_count_after_dedup():
    before = pd.DataFrame({
        "id": [1, 1, 2, 3],
        "order_date": ["2024-01-01", "2024-01-01", "invalid-date", "2024-02-01"],
    })
    after = pd.DataFrame({
        "id": [1, 2, 3],
        "order_date": ["2024-01-01", pd.NA, "2024-02-01"],
    })
    issues = [
        DataIssue(
            issue_type="invalid_datetime",
            column="order_date",
            severity="medium",
            description="invalid date",
            evidence={"invalid_count": 1, "ratio": 1 / 4},
        )
    ]

    validation = validate_result(before, after, issues)

    assert validation.passed is True
    assert validation.problems == []
