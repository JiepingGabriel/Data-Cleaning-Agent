from __future__ import annotations

from data_cleaning_agent.models import DataIssue
from data_cleaning_agent.planner import build_plan


def test_missing_identifier_uses_constant_not_mode():
    plan = build_plan([
        DataIssue(
            issue_type="missing_values",
            column="phone",
            severity="medium",
            description="missing phone",
            evidence={"candidate_type": "string", "missing_ratio": 0.3},
        )
    ])

    assert len(plan.actions) == 1
    action = plan.actions[0]
    assert action.action_type == "fill_missing_text_constant"
    assert action.parameters["value"] == "Unknown"


def test_outlier_actions_recompute_bounds_after_prior_cleaning_steps():
    plan = build_plan([
        DataIssue(
            issue_type="numeric_outliers",
            column="income",
            severity="medium",
            description="outlier income",
            evidence={"lower_bound": 10000.0, "upper_bound": 120000.0},
        )
    ])

    assert plan.actions[0].parameters["recompute_bounds"] is True
