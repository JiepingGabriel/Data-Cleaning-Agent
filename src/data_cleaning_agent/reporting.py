from __future__ import annotations

import pandas as pd

from .detector import detect_issues
from .executor import ExecutionLog
from .models import (
    CleaningPlan,
    CleaningReport,
    DataIssue,
    DataProfile,
    TaskContext,
    ValidationResult,
)
from .profiling import profile_dataframe


def generate_report(
    task: TaskContext,
    profile: DataProfile,
    issues: list[DataIssue],
    plan: CleaningPlan,
    logs: list[ExecutionLog],
    validation: ValidationResult,
    cleaned_path: str,
    df_before: pd.DataFrame | None = None,
    df_after: pd.DataFrame | None = None,
) -> CleaningReport:
    profile_after: DataProfile | None = None
    unresolved_issues: list[DataIssue] = []
    if df_after is not None:
        profile_after = profile_dataframe(df_after)
        unresolved_issues = detect_issues(df_after, profile_after)

    action_impact = [_impact_from_log(log) for log in logs]
    change_summary = _build_change_summary(profile, profile_after, issues, unresolved_issues)

    return CleaningReport(
        task=task,
        profile_before=profile,
        profile_after=profile_after,
        issues=issues,
        unresolved_issues=unresolved_issues,
        plan=plan,
        execution_logs=logs,
        action_impact=action_impact,
        change_summary=change_summary,
        validation=validation,
        cleaned_output_path=cleaned_path,
    )


def report_to_json(report: CleaningReport) -> str:
    return report.model_dump_json(indent=2, ensure_ascii=False)


def _impact_from_log(log: ExecutionLog) -> dict:
    before = log.before_summary or {}
    after = log.after_summary or {}
    impact = {
        "step": log.step,
        "action_type": log.action_type,
        "column": log.column,
        "success": log.success,
        "message": log.message,
        "row_count_before": before.get("row_count"),
        "row_count_after": after.get("row_count"),
    }
    if "missing" in before or "missing" in after:
        impact["missing_before"] = before.get("missing")
        impact["missing_after"] = after.get("missing")
        if before.get("missing") is not None and after.get("missing") is not None:
            impact["missing_delta"] = after["missing"] - before["missing"]
    if "unique" in before or "unique" in after:
        impact["unique_before"] = before.get("unique")
        impact["unique_after"] = after.get("unique")
    if before.get("row_count") is not None and after.get("row_count") is not None:
        impact["row_delta"] = after["row_count"] - before["row_count"]
    return impact


def _build_change_summary(
    profile_before: DataProfile,
    profile_after: DataProfile | None,
    issues_before: list[DataIssue],
    issues_after: list[DataIssue],
) -> dict:
    if profile_after is None:
        return {
            "issues_before": len(issues_before),
            "issues_after": None,
            "note": "profile_after unavailable; pass df_after to generate_report for full explainability",
        }
    return {
        "rows_before": profile_before.row_count,
        "rows_after": profile_after.row_count,
        "row_delta": profile_after.row_count - profile_before.row_count,
        "columns_before": profile_before.column_count,
        "columns_after": profile_after.column_count,
        "duplicate_rows_before": profile_before.duplicate_row_count,
        "duplicate_rows_after": profile_after.duplicate_row_count,
        "duplicate_row_delta": profile_after.duplicate_row_count - profile_before.duplicate_row_count,
        "issues_before": len(issues_before),
        "issues_after": len(issues_after),
        "issue_delta": len(issues_after) - len(issues_before),
        "unresolved_issue_types": sorted({issue.issue_type for issue in issues_after}),
    }
