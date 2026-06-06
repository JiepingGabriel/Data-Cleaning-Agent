from __future__ import annotations

import pandas as pd

from .models import ValidationProblem, ValidationResult
from .profiling import compute_before_after_metrics


def validate_result(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    issues: list,
) -> ValidationResult:
    metrics = compute_before_after_metrics(df_before, df_after, issues)
    problems: list[ValidationProblem] = []
    suggestions: list[str] = []
    allowed_null_increase = _allowed_null_increase_by_column(
        issues,
        max(1, min(len(df_before), len(df_after))),
    )

    # 1) Row count drop check
    before_rows, after_rows = metrics.get("row_count", [1, 1])
    if before_rows > 0:
        drop_ratio = (before_rows - after_rows) / before_rows
        if drop_ratio > 0.3:
            problems.append(
                ValidationProblem(
                    type="excessive_row_drop",
                    message=f"Dropped {drop_ratio:.1%} of rows — consider a less aggressive strategy.",
                    details={"drop_ratio": round(drop_ratio, 3)},
                )
            )
            suggestions.append("Review duplicate or missing-value strategies and mark instead of drop.")

    # 2) New nulls introduced
    for key in list(metrics.keys()):
        if key.startswith("missing_") and len(metrics[key]) == 2:
            before_nulls, after_nulls = metrics[key]
            if after_nulls > before_nulls + 0.05:
                col = key[len("missing_"):]
                allowed = allowed_null_increase.get(col, 0.0)
                if after_nulls <= before_nulls + allowed + 1e-9:
                    continue
                problems.append(
                    ValidationProblem(
                        type="nulls_increased",
                        message=f"Column '{col}' null ratio increased from {before_nulls:.2%} to {after_nulls:.2%}.",
                        details={"column": col, "before": before_nulls, "after": after_nulls},
                    )
                )
                suggestions.append(f"Column '{col}' — verify cleaning steps did not introduce new nulls.")

    # 3) Duplicate check
    dup_vals = metrics.get("duplicate_rows")
    if dup_vals and len(dup_vals) == 2:
        before_dup, after_dup = dup_vals
        if after_dup > before_dup:
            problems.append(
                ValidationProblem(
                    type="duplicates_increased",
                    message="Duplicate rows increased unexpectedly.",
                    details={"before": before_dup, "after": after_dup},
                )
            )

    passed = len(problems) == 0
    return ValidationResult(
        passed=passed,
        metrics_before_after=metrics,
        problems=problems,
        suggestions=suggestions,
    )


def _allowed_null_increase_by_column(issues: list, row_count: int) -> dict[str, float]:
    """Allow expected nulls when invalid values are explicitly coerced to missing.

    Example: an `invalid_datetime` value like "invalid-date" cannot be safely
    invented. Converting it to missing is a conservative cleaning result, not a
    regression, as long as the increase is within the detected invalid count.
    """
    allowed: dict[str, float] = {}
    if row_count <= 0:
        return allowed
    for issue in issues:
        if getattr(issue, "issue_type", None) != "invalid_datetime":
            continue
        col = getattr(issue, "column", None)
        if not col:
            continue
        evidence = getattr(issue, "evidence", {}) or {}
        invalid_count = evidence.get("invalid_count")
        if invalid_count is None:
            ratio = evidence.get("ratio", 0.0)
            try:
                invalid_count = float(ratio) * row_count
            except (TypeError, ValueError):
                invalid_count = 0
        try:
            allowed[col] = max(allowed.get(col, 0.0), float(invalid_count) / row_count)
        except (TypeError, ValueError):
            continue
    return allowed
