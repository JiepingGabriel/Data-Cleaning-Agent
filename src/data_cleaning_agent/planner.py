from __future__ import annotations

from .models import CleaningAction, CleaningPlan, DataIssue


ACTION_ORDER = {
    "drop_duplicate_rows": 0,
    "drop_fuzzy_duplicates": 1,
    "normalize_column_names": 2,
    "normalize_text": 3,
    "parse_json": 4,
    "parse_datetime": 5,
    "normalize_date_format": 6,
    "normalize_email": 7,
    "normalize_url": 8,
    "normalize_boolean": 9,
    "fill_missing_text_mode": 10,
    "fill_missing_text_constant": 11,
    "fill_missing_numeric_median": 12,
    "cap_outliers_iqr": 13,
    "cap_outliers_zscore": 14,
    "execute_custom_code": 15,
}

IDENTIFIER_COLUMN_HINTS = {
    "id",
    "phone",
    "mobile",
    "tel",
    "email",
    "ssn",
    "zip",
    "postal",
    "postcode",
    "uuid",
    "guid",
    "account",
    "acct",
    "number",
    "no",
    "code",
}


def build_plan(issues: list[DataIssue]) -> CleaningPlan:
    actions: list[CleaningAction] = []

    seen_columns: set[str] = set()

    for issue in issues:
        if issue.issue_type == "messy_column_names":
            actions.append(
                CleaningAction(
                    step=0,
                    action_type="normalize_column_names",
                    reason=f"Convert {len(issue.evidence.get('bad_columns', []))} column name(s) to snake_case.",
                    risk="low",
                )
            )

        elif issue.issue_type == "duplicate_rows":
            actions.append(
                CleaningAction(
                    step=0,
                    action_type="drop_duplicate_rows",
                    reason=f"Remove {issue.evidence.get('count', '?')} duplicate row(s).",
                    risk="low",
                )
            )

        elif issue.issue_type == "near_duplicate_rows":
            threshold = issue.evidence.get("threshold", 0.85)
            actions.append(
                CleaningAction(
                    step=0,
                    action_type="drop_fuzzy_duplicates",
                    reason=f"Remove near-duplicate rows (similarity >= {threshold}).",
                    risk="medium",
                    parameters={"threshold": threshold},
                )
            )

        elif issue.issue_type == "missing_values":
            action = _action_for_missing(issue)
            if action and action.column:
                key = f"{action.action_type}:{action.column}"
                if key not in seen_columns:
                    seen_columns.add(key)
                    actions.append(action)

        elif issue.issue_type == "text_format_inconsistency":
            action = _action_for_text_fmt(issue)
            if action and action.column:
                key = f"{action.action_type}:{action.column}"
                if key not in seen_columns:
                    seen_columns.add(key)
                    actions.append(action)

        elif issue.issue_type == "invalid_datetime":
            action = _action_for_datetime(issue)
            if action and action.column:
                key = f"{action.action_type}:{action.column}"
                if key not in seen_columns:
                    seen_columns.add(key)
                    actions.append(action)

        elif issue.issue_type == "inconsistent_date_format":
            if issue.column:
                actions.append(
                    CleaningAction(
                        step=0,
                        action_type="normalize_date_format",
                        column=issue.column,
                        reason=f"Normalize dates in column '{issue.column}' to ISO 8601 (YYYY-MM-DD).",
                        risk="low",
                    )
                )

        elif issue.issue_type == "numeric_outliers":
            action = _action_for_outliers(issue, action_type="cap_outliers_iqr")
            if action and action.column:
                key = f"{action.action_type}:{action.column}"
                if key not in seen_columns:
                    seen_columns.add(key)
                    actions.append(action)

        elif issue.issue_type == "numeric_outliers_zscore":
            action = _action_for_outliers(issue, action_type="cap_outliers_zscore")
            if action and action.column:
                key = f"{action.action_type}:{action.column}"
                if key not in seen_columns:
                    seen_columns.add(key)
                    actions.append(action)

        elif issue.issue_type == "invalid_json":
            actions.append(
                CleaningAction(
                    step=0,
                    action_type="parse_json",
                    column=issue.column,
                    reason=f"Normalize JSON formatting in column '{issue.column}'.",
                    risk="low",
                )
            )

        elif issue.issue_type == "json_schema_drift":
            actions.append(
                CleaningAction(
                    step=0,
                    action_type="parse_json",
                    column=issue.column,
                    reason=f"Re-serialize JSON with canonical key order in column '{issue.column}'.",
                    risk="medium",
                )
            )

        elif issue.issue_type == "invalid_email":
            actions.append(
                CleaningAction(
                    step=0,
                    action_type="normalize_email",
                    column=issue.column,
                    reason=f"Normalize email addresses (lowercase, trim) in column '{issue.column}'.",
                    risk="low",
                )
            )

        elif issue.issue_type == "invalid_url":
            actions.append(
                CleaningAction(
                    step=0,
                    action_type="normalize_url",
                    column=issue.column,
                    reason=f"Normalize URLs (lowercase, trim) in column '{issue.column}'.",
                    risk="low",
                )
            )

        elif issue.issue_type == "inconsistent_boolean":
            actions.append(
                CleaningAction(
                    step=0,
                    action_type="normalize_boolean",
                    column=issue.column,
                    reason=f"Convert mixed boolean representations to standard true/false in column '{issue.column}'.",
                    risk="low",
                )
            )

    # Sort by action order
    actions.sort(key=lambda a: ACTION_ORDER.get(a.action_type, 999))
    for idx, action in enumerate(actions):
        action.step = idx + 1

    return CleaningPlan(actions=actions)


def _action_for_missing(issue: DataIssue) -> CleaningAction | None:
    column = issue.column
    if not column:
        return None
    if _is_identifier_like_column(column):
        return CleaningAction(
            step=0,
            action_type="fill_missing_text_constant",
            column=column,
            parameters={"value": "Unknown"},
            reason=(
                f"Mark missing {column} values as Unknown instead of copying "
                "another record's identifier."
            ),
            risk="low",
        )
    # Use user_friendly type hint if present
    if issue.evidence.get("candidate_type") in ("int64", "float64"):
        return CleaningAction(
            step=0,
            action_type="fill_missing_numeric_median",
            column=column,
            reason=f"Fill {column} missing values with column median.",
            risk="medium",
        )
    return CleaningAction(
        step=0,
        action_type="fill_missing_text_mode",
        column=column,
        reason=f"Fill {column} missing values with most frequent value.",
        risk="medium",
    )


def _action_for_text_fmt(issue: DataIssue) -> CleaningAction | None:
    column = issue.column
    if not column:
        return None
    return CleaningAction(
        step=0,
        action_type="normalize_text",
        column=column,
        reason=f"Normalize casing and whitespace in column '{column}'.",
        risk="low",
    )


def _action_for_datetime(issue: DataIssue) -> CleaningAction | None:
    column = issue.column
    if not column:
        return None
    return CleaningAction(
        step=0,
        action_type="parse_datetime",
        column=column,
        reason=f"Convert column '{column}' to datetime, coerce invalid values to NaT.",
        risk="medium",
    )


def _action_for_outliers(
    issue: DataIssue, action_type: str = "cap_outliers_iqr",
) -> CleaningAction | None:
    column = issue.column
    if not column:
        return None
    lower = issue.evidence.get("lower_bound")
    upper = issue.evidence.get("upper_bound")
    method = "Z-score" if "zscore" in action_type else "IQR"
    return CleaningAction(
        step=0,
        action_type=action_type,
        column=column,
        parameters={
            "lower_bound": lower,
            "upper_bound": upper,
            "recompute_bounds": True,
        },
        reason=f"Cap outliers in column '{column}' at {method} bounds.",
        risk="medium",
    )


def _is_identifier_like_column(column: str) -> bool:
    normalized = column.lower().replace("-", "_").replace(" ", "_")
    parts = {part for part in normalized.split("_") if part}
    if parts & IDENTIFIER_COLUMN_HINTS:
        return True
    return any(hint in normalized for hint in ("phone", "email", "uuid", "ssn"))
