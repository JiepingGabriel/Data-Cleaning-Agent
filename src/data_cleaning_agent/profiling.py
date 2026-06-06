from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .constants import BOOLEAN_VALUES, EMAIL_RE, URL_RE
from .models import ColumnProfile, DataProfile


def profile_dataframe(df: pd.DataFrame) -> DataProfile:
    row_count = len(df)
    column_count = len(df.columns)
    duplicate_row_count = int(df.duplicated().sum())
    columns = [_compute_column_profile(df, col) for col in df.columns]
    return DataProfile(
        row_count=row_count,
        column_count=column_count,
        duplicate_row_count=duplicate_row_count,
        columns=columns,
    )


def _compute_column_profile(df: pd.DataFrame, column_name: str) -> ColumnProfile:
    series = df[column_name]
    total = len(series)
    missing_count = int(series.isna().sum())

    # Deduplicate and trim for sample values
    non_null = series.dropna()
    unique_count = int(non_null.nunique())
    samples = non_null.unique()[:6]
    sample_values = [str(v) for v in samples]

    inferred_type = _infer_column_type(series)

    profile = ColumnProfile(
        name=column_name,
        inferred_type=inferred_type,
        missing_ratio=missing_count / total if total > 0 else 0.0,
        unique_ratio=unique_count / len(non_null) if len(non_null) > 0 else 0.0,
        sample_values=sample_values,
    )

    # Mark candidates for later detection
    if inferred_type == "string":
        profile.normalized_candidate = True
        # Subtype cascade: check most-specific to least-specific
        if _detect_subtype_email(series):
            profile.email_candidate = True
            inferred_type = "email"
        elif _detect_subtype_url(series):
            profile.url_candidate = True
            inferred_type = "url"
        elif _detect_subtype_json(series):
            profile.json_candidate = True
            inferred_type = "json_object"
        elif _detect_subtype_boolean(series):
            profile.boolean_candidate = True
            inferred_type = "boolean"
        if _detect_categorical(series):
            profile.categorical_candidate = True
        profile.inferred_type = inferred_type

    if inferred_type == "datetime":
        profile.datetime_candidate = True
    if inferred_type in ("int64", "float64"):
        profile.numeric_candidate = True

    return profile


def _infer_column_type(series: pd.Series) -> str:
    # If pandas already has a strong numeric type, accept it
    if pd.api.types.is_integer_dtype(series):
        return "int64"
    if pd.api.types.is_float_dtype(series):
        return "float64"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # For object / string columns, try to cast
    non_null = series.dropna()
    if len(non_null) == 0:
        return "string"

    # Datetime heuristic
    attempted = pd.to_datetime(non_null, format="mixed", errors="coerce")
    datetime_ratio = attempted.notna().mean()
    if datetime_ratio >= 0.5:
        return "datetime"

    # Numeric heuristic
    attempted_num = pd.to_numeric(non_null, errors="coerce")
    numeric_mask = attempted_num.notna()
    numeric_ratio = numeric_mask.mean()
    if numeric_ratio >= 0.5:
        # If the non-coercible values look like formatted phone numbers or IDs,
        # treat the whole column as string to avoid destroying formatted values
        failed = non_null[~numeric_mask].astype(str)
        if len(failed) > 0:
            # Fraction of failed values that contain formatting characters
            formatted = failed.str.contains(r"[\-\(\)\s\+]")
            if formatted.mean() >= 0.5:
                return "string"
        if (attempted_num.dropna() == attempted_num.dropna().astype(int)).all():
            return "int64"
        return "float64"

    return "string"


def compute_before_after_metrics(
    df_before: pd.DataFrame, df_after: pd.DataFrame, issues: list[Any]
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    metrics["row_count"] = [len(df_before), len(df_after)]
    metrics["duplicate_rows"] = [
        int(df_before.duplicated().sum()),
        int(df_after.duplicated().sum()),
    ]

    for issue in issues:
        col = issue.column
        if col and col in df_before.columns and col in df_after.columns:
            metrics[f"missing_{col}"] = [
                float(df_before[col].isna().mean()),
                float(df_after[col].isna().mean()),
            ]
    return metrics


# ---------------------------------------------------------------------------
# Subtype detection helpers (run on string columns only)
# ---------------------------------------------------------------------------


def _sample_strings(series: pd.Series, max_samples: int = 100) -> pd.Series:
    """Return up to max_samples non-null, non-empty string values."""
    strings = series.dropna().astype(str).str.strip()
    strings = strings[strings != ""]
    if len(strings) > max_samples:
        strings = strings.sample(max_samples, random_state=42)
    return strings


def _detect_subtype_email(series: pd.Series) -> bool:
    samples = _sample_strings(series)
    if len(samples) < 3:
        return False
    matches = samples.str.match(EMAIL_RE)
    return matches.mean() >= 0.8


def _detect_subtype_url(series: pd.Series) -> bool:
    samples = _sample_strings(series)
    if len(samples) < 3:
        return False
    matches = samples.str.match(URL_RE)
    return matches.mean() >= 0.8


def _detect_subtype_json(series: pd.Series) -> bool:
    samples = _sample_strings(series)
    if len(samples) < 3:
        return False
    parse_ok = 0
    for v in samples:
        if isinstance(v, str) and (v.startswith("{") or v.startswith("[")):
            try:
                json.loads(v)
                parse_ok += 1
            except (json.JSONDecodeError, ValueError):
                pass
    return parse_ok >= 3 and (parse_ok / len(samples)) >= 0.7


def _detect_subtype_boolean(series: pd.Series) -> bool:
    samples = _sample_strings(series)
    if len(samples) < 3:
        return False
    lowered = samples.str.lower()
    in_set = lowered.isin(BOOLEAN_VALUES)
    match_ratio = in_set.mean()
    if match_ratio < 0.9:
        return False
    unique_matched = lowered[in_set].nunique()
    return 2 <= unique_matched <= 10


def _detect_categorical(series: pd.Series) -> bool:
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    unique = non_null.nunique()
    return unique <= 20 and (unique / len(non_null)) <= 0.2
