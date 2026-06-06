from __future__ import annotations

import difflib
import json
import re

import pandas as pd

from .constants import BOOLEAN_COUNT_KEYS, EMAIL_RE, URL_RE
from .models import DataIssue, DataProfile

def detect_issues(df: pd.DataFrame, profile: DataProfile) -> list[DataIssue]:
    issues: list[DataIssue] = []

    # 0) Messy column names
    messy_cols = _check_messy_column_names(df)
    if messy_cols:
        issues.append(
            DataIssue(
                issue_type="messy_column_names",
                severity="low",
                description=f"{len(messy_cols)} column name(s) need normalization: {messy_cols[:5]}.",
                evidence={"bad_columns": messy_cols},
            )
        )

    # 1) Duplicate rows
    if profile.duplicate_row_count > 0:
        issues.append(
            DataIssue(
                issue_type="duplicate_rows",
                severity="high" if profile.duplicate_row_count / max(profile.row_count, 1) > 0.05 else "medium",
                description=f"Found {profile.duplicate_row_count} duplicate row(s).",
                evidence={
                    "count": profile.duplicate_row_count,
                    "ratio": round(profile.duplicate_row_count / max(profile.row_count, 1), 3),
                },
            )
        )

    # 1b) Near-duplicate rows (fuzzy matching)
    fuzzy_info = _detect_fuzzy_duplicates(df)
    if fuzzy_info["count"] > 0:
        ratio = fuzzy_info["count"] / max(len(df), 1)
        severity = "medium" if ratio > 0.05 else "low"
        issues.append(
            DataIssue(
                issue_type="near_duplicate_rows",
                severity=severity,
                description=f"Found {fuzzy_info['count']} near-duplicate row pair(s) (similarity >= 0.85).",
                evidence=fuzzy_info,
            )
        )

    # 2) Missing values per column
    for col in profile.columns:
        if col.missing_ratio > 0:
            severity = "low"
            if col.missing_ratio > 0.2:
                severity = "high"
            elif col.missing_ratio > 0.05:
                severity = "medium"
            issues.append(
                DataIssue(
                    issue_type="missing_values",
                    column=col.name,
                    severity=severity,
                    description=f"Column '{col.name}' has {col.missing_ratio:.2%} missing values.",
                    evidence={
                        "missing_ratio": round(col.missing_ratio, 3),
                        "candidate_type": col.inferred_type,
                    },
                )
            )

    # 3) Text format inconsistencies
    for col in profile.columns:
        if col.normalized_candidate and col.name in df.columns:
            if _has_whitespace_or_case_issues(df[col.name]):
                issues.append(
                    DataIssue(
                        issue_type="text_format_inconsistency",
                        column=col.name,
                        severity="low",
                        description=f"Column '{col.name}' has inconsistent casing or whitespace.",
                        evidence={"sample": col.sample_values},
                    )
                )

    # 4) Invalid datetime
    for col in profile.columns:
        if col.datetime_candidate and col.name in df.columns:
            invalid_count = _count_datetime_issues(df[col.name])
            if invalid_count > 0:
                ratio = invalid_count / max(len(df), 1)
                severity = "medium" if ratio > 0.1 else "low"
                issues.append(
                    DataIssue(
                        issue_type="invalid_datetime",
                        column=col.name,
                        severity=severity,
                        description=f"Column '{col.name}' has {invalid_count} value(s) that cannot be parsed as datetime.",
                        evidence={"invalid_count": invalid_count, "ratio": round(ratio, 3)},
                    )
                )

    # 4b) Inconsistent date format (after datetime detection)
    for col in profile.columns:
        if col.datetime_candidate and col.name in df.columns:
            fmt_count = _count_date_formats(df[col.name])
            if fmt_count > 1:
                issues.append(
                    DataIssue(
                        issue_type="inconsistent_date_format",
                        column=col.name,
                        severity="low",
                        description=f"Column '{col.name}' has {fmt_count} different date format(s).",
                        evidence={"format_count": fmt_count},
                    )
                )

    # 5) Numeric outliers (IQR)
    for col in profile.columns:
        if col.numeric_candidate and col.name in df.columns:
            outlier_info = _detect_outliers_iqr(df[col.name])
            if outlier_info["count"] > 0:
                ratio = outlier_info["count"] / max(len(df), 1)
                severity = "medium" if ratio > 0.05 else "low"
                issues.append(
                    DataIssue(
                        issue_type="numeric_outliers",
                        column=col.name,
                        severity=severity,
                        description=f"Column '{col.name}' has {outlier_info['count']} IQR outlier(s).",
                        evidence=outlier_info,
                    )
                )

    # 5b) Numeric outliers (Z-score)
    for col in profile.columns:
        if col.numeric_candidate and col.name in df.columns:
            z_info = _detect_outliers_zscore(df[col.name])
            if z_info["count"] > 0:
                ratio = z_info["count"] / max(len(df), 1)
                # Only flag if IQR didn't already cover it, or if Z-score finds more
                severity = "medium" if ratio > 0.05 else "low"
                issues.append(
                    DataIssue(
                        issue_type="numeric_outliers_zscore",
                        column=col.name,
                        severity=severity,
                        description=f"Column '{col.name}' has {z_info['count']} Z-score outlier(s) (|z| > 3).",
                        evidence=z_info,
                    )
                )

    # 6) Invalid JSON / schema drift
    for col in profile.columns:
        if col.json_candidate and col.name in df.columns:
            info = _detect_json_issues(df[col.name])
            if info["invalid_count"] > 0:
                ratio = info["invalid_ratio"]
                severity = "medium" if ratio > 0.1 else "low"
                issues.append(
                    DataIssue(
                        issue_type="invalid_json",
                        column=col.name,
                        severity=severity,
                        description=f"Column '{col.name}' has {info['invalid_count']} value(s) that fail JSON parse.",
                        evidence=info,
                    )
                )
            if info["schema_drift"]:
                issues.append(
                    DataIssue(
                        issue_type="json_schema_drift",
                        column=col.name,
                        severity="medium",
                        description=f"Column '{col.name}' JSON objects have inconsistent keys (schema drift).",
                        evidence={"schema_drift": True},
                    )
                )

    # 7) Invalid email
    for col in profile.columns:
        if col.email_candidate and col.name in df.columns:
            invalid_count = _count_pattern_issues(df[col.name], EMAIL_RE)
            if invalid_count > 0:
                ratio = invalid_count / max(len(df), 1)
                severity = "medium" if ratio > 0.1 else "low"
                issues.append(
                    DataIssue(
                        issue_type="invalid_email",
                        column=col.name,
                        severity=severity,
                        description=f"Column '{col.name}' has {invalid_count} value(s) that fail email format.",
                        evidence={"invalid_count": invalid_count, "ratio": round(ratio, 3)},
                    )
                )

    # 8) Invalid URL
    for col in profile.columns:
        if col.url_candidate and col.name in df.columns:
            invalid_count = _count_pattern_issues(df[col.name], URL_RE)
            if invalid_count > 0:
                ratio = invalid_count / max(len(df), 1)
                severity = "medium" if ratio > 0.1 else "low"
                issues.append(
                    DataIssue(
                        issue_type="invalid_url",
                        column=col.name,
                        severity=severity,
                        description=f"Column '{col.name}' has {invalid_count} value(s) that fail URL format.",
                        evidence={"invalid_count": invalid_count, "ratio": round(ratio, 3)},
                    )
                )

    # 9) Inconsistent boolean
    for col in profile.columns:
        if col.boolean_candidate and col.name in df.columns:
            info = _detect_boolean_inconsistency(df[col.name])
            reps_used = sum(1 for v in info.values() if v > 0)
            if reps_used > 2:
                issues.append(
                    DataIssue(
                        issue_type="inconsistent_boolean",
                        column=col.name,
                        severity="low",
                        description=f"Column '{col.name}' uses {reps_used} different boolean representations.",
                        evidence=info,
                    )
                )

    return issues


def _has_whitespace_or_case_issues(series: pd.Series) -> bool:
    strings = series.dropna().astype(str)
    if len(strings) == 0:
        return False
    # If any value has leading/trailing whitespace
    if any(v != v.strip() for v in strings):
        return True
    # If the same string appears in multiple cases
    lowered = strings.str.lower().str.strip()
    if lowered.nunique() < strings.nunique():
        return True
    return False


def _count_datetime_issues(series: pd.Series) -> int:
    non_null = series.dropna()
    if len(non_null) == 0:
        return 0
    coerced = pd.to_datetime(non_null, format="mixed", errors="coerce")
    return int(coerced.isna().sum())


def _detect_outliers_iqr(series: pd.Series) -> dict:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) == 0:
        return {"count": 0, "lower_bound": None, "upper_bound": None}
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = numeric[(numeric < lower) | (numeric > upper)]
    return {"count": int(len(outliers)), "lower_bound": float(lower), "upper_bound": float(upper)}


def _detect_json_issues(series: pd.Series) -> dict:
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    total = len(non_null)
    if total == 0:
        return {"invalid_count": 0, "invalid_ratio": 0.0, "schema_drift": False}
    parse_failures = 0
    schema_keys: set[frozenset] = set()
    schema_drift = False
    for val in non_null:
        if not (val.startswith("{") or val.startswith("[")):
            parse_failures += 1
            continue
        try:
            obj = json.loads(val)
            if isinstance(obj, dict) and not schema_drift:
                keys = frozenset(obj.keys())
                if schema_keys and keys not in schema_keys:
                    schema_drift = True
                elif not schema_keys:
                    schema_keys.add(keys)
        except (json.JSONDecodeError, ValueError):
            parse_failures += 1
    return {
        "invalid_count": parse_failures,
        "invalid_ratio": round(parse_failures / total, 3) if total > 0 else 0.0,
        "schema_drift": schema_drift,
    }


def _count_pattern_issues(series: pd.Series, pattern: re.Pattern) -> int:
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if len(non_null) == 0:
        return 0
    return int((~non_null.str.match(pattern)).sum())


def _detect_boolean_inconsistency(series: pd.Series) -> dict[str, int]:
    non_null = series.dropna().astype(str).str.strip().str.lower()
    non_null = non_null[non_null != ""]
    true_counts = {k: 0 for k in BOOLEAN_COUNT_KEYS}
    for v in non_null:
        if v in true_counts:
            true_counts[v] += 1
    return true_counts


# ---------------------------------------------------------------------------
# Phase 6: New detection helpers
# ---------------------------------------------------------------------------

_SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")


def _check_messy_column_names(df: pd.DataFrame) -> list[str]:
    """Return column names that are not clean snake_case."""
    bad: list[str] = []
    for col in df.columns:
        col_str = str(col)
        if not _SNAKE_CASE_RE.match(col_str):
            bad.append(col_str)
    return bad


def _detect_fuzzy_duplicates(df: pd.DataFrame) -> dict:
    """Detect near-duplicate rows using string similarity on text columns."""
    text_cols = [
        c for c in df.columns
        if df[c].dtype == object and df[c].dropna().nunique() > 1
    ]
    if len(text_cols) == 0:
        return {"count": 0, "threshold": 0.85}

    # Build a combined string key per row from text columns
    keys: list[str] = []
    for _, row in df.iterrows():
        parts = [str(row[c]) for c in text_cols if pd.notna(row[c])]
        keys.append(" | ".join(parts).strip().lower())

    # Sample-based pairwise comparison (limit to 500 rows for performance)
    n = min(len(keys), 500)
    fuzzy_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if keys[i] == keys[j]:
                continue  # Already caught by exact duplicate detection
            ratio = difflib.SequenceMatcher(None, keys[i], keys[j]).ratio()
            if ratio >= 0.85:
                fuzzy_pairs += 1

    return {"count": fuzzy_pairs, "threshold": 0.85}


# Common date format patterns for detection
_DATE_FORMATS = [
    (re.compile(r"^\d{4}-\d{2}-\d{2}$"), "YYYY-MM-DD"),
    (re.compile(r"^\d{2}/\d{2}/\d{4}$"), "MM/DD/YYYY"),
    (re.compile(r"^\d{2}-\d{2}-\d{4}$"), "DD-MM-YYYY"),
    (re.compile(r"^\d{4}/\d{2}/\d{2}$"), "YYYY/MM/DD"),
    (re.compile(r"^\d{2}\.\d{2}\.\d{4}$"), "DD.MM.YYYY"),
    (re.compile(r"^\d{2}-[A-Za-z]{3}-\d{4}$"), "DD-Mon-YYYY"),
    (re.compile(r"^\d{2} [A-Za-z]{3} \d{4}$"), "DD Mon YYYY"),
]


def _count_date_formats(series: pd.Series) -> int:
    """Count how many distinct date format patterns appear in a column."""
    non_null = series.dropna().astype(str).str.strip()
    if len(non_null) < 2:
        return 1
    seen_formats: set[str] = set()
    for val in non_null.head(100):
        for pattern, fmt_name in _DATE_FORMATS:
            if pattern.match(val):
                seen_formats.add(fmt_name)
                break
        else:
            seen_formats.add("other")
    return len(seen_formats)


def _detect_outliers_zscore(series: pd.Series) -> dict:
    """Detect outliers using Z-score (|z| > 3)."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 5:
        return {"count": 0, "mean": None, "std": None, "threshold": 3.0}
    mean = numeric.mean()
    std = numeric.std()
    if std == 0:
        return {"count": 0, "mean": float(mean), "std": 0.0, "threshold": 3.0}
    z_scores = ((numeric - mean) / std).abs()
    outliers = z_scores[z_scores > 3.0]
    return {
        "count": int(len(outliers)),
        "mean": round(float(mean), 2),
        "std": round(float(std), 2),
        "threshold": 3.0,
        "lower_bound": round(float(mean - 3.0 * std), 2),
        "upper_bound": round(float(mean + 3.0 * std), 2),
    }
