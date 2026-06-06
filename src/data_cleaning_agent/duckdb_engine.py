"""
DuckDB acceleration engine for large dataset profiling and cleaning.

Uses DuckDB's columnar SQL engine to profile and clean data without loading
the entire file into pandas memory. Falls back to pandas bridge for Excel files
since DuckDB does not natively read Excel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

import difflib
import re

from .models import (
    CleaningAction,
    CleaningPlan,
    ColumnProfile,
    DataIssue,
    DataProfile,
    ExecutionLog,
)

_SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")

# ---------------------------------------------------------------------------
# DuckDBEngine
# ---------------------------------------------------------------------------


class DuckDBEngine:
    """DuckDB-powered engine for large dataset profiling and cleaning.

    Loads CSV files via ``read_csv_auto`` and Excel files via a pandas bridge.
    Profiling uses DuckDB ``SUMMARIZE`` plus sampling queries.
    Execution runs SQL-based cleaning actions directly in DuckDB.
    """

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.conn = duckdb.connect()
        self.table_name = "raw_data"
        self._loaded = False

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(self) -> str:
        """Load source file into a DuckDB table. Returns the table name."""
        ext = self.file_path.suffix.lower()

        if ext == ".csv":
            self._load_csv()
        elif ext in (".xlsx", ".xls"):
            self._load_excel()
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        self._loaded = True
        return self.table_name

    def _load_csv(self) -> None:
        path_str = str(self.file_path.resolve()).replace("\\", "/")
        self.conn.execute(
            f"CREATE TABLE {self.table_name} AS "
            f"SELECT * FROM read_csv_auto('{path_str}', all_varchar=1)"
        )
        self._standardize_null_markers()

    def _load_excel(self) -> None:
        df = pd.read_excel(str(self.file_path))
        self.conn.execute(
            f"CREATE TABLE {self.table_name} AS SELECT * FROM df"
        )
        self._standardize_null_markers()

    def _standardize_null_markers(self) -> None:
        """Convert common NULL markers ('NA', 'null', 'n/a', '', 'none', 'nan')
        to actual SQL NULL in every VARCHAR column."""
        null_markers = ("''", "'na'", "'n/a'", "'null'", "'none'", "'nan'",
                        "'Na'", "'NA'", "'Null'", "'NULL'", "'N/A'")
        marker_list = ", ".join(null_markers)

        col_names = self._column_names()
        for col in col_names:
            safe_col = f'"{col}"'
            self.conn.execute(
                f"UPDATE {self.table_name} SET {safe_col} = NULL "
                f"WHERE LOWER(TRIM(CAST({safe_col} AS VARCHAR))) IN ({marker_list})"
            )

    # ------------------------------------------------------------------
    # Profile
    # ------------------------------------------------------------------

    def profile(self) -> DataProfile:
        """Run profiling via DuckDB SUMMARIZE and sampling queries."""
        if not self._loaded:
            self.load()

        row_count = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name}"
        ).fetchone()[0]

        col_names = self._column_names()
        column_count = len(col_names)

        duplicate_row_count = self._count_duplicates()

        columns = [self._profile_column(name) for name in col_names]

        return DataProfile(
            row_count=row_count,
            column_count=column_count,
            duplicate_row_count=duplicate_row_count,
            columns=columns,
        )

    def _column_names(self) -> list[str]:
        rows = self.conn.execute(
            f"SELECT column_name FROM information_schema.columns "
            f"WHERE table_name = '{self.table_name}' ORDER BY ordinal_position"
        ).fetchall()
        return [r[0] for r in rows]

    def _count_duplicates(self) -> int:
        cols = self._column_names()
        if not cols:
            return 0
        col_expr = ", ".join(f'"{c}"' for c in cols)
        try:
            result = self.conn.execute(
                f"SELECT COUNT(*) FROM ("
                f"  SELECT {col_expr}, COUNT(*) as _cnt "
                f"  FROM {self.table_name} GROUP BY ALL HAVING _cnt > 1"
                f")"
            ).fetchone()
            return result[0] if result else 0
        except Exception:
            return 0

    def _profile_column(self, col_name: str) -> ColumnProfile:
        total = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name}"
        ).fetchone()[0]

        null_count = self.conn.execute(
            f"SELECT COUNT(*) - COUNT(\"{col_name}\") FROM {self.table_name}"
        ).fetchone()[0]

        missing_ratio = null_count / total if total > 0 else 0.0

        # Distinct non-null count
        unique_result = self.conn.execute(
            f"SELECT COUNT(DISTINCT \"{col_name}\") FROM {self.table_name}"
        ).fetchone()[0]
        non_null = total - null_count
        unique_ratio = unique_result / non_null if non_null > 0 else 0.0

        # Sample values
        sample_rows = self.conn.execute(
            f"SELECT DISTINCT \"{col_name}\" FROM {self.table_name} "
            f"WHERE \"{col_name}\" IS NOT NULL USING SAMPLE 100 LIMIT 6"
        ).fetchall()
        sample_values = [str(r[0]) for r in sample_rows]

        # Type inference: start from DuckDB schema type, override with heuristics
        duckdb_type = self.conn.execute(
            f"SELECT data_type FROM information_schema.columns "
            f"WHERE table_name = '{self.table_name}' AND column_name = '{col_name}'"
        ).fetchone()[0]

        inferred_type = _infer_type_duckdb(
            self.conn, self.table_name, col_name, duckdb_type, sample_values
        )

        profile = ColumnProfile(
            name=col_name,
            inferred_type=inferred_type,
            missing_ratio=missing_ratio,
            unique_ratio=unique_ratio,
            sample_values=sample_values,
        )

        if inferred_type == "string":
            profile.normalized_candidate = True
            # Subtype cascade for VARCHAR columns
            subtype = _detect_string_subtype_duckdb(
                self.conn, self.table_name, col_name
            )
            if subtype == "email":
                profile.email_candidate = True
                inferred_type = "email"
            elif subtype == "url":
                profile.url_candidate = True
                inferred_type = "url"
            elif subtype == "json_object":
                profile.json_candidate = True
                inferred_type = "json_object"
            elif subtype == "boolean":
                profile.boolean_candidate = True
                inferred_type = "boolean"
            if _detect_categorical_duckdb(
                self.conn, self.table_name, col_name
            ):
                profile.categorical_candidate = True
            profile.inferred_type = inferred_type

        if inferred_type == "datetime":
            profile.datetime_candidate = True
        if inferred_type == "email":
            profile.email_candidate = True
        if inferred_type == "url":
            profile.url_candidate = True
        if inferred_type == "json_object":
            profile.json_candidate = True
        if inferred_type == "boolean":
            profile.boolean_candidate = True
        if inferred_type in ("int64", "float64"):
            profile.numeric_candidate = True

        return profile

    # ------------------------------------------------------------------
    # Issue detection
    # ------------------------------------------------------------------

    def detect_issues(self, profile: DataProfile) -> list[DataIssue]:
        """Run issue detection via SQL queries."""
        issues: list[DataIssue] = []

        # 1) Duplicate rows
        if profile.duplicate_row_count > 0:
            dup_ratio = profile.duplicate_row_count / max(profile.row_count, 1)
            issues.append(
                DataIssue(
                    issue_type="duplicate_rows",
                    severity="high" if dup_ratio > 0.05 else "medium",
                    description=f"Found {profile.duplicate_row_count} duplicate row(s).",
                    evidence={
                        "count": profile.duplicate_row_count,
                        "ratio": round(dup_ratio, 3),
                    },
                )
            )

        # 1b) Messy column names
        messy_cols = self._check_messy_column_names()
        if messy_cols:
            issues.append(
                DataIssue(
                    issue_type="messy_column_names",
                    severity="low",
                    description=f"{len(messy_cols)} column name(s) need normalization: {messy_cols[:5]}.",
                    evidence={"bad_columns": messy_cols},
                )
            )

        # 1c) Near-duplicate rows (fuzzy matching)
        fuzzy_info = self._detect_fuzzy_duplicates()
        if fuzzy_info["count"] > 0:
            ratio = fuzzy_info["count"] / max(profile.row_count, 1)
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
            if col.normalized_candidate and col.name not in (None,):
                has_issues = self._check_text_inconsistency(col.name)
                if has_issues:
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
            if col.datetime_candidate and col.name not in (None,):
                invalid_count = self._count_datetime_issues(col.name)
                if invalid_count > 0:
                    ratio = invalid_count / max(profile.row_count, 1)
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

        # 4b) Inconsistent date format
        for col in profile.columns:
            if col.datetime_candidate and col.name not in (None,):
                fmt_count = self._count_date_formats(col.name)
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
            if col.numeric_candidate and col.name not in (None,):
                outlier_info = self._detect_outliers_iqr(col.name)
                if outlier_info["count"] > 0:
                    ratio = outlier_info["count"] / max(profile.row_count, 1)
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
            if col.numeric_candidate and col.name not in (None,):
                z_info = self._detect_outliers_zscore(col.name)
                if z_info["count"] > 0:
                    ratio = z_info["count"] / max(profile.row_count, 1)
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
            if col.json_candidate and col.name not in (None,):
                invalid_count = self._count_json_parse_issues(col.name)
                if invalid_count > 0:
                    ratio = invalid_count / max(profile.row_count, 1)
                    severity = "medium" if ratio > 0.1 else "low"
                    issues.append(
                        DataIssue(
                            issue_type="invalid_json",
                            column=col.name,
                            severity=severity,
                            description=f"Column '{col.name}' has {invalid_count} value(s) that fail JSON parse.",
                            evidence={"invalid_count": invalid_count, "ratio": round(ratio, 3)},
                        )
                    )
                if self._check_json_schema_drift(col.name):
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
            if col.email_candidate and col.name not in (None,):
                invalid_count = self._count_email_issues_duckdb(col.name)
                if invalid_count > 0:
                    ratio = invalid_count / max(profile.row_count, 1)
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
            if col.url_candidate and col.name not in (None,):
                invalid_count = self._count_url_issues_duckdb(col.name)
                if invalid_count > 0:
                    ratio = invalid_count / max(profile.row_count, 1)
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
            if col.boolean_candidate and col.name not in (None,):
                info = self._check_boolean_inconsistency(col.name)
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

    def _check_text_inconsistency(self, col_name: str) -> bool:
        safe_col = f'"{col_name}"'
        # Check 1: any value with leading/trailing whitespace
        ws_count = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name} "
            f"WHERE {safe_col} IS NOT NULL AND {safe_col} != TRIM({safe_col})"
        ).fetchone()[0]
        if ws_count > 0:
            return True
        # Check 2: same string appears in multiple cases
        distinct_original = self.conn.execute(
            f"SELECT COUNT(DISTINCT {safe_col}) FROM {self.table_name}"
        ).fetchone()[0]
        distinct_lowered = self.conn.execute(
            f"SELECT COUNT(DISTINCT LOWER(TRIM({safe_col}))) FROM {self.table_name}"
        ).fetchone()[0]
        return distinct_lowered < distinct_original

    def _count_datetime_issues(self, col_name: str) -> int:
        result = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name} "
            f"WHERE \"{col_name}\" IS NOT NULL "
            f"AND TRY_CAST(\"{col_name}\" AS TIMESTAMP) IS NULL"
        ).fetchone()[0]
        return result

    def _detect_outliers_iqr(self, col_name: str) -> dict[str, Any]:
        row = self.conn.execute(
            f"SELECT "
            f"  QUANTILE(TRY_CAST(\"{col_name}\" AS DOUBLE), 0.25), "
            f"  QUANTILE(TRY_CAST(\"{col_name}\" AS DOUBLE), 0.75) "
            f"FROM {self.table_name}"
        ).fetchone()
        q1, q3 = row[0], row[1]
        if q1 is None or q3 is None:
            return {"count": 0, "lower_bound": None, "upper_bound": None}
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count_result = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name} "
            f"WHERE TRY_CAST(\"{col_name}\" AS DOUBLE) < {lower} "
            f"OR TRY_CAST(\"{col_name}\" AS DOUBLE) > {upper}"
        ).fetchone()[0]
        return {"count": int(count_result), "lower_bound": float(lower), "upper_bound": float(upper)}

    # ------------------------------------------------------------------
    # Execute cleaning plan
    # ------------------------------------------------------------------

    def execute(self, plan: CleaningPlan) -> tuple[pd.DataFrame, list[ExecutionLog]]:
        """Execute every action in the cleaning plan using DuckDB SQL."""
        logs: list[ExecutionLog] = []

        if not plan.actions:
            return self.to_pandas(), logs

        col_name_map: dict[str, str] = {}

        for action in plan.actions:
            # Update column reference if renamed
            if col_name_map and action.column and action.column in col_name_map:
                action.column = col_name_map[action.column]

            before = self._action_snapshot(action)
            try:
                self._execute_action(action)
                # If normalize_column_names ran, update map for remaining actions
                if action.action_type == "normalize_column_names":
                    col_name_map = action.parameters.get("col_map", {})

                after = self._action_snapshot(action)
                logs.append(
                    ExecutionLog(
                        step=action.step,
                        action_type=action.action_type,
                        column=action.column,
                        success=True,
                        before_summary=before,
                        after_summary=after,
                        message=f"Executed {action.action_type} on column '{action.column or 'rows'}'.",
                    )
                )
            except Exception as exc:
                logs.append(
                    ExecutionLog(
                        step=action.step,
                        action_type=action.action_type,
                        column=action.column,
                        success=False,
                        before_summary=before,
                        after_summary={},
                        message=str(exc),
                    )
                )

        return self.to_pandas(), logs

    def _action_snapshot(self, action: CleaningAction) -> dict[str, Any]:
        total = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name}"
        ).fetchone()[0]
        snapshot: dict[str, Any] = {"row_count": total}
        if action.column and action.column in set(self._column_names()):
            col = action.column
            missing = self.conn.execute(
                f"SELECT COUNT(*) - COUNT(\"{col}\") FROM {self.table_name}"
            ).fetchone()[0]
            unique = self.conn.execute(
                f"SELECT COUNT(DISTINCT \"{col}\") FROM {self.table_name}"
            ).fetchone()[0]
            snapshot["missing"] = missing
            snapshot["unique"] = unique
        return snapshot

    def _execute_action(self, action: CleaningAction) -> None:
        handlers = {
            "drop_duplicate_rows": self._sql_drop_duplicates,
            "normalize_text": self._sql_normalize_text,
            "parse_json": self._sql_parse_json,
            "parse_datetime": self._sql_parse_datetime,
            "normalize_email": self._sql_normalize_email,
            "normalize_url": self._sql_normalize_url,
            "normalize_boolean": self._sql_normalize_boolean,
            "fill_missing_numeric_median": self._sql_fill_numeric_median,
            "fill_missing_text_mode": self._sql_fill_text_mode,
            "fill_missing_text_constant": self._sql_fill_text_constant,
            "cap_outliers_iqr": self._sql_cap_outliers,
            "cap_outliers_zscore": self._sql_cap_outliers,
            "normalize_column_names": self._sql_normalize_column_names,
            "drop_fuzzy_duplicates": self._sql_drop_fuzzy_duplicates,
            "normalize_date_format": self._sql_normalize_date_format,
        }
        handler = handlers.get(action.action_type)
        if handler is None:
            raise ValueError(f"Unknown action type: {action.action_type}")
        handler(action)

    def _sql_drop_duplicates(self, action: CleaningAction) -> None:
        cols = self._column_names()
        col_expr = ", ".join(f'"{c}"' for c in cols)
        self.conn.execute(
            f"CREATE OR REPLACE TABLE {self.table_name} AS "
            f"SELECT DISTINCT {col_expr} FROM {self.table_name}"
        )

    def _sql_normalize_text(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        self.conn.execute(
            f"UPDATE {self.table_name} SET {safe_col} = "
            f"UPPER(LEFT(TRIM({safe_col}), 1)) || LOWER(SUBSTRING(TRIM({safe_col}), 2)) "
            f"WHERE {safe_col} IS NOT NULL"
        )

    def _sql_parse_datetime(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        new_col = f"{col}_parsed"
        self.conn.execute(
            f"ALTER TABLE {self.table_name} ADD COLUMN \"{new_col}\" TIMESTAMP"
        )
        self.conn.execute(
            f"UPDATE {self.table_name} SET \"{new_col}\" = "
            f"TRY_CAST({safe_col} AS TIMESTAMP)"
        )
        self.conn.execute(
            f"ALTER TABLE {self.table_name} DROP COLUMN {safe_col}"
        )
        self.conn.execute(
            f"ALTER TABLE {self.table_name} RENAME COLUMN \"{new_col}\" TO {safe_col}"
        )

    def _sql_fill_numeric_median(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        median_val = self.conn.execute(
            f"SELECT MEDIAN(TRY_CAST({safe_col} AS DOUBLE)) FROM {self.table_name}"
        ).fetchone()[0]
        if median_val is not None:
            self.conn.execute(
                f"UPDATE {self.table_name} SET {safe_col} = {median_val} "
                f"WHERE {safe_col} IS NULL"
            )

    def _sql_fill_text_mode(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        mode_result = self.conn.execute(
            f"SELECT {safe_col} FROM {self.table_name} "
            f"WHERE {safe_col} IS NOT NULL "
            f"GROUP BY {safe_col} ORDER BY COUNT(*) DESC LIMIT 1"
        ).fetchone()
        if mode_result is not None:
            mode_val = mode_result[0]
            if isinstance(mode_val, str):
                mode_val = mode_val.replace("'", "''")
                self.conn.execute(
                    f"UPDATE {self.table_name} SET {safe_col} = "
                    f"COALESCE({safe_col}, '{mode_val}')"
                )
            else:
                self.conn.execute(
                    f"UPDATE {self.table_name} SET {safe_col} = "
                    f"COALESCE({safe_col}, {mode_val})"
                )

    def _sql_fill_text_constant(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        value = str(action.parameters.get("value", "Unknown")).replace("'", "''")
        self.conn.execute(
            f"UPDATE {self.table_name} SET {safe_col} = "
            f"COALESCE({safe_col}, '{value}')"
        )

    def _sql_cap_outliers(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        lower = action.parameters.get("lower_bound")
        upper = action.parameters.get("upper_bound")
        safe_col = f'"{col}"'
        if action.parameters.get("recompute_bounds"):
            bounds = self.conn.execute(
                f"SELECT "
                f"  quantile_cont(TRY_CAST({safe_col} AS DOUBLE), 0.25), "
                f"  quantile_cont(TRY_CAST({safe_col} AS DOUBLE), 0.75) "
                f"FROM {self.table_name} "
                f"WHERE TRY_CAST({safe_col} AS DOUBLE) IS NOT NULL"
            ).fetchone()
            if bounds is not None and bounds[0] is not None and bounds[1] is not None:
                q1, q3 = float(bounds[0]), float(bounds[1])
                iqr = q3 - q1
                if iqr != 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
        if lower is not None and upper is not None:
            self.conn.execute(
                f"UPDATE {self.table_name} SET {safe_col} = "
                f"CASE "
                f"  WHEN TRY_CAST({safe_col} AS DOUBLE) < {lower} THEN {lower} "
                f"  WHEN TRY_CAST({safe_col} AS DOUBLE) > {upper} THEN {upper} "
                f"  ELSE TRY_CAST({safe_col} AS DOUBLE) END"
            )
        elif lower is not None:
            self.conn.execute(
                f"UPDATE {self.table_name} SET {safe_col} = "
                f"GREATEST(TRY_CAST({safe_col} AS DOUBLE), {lower})"
            )
        elif upper is not None:
            self.conn.execute(
                f"UPDATE {self.table_name} SET {safe_col} = "
                f"LEAST(TRY_CAST({safe_col} AS DOUBLE), {upper})"
            )

    def _sql_parse_json(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        self.conn.execute(
            f"UPDATE {self.table_name} SET {safe_col} = json({safe_col}) "
            f"WHERE {safe_col} IS NOT NULL AND json_valid({safe_col})"
        )

    def _sql_normalize_email(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        self.conn.execute(
            f"UPDATE {self.table_name} SET {safe_col} = LOWER(TRIM({safe_col})) "
            f"WHERE {safe_col} IS NOT NULL"
        )

    def _sql_normalize_url(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        self.conn.execute(
            f"UPDATE {self.table_name} SET {safe_col} = LOWER(TRIM({safe_col})) "
            f"WHERE {safe_col} IS NOT NULL"
        )

    def _sql_normalize_boolean(self, action: CleaningAction) -> None:
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        self.conn.execute(
            f"UPDATE {self.table_name} SET {safe_col} = CASE "
            f"  WHEN LOWER(TRIM({safe_col})) IN ('true', 'yes', 'y', 't', '1') THEN 'true' "
            f"  WHEN LOWER(TRIM({safe_col})) IN ('false', 'no', 'n', 'f', '0') THEN 'false' "
            f"  ELSE {safe_col} END "
            f"WHERE {safe_col} IS NOT NULL"
        )

    def _sql_normalize_column_names(self, action: CleaningAction) -> None:
        """Convert column names to snake_case: lowercase, spaces/periods to underscores."""
        col_map: dict[str, str] = {}
        for col in self._column_names():
            name = str(col).strip()
            # Same logic as executor._normalize_column_names
            name = re.sub(r"[\s\-\.\(\)]+", "_", name)
            name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
            name = re.sub(r"_+", "_", name)
            name = name.lower().strip("_")
            if name and name != col:
                col_map[col] = name

        for old_name, new_name in col_map.items():
            self.conn.execute(
                f'ALTER TABLE {self.table_name} RENAME COLUMN "{old_name}" TO "{new_name}"'
            )

        action.parameters["col_map"] = col_map

    def _sql_drop_fuzzy_duplicates(self, action: CleaningAction) -> None:
        """Drop near-duplicate rows using difflib fuzzy matching."""
        threshold = action.parameters.get("threshold", 0.85)
        df = self.to_pandas()

        text_cols = [
            c for c in df.columns
            if df[c].dtype == object and df[c].dropna().nunique() > 1
        ]
        if len(text_cols) == 0:
            return

        keys: list[str] = []
        for _, row in df.iterrows():
            parts = [str(row[c]) for c in text_cols if pd.notna(row[c])]
            keys.append(" | ".join(parts).strip().lower())

        to_drop: list[int] = []
        n = min(len(keys), 500)
        for i in range(n):
            if i in to_drop:
                continue
            for j in range(i + 1, n):
                if j in to_drop:
                    continue
                if keys[i] == keys[j]:
                    to_drop.append(j)
                    continue
                ratio = difflib.SequenceMatcher(None, keys[i], keys[j]).ratio()
                if ratio >= threshold:
                    to_drop.append(j)

        if to_drop:
            df = df.drop(df.index[to_drop]).reset_index(drop=True)
            # Replace table with deduped data
            self.conn.execute(f"DROP TABLE {self.table_name}")
            self.conn.execute(
                f"CREATE TABLE {self.table_name} AS SELECT * FROM df"
            )

    def _sql_normalize_date_format(self, action: CleaningAction) -> None:
        """Convert datetime column to ISO 8601 date string (YYYY-MM-DD)."""
        col = action.column
        if col is None:
            return
        safe_col = f'"{col}"'
        # Parse as timestamp, then format only valid dates
        self.conn.execute(
            f"UPDATE {self.table_name} SET {safe_col} = "
            f"STRFTIME(TRY_CAST({safe_col} AS TIMESTAMP), '%Y-%m-%d') "
            f"WHERE {safe_col} IS NOT NULL "
            f"AND TRY_CAST({safe_col} AS TIMESTAMP) IS NOT NULL"
        )

    # ------------------------------------------------------------------
    # New DuckDB detection helpers
    # ------------------------------------------------------------------

    def _count_json_parse_issues(self, col_name: str) -> int:
        result = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name} "
            f"WHERE \"{col_name}\" IS NOT NULL "
            f"AND NOT json_valid(\"{col_name}\")"
        ).fetchone()[0]
        return result

    def _check_json_schema_drift(self, col_name: str) -> bool:
        result = self.conn.execute(
            f"SELECT COUNT(DISTINCT json_keys(\"{col_name}\")) FROM {self.table_name} "
            f"WHERE \"{col_name}\" IS NOT NULL AND json_valid(\"{col_name}\")"
        ).fetchone()[0]
        return result > 1

    def _count_email_issues_duckdb(self, col_name: str) -> int:
        result = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name} "
            f"WHERE \"{col_name}\" IS NOT NULL "
            f"AND NOT regexp_matches(\"{col_name}\", "
            f"'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{{2,}}$')"
        ).fetchone()[0]
        return result

    def _count_url_issues_duckdb(self, col_name: str) -> int:
        result = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name} "
            f"WHERE \"{col_name}\" IS NOT NULL "
            f"AND NOT ("
            f"  regexp_matches(\"{col_name}\", '^(https?|ftp)://') "
            f"  OR regexp_matches(\"{col_name}\", '^www\\.') "
            f"  OR regexp_matches(\"{col_name}\", '^[a-zA-Z0-9.-]+\\.[a-zA-Z]{{2,}}(/|$)')"
            f")"
        ).fetchone()[0]
        return result

    def _check_boolean_inconsistency(self, col_name: str) -> dict[str, int]:
        rows = self.conn.execute(
            f"SELECT LOWER(TRIM(\"{col_name}\")), COUNT(*) FROM {self.table_name} "
            f"WHERE \"{col_name}\" IS NOT NULL "
            f"GROUP BY LOWER(TRIM(\"{col_name}\"))"
        ).fetchall()
        counts: dict[str, int] = {
            "true": 0, "yes": 0, "y": 0, "t": 0, "1": 0,
            "false": 0, "no": 0, "n": 0, "f": 0, "0": 0,
        }
        for val, cnt in rows:
            key = str(val) if val is not None else ""
            if key in counts:
                counts[key] = cnt
        return counts

    def _check_messy_column_names(self) -> list[str]:
        """Return column names that are not clean snake_case."""
        bad: list[str] = []
        for col in self._column_names():
            if not _SNAKE_CASE_RE.match(str(col)):
                bad.append(str(col))
        return bad

    def _detect_fuzzy_duplicates(self) -> dict:
        """Detect near-duplicate rows via difflib on sampled text columns."""
        df_sample = self.conn.execute(
            f"SELECT * FROM {self.table_name} USING SAMPLE 500 LIMIT 500"
        ).fetchdf()
        if df_sample.empty:
            return {"count": 0, "threshold": 0.85}

        text_cols = [
            c for c in df_sample.columns
            if df_sample[c].dtype == object and df_sample[c].dropna().nunique() > 1
        ]
        if len(text_cols) == 0:
            return {"count": 0, "threshold": 0.85}

        keys: list[str] = []
        for _, row in df_sample.iterrows():
            parts = [str(row[c]) for c in text_cols if pd.notna(row[c])]
            keys.append(" | ".join(parts).strip().lower())

        n = len(keys)
        fuzzy_pairs = 0
        for i in range(n):
            for j in range(i + 1, n):
                if keys[i] == keys[j]:
                    continue
                ratio = difflib.SequenceMatcher(None, keys[i], keys[j]).ratio()
                if ratio >= 0.85:
                    fuzzy_pairs += 1

        return {"count": fuzzy_pairs, "threshold": 0.85}

    def _count_date_formats(self, col_name: str) -> int:
        """Count distinct date format patterns in a column sample."""
        safe_col = f'"{col_name}"'
        samples = self.conn.execute(
            f"SELECT DISTINCT {safe_col} FROM {self.table_name} "
            f"WHERE {safe_col} IS NOT NULL LIMIT 100"
        ).fetchall()
        if len(samples) < 2:
            return 1

        patterns = [
            (r"^\d{4}-\d{2}-\d{2}$", "YYYY-MM-DD"),
            (r"^\d{2}/\d{2}/\d{4}$", "MM/DD/YYYY"),
            (r"^\d{2}-\d{2}-\d{4}$", "DD-MM-YYYY"),
            (r"^\d{4}/\d{2}/\d{2}$", "YYYY/MM/DD"),
            (r"^\d{2}\.\d{2}\.\d{4}$", "DD.MM.YYYY"),
            (r"^\d{2}-[A-Za-z]{3}-\d{4}$", "DD-Mon-YYYY"),
            (r"^\d{2} [A-Za-z]{3} \d{4}$", "DD Mon YYYY"),
        ]

        seen_formats: set[str] = set()
        for row in samples:
            val = str(row[0]).strip() if row[0] is not None else ""
            matched = False
            for pattern, fmt_name in patterns:
                if re.match(pattern, val):
                    seen_formats.add(fmt_name)
                    matched = True
                    break
            if not matched:
                seen_formats.add("other")

        return len(seen_formats)

    def _detect_outliers_zscore(self, col_name: str) -> dict:
        """Detect outliers using Z-score (|z| > 3) via DuckDB."""
        stats = self.conn.execute(
            f"SELECT AVG(TRY_CAST(\"{col_name}\" AS DOUBLE)), "
            f"STDDEV(TRY_CAST(\"{col_name}\" AS DOUBLE)), "
            f"COUNT(TRY_CAST(\"{col_name}\" AS DOUBLE)) "
            f"FROM {self.table_name}"
        ).fetchone()
        mean, std, cnt = stats[0], stats[1], stats[2]
        if cnt is None or cnt < 5 or std is None or std == 0:
            return {"count": 0, "mean": None, "std": None, "threshold": 3.0}

        lower = round(float(mean - 3.0 * std), 2)
        upper = round(float(mean + 3.0 * std), 2)
        outlier_count = self.conn.execute(
            f"SELECT COUNT(*) FROM {self.table_name} "
            f"WHERE TRY_CAST(\"{col_name}\" AS DOUBLE) IS NOT NULL "
            f"AND (TRY_CAST(\"{col_name}\" AS DOUBLE) < {lower} "
            f"OR TRY_CAST(\"{col_name}\" AS DOUBLE) > {upper})"
        ).fetchone()[0]

        return {
            "count": int(outlier_count),
            "mean": round(float(mean), 2),
            "std": round(float(std), 2),
            "threshold": 3.0,
            "lower_bound": lower,
            "upper_bound": upper,
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def to_pandas(self) -> pd.DataFrame:
        """Export the current table state to a pandas DataFrame."""
        return self.conn.execute(
            f"SELECT * FROM {self.table_name}"
        ).fetchdf()

    def export_csv(self, output_path: str) -> str:
        """Write the current table directly to CSV via DuckDB."""
        path_str = str(Path(output_path).resolve()).replace("\\", "/")
        self.conn.execute(
            f"COPY {self.table_name} TO '{path_str}' (FORMAT CSV, HEADER)"
        )
        return path_str

    def close(self) -> None:
        """Close the DuckDB connection."""
        self.conn.close()


# ---------------------------------------------------------------------------
# Type inference helpers
# ---------------------------------------------------------------------------

DUCKDB_NUMERIC_TYPES = {
    "TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT",
    "FLOAT", "DOUBLE", "REAL", "DECIMAL", "NUMERIC",
}
DUCKDB_DATETIME_TYPES = {"TIMESTAMP", "TIMESTAMP WITH TIME ZONE", "DATE", "TIME", "INTERVAL"}
DUCKDB_STRING_TYPES = {"VARCHAR", "CHAR", "BPCHAR", "TEXT", "STRING"}


def _infer_type_duckdb(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    col_name: str,
    duckdb_type: str,
    sample_values: list[str],
) -> str:
    """Map DuckDB schema type to our inferred type, with heuristics for edge cases."""
    dtype_upper = duckdb_type.upper().split("(")[0].strip()

    if dtype_upper in DUCKDB_DATETIME_TYPES:
        return "datetime"

    if dtype_upper in DUCKDB_NUMERIC_TYPES:
        # Check if this numeric column might actually be an ID/phone-like string
        if dtype_upper in ("BIGINT", "INTEGER", "HUGEINT", "INT"):
            if _looks_like_id_or_phone(sample_values):
                return "string"
        if dtype_upper in ("FLOAT", "DOUBLE", "REAL", "DECIMAL", "NUMERIC"):
            return "float64"
        return "int64"

    if dtype_upper in DUCKDB_STRING_TYPES:
        # Apply heuristics: could be datetime, numeric, or stay string
        return _infer_string_subtype_duckdb(conn, table_name, col_name)

    return "string"


def _looks_like_id_or_phone(samples: list[str]) -> bool:
    """Check if sample values look like phone numbers or formatted IDs."""
    if not samples:
        return False
    formatted_count = 0
    for v in samples:
        if any(ch in v for ch in ("-", "(", ")", " ", "+")):
            formatted_count += 1
    return formatted_count >= len(samples) * 0.5


def _infer_string_subtype_duckdb(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    col_name: str,
) -> str:
    """For VARCHAR columns, check if they are really datetime or numeric."""
    safe_col = f'"{col_name}"'

    # Check datetime
    total = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} WHERE {safe_col} IS NOT NULL"
    ).fetchone()[0]
    if total == 0:
        return "string"

    dt_ok = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} "
        f"WHERE {safe_col} IS NOT NULL AND TRY_CAST({safe_col} AS TIMESTAMP) IS NOT NULL"
    ).fetchone()[0]

    if dt_ok / total >= 0.5:
        return "datetime"

    # Check numeric
    num_ok = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} "
        f"WHERE {safe_col} IS NOT NULL AND TRY_CAST({safe_col} AS DOUBLE) IS NOT NULL"
    ).fetchone()[0]

    if num_ok / total >= 0.5:
        # Check for formatted strings (phone numbers, etc.) among the failures
        if num_ok < total:
            failed = conn.execute(
                f"SELECT {safe_col} FROM {table_name} "
                f"WHERE {safe_col} IS NOT NULL AND TRY_CAST({safe_col} AS DOUBLE) IS NULL "
                f"LIMIT 20"
            ).fetchall()
            failed_strs = [str(r[0]) for r in failed]
            formatted = sum(
                1 for v in failed_strs if any(ch in v for ch in ("-", "(", ")", " ", "+"))
            )
            if len(failed_strs) > 0 and formatted / len(failed_strs) >= 0.5:
                return "string"

        # Detect phone/ID columns: long numeric strings (>=8 chars avg) are
        # likely identifiers, not quantities — keep as string to avoid data loss
        avg_len_result = conn.execute(
            f"SELECT AVG(LENGTH(CAST({safe_col} AS VARCHAR))) FROM {table_name} "
            f"WHERE {safe_col} IS NOT NULL"
        ).fetchone()[0]
        if avg_len_result and avg_len_result >= 8:
            return "string"

        # Check if int or float
        int_ok = conn.execute(
            f"SELECT COUNT(*) FROM {table_name} "
            f"WHERE {safe_col} IS NOT NULL "
            f"AND TRY_CAST({safe_col} AS DOUBLE) IS NOT NULL "
            f"AND TRY_CAST({safe_col} AS DOUBLE) = FLOOR(TRY_CAST({safe_col} AS DOUBLE))"
        ).fetchone()[0]
        if int_ok == num_ok:
            return "int64"
        return "float64"

    return "string"


def _detect_string_subtype_duckdb(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    col_name: str,
) -> str:
    """Detect specialized string subtypes (email, url, json, boolean).
    Called only when _infer_string_subtype_duckdb returns 'string'.
    Returns the subtype name or 'string' if no subtype matches."""
    safe_col = f'"{col_name}"'

    total_non_null = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} "
        f"WHERE {safe_col} IS NOT NULL AND TRIM(CAST({safe_col} AS VARCHAR)) != ''"
    ).fetchone()[0]

    if total_non_null < 3:
        return "string"

    # 1) Email detection
    email_ok = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} "
        f"WHERE {safe_col} IS NOT NULL "
        f"AND regexp_matches(CAST({safe_col} AS VARCHAR), "
        f"'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{{2,}}$')"
    ).fetchone()[0]
    if email_ok / total_non_null >= 0.8:
        return "email"

    # 2) URL detection
    url_ok = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} "
        f"WHERE {safe_col} IS NOT NULL AND ("
        f"  regexp_matches(CAST({safe_col} AS VARCHAR), '^(https?|ftp)://') "
        f"  OR regexp_matches(CAST({safe_col} AS VARCHAR), '^www\\.') "
        f"  OR regexp_matches(CAST({safe_col} AS VARCHAR), '^[a-zA-Z0-9.-]+\\.[a-zA-Z]{{2,}}(/|$)')"
        f")"
    ).fetchone()[0]
    if url_ok / total_non_null >= 0.8:
        return "url"

    # 3) JSON detection
    json_ok = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} "
        f"WHERE {safe_col} IS NOT NULL "
        f"AND (STARTS_WITH(TRIM(CAST({safe_col} AS VARCHAR)), '{{') "
        f"  OR STARTS_WITH(TRIM(CAST({safe_col} AS VARCHAR)), '['))"
        f"AND json_valid(CAST({safe_col} AS VARCHAR))"
    ).fetchone()[0]
    if json_ok >= 3 and json_ok / total_non_null >= 0.7:
        return "json_object"

    # 4) Boolean detection
    bool_set = "'true','false','yes','no','y','n','t','f','1','0'"
    bool_ok = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} "
        f"WHERE {safe_col} IS NOT NULL "
        f"AND LOWER(TRIM(CAST({safe_col} AS VARCHAR))) IN ({bool_set})"
    ).fetchone()[0]
    if bool_ok / total_non_null >= 0.9:
        unique_bool = conn.execute(
            f"SELECT COUNT(DISTINCT LOWER(TRIM(CAST({safe_col} AS VARCHAR)))) "
            f"FROM {table_name} WHERE {safe_col} IS NOT NULL "
            f"AND LOWER(TRIM(CAST({safe_col} AS VARCHAR))) IN ({bool_set})"
        ).fetchone()[0]
        if 2 <= unique_bool <= 10:
            return "boolean"

    return "string"


def _detect_categorical_duckdb(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    col_name: str,
) -> bool:
    """Return True if the column is low-cardinality categorical."""
    safe_col = f'"{col_name}"'
    non_null = conn.execute(
        f"SELECT COUNT(*) FROM {table_name} WHERE {safe_col} IS NOT NULL"
    ).fetchone()[0]
    if non_null == 0:
        return False
    unique = conn.execute(
        f"SELECT COUNT(DISTINCT {safe_col}) FROM {table_name}"
    ).fetchone()[0]
    return unique <= 20 and (unique / non_null) <= 0.2
