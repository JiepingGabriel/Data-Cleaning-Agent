from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


NULL_MARKERS = {"", "na", "n/a", "null", "none", "nan"}
AUTO_DUCKDB_THRESHOLD_MB = 100


def get_file_size_mb(file_path: str) -> float:
    """Return file size in megabytes."""
    size_bytes = os.path.getsize(file_path)
    return size_bytes / (1024 * 1024)


def should_use_duckdb(file_path: str) -> bool:
    """Return True if the file is large enough to benefit from DuckDB."""
    ext = Path(file_path).suffix.lower()
    if ext != ".csv":
        return False
    return get_file_size_mb(file_path) >= AUTO_DUCKDB_THRESHOLD_MB


def load_dataframe(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported input type: {suffix}")

    return standardize_null_markers(df)


def standardize_null_markers(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    for column in normalized.columns:
        if pd.api.types.is_object_dtype(normalized[column]) or pd.api.types.is_string_dtype(normalized[column]):
            normalized[column] = normalized[column].map(
                lambda value: _normalize_string_null(value)
            )
    return normalized


def _normalize_string_null(value: object) -> object:
    if isinstance(value, str) and value.strip().lower() in NULL_MARKERS:
        return pd.NA
    return value


def ensure_output_dir(output_dir: str) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_cleaned_dataframe(df: pd.DataFrame, input_path: str, output_dir: str) -> str:
    output_path = ensure_output_dir(output_dir)
    source = Path(input_path)
    cleaned_path = output_path / f"{source.stem}_cleaned.csv"
    df.to_csv(cleaned_path, index=False)
    return str(cleaned_path)


def write_report(report_json: str, output_dir: str) -> str:
    output_path = ensure_output_dir(output_dir)
    report_path = output_path / "cleaning_report.json"
    report_path.write_text(report_json, encoding="utf-8")
    return str(report_path)
