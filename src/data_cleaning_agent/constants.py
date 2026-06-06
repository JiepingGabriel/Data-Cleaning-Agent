"""
Shared constants used across the data_cleaning_agent package.

Regex patterns for email/URL detection, boolean value sets, and null
markers are defined once here to avoid duplication across profiling.py,
detector.py, executor.py, io.py, and duckdb_engine.py.
"""

from __future__ import annotations

import re

# Regex patterns for subtype detection
EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
URL_RE = re.compile(r"^(https?|ftp)://|^www\.|[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(/|$)")

# Boolean value sets (used in profiling.py, executor.py)
BOOLEAN_TRUE: set[str] = {"true", "yes", "y", "t", "1"}
BOOLEAN_FALSE: set[str] = {"false", "no", "n", "f", "0"}
BOOLEAN_VALUES: set[str] = BOOLEAN_TRUE | BOOLEAN_FALSE

# Canonical boolean mapping (used in executor.py, duckdb_engine.py)
BOOLEAN_MAP: dict[str, str] = {
    "true": "true", "yes": "true", "y": "true", "t": "true", "1": "true",
    "false": "false", "no": "false", "n": "false", "f": "false", "0": "false",
}

# Boolean counts template keys (used in detector.py, duckdb_engine.py)
BOOLEAN_COUNT_KEYS = [
    "true", "yes", "y", "t", "1",
    "false", "no", "n", "f", "0",
]

# Null markers for CSV/Excel loading (used in io.py, duckdb_engine.py)
NULL_MARKERS: set[str] = {"", "na", "n/a", "null", "none", "nan"}
