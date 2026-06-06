from __future__ import annotations

import ast
import difflib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import textwrap

import pandas as pd

from .constants import BOOLEAN_MAP
from .models import CleaningAction, CleaningPlan, ExecutionLog


def execute_plan(
    df: pd.DataFrame,
    plan: CleaningPlan,
    on_action_start=None,
) -> tuple[pd.DataFrame, list[ExecutionLog]]:
    """Run a cleaning plan.

    Args:
        df: input dataframe
        plan: cleaning plan
        on_action_start: optional callback `(index, total, action) -> None`
            invoked just before each action runs. Used by the agent layer to
            stream per-step progress to the UI.
    """
    logs: list[ExecutionLog] = []
    df_current = df.copy()

    # Build old→new column name map before any renaming
    col_name_map: dict[str, str] = {}
    total = len(plan.actions)

    for idx, action in enumerate(plan.actions):
        if on_action_start is not None:
            try:
                on_action_start(idx, total, action)
            except Exception:
                pass  # progress callback must never break execution

        # If columns were renamed, update this action's column reference
        if col_name_map and action.column and action.column in col_name_map:
            action.column = col_name_map[action.column]

        handler = _EXECUTOR_REGISTRY.get(action.action_type)
        if handler is None:
            logs.append(
                ExecutionLog(
                    step=action.step,
                    action_type=action.action_type,
                    column=action.column,
                    success=False,
                    before_summary={},
                    after_summary={},
                    message=f"Unknown action type: {action.action_type}",
                )
            )
            continue

        before = _column_snapshot(df_current, action.column)

        try:
            df_current = handler(df_current, action)
            # If normalize_column_names ran, update column name map for remaining actions
            if action.action_type == "normalize_column_names":
                col_name_map = action.parameters.get("col_map", {})

            after = _column_snapshot(df_current, action.column)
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

    return df_current, logs


def _column_snapshot(df: pd.DataFrame, column: str | None) -> dict:
    if column is None or column not in df.columns:
        return {"row_count": len(df)}
    series = df[column]
    return {
        "row_count": len(df),
        "dtype": str(series.dtype),
        "missing": int(series.isna().sum()),
        "unique": int(series.nunique()),
    }


# ---------------------------------------------------------------
# Action handlers
# ---------------------------------------------------------------


def _drop_duplicate_rows(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    return df.drop_duplicates().reset_index(drop=True)


def _normalize_text(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    mask = df[column].notna()
    df.loc[mask, column] = df.loc[mask, column].astype(str).str.strip().str.title()
    return df


def _parse_datetime(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    df[column] = pd.to_datetime(df[column], format="mixed", errors="coerce")
    return df


def _fill_missing_numeric_median(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    numeric = pd.to_numeric(df[column], errors="coerce")
    median_val = numeric.median(skipna=True)
    if not pd.isna(median_val):
        df[column] = numeric.fillna(median_val)
    return df


def _fill_missing_text_mode(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    mode_vals = df[column].mode(dropna=True)
    if len(mode_vals) > 0:
        df[column] = df[column].fillna(mode_vals[0])
    return df


def _fill_missing_text_constant(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    value = action.parameters.get("value", "Unknown")
    df[column] = df[column].fillna(value)
    return df


def _cap_outliers_iqr(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    numeric = pd.to_numeric(df[column], errors="coerce")
    lower = action.parameters.get("lower_bound")
    upper = action.parameters.get("upper_bound")
    if action.parameters.get("recompute_bounds"):
        lower, upper = _iqr_bounds(numeric)
    if lower is not None:
        numeric = numeric.clip(lower=lower)
    if upper is not None:
        numeric = numeric.clip(upper=upper)
    df[column] = numeric
    return df


def _iqr_bounds(series: pd.Series) -> tuple[float | None, float | None]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return None, None
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return None, None
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def _parse_json(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    mask = df[column].notna()

    def _normalize(val: object) -> object:
        if not isinstance(val, str):
            return val
        s = val.strip()
        if not (s.startswith("{") or s.startswith("[")):
            return val
        try:
            obj = json.loads(s)
            return json.dumps(obj, sort_keys=True, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError, TypeError):
            return val

    df.loc[mask, column] = df.loc[mask, column].apply(_normalize)
    return df


def _lowercase_strip(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    mask = df[column].notna()
    df.loc[mask, column] = df.loc[mask, column].astype(str).str.strip().str.lower()
    return df


def _normalize_boolean_df(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    mask = df[column].notna()
    normalized = df.loc[mask, column].astype(str).str.strip().str.lower()
    df.loc[mask, column] = normalized.map(lambda v: BOOLEAN_MAP.get(v, v))
    return df


def _normalize_column_names(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    """Convert column names to snake_case: lowercase, spaces/periods to underscores."""
    import re

    df = df.copy()
    col_map: dict[str, str] = {}
    for col in df.columns:
        name = str(col).strip()
        name = re.sub(r"[\s\-\.\(\)]+", "_", name)
        name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
        name = re.sub(r"_+", "_", name)
        name = name.lower().strip("_")
        if name != col:
            col_map[col] = name
    df.rename(columns=col_map, inplace=True)
    # Store mapping so execute_plan can update remaining actions
    action.parameters["col_map"] = col_map
    return df


def _drop_fuzzy_duplicates(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    """Drop near-duplicate rows using difflib fuzzy matching."""
    threshold = action.parameters.get("threshold", 0.85)
    text_cols = [
        c for c in df.columns
        if df[c].dtype == object and df[c].dropna().nunique() > 1
    ]
    if len(text_cols) == 0:
        return df

    # Build combined text keys
    keys: list[str] = []
    for _, row in df.iterrows():
        parts = [str(row[c]) for c in text_cols if pd.notna(row[c])]
        keys.append(" | ".join(parts).strip().lower())

    # Mark fuzzy duplicates (keep first occurrence)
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
    return df


def _normalize_date_format_df(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    """Convert datetime column to ISO 8601 date string (YYYY-MM-DD)."""
    column = action.column
    if column is None or column not in df.columns:
        return df
    df = df.copy()
    parsed = pd.to_datetime(df[column], format="mixed", errors="coerce")
    # Format only valid datetimes; leave NaT as is (outputs NaT/NaN)
    mask = parsed.notna()
    df.loc[mask, column] = parsed[mask].dt.strftime("%Y-%m-%d")
    return df


def _cap_outliers_zscore_df(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    """Cap numeric outliers using Z-score method (|z| > threshold)."""
    column = action.column
    if column is None or column not in df.columns:
        return df
    lower = action.parameters.get("lower_bound")
    upper = action.parameters.get("upper_bound")
    df = df.copy()
    numeric = pd.to_numeric(df[column], errors="coerce")
    if lower is not None:
        numeric = numeric.clip(lower=lower)
    if upper is not None:
        numeric = numeric.clip(upper=upper)
    df[column] = numeric
    return df


def _execute_custom_code(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    """Execute user-supplied pandas code in a subprocess sandbox with timeout."""
    code = action.parameters.get("code", "")
    if not code or not isinstance(code, str):
        return df

    try:
        return execute_custom_code_sandbox(
            df,
            code,
            column=action.column,
            timeout=10.0,
        )
    except Exception as exc:
        raise RuntimeError(f"Custom code execution failed: {exc}") from exc


def _exec_with_timeout(code: str, globals_dict: dict, locals_dict: dict, timeout: float) -> None:
    """Run `exec(code)` with a wall-clock timeout.

    Runs the code in a daemon thread and joins with a deadline. On timeout we
    raise TimeoutError; the thread is left to wind down on its own (Python
    can't forcibly kill threads, but daemon=True means it dies with the
    process and won't block exit). Exceptions from the code are re-raised.
    """
    import threading

    captured: list[BaseException] = []
    done = threading.Event()

    def _runner() -> None:
        try:
            exec(code, globals_dict, locals_dict)
        except BaseException as exc:  # noqa: BLE001 — surface any failure
            captured.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    if not done.wait(timeout=timeout):
        raise TimeoutError(
            f"Custom code exceeded {timeout:.0f}s timeout (possible infinite loop)"
        )
    if captured:
        raise captured[0]


def execute_custom_code_sandbox(
    df: pd.DataFrame,
    code: str,
    column: str | None = None,
    timeout: float = 10.0,
) -> pd.DataFrame:
    """Run custom pandas-cleaning code in a separate Python process.

    This is intentionally stricter than a normal Python REPL. The code is AST
    checked before launch, receives only df/pd/column/series plus restricted
    builtins, and runs in a temp directory with a wall-clock timeout. The child
    process returns a pickled DataFrame; anything else is rejected.
    """
    _validate_custom_code_ast(code)

    with tempfile.TemporaryDirectory(prefix="dca_sandbox_") as tmp:
        input_path = os.path.join(tmp, "input.pkl")
        output_path = os.path.join(tmp, "output.pkl")
        code_path = os.path.join(tmp, "user_code.py")
        runner_path = os.path.join(tmp, "runner.py")

        with open(input_path, "wb") as f:
            pickle.dump(df.copy(), f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(code_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(_SANDBOX_RUNNER)

        env = os.environ.copy()
        env["PYTHONNOUSERSITE"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                runner_path,
                input_path,
                output_path,
                code_path,
                column or "",
            ],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "child process failed").strip()
            raise RuntimeError(detail[:1000])
        if not os.path.exists(output_path):
            raise RuntimeError("sandbox did not produce an output DataFrame")
        with open(output_path, "rb") as f:
            result = pickle.load(f)
        if not isinstance(result, pd.DataFrame):
            raise RuntimeError("sandbox output was not a pandas DataFrame")
        return result.reset_index(drop=True)


def _validate_custom_code_ast(code: str) -> None:
    """Reject code shapes that should never be needed for data cleaning."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"invalid Python syntax: {exc}") from exc

    banned_nodes = (
        ast.Import,
        ast.ImportFrom,
        ast.Global,
        ast.Nonlocal,
        ast.ClassDef,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.Lambda,
        ast.With,
        ast.AsyncWith,
        ast.Try,
    )
    banned_call_names = {
        "__import__",
        "compile",
        "eval",
        "exec",
        "globals",
        "input",
        "locals",
        "open",
    }
    banned_attrs = {
        "to_clipboard",
        "to_csv",
        "to_excel",
        "to_feather",
        "to_hdf",
        "to_json",
        "to_orc",
        "to_parquet",
        "to_pickle",
        "to_sql",
    }
    banned_pd_prefixes = ("read_",)

    for node in ast.walk(tree):
        if isinstance(node, banned_nodes):
            raise ValueError(f"{type(node).__name__} is not allowed in custom code")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise ValueError("dunder attribute access is not allowed")
            if node.attr in banned_attrs:
                raise ValueError(f"{node.attr} is not allowed in custom code")
            if isinstance(node.value, ast.Name) and node.value.id == "pd":
                if node.attr.startswith(banned_pd_prefixes):
                    raise ValueError(f"pd.{node.attr} is not allowed in custom code")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in banned_call_names:
                raise ValueError(f"{func.id}() is not allowed in custom code")


_SANDBOX_RUNNER = textwrap.dedent(
    r"""
    import pickle
    import sys

    import pandas as pd

    SAFE_BUILTINS = {
        "True": True,
        "False": False,
        "None": None,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "min": min,
        "max": max,
        "sum": sum,
        "abs": abs,
        "round": round,
        "sorted": sorted,
        "reversed": reversed,
        "type": type,
        "isinstance": isinstance,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
    }

    input_path, output_path, code_path, column = sys.argv[1:5]
    with open(input_path, "rb") as f:
        df = pickle.load(f)
    with open(code_path, "r", encoding="utf-8") as f:
        code = f.read()

    local_vars = {
        "df": df,
        "pd": pd,
        "column": column or None,
        "series": df[column].copy() if column and column in df.columns else None,
    }
    exec(code, {"__builtins__": SAFE_BUILTINS}, local_vars)
    result = local_vars.get("df", df)
    if not isinstance(result, pd.DataFrame):
        raise TypeError("custom code must leave variable 'df' as a pandas DataFrame")
    with open(output_path, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
    """
)


# Restricted builtins for execute_custom_code sandbox.
# Only safe operations are exposed; dangerous ones (__import__, open, exec, eval,
# compile, etc.) are excluded.
_SAFE_BUILTINS: dict[str, object] = {
    "True": True,
    "False": False,
    "None": None,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "len": len,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "reversed": reversed,
    "type": type,
    "isinstance": isinstance,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
}


_EXECUTOR_REGISTRY = {
    "drop_duplicate_rows": _drop_duplicate_rows,
    "normalize_text": _normalize_text,
    "parse_json": _parse_json,
    "parse_datetime": _parse_datetime,
    "normalize_email": _lowercase_strip,
    "normalize_url": _lowercase_strip,
    "normalize_boolean": _normalize_boolean_df,
    "fill_missing_numeric_median": _fill_missing_numeric_median,
    "fill_missing_text_mode": _fill_missing_text_mode,
    "fill_missing_text_constant": _fill_missing_text_constant,
    "cap_outliers_iqr": _cap_outliers_iqr,
    "normalize_column_names": _normalize_column_names,
    "drop_fuzzy_duplicates": _drop_fuzzy_duplicates,
    "normalize_date_format": _normalize_date_format_df,
    "cap_outliers_zscore": _cap_outliers_zscore_df,
    "execute_custom_code": _execute_custom_code,
}
