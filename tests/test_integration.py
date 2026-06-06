from __future__ import annotations

import json

import pandas as pd

from data_cleaning_agent.agent import DataCleaningAgent
from data_cleaning_agent.models import TaskContext


def _write_dirty_csv(tmp_path):
    path = tmp_path / "dirty.csv"
    pd.DataFrame(
        {
            "First Name": [" alice ", "ALICE", "Bob", "Bob", None],
            "age": [20, 20, 30, 30, 999],
            "email": [
                "A@EXAMPLE.COM",
                "a@example.com",
                "bob@example.com",
                "bob@example.com",
                "bad-email",
            ],
        }
    ).to_csv(path, index=False)
    return path


def test_deterministic_pipeline_writes_explainable_report(tmp_path):
    input_path = _write_dirty_csv(tmp_path)
    output_dir = tmp_path / "out"
    task = TaskContext(input_path=str(input_path), output_dir=str(output_dir))

    report = DataCleaningAgent().run(task, use_duckdb=False)

    assert report.cleaned_output_path.endswith("_cleaned.csv")
    assert report.profile_after is not None
    assert report.action_impact
    assert "issues_before" in report.change_summary
    report_path = output_dir / "cleaning_report.json"
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["profile_after"] is not None
    assert isinstance(data["unresolved_issues"], list)
    assert isinstance(data["action_impact"], list)
    assert "change_summary" in data


def test_forced_duckdb_and_pandas_paths_produce_same_shape(tmp_path):
    input_path = _write_dirty_csv(tmp_path)
    pandas_dir = tmp_path / "pandas"
    duckdb_dir = tmp_path / "duckdb"

    pandas_report = DataCleaningAgent().run(
        TaskContext(input_path=str(input_path), output_dir=str(pandas_dir)),
        use_duckdb=False,
    )
    duckdb_report = DataCleaningAgent().run(
        TaskContext(input_path=str(input_path), output_dir=str(duckdb_dir)),
        use_duckdb=True,
    )

    pandas_out = pd.read_csv(pandas_report.cleaned_output_path)
    duckdb_out = pd.read_csv(duckdb_report.cleaned_output_path)

    assert list(pandas_out.columns) == list(duckdb_out.columns)
    assert len(pandas_out) == len(duckdb_out)
    assert duckdb_report.profile_after is not None
