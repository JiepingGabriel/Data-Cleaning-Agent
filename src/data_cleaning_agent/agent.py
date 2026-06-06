from __future__ import annotations

from pathlib import Path
from typing import Literal

from .detector import detect_issues
from .duckdb_engine import DuckDBEngine
from .executor import execute_plan
from .io import (
    ensure_output_dir,
    get_file_size_mb,
    load_dataframe,
    should_use_duckdb,
    write_cleaned_dataframe,
    write_report,
)
from .models import CleaningReport, TaskContext
from .planner import build_plan
from .profiling import profile_dataframe
from .reporting import generate_report, report_to_json
from .validator import validate_result


class DataCleaningAgent:
    def __init__(self):
        self.last_report: CleaningReport | None = None

    def run(
        self,
        task: TaskContext,
        use_duckdb: bool | Literal["auto"] = "auto",
    ) -> CleaningReport:
        if use_duckdb == "auto":
            use_duckdb = should_use_duckdb(task.input_path)

        if use_duckdb and Path(task.input_path).suffix.lower() == ".csv":
            return self._run_duckdb(task)
        return self._run_pandas(task)

    def _run_pandas(self, task: TaskContext) -> CleaningReport:
        # 1) Load data
        df = load_dataframe(task.input_path)

        # 2) Profile
        profile = profile_dataframe(df)

        # 3) Detect issues
        issues = detect_issues(df, profile)

        # 4) Plan actions
        plan = build_plan(issues)

        # 5) Execute plan
        df_cleaned, logs = execute_plan(df, plan)

        # 6) Validate
        validation = validate_result(df, df_cleaned, issues)

        # 7) Save outputs
        cleaned_path = write_cleaned_dataframe(df_cleaned, task.input_path, task.output_dir)

        # 8) Generate and save report
        report = generate_report(
            task,
            profile,
            issues,
            plan,
            logs,
            validation,
            cleaned_path,
            df_before=df,
            df_after=df_cleaned,
        )
        report_json = report_to_json(report)
        report_file = write_report(report_json, task.output_dir)

        report.cleaned_output_path = cleaned_path

        self.last_report = report

        # Print summary to console
        self._print_summary(report, report_file)

        return report

    def _run_duckdb(self, task: TaskContext) -> CleaningReport:
        """Run the pipeline with DuckDB acceleration for large CSV files."""
        print(f"Using DuckDB engine (file size: {get_file_size_mb(task.input_path):.1f} MB)")

        engine = DuckDBEngine(task.input_path)
        engine.load()

        # 2) Profile (DuckDB)
        profile = engine.profile()

        # 3) Detect issues (DuckDB)
        issues = engine.detect_issues(profile)

        # 4) Plan actions (same planner — model-based, backend-agnostic)
        plan = build_plan(issues)

        # 5) Execute plan (DuckDB)
        df_cleaned, logs = engine.execute(plan)

        # 6) Validate (needs pandas DataFrames for comparison)
        # Re-load original for validation comparison
        df_before = load_dataframe(task.input_path)
        validation = validate_result(df_before, df_cleaned, issues)

        # 7) Save outputs
        output_dir = ensure_output_dir(task.output_dir)
        cleaned_path = str(output_dir / f"{Path(task.input_path).stem}_cleaned.csv")
        engine.export_csv(cleaned_path)

        # 8) Generate and save report
        report = generate_report(
            task,
            profile,
            issues,
            plan,
            logs,
            validation,
            cleaned_path,
            df_before=df_before,
            df_after=df_cleaned,
        )
        report_json = report_to_json(report)
        report_file = write_report(report_json, task.output_dir)

        report.cleaned_output_path = cleaned_path
        self.last_report = report

        engine.close()
        self._print_summary(report, report_file)

        return report

    @staticmethod
    def _print_summary(report: CleaningReport, report_file: str) -> None:
        print("\n" + "=" * 60)
        print("Data Cleaning Agent — Completed")
        print("=" * 60)
        print(f"Input          : {report.task.input_path}")
        print(f"Rows (before)  : {report.profile_before.row_count}")
        print(f"Duplicates     : {report.profile_before.duplicate_row_count}")
        print(f"Issues found   : {len(report.issues)}")
        print(f"Plan steps     : {len(report.plan.actions)}")
        print()

        for log in report.execution_logs:
            ok = "OK" if log.success else "FAIL"
            col_info = log.column or "rows"
            print(f"  [{ok}] step {log.step}: {log.action_type} ({col_info}) - {log.message}")

        print()
        print(f"Validation     : {'PASSED' if report.validation.passed else 'WARNINGS'}")
        for problem in report.validation.problems:
            print(f"    - {problem.message}")
        for suggestion in report.validation.suggestions:
            print(f"    Suggestion: {suggestion}")

        print(f"\nCleaned output : {report.cleaned_output_path}")
        print(f"Report file    : {report_file}")
        print("=" * 60 + "\n")
