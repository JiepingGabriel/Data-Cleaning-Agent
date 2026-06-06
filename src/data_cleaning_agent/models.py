from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskContext(BaseModel):
    input_path: str
    output_dir: str
    user_instruction: str = "Clean this dataset and improve data quality."
    dataset_name: str | None = None


class ColumnProfile(BaseModel):
    name: str
    inferred_type: str
    missing_ratio: float
    unique_ratio: float
    sample_values: list[str]
    normalized_candidate: bool = False
    datetime_candidate: bool = False
    numeric_candidate: bool = False
    json_candidate: bool = False
    email_candidate: bool = False
    url_candidate: bool = False
    boolean_candidate: bool = False
    categorical_candidate: bool = False


class DataProfile(BaseModel):
    row_count: int
    column_count: int
    duplicate_row_count: int
    columns: list[ColumnProfile]


class DataIssue(BaseModel):
    issue_type: Literal[
        "missing_values",
        "duplicate_rows",
        "text_format_inconsistency",
        "invalid_datetime",
        "numeric_outliers",
        "invalid_json",
        "json_schema_drift",
        "invalid_email",
        "invalid_url",
        "inconsistent_boolean",
        "messy_column_names",
        "near_duplicate_rows",
        "inconsistent_date_format",
        "numeric_outliers_zscore",
    ]
    column: str | None = None
    severity: Literal["low", "medium", "high"]
    description: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class CleaningAction(BaseModel):
    step: int
    action_type: Literal[
        "drop_duplicate_rows",
        "normalize_text",
        "normalize_column_names",
        "parse_json",
        "parse_datetime",
        "normalize_date_format",
        "normalize_email",
        "normalize_url",
        "normalize_boolean",
        "drop_fuzzy_duplicates",
        "fill_missing_text_mode",
        "fill_missing_text_constant",
        "fill_missing_numeric_median",
        "cap_outliers_iqr",
        "cap_outliers_zscore",
        "execute_custom_code",
    ]
    column: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    reason: str
    risk: Literal["low", "medium", "high"]


class CleaningPlan(BaseModel):
    actions: list[CleaningAction]


class ExecutionLog(BaseModel):
    step: int
    action_type: str
    column: str | None = None
    success: bool
    before_summary: dict[str, Any] = Field(default_factory=dict)
    after_summary: dict[str, Any] = Field(default_factory=dict)
    message: str


class ValidationProblem(BaseModel):
    type: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationResult(BaseModel):
    passed: bool
    metrics_before_after: dict[str, Any] = Field(default_factory=dict)
    problems: list[ValidationProblem] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class CleaningReport(BaseModel):
    task: TaskContext
    profile_before: DataProfile
    profile_after: DataProfile | None = None
    issues: list[DataIssue]
    unresolved_issues: list[DataIssue] = Field(default_factory=list)
    plan: CleaningPlan
    execution_logs: list[ExecutionLog]
    action_impact: list[dict[str, Any]] = Field(default_factory=list)
    change_summary: dict[str, Any] = Field(default_factory=dict)
    validation: ValidationResult
    cleaned_output_path: str
