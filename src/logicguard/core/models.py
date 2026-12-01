"""Core Pydantic v2 data contracts for LogicGuard."""

from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, Field, field_validator, model_validator


class Severity(StrEnum):
    """Severity levels for reported business-logic findings."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RuleContext(BaseModel):
    """Structured context passed to security rules for evaluation."""

    file_path: str = Field(min_length=1)
    language: str = Field(min_length=1)
    function_name: str = Field(min_length=1)
    source_snippet: str
    diff_hunk: str = ""
    ast_signals: dict[str, Any] = Field(default_factory=dict)


class Finding(BaseModel):
    """Validated security finding produced by a rule evaluation."""

    rule_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    file_path: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    explanation: str = Field(min_length=1)
    remediation: str = Field(min_length=1)
    # Omit regex pattern so LLM structured-output JSON schemas remain compatible.
    cwe_id: str | None = None

    @field_validator("cwe_id")
    @classmethod
    def _reject_blank_cwe_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("cwe_id must not be blank when provided")
        return value

    @model_validator(mode="after")
    def _validate_line_range(self) -> Self:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line")
        return self


class ScanResult(BaseModel):
    """Aggregate outcome and telemetry for a LogicGuard scan run."""

    findings: list[Finding] = Field(default_factory=list)
    files_scanned: int = Field(ge=0)
    candidates_evaluated: int = Field(ge=0)
    provider: str = Field(min_length=1)
    duration_ms: float = Field(ge=0.0, allow_inf_nan=False)
