import json
import math

import pytest
from pydantic import ValidationError

from logicguard.core.models import Finding, RuleContext, ScanResult, Severity


def test_severity_values_match_spec() -> None:
    assert [s.value for s in Severity] == ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert Severity.HIGH == "HIGH"


def test_rule_context_exact_fields_and_defaults() -> None:
    ctx = RuleContext(
        file_path="src/auth.py",
        language="python",
        function_name="login",
        source_snippet="def login(): pass",
    )
    assert set(RuleContext.model_fields) == {
        "file_path",
        "language",
        "function_name",
        "source_snippet",
        "diff_hunk",
        "ast_signals",
    }
    assert ctx.diff_hunk == ""
    assert ctx.ast_signals == {}


def test_finding_valid_and_json_roundtrip() -> None:
    finding = Finding(
        rule_id="broken-auth",
        title="Missing authentication check",
        severity=Severity.CRITICAL,
        confidence=0.92,
        file_path="src/routes.py",
        start_line=10,
        end_line=24,
        explanation="Admin endpoint lacks auth guard.",
        remediation="Add require_admin dependency.",
        cwe_id="CWE-306",
    )
    restored = Finding.model_validate_json(finding.model_dump_json())
    assert restored == finding
    schema = Finding.model_json_schema()
    assert set(schema["properties"]) == {
        "rule_id",
        "title",
        "severity",
        "confidence",
        "file_path",
        "start_line",
        "end_line",
        "explanation",
        "remediation",
        "cwe_id",
    }


def test_finding_rejects_invalid_bounds_and_nan_confidence() -> None:
    base: dict[str, object] = {
        "rule_id": "idor",
        "title": "IDOR",
        "severity": "HIGH",
        "confidence": 0.8,
        "file_path": "api.py",
        "start_line": 10,
        "end_line": 12,
        "explanation": "No ownership check.",
        "remediation": "Verify owner.",
        "cwe_id": None,
    }
    with pytest.raises(ValidationError):
        Finding.model_validate({**base, "end_line": 5})
    with pytest.raises(ValidationError):
        Finding.model_validate({**base, "confidence": 1.1})
    with pytest.raises(ValidationError):
        Finding.model_validate({**base, "confidence": math.nan})
    with pytest.raises(ValidationError):
        Finding.model_validate({**base, "severity": "INFO"})


def test_finding_rejects_blank_cwe_id_and_omits_regex_pattern() -> None:
    base: dict[str, object] = {
        "rule_id": "idor",
        "title": "IDOR",
        "severity": "HIGH",
        "confidence": 0.8,
        "file_path": "api.py",
        "start_line": 10,
        "end_line": 12,
        "explanation": "No ownership check.",
        "remediation": "Verify owner.",
    }
    with pytest.raises(ValidationError):
        Finding.model_validate({**base, "cwe_id": ""})
    with pytest.raises(ValidationError):
        Finding.model_validate({**base, "cwe_id": "   "})

    schema = Finding.model_json_schema()
    cwe_schema = schema["properties"]["cwe_id"]
    assert "pattern" not in json.dumps(cwe_schema)


def test_scan_result_counts_and_serialization() -> None:
    result = ScanResult(
        findings=[],
        files_scanned=3,
        candidates_evaluated=5,
        provider="ollama:qwen2.5-coder:7b",
        duration_ms=42.5,
    )
    payload = json.loads(result.model_dump_json())
    assert payload["files_scanned"] == 3
    assert payload["candidates_evaluated"] == 5
    with pytest.raises(ValidationError):
        ScanResult(
            findings=[],
            files_scanned=-1,
            candidates_evaluated=0,
            provider="ollama",
            duration_ms=0.0,
        )
