import json
from pathlib import Path, PurePosixPath

import pytest

from logicguard import __version__
from logicguard.core.models import Finding, RuleContext, ScanResult, Severity
from logicguard.reporters import format_json
from logicguard.reporters.sarif import (
    SARIF_SCHEMA_URI,
    SARIF_VERSION,
    build_sarif_report,
    format_sarif,
)
from logicguard.rules.base import BaseRule, RuleRegistry


class _RegisteredAuthRule(BaseRule):
    rule_id = "auth-missing"
    title = "Missing authentication check"
    default_severity = Severity.CRITICAL
    cwe_id = "CWE-306"
    description = "Admin endpoint lacks auth guard."
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return True

    def build_prompt(self, context: RuleContext) -> str:
        return "check"


class _RegisteredNoCweRule(BaseRule):
    rule_id = "custom-invariant"
    title = "Broken state transition"
    default_severity = Severity.LOW
    cwe_id = ""
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return True

    def build_prompt(self, context: RuleContext) -> str:
        return "check"


def test_sarif_2_1_0_schema_structure_rule_metadata_and_windows_uris() -> None:
    registry = RuleRegistry()
    registry.register(_RegisteredAuthRule())
    registry.register(_RegisteredNoCweRule())

    finding_win = Finding(
        rule_id="auth-missing",
        title="Missing authentication check",
        severity=Severity.CRITICAL,
        confidence=0.95,
        file_path=r"src\routes\admin.py",
        start_line=10,
        end_line=15,
        explanation="No auth check on admin handler.",
        remediation="Enforce admin role.",
        cwe_id="CWE-306",
    )
    finding_unregistered = Finding(
        rule_id="fallback-rule",
        title="Fallback issue",
        severity=Severity.MEDIUM,
        confidence=0.7,
        file_path="worker.py",
        start_line=4,
        end_line=4,
        explanation="Swallowed exception.",
        remediation="Log error.",
        cwe_id=None,
    )
    result = ScanResult(
        findings=[finding_win, finding_unregistered],
        files_scanned=2,
        candidates_evaluated=2,
        provider="offline-ast",
        duration_ms=4.2,
    )

    report = build_sarif_report(result, registry=registry)
    assert report["$schema"] == SARIF_SCHEMA_URI
    assert report["version"] == SARIF_VERSION
    assert len(report["runs"]) == 1

    driver = report["runs"][0]["tool"]["driver"]
    assert driver["name"] == "LogicGuard"
    assert driver["version"] == __version__
    rules_by_id = {r["id"]: r for r in driver["rules"]}
    assert set(rules_by_id) == {"auth-missing", "custom-invariant", "fallback-rule"}
    assert rules_by_id["auth-missing"]["defaultConfiguration"]["level"] == "error"
    assert "external/cwe/cwe-306" in rules_by_id["auth-missing"]["properties"]["tags"]
    assert rules_by_id["auth-missing"]["properties"]["security-severity"] == "9.5"
    assert rules_by_id["custom-invariant"]["defaultConfiguration"]["level"] == "note"
    assert rules_by_id["custom-invariant"]["properties"]["tags"] == ["security"]
    assert "cwe_id" not in rules_by_id["custom-invariant"]["properties"]
    assert rules_by_id["fallback-rule"]["defaultConfiguration"]["level"] == "warning"
    assert rules_by_id["fallback-rule"]["properties"]["tags"] == ["security"]
    assert "cwe_id" not in rules_by_id["fallback-rule"]["properties"]

    sarif_results = report["runs"][0]["results"]
    assert len(sarif_results) == 2
    first = sarif_results[0]
    assert first["ruleId"] == "auth-missing"
    assert driver["rules"][first["ruleIndex"]]["id"] == "auth-missing"
    assert first["level"] == "error"
    phys = first["locations"][0]["physicalLocation"]
    assert phys["artifactLocation"]["uri"] == "src/routes/admin.py"
    assert phys["artifactLocation"]["uriBaseId"] == "%SRCROOT%"
    assert phys["region"] == {"startLine": 10, "endLine": 15}

    second = sarif_results[1]
    assert second["ruleId"] == "fallback-rule"
    assert driver["rules"][second["ruleIndex"]]["id"] == "fallback-rule"
    assert second["level"] == "warning"

    parsed = json.loads(format_sarif(result, registry=registry))
    assert parsed == report


def test_sarif_handles_relative_dot_prefix_absolute_paths_and_duplicate_unregistered(
    tmp_path: Path,
) -> None:
    abs_file = tmp_path / "pkg" / "handler.py"
    finding_rel = Finding(
        rule_id="unreg-1",
        title="Issue one",
        severity=Severity.HIGH,
        confidence=0.88,
        file_path="./src/app.py",
        start_line=1,
        end_line=2,
        explanation="Explanation one.",
        remediation="Fix one.",
        cwe_id="CWE-79",
    )
    finding_abs = Finding(
        rule_id="unreg-1",
        title="Issue two",
        severity=Severity.HIGH,
        confidence=0.81,
        file_path=str(abs_file),
        start_line=5,
        end_line=6,
        explanation="Explanation two.",
        remediation="Fix two.",
        cwe_id="CWE-79",
    )
    result = ScanResult(
        findings=[finding_rel, finding_abs],
        files_scanned=2,
        candidates_evaluated=2,
        provider="offline-ast",
        duration_ms=3.0,
    )
    report = build_sarif_report(result)
    driver = report["runs"][0]["tool"]["driver"]
    assert len(driver["rules"]) == 1
    assert driver["rules"][0]["properties"]["security-severity"] == "8.0"
    assert "external/cwe/cwe-79" in driver["rules"][0]["properties"]["tags"]

    sarif_results = report["runs"][0]["results"]
    assert sarif_results[0]["ruleIndex"] == 0
    assert sarif_results[1]["ruleIndex"] == 0
    rel_loc = sarif_results[0]["locations"][0]["physicalLocation"]["artifactLocation"]
    assert rel_loc == {"uri": "src/app.py", "uriBaseId": "%SRCROOT%"}
    abs_loc = sarif_results[1]["locations"][0]["physicalLocation"]["artifactLocation"]
    assert abs_loc["uri"] == abs_file.resolve().as_uri()
    assert "uriBaseId" not in abs_loc


def test_format_json_serializes_scan_result() -> None:
    result = ScanResult(
        findings=[],
        files_scanned=1,
        candidates_evaluated=0,
        provider="offline-ast",
        duration_ms=0.25,
    )
    parsed = json.loads(format_json(result))
    assert parsed["files_scanned"] == 1
    assert parsed["provider"] == "offline-ast"
    assert parsed["findings"] == []


def test_sarif_preserves_windows_drive_colon_on_posix_and_handles_unc_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _finding(file_path: str) -> Finding:
        return Finding(
            rule_id="r1",
            title="Issue",
            severity=Severity.LOW,
            confidence=0.8,
            file_path=file_path,
            start_line=1,
            end_line=1,
            explanation="Exp.",
            remediation="Rem.",
        )

    posix_and_unc_result = ScanResult(
        findings=[
            _finding(r"\\fileserver\share\src\app.py"),
            _finding("//fileserver/share/src/my app.py"),
            _finding("/opt/app/my file.py"),
        ],
        files_scanned=3,
        candidates_evaluated=3,
        provider="offline-ast",
        duration_ms=1.0,
    )
    report = build_sarif_report(posix_and_unc_result)
    locs = [
        item["locations"][0]["physicalLocation"]["artifactLocation"]
        for item in report["runs"][0]["results"]
    ]
    assert locs == [
        {"uri": "file://fileserver/share/src/app.py"},
        {"uri": "file://fileserver/share/src/my%20app.py"},
        {"uri": "file:///opt/app/my%20file.py"},
    ]

    monkeypatch.setattr("logicguard.reporters.sarif.Path", PurePosixPath)
    win_on_posix_result = ScanResult(
        findings=[_finding(r"C:\Users\dev\my app.py")],
        files_scanned=1,
        candidates_evaluated=1,
        provider="offline-ast",
        duration_ms=1.0,
    )
    cross_report = build_sarif_report(win_on_posix_result)
    cross_locs = [
        item["locations"][0]["physicalLocation"]["artifactLocation"]
        for item in cross_report["runs"][0]["results"]
    ]
    assert cross_locs == [{"uri": "file:///C:/Users/dev/my%20app.py"}]
