"""SARIF 2.1.0 reporter for LogicGuard scan results."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import quote

from logicguard import __version__
from logicguard.core.models import Finding, ScanResult, Severity
from logicguard.rules.base import RuleRegistry

SARIF_SCHEMA_URI = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"

_SEVERITY_TO_SARIF_LEVEL: dict[Severity, str] = {
    Severity.LOW: "note",
    Severity.MEDIUM: "warning",
    Severity.HIGH: "error",
    Severity.CRITICAL: "error",
}

_SEVERITY_TO_SECURITY_SEVERITY: dict[Severity, str] = {
    Severity.LOW: "2.5",
    Severity.MEDIUM: "5.5",
    Severity.HIGH: "8.0",
    Severity.CRITICAL: "9.5",
}


def _build_rule_descriptor(
    *,
    rule_id: str,
    title: str,
    description: str,
    severity: Severity,
    cwe_id: str | None,
) -> dict[str, Any]:
    """Build a SARIF reportingDescriptor object for a rule or fallback finding."""
    tags = ["security"]
    normalized_cwe = cwe_id.strip() if cwe_id else ""
    properties: dict[str, Any] = {
        "security-severity": _SEVERITY_TO_SECURITY_SEVERITY[severity],
        "tags": tags,
    }
    if normalized_cwe:
        tags.append(f"external/cwe/{normalized_cwe.lower()}")
        properties["cwe_id"] = normalized_cwe

    return {
        "id": rule_id,
        "name": title,
        "shortDescription": {"text": title},
        "fullDescription": {"text": description or title},
        "defaultConfiguration": {"level": _SEVERITY_TO_SARIF_LEVEL[severity]},
        "properties": properties,
    }


def _build_artifact_location(file_path: str) -> dict[str, str]:
    """Normalize a finding file path into a SARIF artifactLocation object."""
    normalized = file_path.replace("\\", "/")
    if normalized.startswith("//") and len(normalized) > 2 and normalized[2] != "/":
        unc_path = normalized.lstrip("/")
        return {"uri": f"file://{quote(unc_path, safe=':/')}"}

    path_obj = Path(file_path)
    if path_obj.is_absolute():
        return {"uri": path_obj.resolve().as_uri()}
    if PurePosixPath(normalized).is_absolute():
        return {"uri": f"file://{quote(PurePosixPath(normalized).as_posix(), safe=':/')}"}
    if PureWindowsPath(file_path).is_absolute():
        return {"uri": f"file:///{quote(normalized.lstrip('/'), safe=':/')}"}

    relative_uri = PurePosixPath(normalized).as_posix()
    return {"uri": relative_uri, "uriBaseId": "%SRCROOT%"}


def _build_sarif_result(finding: Finding, rule_index: int) -> dict[str, Any]:
    """Build a single SARIF result entry bound to its driver rule index."""
    properties: dict[str, Any] = {
        "confidence": finding.confidence,
        "severity": finding.severity.value,
        "remediation": finding.remediation,
    }
    normalized_cwe = finding.cwe_id.strip() if finding.cwe_id else ""
    if normalized_cwe:
        properties["cwe_id"] = normalized_cwe

    return {
        "ruleId": finding.rule_id,
        "ruleIndex": rule_index,
        "level": _SEVERITY_TO_SARIF_LEVEL[finding.severity],
        "message": {
            "text": (
                f"{finding.title}: {finding.explanation} "
                f"Remediation: {finding.remediation}"
            )
        },
        "locations": [
            {
                "physicalLocation": {
                    "artifactLocation": _build_artifact_location(finding.file_path),
                    "region": {
                        "startLine": finding.start_line,
                        "endLine": finding.end_line,
                    },
                }
            }
        ],
        "properties": properties,
    }


def build_sarif_report(
    result: ScanResult,
    *,
    registry: RuleRegistry | None = None,
) -> dict[str, Any]:
    """Build a SARIF 2.1.0 report dictionary from a ScanResult."""
    rules: list[dict[str, Any]] = []
    rule_index_by_id: dict[str, int] = {}

    if registry is not None:
        for rule in registry.all():
            rule_index_by_id[rule.rule_id] = len(rules)
            rules.append(
                _build_rule_descriptor(
                    rule_id=rule.rule_id,
                    title=rule.title,
                    description=rule.description,
                    severity=rule.default_severity,
                    cwe_id=rule.cwe_id,
                )
            )

    sarif_results: list[dict[str, Any]] = []
    for finding in result.findings:
        if finding.rule_id not in rule_index_by_id:
            rule_index_by_id[finding.rule_id] = len(rules)
            rules.append(
                _build_rule_descriptor(
                    rule_id=finding.rule_id,
                    title=finding.title,
                    description=finding.explanation,
                    severity=finding.severity,
                    cwe_id=finding.cwe_id,
                )
            )
        sarif_results.append(
            _build_sarif_result(finding, rule_index_by_id[finding.rule_id])
        )

    return {
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "LogicGuard",
                        "version": __version__,
                        "rules": rules,
                    }
                },
                "results": sarif_results,
            }
        ],
    }


def format_sarif(
    result: ScanResult,
    *,
    registry: RuleRegistry | None = None,
    indent: int = 2,
) -> str:
    """Serialize a ScanResult into a formatted SARIF 2.1.0 JSON string."""
    return json.dumps(build_sarif_report(result, registry=registry), indent=indent)
