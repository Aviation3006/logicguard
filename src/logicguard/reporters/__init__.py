"""Output reporters for LogicGuard scan results."""

from __future__ import annotations

from logicguard.core.models import ScanResult
from logicguard.reporters.sarif import (
    SARIF_SCHEMA_URI,
    SARIF_VERSION,
    build_sarif_report,
    format_sarif,
)
from logicguard.reporters.terminal import format_terminal, print_terminal


def format_json(result: ScanResult, *, indent: int = 2) -> str:
    """Serialize a ScanResult into indented JSON."""
    return result.model_dump_json(indent=indent)


__all__ = [
    "SARIF_SCHEMA_URI",
    "SARIF_VERSION",
    "build_sarif_report",
    "format_json",
    "format_sarif",
    "format_terminal",
    "print_terminal",
]
