import io
from pathlib import Path

import pytest
from rich.console import Console

from logicguard.core.models import Finding, ScanResult, Severity
from logicguard.reporters.terminal import format_terminal, print_terminal


def test_format_terminal_renders_file_line_snippets_and_summary() -> None:
    finding = Finding(
        rule_id="test-rule",
        title="Missing auth check",
        severity=Severity.HIGH,
        confidence=0.92,
        file_path="src/api.py",
        start_line=3,
        end_line=4,
        explanation="Endpoint mutates state without auth.",
        remediation="Add require_auth dependency.",
        cwe_id="CWE-862",
    )
    result = ScanResult(
        findings=[finding],
        files_scanned=1,
        candidates_evaluated=2,
        provider="ollama:qwen2.5-coder:7b",
        duration_ms=15.4,
    )
    rendered = format_terminal(
        result,
        file_sources={"src/api.py": "line1\nline2\ndef bad():\n    return db.drop()\nline5\n"},
    )
    assert "src/api.py:3-4" in rendered
    assert "HIGH" in rendered
    assert "test-rule" in rendered
    assert "def bad():" in rendered
    assert "Endpoint mutates state without auth." in rendered
    assert "Add require_auth dependency." in rendered
    assert "ollama:qwen2.5-coder:7b" in rendered
    assert "CWE-862" in rendered
    assert "line1" in rendered
    assert "line5" in rendered


def test_format_terminal_handles_unreadable_file_and_clean_scan() -> None:
    missing_finding = Finding(
        rule_id="r1",
        title="Issue",
        severity=Severity.MEDIUM,
        confidence=0.5,
        file_path="deleted/missing.py",
        start_line=1,
        end_line=2,
        explanation="Problem.",
        remediation="Fix.",
        cwe_id=None,
    )
    rendered_missing = format_terminal(
        ScanResult(
            findings=[missing_finding],
            files_scanned=1,
            candidates_evaluated=1,
            provider="offline-ast",
            duration_ms=1.0,
        )
    )
    assert "deleted/missing.py:1-2" in rendered_missing
    assert "[source unavailable]" in rendered_missing

    clean = format_terminal(
        ScanResult(
            findings=[],
            files_scanned=2,
            candidates_evaluated=0,
            provider="offline-ast",
            duration_ms=0.5,
        )
    )
    assert "No security findings detected." in clean


def test_format_terminal_reads_from_repo_root_and_blocks_path_traversal(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "app.py"
    target.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    secret = tmp_path / "secret.py"
    secret.write_text("TOP_SECRET = 'do-not-leak'\n", encoding="utf-8")

    valid_finding = Finding(
        rule_id="r-valid",
        title="Valid file",
        severity=Severity.LOW,
        confidence=0.6,
        file_path="app.py",
        start_line=2,
        end_line=2,
        explanation="Check line 2.",
        remediation="Update line 2.",
    )
    traversal_finding = Finding(
        rule_id="r-trav",
        title="Traversal attempt",
        severity=Severity.HIGH,
        confidence=0.9,
        file_path="../secret.py",
        start_line=1,
        end_line=1,
        explanation="Outside repo root.",
        remediation="Ignore.",
    )

    rendered = format_terminal(
        ScanResult(
            findings=[valid_finding, traversal_finding],
            files_scanned=2,
            candidates_evaluated=2,
            provider="offline-ast",
            duration_ms=2.0,
        ),
        repo_root=repo,
    )
    assert "b = 2" in rendered
    assert "TOP_SECRET" not in rendered
    assert "[source unavailable]" in rendered


def test_print_terminal_writes_to_provided_console() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, no_color=True, width=100)
    result = ScanResult(
        findings=[],
        files_scanned=3,
        candidates_evaluated=5,
        provider="offline-ast",
        duration_ms=12.3,
    )
    print_terminal(result, console=console)
    output = buf.getvalue()
    assert "No security findings detected." in output
    assert "offline-ast" in output


def test_format_terminal_preserves_bracketed_route_path_in_panel_title() -> None:
    finding = Finding(
        rule_id="auth-missing",
        title="Missing auth check",
        severity=Severity.HIGH,
        confidence=0.9,
        file_path="src/app/users/[id]/route.ts",
        start_line=2,
        end_line=3,
        explanation="Route deletes user without auth.",
        remediation="Check session before deleting.",
    )
    rendered = format_terminal(
        ScanResult(
            findings=[finding],
            files_scanned=1,
            candidates_evaluated=1,
            provider="offline-ast",
            duration_ms=1.5,
        ),
        file_sources={
            "src/app/users/[id]/route.ts": (
                "export async function DELETE() {\n  return db.users.delete();\n}\n"
            )
        },
    )
    panel_top_border = rendered.splitlines()[0]
    assert "src/app/users/[id]/route.ts:2-3" in panel_top_border


def test_format_terminal_blocks_external_absolute_path_when_repo_root_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    inside = workspace / "local.py"
    inside.write_text("SAFE_LOCAL = 'ok'\n", encoding="utf-8")

    outside = tmp_path / "outside_secret.py"
    outside.write_text("EXTERNAL_SECRET = 'do-not-leak'\n", encoding="utf-8")

    monkeypatch.chdir(workspace)
    inside_finding = Finding(
        rule_id="r-in",
        title="Inside cwd",
        severity=Severity.LOW,
        confidence=0.7,
        file_path=str(inside),
        start_line=1,
        end_line=1,
        explanation="Inside cwd.",
        remediation="Keep.",
    )
    outside_finding = Finding(
        rule_id="r-out",
        title="Outside cwd",
        severity=Severity.HIGH,
        confidence=0.9,
        file_path=str(outside),
        start_line=1,
        end_line=1,
        explanation="Outside cwd.",
        remediation="Block.",
    )
    rendered = format_terminal(
        ScanResult(
            findings=[inside_finding, outside_finding],
            files_scanned=2,
            candidates_evaluated=2,
            provider="offline-ast",
            duration_ms=1.0,
        )
    )
    assert "SAFE_LOCAL" in rendered
    assert "EXTERNAL_SECRET" not in rendered
    assert "[source unavailable]" in rendered


def test_format_terminal_handles_backslash_file_sources_and_provider_brackets() -> None:
    finding = Finding(
        rule_id="r-win",
        title="Backslash lookup",
        severity=Severity.MEDIUM,
        confidence=0.8,
        file_path="src/sub/api.py",
        start_line=1,
        end_line=2,
        explanation="Check.",
        remediation="Fix.",
    )
    rendered = format_terminal(
        ScanResult(
            findings=[finding],
            files_scanned=1,
            candidates_evaluated=1,
            provider="custom/[v1]",
            duration_ms=1.0,
        ),
        file_sources={r"src\sub\api.py": "first_line()\nsecond_line()\n"},
    )
    assert "first_line()" in rendered
    assert "second_line()" in rendered
    assert "[source unavailable]" not in rendered
    assert "custom/[v1]" in rendered

