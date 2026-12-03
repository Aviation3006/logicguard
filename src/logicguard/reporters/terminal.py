"""Rich terminal reporter for LogicGuard scan results."""

from __future__ import annotations

import io
from collections.abc import Mapping
from pathlib import Path

from rich import box
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from logicguard.core.ast_parser import detect_language
from logicguard.core.models import Finding, ScanResult, Severity

_CONTEXT_LINES = 2
_DEFAULT_TERMINAL_WIDTH = 120

_SEVERITY_STYLES: dict[Severity, str] = {
    Severity.LOW: "cyan",
    Severity.MEDIUM: "yellow",
    Severity.HIGH: "red",
    Severity.CRITICAL: "bold red",
}


def _read_source_text(
    file_path: str,
    *,
    repo_root: Path | None,
    file_sources: Mapping[str, str] | None,
) -> str | None:
    """Resolve source code from an in-memory map or a safe path under repo_root."""
    if file_sources is not None:
        if file_path in file_sources:
            return file_sources[file_path]
        normalized = file_path.replace("\\", "/")
        if normalized in file_sources:
            return file_sources[normalized]

    if "\x00" in file_path:
        return None

    raw_path = Path(file_path)
    try:
        if raw_path.is_absolute():
            candidate = raw_path.resolve()
            if repo_root is not None and not candidate.is_relative_to(repo_root.resolve()):
                return None
        else:
            base_root = (repo_root if repo_root is not None else Path.cwd()).resolve()
            candidate = (base_root / raw_path).resolve()
            if not candidate.is_relative_to(base_root):
                return None

        if not candidate.is_file():
            return None
        return candidate.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return None


def _build_snippet_renderable(finding: Finding, source_text: str | None) -> RenderableType:
    """Build a line-numbered Rich Syntax snippet with context, or a fallback marker."""
    if source_text is None:
        return Text("[source unavailable]", style="dim")

    lines = source_text.splitlines()
    if not lines or finding.start_line > len(lines):
        return Text("[source unavailable]", style="dim")

    context_start = max(1, finding.start_line - _CONTEXT_LINES)
    context_end = min(len(lines), finding.end_line + _CONTEXT_LINES)
    snippet = "\n".join(lines[context_start - 1 : context_end])
    language = detect_language(finding.file_path) or "text"
    highlight_lines = set(range(finding.start_line, min(finding.end_line, context_end) + 1))

    return Syntax(
        snippet,
        language,
        line_numbers=True,
        start_line=context_start,
        highlight_lines=highlight_lines,
        word_wrap=True,
    )


def _build_finding_panel(
    finding: Finding,
    *,
    repo_root: Path | None,
    file_sources: Mapping[str, str] | None,
) -> Panel:
    """Build a Rich Panel displaying finding metadata, code snippet, and guidance."""
    severity_style = _SEVERITY_STYLES[finding.severity]
    location = f"{finding.file_path}:{finding.start_line}-{finding.end_line}"

    header = Text.assemble(
        (f"[{finding.severity.value}]", severity_style),
        " ",
        (finding.rule_id, "bold"),
        f" - {finding.title}",
    )
    meta_parts = [f"Location: {location}", f"Confidence: {finding.confidence:.2f}"]
    if finding.cwe_id:
        meta_parts.append(finding.cwe_id)
    metadata = Text(" | ".join(meta_parts), style="dim")

    source_text = _read_source_text(
        finding.file_path,
        repo_root=repo_root,
        file_sources=file_sources,
    )
    snippet = _build_snippet_renderable(finding, source_text)
    explanation = Text.assemble(("Explanation: ", "bold"), finding.explanation)
    remediation = Text.assemble(("Remediation: ", "bold"), finding.remediation)

    return Panel(
        Group(header, metadata, snippet, explanation, remediation),
        title=Text(location),
        box=box.ASCII,
        expand=True,
    )


def _build_summary_table(result: ScanResult) -> Table:
    """Build an ASCII summary table for scan telemetry."""
    table = Table(title="Scan Summary", box=box.ASCII, show_header=False)
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Findings", str(len(result.findings)))
    table.add_row("Files scanned", str(result.files_scanned))
    table.add_row("Candidates evaluated", str(result.candidates_evaluated))
    table.add_row("Provider", result.provider)
    table.add_row("Duration", f"{result.duration_ms:.1f} ms")
    return table


def _build_terminal_renderables(
    result: ScanResult,
    *,
    repo_root: Path | None = None,
    file_sources: Mapping[str, str] | None = None,
) -> list[RenderableType]:
    """Build the ordered list of Rich renderables for a scan result."""
    renderables: list[RenderableType] = []
    if not result.findings:
        renderables.append(
            Panel(
                Text("No security findings detected.", style="green"),
                title="LogicGuard",
                box=box.ASCII,
            )
        )
    else:
        for finding in result.findings:
            renderables.append(
                _build_finding_panel(
                    finding,
                    repo_root=repo_root,
                    file_sources=file_sources,
                )
            )
    renderables.append(_build_summary_table(result))
    return renderables


def print_terminal(
    result: ScanResult,
    *,
    console: Console | None = None,
    repo_root: Path | None = None,
    file_sources: Mapping[str, str] | None = None,
) -> None:
    """Render scan findings and summary telemetry to a Rich Console."""
    target_console = console if console is not None else Console()
    for renderable in _build_terminal_renderables(
        result,
        repo_root=repo_root,
        file_sources=file_sources,
    ):
        target_console.print(renderable)


def format_terminal(
    result: ScanResult,
    *,
    repo_root: Path | None = None,
    file_sources: Mapping[str, str] | None = None,
) -> str:
    """Render scan findings and summary telemetry to a plain text string."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        force_terminal=False,
        no_color=True,
        width=_DEFAULT_TERMINAL_WIDTH,
    )
    print_terminal(
        result,
        console=console,
        repo_root=repo_root,
        file_sources=file_sources,
    )
    return buffer.getvalue()
