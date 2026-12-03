"""Typer CLI entry point for LogicGuard (`scan`, `diff`, `rules`)."""

import os
import subprocess
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from logicguard.core.engine import SEVERITY_RANK, LogicGuardEngine
from logicguard.core.models import Finding, ScanResult, Severity
from logicguard.providers import ProviderError, create_provider
from logicguard.reporters import (
    format_json,
    format_sarif,
    format_terminal,
    print_terminal,
)
from logicguard.rules.base import RuleRegistry, discover_rules

DEFAULT_RULES_PACKAGE = "logicguard.rules"


class OutputFormat(StrEnum):
    """Supported CLI report output formats."""

    TERMINAL = "terminal"
    JSON = "json"
    SARIF = "sarif"


class ProviderChoice(StrEnum):
    """Supported verification provider backends."""

    OLLAMA = "ollama"
    OPENROUTER = "openrouter"
    ANTHROPIC = "anthropic"


class FailOnLevel(StrEnum):
    """Minimum finding severity threshold that triggers exit code 1."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


_FAIL_ON_TO_SEVERITY: dict[FailOnLevel, Severity] = {
    FailOnLevel.LOW: Severity.LOW,
    FailOnLevel.MEDIUM: Severity.MEDIUM,
    FailOnLevel.HIGH: Severity.HIGH,
    FailOnLevel.CRITICAL: Severity.CRITICAL,
}

FormatOption = Annotated[
    OutputFormat,
    typer.Option("--format", help="Report output format."),
]
OutputOption = Annotated[
    Path | None,
    typer.Option("--output", help="Write report to a file instead of stdout."),
]
FailOnOption = Annotated[
    FailOnLevel,
    typer.Option("--fail-on", help="Minimum finding severity causing exit code 1."),
]
ProviderOption = Annotated[
    ProviderChoice,
    typer.Option("--provider", help="LLM verification provider backend."),
]
ModelOption = Annotated[
    str | None,
    typer.Option("--model", help="Override the default model for the selected provider."),
]
OfflineOnlyOption = Annotated[
    bool,
    typer.Option("--offline-only", help="Run deterministic AST checks with zero network calls."),
]

app = typer.Typer(
    name="logicguard",
    help="Diff-aware static + LLM security analyzer.",
    no_args_is_help=True,
)


def should_fail(findings: Sequence[Finding], fail_on: FailOnLevel) -> bool:
    """Return True when any finding meets or exceeds the fail_on severity threshold."""
    threshold = SEVERITY_RANK[_FAIL_ON_TO_SEVERITY[fail_on]]
    return any(SEVERITY_RANK[finding.severity] >= threshold for finding in findings)


def _run_git(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Execute a git command, raising RuntimeError when git is unavailable."""
    if cwd is not None and not cwd.exists():
        raise FileNotFoundError(f"Working directory does not exist: {cwd}")
    cmd = ["git", *args]
    env = {**os.environ, "LC_ALL": "C", "LANG": "C"}
    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("git executable not found on PATH.") from exc


def _is_unborn_head_error(stderr: str) -> bool:
    """Return True if git diff HEAD failed because HEAD does not exist yet."""
    lowered = stderr.lower()
    return (
        "ambiguous argument 'head'" in lowered
        or "unknown revision" in lowered
        or "bad revision 'head'" in lowered
        or "needed a single revision" in lowered
    )


def get_git_diff(base: str | None = None, *, cwd: Path | None = None) -> tuple[str, Path]:
    """Collect unified git diff output and the resolved repository root directory."""
    cleaned_base: str | None = None
    if base is not None:
        cleaned_base = base.strip()
        if not cleaned_base:
            raise ValueError("Git base reference must not be blank.")
        if "\x00" in cleaned_base:
            raise ValueError("Git base reference must not contain NUL bytes.")
        if cleaned_base.startswith("-"):
            raise ValueError(f"Invalid git base reference {base!r}: must not start with '-'.")

    working_dir = cwd if cwd is not None else Path.cwd()
    top_proc = _run_git(["rev-parse", "--show-toplevel"], cwd=working_dir)
    in_git_repo = top_proc.returncode == 0 and bool(top_proc.stdout.strip())
    repo_root = Path(top_proc.stdout.strip()) if in_git_repo else working_dir

    ref = cleaned_base if cleaned_base is not None else "HEAD"
    diff_args = ["diff", "--no-ext-diff", "--no-color"]
    diff_proc = _run_git([*diff_args, ref], cwd=repo_root)

    if (
        diff_proc.returncode != 0
        and cleaned_base is None
        and in_git_repo
        and _is_unborn_head_error(diff_proc.stderr)
    ):
        diff_proc = _run_git(diff_args, cwd=repo_root)

    if diff_proc.returncode != 0:
        detail = diff_proc.stderr.strip() or f"exit code {diff_proc.returncode}"
        raise RuntimeError(f"git diff failed: {detail}")

    return diff_proc.stdout, repo_root


def _exit_with_error(exc: BaseException) -> NoReturn:
    """Print an error message to stderr and exit with code 2."""
    err_console = Console(stderr=True)
    err_console.print(f"Error: {exc}", style="bold red", markup=False)
    raise typer.Exit(code=2)


def _write_output_file(output: Path, content: str) -> None:
    """Write formatted report content to disk, creating parent directories if needed."""
    output.parent.mkdir(parents=True, exist_ok=True)
    normalized = content if content.endswith("\n") else f"{content}\n"
    output.write_text(normalized, encoding="utf-8")


def _render_result(
    result: ScanResult,
    *,
    output_format: OutputFormat,
    output: Path | None,
    registry: RuleRegistry,
    repo_root: Path | None = None,
) -> None:
    """Render a ScanResult to stdout or a target file in the requested format."""
    if output_format == OutputFormat.TERMINAL:
        if output is not None:
            _write_output_file(output, format_terminal(result, repo_root=repo_root))
        else:
            print_terminal(result, repo_root=repo_root)
        return

    rendered = (
        format_json(result)
        if output_format == OutputFormat.JSON
        else format_sarif(result, registry=registry)
    )
    if output is not None:
        _write_output_file(output, rendered)
    else:
        typer.echo(rendered)


def _execute_scan(
    *,
    output_format: OutputFormat,
    output: Path | None,
    fail_on: FailOnLevel,
    provider_choice: ProviderChoice,
    model: str | None,
    offline_only: bool,
    scan_fn: Callable[[LogicGuardEngine], tuple[ScanResult, Path | None]],
) -> int:
    """Instantiate provider and engine, run scan_fn, render output, and return exit code."""
    registry = discover_rules(DEFAULT_RULES_PACKAGE)
    provider = create_provider(
        provider=provider_choice.value,
        model=model,
        offline_only=offline_only,
    )
    try:
        engine = LogicGuardEngine(provider, registry=registry)
        result, repo_root = scan_fn(engine)
    finally:
        close_fn = getattr(provider, "close", None)
        if callable(close_fn):
            close_fn()

    _render_result(
        result,
        output_format=output_format,
        output=output,
        registry=registry,
        repo_root=repo_root,
    )
    return 1 if should_fail(result.findings, fail_on) else 0


def _run_guarded(action: Callable[[], int]) -> None:
    """Execute a CLI command body, mapping runtime and config failures to exit code 2."""
    try:
        exit_code = action()
    except (
        ProviderError,
        ImportError,
        SyntaxError,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        _exit_with_error(exc)
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


def _print_rules(registry: RuleRegistry) -> None:
    """Display discovered rules as an ASCII table, or a clear empty-state message."""
    console = Console()
    discovered = registry.all()
    if not discovered:
        console.print("No security rules registered.")
        return

    table = Table(title="Registered Security Rules", box=box.ASCII)
    table.add_column("Rule ID", style="bold", no_wrap=True)
    table.add_column("Title")
    table.add_column("Severity", no_wrap=True)
    table.add_column("CWE", no_wrap=True)
    table.add_column("Languages")
    for rule in discovered:
        table.add_row(
            Text(rule.rule_id),
            Text(rule.title),
            Text(rule.default_severity.value),
            Text(rule.cwe_id.strip() or "-"),
            Text(", ".join(rule.languages)),
        )
    console.print(table)


@app.command()
def scan(
    target: Annotated[Path, typer.Argument(help="File or directory path to scan.")],
    output_format: FormatOption = OutputFormat.TERMINAL,
    output: OutputOption = None,
    fail_on: FailOnOption = FailOnLevel.MEDIUM,
    provider: ProviderOption = ProviderChoice.OLLAMA,
    model: ModelOption = None,
    offline_only: OfflineOnlyOption = False,
) -> None:
    """Scan a file or directory for business-logic vulnerabilities."""

    def _action() -> int:
        if not target.exists():
            raise FileNotFoundError(f"Scan target does not exist: {target}")
        resolved_cwd = Path.cwd().resolve()
        resolved_target = target.resolve()
        scan_root = (
            resolved_cwd
            if resolved_target.is_relative_to(resolved_cwd)
            else (resolved_target if resolved_target.is_dir() else resolved_target.parent)
        )
        return _execute_scan(
            output_format=output_format,
            output=output,
            fail_on=fail_on,
            provider_choice=provider,
            model=model,
            offline_only=offline_only,
            scan_fn=lambda engine: (engine.scan_path(target), scan_root),
        )

    _run_guarded(_action)


@app.command()
def diff(
    base: Annotated[
        str | None,
        typer.Option("--base", help="Git ref or range to diff against (defaults to HEAD)."),
    ] = None,
    output_format: FormatOption = OutputFormat.TERMINAL,
    output: OutputOption = None,
    fail_on: FailOnOption = FailOnLevel.MEDIUM,
    provider: ProviderOption = ProviderChoice.OLLAMA,
    model: ModelOption = None,
    offline_only: OfflineOnlyOption = False,
) -> None:
    """Scan changed functions in the current git diff for business-logic vulnerabilities."""

    def _action() -> int:
        diff_text, repo_root = get_git_diff(base)
        return _execute_scan(
            output_format=output_format,
            output=output,
            fail_on=fail_on,
            provider_choice=provider,
            model=model,
            offline_only=offline_only,
            scan_fn=lambda engine: (engine.scan_diff(diff_text, repo_root=repo_root), repo_root),
        )

    _run_guarded(_action)


@app.command()
def rules() -> None:
    """List all auto-discovered security rules."""

    def _action() -> int:
        registry = discover_rules(DEFAULT_RULES_PACKAGE)
        _print_rules(registry)
        return 0

    _run_guarded(_action)
