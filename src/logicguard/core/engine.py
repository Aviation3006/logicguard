"""Core two-stage scan orchestration engine and finding deduplication."""

import asyncio
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from logicguard.core.ast_parser import detect_language, extract_rule_contexts
from logicguard.core.diff_slicer import parse_unified_diff, slice_diff
from logicguard.core.models import Finding, RuleContext, ScanResult, Severity
from logicguard.providers.base import BaseProvider
from logicguard.rules.base import BaseRule, RuleRegistry, discover_rules

SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".worktrees",
        "dist",
        "build",
    }
)

SERIAL_PROVIDERS: frozenset[str] = frozenset({"ollama", "offline-ast"})
DEFAULT_CONCURRENCY: int = 4


def _normalize_posix_path(file_path: str) -> str:
    return Path(file_path.replace("\\", "/")).as_posix()


def deduplicate_findings(findings: Iterable[Finding]) -> list[Finding]:
    """Deduplicate findings by rule and location, retaining highest severity and confidence."""
    best_by_key: dict[tuple[str, str, int, int], Finding] = {}
    for finding in findings:
        key = (
            finding.rule_id,
            _normalize_posix_path(finding.file_path),
            finding.start_line,
            finding.end_line,
        )
        existing = best_by_key.get(key)
        if existing is None or (
            SEVERITY_RANK[finding.severity],
            finding.confidence,
        ) > (
            SEVERITY_RANK[existing.severity],
            existing.confidence,
        ):
            best_by_key[key] = finding

    return sorted(
        best_by_key.values(),
        key=lambda item: (
            -SEVERITY_RANK[item.severity],
            item.file_path,
            item.start_line,
            item.end_line,
            item.rule_id,
        ),
    )


def _can_resolve_diff_source(
    file_path: str,
    *,
    repo_root: Path | None,
    file_sources: Mapping[str, str] | None,
) -> bool:
    """Mirror diff_slicer source safety checks without re-parsing file contents."""
    if "\x00" in file_path:
        return False
    if file_sources is not None and file_path in file_sources:
        return True
    if repo_root is None:
        return False
    try:
        resolved_root = repo_root.resolve()
        candidate = (repo_root / file_path).resolve()
    except (OSError, ValueError):
        return False
    if not candidate.is_relative_to(resolved_root):
        return False
    try:
        if not candidate.is_file():
            return False
        with candidate.open("rb"):
            return True
    except (OSError, ValueError):
        return False


def _count_resolvable_diff_files(
    diff_text: str,
    *,
    repo_root: Path | None,
    file_sources: Mapping[str, str] | None,
) -> int:
    """Count unique non-deleted, supported-language, resolvable files touched by diff_text."""
    effective_root = Path.cwd() if repo_root is None and file_sources is None else repo_root
    scanned_paths: set[str] = set()
    for file_diff in parse_unified_diff(diff_text):
        if file_diff.is_deleted or not file_diff.hunks:
            continue
        if detect_language(file_diff.file_path) is None:
            continue
        if _can_resolve_diff_source(
            file_diff.file_path,
            repo_root=effective_root,
            file_sources=file_sources,
        ):
            scanned_paths.add(_normalize_posix_path(file_diff.file_path))
    return len(scanned_paths)


def _format_scanned_path(path: Path) -> str:
    """Format a scanned file path as POSIX relative to cwd when inside cwd."""
    try:
        resolved_path = path.resolve()
        resolved_cwd = Path.cwd().resolve()
    except OSError:
        return path.as_posix()
    if resolved_path.is_relative_to(resolved_cwd):
        return resolved_path.relative_to(resolved_cwd).as_posix()
    return resolved_path.as_posix()


def _collect_target_files(target: Path) -> list[tuple[Path, str]]:
    """Collect `(path, language)` tuples for supported files, pruning IGNORED_DIRS."""
    if not target.exists():
        raise FileNotFoundError(f"Scan target does not exist: {target}")
    if target.is_file():
        language = detect_language(target)
        return [(target, language)] if language is not None else []
    if not target.is_dir():
        return []

    collected: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(name for name in dirnames if name not in IGNORED_DIRS)
        for filename in sorted(filenames):
            candidate = Path(dirpath) / filename
            if not candidate.is_file():
                continue
            language = detect_language(candidate)
            if language is not None:
                collected.append((candidate, language))
    return collected


class LogicGuardEngine:
    """Orchestrates Stage 1 AST/diff extraction, rule matching, verification, and dedup."""

    def __init__(
        self,
        provider: BaseProvider,
        registry: RuleRegistry | None = None,
        *,
        max_concurrency: int | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry if registry is not None else discover_rules("logicguard.rules")
        if max_concurrency is None:
            resolved_concurrency = (
                1 if provider.provider_name.lower() in SERIAL_PROVIDERS else DEFAULT_CONCURRENCY
            )
        else:
            resolved_concurrency = max_concurrency
        if resolved_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self.max_concurrency = resolved_concurrency

    def _build_candidates(
        self, contexts: Sequence[RuleContext]
    ) -> list[tuple[RuleContext, BaseRule]]:
        candidates: list[tuple[RuleContext, BaseRule]] = []
        for context in contexts:
            for rule in self.registry.match_candidates(context):
                candidates.append((context, rule))
        return candidates

    def _build_scan_result(
        self,
        raw_findings: Iterable[Finding],
        *,
        files_scanned: int,
        candidates_evaluated: int,
        started_at: float,
    ) -> ScanResult:
        elapsed_ms = max(0.0, (time.perf_counter() - started_at) * 1000.0)
        return ScanResult(
            findings=deduplicate_findings(raw_findings),
            files_scanned=files_scanned,
            candidates_evaluated=candidates_evaluated,
            provider=self.provider.provider_id,
            duration_ms=elapsed_ms,
        )

    def _scan_contexts(
        self,
        contexts: Sequence[RuleContext],
        *,
        files_scanned: int,
        started_at: float,
    ) -> ScanResult:
        candidates = self._build_candidates(contexts)
        raw_findings: list[Finding] = []
        for context, rule in candidates:
            finding = self.provider.verify(context, rule)
            if finding is not None:
                raw_findings.append(finding)
        return self._build_scan_result(
            raw_findings,
            files_scanned=files_scanned,
            candidates_evaluated=len(candidates),
            started_at=started_at,
        )

    async def _ascan_contexts(
        self,
        contexts: Sequence[RuleContext],
        *,
        files_scanned: int,
        started_at: float,
    ) -> ScanResult:
        candidates = self._build_candidates(contexts)
        if not candidates:
            return self._build_scan_result(
                [],
                files_scanned=files_scanned,
                candidates_evaluated=0,
                started_at=started_at,
            )

        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _evaluate(context: RuleContext, rule: BaseRule) -> Finding | None:
            async with semaphore:
                return await self.provider.averify(context, rule)

        tasks: list[asyncio.Task[Finding | None]] = [
            asyncio.create_task(_evaluate(context, rule)) for context, rule in candidates
        ]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        raw_findings = [finding for finding in results if finding is not None]
        return self._build_scan_result(
            raw_findings,
            files_scanned=files_scanned,
            candidates_evaluated=len(candidates),
            started_at=started_at,
        )

    def _prepare_diff_scan(
        self,
        diff_text: str,
        *,
        repo_root: Path | None = None,
        file_sources: Mapping[str, str] | None = None,
    ) -> tuple[list[RuleContext], int]:
        contexts = slice_diff(diff_text, repo_root=repo_root, file_sources=file_sources)
        files_scanned = _count_resolvable_diff_files(
            diff_text,
            repo_root=repo_root,
            file_sources=file_sources,
        )
        return contexts, files_scanned

    def _prepare_path_scan(self, target: str | Path) -> tuple[list[RuleContext], int]:
        files = _collect_target_files(Path(target))
        contexts: list[RuleContext] = []
        files_scanned = 0
        for file_path, language in files:
            source = file_path.read_text(encoding="utf-8", errors="replace")
            display_path = _format_scanned_path(file_path)
            contexts.extend(extract_rule_contexts(source, language, file_path=display_path))
            files_scanned += 1
        return contexts, files_scanned

    def scan_contexts(self, contexts: Sequence[RuleContext], *, files_scanned: int) -> ScanResult:
        """Synchronously evaluate pre-extracted RuleContext objects."""
        if files_scanned < 0:
            raise ValueError("files_scanned must be non-negative")
        return self._scan_contexts(
            contexts,
            files_scanned=files_scanned,
            started_at=time.perf_counter(),
        )

    async def ascan_contexts(
        self, contexts: Sequence[RuleContext], *, files_scanned: int
    ) -> ScanResult:
        """Asynchronously evaluate pre-extracted RuleContext objects with bounded concurrency."""
        if files_scanned < 0:
            raise ValueError("files_scanned must be non-negative")
        return await self._ascan_contexts(
            contexts,
            files_scanned=files_scanned,
            started_at=time.perf_counter(),
        )

    def scan_diff(
        self,
        diff_text: str,
        *,
        repo_root: Path | None = None,
        file_sources: Mapping[str, str] | None = None,
    ) -> ScanResult:
        """Synchronously slice a unified diff and evaluate matching candidates."""
        started_at = time.perf_counter()
        contexts, files_scanned = self._prepare_diff_scan(
            diff_text,
            repo_root=repo_root,
            file_sources=file_sources,
        )
        return self._scan_contexts(
            contexts,
            files_scanned=files_scanned,
            started_at=started_at,
        )

    async def ascan_diff(
        self,
        diff_text: str,
        *,
        repo_root: Path | None = None,
        file_sources: Mapping[str, str] | None = None,
    ) -> ScanResult:
        """Asynchronously slice a unified diff and evaluate matching candidates."""
        started_at = time.perf_counter()
        contexts, files_scanned = self._prepare_diff_scan(
            diff_text,
            repo_root=repo_root,
            file_sources=file_sources,
        )
        return await self._ascan_contexts(
            contexts,
            files_scanned=files_scanned,
            started_at=started_at,
        )

    def scan_path(self, target: str | Path) -> ScanResult:
        """Synchronously scan a file or directory tree for supported source files."""
        started_at = time.perf_counter()
        contexts, files_scanned = self._prepare_path_scan(target)
        return self._scan_contexts(
            contexts,
            files_scanned=files_scanned,
            started_at=started_at,
        )

    async def ascan_path(self, target: str | Path) -> ScanResult:
        """Asynchronously scan a file or directory tree for supported source files."""
        started_at = time.perf_counter()
        contexts, files_scanned = self._prepare_path_scan(target)
        return await self._ascan_contexts(
            contexts,
            files_scanned=files_scanned,
            started_at=started_at,
        )
