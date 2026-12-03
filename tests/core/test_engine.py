import asyncio
from pathlib import Path
from typing import Any, ClassVar

import pytest

from logicguard.core.engine import (
    IGNORED_DIRS,
    SEVERITY_RANK,
    LogicGuardEngine,
    deduplicate_findings,
)
from logicguard.core.models import Finding, RuleContext, Severity
from logicguard.providers.base import BaseProvider, OfflineASTProvider, ProviderResponseError
from logicguard.rules.base import BaseRule, RuleRegistry


class _AdminRule(BaseRule):
    rule_id = "admin-guard"
    title = "Unprotected admin route"
    default_severity = Severity.HIGH
    cwe_id = "CWE-862"
    languages = ("python", "typescript")

    def ast_match(self, context: RuleContext) -> bool:
        return "admin" in context.function_name

    def build_prompt(self, context: RuleContext) -> str:
        return context.function_name


class _SecondaryRule(BaseRule):
    rule_id = "audit-log"
    title = "Missing audit log"
    default_severity = Severity.LOW
    cwe_id = ""
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return "admin" in context.function_name

    def build_prompt(self, context: RuleContext) -> str:
        return context.function_name


class _StubProvider(BaseProvider):
    provider_name: ClassVar[str] = "stub"

    def __init__(self, *, model: str = "stub-1") -> None:
        self.model = model

    def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        if "safe" in context.function_name:
            return None
        return Finding(
            rule_id=rule.rule_id,
            title=rule.title,
            severity=rule.default_severity,
            confidence=0.9,
            file_path=context.file_path,
            start_line=int(context.ast_signals.get("start_line", 1)),
            end_line=int(context.ast_signals.get("end_line", 1)),
            explanation="Missing guard.",
            remediation="Add guard.",
            cwe_id=rule.cwe_id or None,
        )

    async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        return self.verify(context, rule)


def test_engine_scan_diff_filters_false_positives_and_counts_telemetry() -> None:
    source = (
        "def admin_safe():\n    return True\n\n"
        "def admin_wipe():\n    return 'wiped'\n"
    )
    diff = (
        "diff --git a/routes.py b/routes.py\n"
        "--- a/routes.py\n"
        "+++ b/routes.py\n"
        "@@ -1,5 +1,5 @@\n"
        "+def admin_safe():\n"
        "+    return True\n"
        " \n"
        "+def admin_wipe():\n"
        "+    return 'wiped'\n"
    )
    registry = RuleRegistry()
    registry.register(_AdminRule())
    engine = LogicGuardEngine(_StubProvider(), registry=registry)
    result = engine.scan_diff(diff, file_sources={"routes.py": source})

    assert result.files_scanned == 1
    assert result.candidates_evaluated == 2
    assert result.provider == "stub:stub-1"
    assert result.duration_ms >= 0.0
    assert len(result.findings) == 1
    assert result.findings[0].start_line == 4


def test_engine_scan_path_skips_ignored_dirs_and_raises_on_missing(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def admin_op():\n    pass\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "handler.ts").write_text(
        "export function adminSave() {}\n", encoding="utf-8"
    )
    (tmp_path / "README.md").write_text("# docs\n", encoding="utf-8")
    for ignored_name in IGNORED_DIRS:
        ignored_dir = tmp_path / ignored_name
        ignored_dir.mkdir(exist_ok=True)
        (ignored_dir / "admin_ignored.py").write_text("def admin_skip(): pass\n", encoding="utf-8")

    registry = RuleRegistry()
    registry.register(_AdminRule())
    engine = LogicGuardEngine(OfflineASTProvider(), registry=registry)
    result = engine.scan_path(tmp_path)

    assert result.files_scanned == 2
    assert result.candidates_evaluated == 2
    assert len(result.findings) == 2

    with pytest.raises(FileNotFoundError):
        engine.scan_path(tmp_path / "does_not_exist.py")


def test_deduplicate_findings_keeps_highest_severity_and_confidence_and_async_scan() -> None:
    low_conf = Finding(
        rule_id="r1",
        title="Issue",
        severity=Severity.MEDIUM,
        confidence=0.6,
        file_path="src\\api.py",
        start_line=10,
        end_line=12,
        explanation="e1",
        remediation="r1",
        cwe_id="CWE-20",
    )
    higher = Finding(
        rule_id="r1",
        title="Issue",
        severity=Severity.HIGH,
        confidence=0.7,
        file_path="src/api.py",
        start_line=10,
        end_line=12,
        explanation="e2",
        remediation="r2",
        cwe_id="CWE-20",
    )
    distinct = Finding(
        rule_id="r1",
        title="Issue",
        severity=Severity.LOW,
        confidence=0.9,
        file_path="src/api.py",
        start_line=20,
        end_line=22,
        explanation="e3",
        remediation="r3",
        cwe_id=None,
    )
    deduped = deduplicate_findings([low_conf, higher, distinct])
    assert deduped == [higher, distinct]

    registry = RuleRegistry()
    registry.register(_AdminRule())
    engine = LogicGuardEngine(_StubProvider(), registry=registry, max_concurrency=2)
    ctx = RuleContext(
        file_path="a.py",
        language="python",
        function_name="admin_wipe",
        source_snippet="def admin_wipe(): pass",
        ast_signals={"start_line": 1, "end_line": 1},
    )
    async_result = asyncio.run(engine.ascan_contexts([ctx, ctx], files_scanned=1))
    assert async_result.candidates_evaluated == 2
    assert len(async_result.findings) == 1


def test_deduplicate_findings_tie_breaking_normalization_and_sort_order() -> None:
    assert SEVERITY_RANK == {
        Severity.LOW: 1,
        Severity.MEDIUM: 2,
        Severity.HIGH: 3,
        Severity.CRITICAL: 4,
    }
    low_same_sev = Finding(
        rule_id="r1",
        title="Issue",
        severity=Severity.HIGH,
        confidence=0.5,
        file_path="./src/api.py",
        start_line=5,
        end_line=8,
        explanation="e1",
        remediation="r1",
    )
    high_same_sev = Finding(
        rule_id="r1",
        title="Issue",
        severity=Severity.HIGH,
        confidence=0.95,
        file_path="src\\api.py",
        start_line=5,
        end_line=8,
        explanation="e2",
        remediation="r2",
    )
    critical_later_file = Finding(
        rule_id="r2",
        title="Crit",
        severity=Severity.CRITICAL,
        confidence=0.8,
        file_path="z.py",
        start_line=1,
        end_line=2,
        explanation="c1",
        remediation="rc",
    )
    other_rule_same_span = Finding(
        rule_id="a0",
        title="Other",
        severity=Severity.HIGH,
        confidence=0.7,
        file_path="src\\api.py",
        start_line=5,
        end_line=8,
        explanation="o1",
        remediation="ro",
    )
    out = deduplicate_findings(
        [low_same_sev, other_rule_same_span, critical_later_file, high_same_sev]
    )
    assert out == [critical_later_file, other_rule_same_span, high_same_sev]


def test_engine_defaults_registry_and_concurrency_by_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    discovered = RuleRegistry()
    discovered.register(_AdminRule())
    calls: list[str] = []

    def fake_discover(package: str = "logicguard.rules") -> RuleRegistry:
        calls.append(package)
        return discovered

    monkeypatch.setattr("logicguard.core.engine.discover_rules", fake_discover)

    class _OllamaLikeProvider(_StubProvider):
        provider_name: ClassVar[str] = "ollama"

    ollama_engine = LogicGuardEngine(_OllamaLikeProvider(model="qwen2.5-coder:7b"))
    assert calls == ["logicguard.rules"]
    assert ollama_engine.registry is discovered
    assert ollama_engine.max_concurrency == 1

    offline_engine = LogicGuardEngine(OfflineASTProvider(), registry=RuleRegistry())
    assert len(calls) == 1  # Empty registry must NOT trigger discover_rules fallback.
    assert len(offline_engine.registry) == 0
    assert offline_engine.max_concurrency == 1

    remote_engine = LogicGuardEngine(_StubProvider(), registry=discovered)
    assert remote_engine.max_concurrency == 4

    with pytest.raises(ValueError):
        LogicGuardEngine(_StubProvider(), registry=discovered, max_concurrency=0)


def test_engine_scan_diff_only_counts_resolvable_supported_non_deleted_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("def admin_leak(): pass\n", encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "routes.py").write_text("def admin_delete():\n    return 'x'\n", encoding="utf-8")
    (repo / "constants.py").write_text("API_VERSION = 2\n", encoding="utf-8")
    (repo / "README.md").write_text("# docs\n", encoding="utf-8")

    diff = (
        "diff --git a/gone.py b/gone.py\n"
        "deleted file mode 100644\n"
        "--- a/gone.py\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-def admin_gone(): pass\n"
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "+# docs\n"
        "diff --git a/../../outside.py b/../../outside.py\n"
        "--- a/../../outside.py\n"
        "+++ b/../../outside.py\n"
        "@@ -1 +1 @@\n"
        "+def admin_leak(): pass\n"
        f"diff --git a/{outside} b/{outside}\n"
        f"--- a/{outside}\n"
        f"+++ b/{outside}\n"
        "@@ -1 +1 @@\n"
        "+def admin_abs(): pass\n"
        'diff --git "a/bad\\000.py" "b/bad\\000.py"\n'
        '--- "a/bad\\000.py"\n'
        '+++ "b/bad\\000.py"\n'
        "@@ -1 +1 @@\n"
        "+def admin_nul(): pass\n"
        "diff --git a/missing.py b/missing.py\n"
        "--- a/missing.py\n"
        "+++ b/missing.py\n"
        "@@ -1 +1 @@\n"
        "+def admin_missing(): pass\n"
        "diff --git a/constants.py b/constants.py\n"
        "--- a/constants.py\n"
        "+++ b/constants.py\n"
        "@@ -1 +1 @@\n"
        "+API_VERSION = 2\n"
        "diff --git a/routes.py b/routes.py\n"
        "--- a/routes.py\n"
        "+++ b/routes.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def admin_delete():\n"
        "+    return 'x'\n"
    )
    registry = RuleRegistry()
    registry.register(_AdminRule())
    registry.register(_SecondaryRule())
    engine = LogicGuardEngine(_StubProvider(), registry=registry)

    async_res = asyncio.run(engine.ascan_diff(diff, repo_root=repo))
    assert async_res.files_scanned == 2
    assert async_res.candidates_evaluated == 2
    assert {f.rule_id for f in async_res.findings} == {"admin-guard", "audit-log"}
    assert {f.file_path for f in async_res.findings} == {"routes.py"}

    # Empty file_sources with repo_root=None must not read from cwd or count files.
    monkeypatch.chdir(repo)
    empty_res = engine.scan_diff(diff, file_sources={})
    assert empty_res.files_scanned == 0
    assert empty_res.candidates_evaluated == 0
    assert empty_res.findings == []


def test_engine_scan_path_single_file_and_relative_cwd_formatting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    py_file = pkg / "service.py"
    py_file.write_text("def admin_reset():\n    pass\n", encoding="utf-8")
    md_file = tmp_path / "README.md"
    md_file.write_text("# readme\n", encoding="utf-8")

    registry = RuleRegistry()
    registry.register(_AdminRule())
    engine = LogicGuardEngine(OfflineASTProvider(), registry=registry)

    # When outside cwd, falls back to resolved absolute POSIX path string.
    outside_res = engine.scan_path(py_file)
    assert outside_res.files_scanned == 1
    assert outside_res.findings[0].file_path == py_file.resolve().as_posix()

    # Unsupported single file returns 0 files scanned and no findings.
    md_res = engine.scan_path(md_file)
    assert md_res.files_scanned == 0
    assert md_res.candidates_evaluated == 0
    assert md_res.findings == []

    # When under cwd, file_path is formatted as POSIX relative to cwd.
    monkeypatch.chdir(tmp_path)
    rel_res = asyncio.run(engine.ascan_path(tmp_path))
    assert rel_res.files_scanned == 1
    assert len(rel_res.findings) == 1
    assert rel_res.findings[0].file_path == "pkg/service.py"


def test_engine_ascan_contexts_enforces_concurrency_and_propagates_errors() -> None:
    in_flight = 0
    max_seen = 0

    class _ConcurrencyProvider(BaseProvider):
        provider_name: ClassVar[str] = "concurrent"

        def __init__(self, *, fail_on_name: str | None = None) -> None:
            self.model = "test"
            self.fail_on_name = fail_on_name

        def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            return None

        async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            nonlocal in_flight, max_seen
            in_flight += 1
            max_seen = max(max_seen, in_flight)
            try:
                await asyncio.sleep(0.01)
                if self.fail_on_name and self.fail_on_name == context.function_name:
                    raise ProviderResponseError("boom", status_code=500)
                return Finding(
                    rule_id=rule.rule_id,
                    title=rule.title,
                    severity=rule.default_severity,
                    confidence=0.8,
                    file_path=context.file_path,
                    start_line=1,
                    end_line=1,
                    explanation="e",
                    remediation="r",
                )
            finally:
                in_flight -= 1

    registry = RuleRegistry()
    registry.register(_AdminRule())
    contexts = [
        RuleContext(
            file_path=f"f{i}.py",
            language="python",
            function_name=f"admin_{i}",
            source_snippet=f"def admin_{i}(): pass",
        )
        for i in range(5)
    ]

    engine = LogicGuardEngine(_ConcurrencyProvider(), registry=registry, max_concurrency=2)
    res = asyncio.run(engine.ascan_contexts(contexts, files_scanned=5))
    assert res.candidates_evaluated == 5
    assert len(res.findings) == 5
    assert max_seen == 2

    failing_engine = LogicGuardEngine(
        _ConcurrencyProvider(fail_on_name="admin_1"),
        registry=registry,
        max_concurrency=2,
    )
    with pytest.raises(ProviderResponseError, match="boom"):
        asyncio.run(failing_engine.ascan_contexts(contexts, files_scanned=5))


def test_engine_scan_path_resolves_relative_outside_cwd_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "external"
    outside.mkdir()
    target = outside / "svc.py"
    target.write_text("def admin_ext():\n    pass\n", encoding="utf-8")

    monkeypatch.chdir(workspace)
    registry = RuleRegistry()
    registry.register(_AdminRule())
    engine = LogicGuardEngine(OfflineASTProvider(), registry=registry)
    res = engine.scan_path(Path("../external/svc.py"))
    assert res.files_scanned == 1
    assert len(res.findings) == 1
    assert res.findings[0].file_path == target.resolve().as_posix()
    assert not res.findings[0].file_path.startswith("../")


def test_engine_scan_contexts_rejects_negative_files_scanned_upfront() -> None:
    class _NeverCallProvider(BaseProvider):
        provider_name: ClassVar[str] = "never"
        model = "m"

        def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            raise AssertionError("provider must not be invoked for negative files_scanned")

        async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            raise AssertionError("provider must not be invoked for negative files_scanned")

    registry = RuleRegistry()
    registry.register(_AdminRule())
    engine = LogicGuardEngine(_NeverCallProvider(), registry=registry)
    ctx = RuleContext(
        file_path="app.py",
        language="python",
        function_name="admin_op",
        source_snippet="def admin_op(): pass",
    )

    with pytest.raises(ValueError, match="files_scanned"):
        engine.scan_contexts([ctx], files_scanned=-1)
    with pytest.raises(ValueError, match="files_scanned"):
        asyncio.run(engine.ascan_contexts([ctx], files_scanned=-1))


def test_engine_scan_diff_excludes_unreadable_files_from_files_scanned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    blocked = repo / "routes.py"
    blocked.write_text("def admin_op():\n    pass\n", encoding="utf-8")
    blocked_resolved = blocked.resolve()

    orig_open = Path.open

    def guarded_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.resolve() == blocked_resolved:
            raise PermissionError("unreadable")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    diff = (
        "diff --git a/routes.py b/routes.py\n"
        "--- a/routes.py\n"
        "+++ b/routes.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def admin_op():\n"
        "+    pass\n"
    )
    registry = RuleRegistry()
    registry.register(_AdminRule())
    engine = LogicGuardEngine(OfflineASTProvider(), registry=registry)
    res = engine.scan_diff(diff, repo_root=repo)
    assert res.files_scanned == 0
    assert res.candidates_evaluated == 0
    assert res.findings == []
