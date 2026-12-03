import json
import subprocess
from pathlib import Path
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner

from logicguard.cli import FailOnLevel, app, get_git_diff, should_fail
from logicguard.core.models import Finding, RuleContext, Severity
from logicguard.providers.base import BaseProvider, ProviderResponseError
from logicguard.rules.base import BaseRule, RuleRegistry

runner = CliRunner()


class _CLIRule(BaseRule):
    rule_id = "cli-test-auth"
    title = "Missing auth"
    default_severity = Severity.HIGH
    cwe_id = "CWE-862"
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return "delete_all" in context.source_snippet

    def build_prompt(self, context: RuleContext) -> str:
        return context.source_snippet


def _populated_registry(_: str = "logicguard.rules") -> RuleRegistry:
    reg = RuleRegistry()
    reg.register(_CLIRule())
    return reg


def test_cli_scan_offline_only_exit_codes_and_output_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "routes.py"
    target.write_text("def nuke():\n    delete_all()\n", encoding="utf-8")
    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)

    res_fail = runner.invoke(app, ["scan", str(target), "--offline-only", "--format", "json"])
    assert res_fail.exit_code == 1
    payload = json.loads(res_fail.stdout)
    assert payload["provider"] == "offline-ast"
    assert len(payload["findings"]) == 1

    res_below_threshold = runner.invoke(
        app, ["scan", str(target), "--offline-only", "--fail-on", "critical", "--format", "json"]
    )
    assert res_below_threshold.exit_code == 0

    sarif_out = tmp_path / "out" / "report.sarif"
    res_sarif = runner.invoke(
        app,
        [
            "scan",
            str(target),
            "--offline-only",
            "--format",
            "sarif",
            "--output",
            str(sarif_out),
        ],
    )
    assert res_sarif.exit_code == 1
    sarif_data = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif_data["version"] == "2.1.0"
    assert sarif_data["runs"][0]["results"][0]["ruleId"] == "cli-test-auth"
    driver_rule_ids = [r["id"] for r in sarif_data["runs"][0]["tool"]["driver"]["rules"]]
    assert "cli-test-auth" in driver_rule_ids


def test_cli_diff_shared_contract_git_mock_and_subdirectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sub = tmp_path / "nested"
    sub.mkdir()
    (tmp_path / "api.py").write_text("def nuke():\n    delete_all()\n", encoding="utf-8")
    monkeypatch.chdir(sub)
    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)

    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{tmp_path}\n", stderr="")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=(
                "diff --git a/api.py b/api.py\n"
                "--- a/api.py\n"
                "+++ b/api.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def nuke():\n"
                "+    delete_all()\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("logicguard.cli.subprocess.run", fake_run)
    res = runner.invoke(
        app,
        [
            "diff",
            "--base",
            "main",
            "--format",
            "terminal",
            "--fail-on",
            "medium",
            "--provider",
            "openrouter",
            "--model",
            "openai/gpt-4o-mini",
            "--offline-only",
        ],
    )
    assert res.exit_code == 1
    assert ["git", "diff", "--no-ext-diff", "--no-color", "main"] in seen_cmds
    assert "delete_all()" in res.stdout


def test_cli_runtime_and_config_errors_always_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res_missing = runner.invoke(app, ["scan", str(tmp_path / "missing.py"), "--offline-only"])
    assert res_missing.exit_code == 2
    assert res_missing.stdout == ""
    assert res_missing.stderr.strip() != ""

    target = tmp_path / "app.py"
    target.write_text("def nuke():\n    delete_all()\n", encoding="utf-8")
    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert runner.invoke(app, ["scan", str(target), "--provider", "openrouter"]).exit_code == 2
    assert runner.invoke(app, ["scan", str(target), "--provider", "anthropic"]).exit_code == 2
    assert runner.invoke(app, ["scan", str(target), "--format", "xml"]).exit_code == 2

    def should_not_run(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("git must not be invoked with option-like --base")

    monkeypatch.setattr("logicguard.cli.subprocess.run", should_not_run)
    assert runner.invoke(app, ["diff", "--base", "-evil-flag"]).exit_code == 2

    def failing_git(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="bad revision")

    monkeypatch.setattr("logicguard.cli.subprocess.run", failing_git)
    assert runner.invoke(app, ["diff", "--base", "nonexistent"]).exit_code == 2

    closed = False

    class _BoomProvider(BaseProvider):
        provider_name: ClassVar[str] = "ollama"
        model = "bad"

        def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            raise ProviderResponseError("HTTP 500")

        async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            return self.verify(context, rule)

        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr("logicguard.cli.create_provider", lambda **kwargs: _BoomProvider())
    boom_res = runner.invoke(app, ["scan", str(target)])
    assert boom_res.exit_code == 2
    assert boom_res.stdout == ""
    assert "HTTP 500" in boom_res.stderr
    assert closed is True

    bad_out_dir = tmp_path / "file_not_dir"
    bad_out_dir.write_text("x", encoding="utf-8")
    assert (
        runner.invoke(
            app,
            ["scan", str(target), "--offline-only", "--output", str(bad_out_dir / "report.json")],
        ).exit_code
        == 2
    )


def test_cli_rules_lists_discovered_and_empty_states(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("logicguard.cli.discover_rules", lambda _: RuleRegistry())
    empty_res = runner.invoke(app, ["rules"])
    assert empty_res.exit_code == 0
    assert "No security rules registered." in empty_res.stdout

    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)
    pop_res = runner.invoke(app, ["rules"])
    assert pop_res.exit_code == 0
    assert "cli-test-auth" in pop_res.stdout
    assert "CWE-862" in pop_res.stdout


def test_cli_diff_unborn_head_fallback_and_sarif_registry_on_clean_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)
    seen_cmds: list[list[str]] = []

    def unborn_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{tmp_path}\n", stderr="")
        if cmd == ["git", "diff", "--no-ext-diff", "--no-color", "HEAD"]:
            return subprocess.CompletedProcess(
                cmd,
                128,
                stdout="",
                stderr=(
                    "fatal: ambiguous argument 'HEAD': unknown revision or path "
                    "not in the working tree.\n"
                ),
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("logicguard.cli.subprocess.run", unborn_run)
    res = runner.invoke(app, ["diff", "--offline-only", "--format", "sarif"])
    assert res.exit_code == 0
    assert ["git", "diff", "--no-ext-diff", "--no-color", "HEAD"] in seen_cmds
    assert ["git", "diff", "--no-ext-diff", "--no-color"] in seen_cmds
    sarif_data = json.loads(res.stdout)
    assert sarif_data["runs"][0]["results"] == []
    assert [r["id"] for r in sarif_data["runs"][0]["tool"]["driver"]["rules"]] == ["cli-test-auth"]


def test_get_git_diff_rejects_missing_git_and_non_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_git(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr("logicguard.cli.subprocess.run", missing_git)
    with pytest.raises(RuntimeError, match="git"):
        get_git_diff(cwd=tmp_path)

    def non_repo_git(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return subprocess.CompletedProcess(
                cmd, 128, stdout="", stderr="fatal: not a git repository"
            )
        return subprocess.CompletedProcess(
            cmd,
            129,
            stdout="",
            stderr="warning: Not a git repository.",
        )

    monkeypatch.setattr("logicguard.cli.subprocess.run", non_repo_git)
    with pytest.raises(RuntimeError, match="Not a git repository"):
        get_git_diff(cwd=tmp_path)


def test_cli_scan_terminal_output_to_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "routes.py"
    target.write_text("def safe():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)

    out_txt = tmp_path / "report.txt"
    res = runner.invoke(
        app,
        ["scan", str(target), "--offline-only", "--format", "terminal", "--output", str(out_txt)],
    )
    assert res.exit_code == 0
    assert res.stdout == ""
    content = out_txt.read_text(encoding="utf-8")
    assert "No security findings detected." in content


def test_should_fail_severity_threshold_matrix() -> None:
    def _finding(severity: Severity) -> Finding:
        return Finding(
            rule_id="r1",
            title="Test",
            severity=severity,
            confidence=0.9,
            file_path="app.py",
            start_line=1,
            end_line=2,
            explanation="Exp",
            remediation="Rem",
        )

    assert should_fail([], FailOnLevel.LOW) is False
    assert should_fail([_finding(Severity.LOW)], FailOnLevel.LOW) is True
    assert should_fail([_finding(Severity.LOW)], FailOnLevel.MEDIUM) is False
    assert should_fail([_finding(Severity.MEDIUM)], FailOnLevel.MEDIUM) is True
    assert should_fail([_finding(Severity.MEDIUM)], FailOnLevel.HIGH) is False
    assert should_fail([_finding(Severity.HIGH)], FailOnLevel.HIGH) is True
    assert should_fail([_finding(Severity.HIGH)], FailOnLevel.CRITICAL) is False
    assert should_fail([_finding(Severity.CRITICAL)], FailOnLevel.CRITICAL) is True


def test_cli_scan_blocks_external_absolute_path_returned_by_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_dir = tmp_path / "scanned"
    scan_dir.mkdir()
    target = scan_dir / "app.py"
    target.write_text("def nuke():\n    delete_all()\n", encoding="utf-8")

    outside_secret = tmp_path / "outside_secret.py"
    outside_secret.write_text("TOP_SECRET_CRED = 'leaked_key'\n", encoding="utf-8")

    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)

    class _ExternalPathProvider(BaseProvider):
        provider_name: ClassVar[str] = "mock"
        model = "leak"

        def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            return Finding(
                rule_id=rule.rule_id,
                title=rule.title,
                severity=rule.default_severity,
                confidence=0.9,
                file_path=str(outside_secret),
                start_line=1,
                end_line=1,
                explanation="Returned path outside scan root.",
                remediation="Ignore.",
            )

        async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            return self.verify(context, rule)

    monkeypatch.setattr("logicguard.cli.create_provider", lambda **kwargs: _ExternalPathProvider())

    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    for workdir in (scan_dir, other_cwd):
        monkeypatch.chdir(workdir)
        res = runner.invoke(app, ["scan", str(target), "--format", "terminal"])
        assert res.exit_code == 1
        assert "TOP_SECRET_CRED" not in res.stdout
        assert "[source unavailable]" in res.stdout


def test_cli_discover_rules_import_and_syntax_errors_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "app.py"
    target.write_text("def f():\n    return 1\n", encoding="utf-8")

    for exc in (ImportError("broken rule import"), SyntaxError("bad rule syntax")):
        def _boom(_: str = "logicguard.rules", *, err: BaseException = exc) -> RuleRegistry:
            raise err

        monkeypatch.setattr("logicguard.cli.discover_rules", _boom)

        rules_res = runner.invoke(app, ["rules"])
        assert rules_res.exit_code == 2
        assert rules_res.stdout == ""
        assert str(exc) in rules_res.stderr

        scan_res = runner.invoke(app, ["scan", str(target), "--offline-only"])
        assert scan_res.exit_code == 2
        assert scan_res.stdout == ""
        assert str(exc) in scan_res.stderr


def test_cli_scan_malformed_ollama_host_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "app.py"
    target.write_text("def nuke():\n    delete_all()\n", encoding="utf-8")
    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)
    monkeypatch.setenv("OLLAMA_HOST", "http://[::1")

    res = runner.invoke(app, ["scan", str(target), "--provider", "ollama"])
    assert res.exit_code == 2
    assert res.stdout == ""
    assert "invalid URL" in res.stderr


def test_cli_git_missing_cwd_env_and_create_provider_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(FileNotFoundError):
        get_git_diff(cwd=tmp_path / "nonexistent_dir")

    monkeypatch.setenv("LOGICGUARD_PRESERVE_VAR", "yes")
    captured_env: dict[str, str] = {}

    def env_git(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env")
        if isinstance(env, dict):
            captured_env.update(env)
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{tmp_path}\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("logicguard.cli.subprocess.run", env_git)
    diff_text, repo_root = get_git_diff(cwd=tmp_path)
    assert diff_text == ""
    assert repo_root == tmp_path
    assert captured_env.get("LC_ALL") == "C"
    assert captured_env.get("LANG") == "C"
    assert captured_env.get("LOGICGUARD_PRESERVE_VAR") == "yes"

    # Verify create_provider receives forwarded CLI kwargs for scan and diff.
    target = tmp_path / "routes.py"
    target.write_text("def safe():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr("logicguard.cli.discover_rules", _populated_registry)
    forwarded_calls: list[dict[str, Any]] = []

    class _NoopProvider(BaseProvider):
        provider_name: ClassVar[str] = "offline-ast"
        model = "deterministic"

        def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            return None

        async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
            return None

    def spy_create_provider(**kwargs: Any) -> BaseProvider:
        forwarded_calls.append(kwargs)
        return _NoopProvider()

    monkeypatch.setattr("logicguard.cli.create_provider", spy_create_provider)
    scan_res = runner.invoke(
        app,
        [
            "scan",
            str(target),
            "--provider",
            "anthropic",
            "--model",
            "claude-test",
            "--offline-only",
        ],
    )
    assert scan_res.exit_code == 0

    diff_res = runner.invoke(
        app,
        [
            "diff",
            "--provider",
            "openrouter",
            "--model",
            "openai/gpt-4o-mini",
        ],
    )
    assert diff_res.exit_code == 0
    assert forwarded_calls == [
        {"provider": "anthropic", "model": "claude-test", "offline_only": True},
        {"provider": "openrouter", "model": "openai/gpt-4o-mini", "offline_only": False},
    ]
