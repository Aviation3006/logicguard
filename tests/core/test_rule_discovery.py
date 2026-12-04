from pathlib import Path

import pytest

from logicguard.core.models import RuleContext, Severity
from logicguard.rules.base import BaseRule, DuplicateRuleError, discover_rules


def test_base_rule_is_abstract_and_declares_typed_metadata() -> None:
    expected_attrs = {"rule_id", "title", "default_severity", "cwe_id", "languages"}
    assert expected_attrs.issubset(BaseRule.__annotations__)
    with pytest.raises(TypeError):
        BaseRule()  # type: ignore[abstract]

    class IncompleteRule(BaseRule):
        rule_id = "incomplete"
        title = "Incomplete"
        default_severity = Severity.LOW
        cwe_id = "CWE-200"
        languages = ("python",)

        def ast_match(self, context: RuleContext) -> bool:
            return True

    with pytest.raises(TypeError):
        IncompleteRule()  # type: ignore[abstract]


def test_discover_rules_skips_base_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "base_skip_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    concrete_stub = (
        "from logicguard.core.models import RuleContext, Severity\n"
        "from logicguard.rules.base import BaseRule\n"
        "class SkippedRule(BaseRule):\n"
        '    rule_id = "skipped-rule"\n'
        '    title = "Skipped"\n'
        "    default_severity = Severity.LOW\n"
        '    cwe_id = "CWE-200"\n'
        '    languages = ("python",)\n'
        "    def ast_match(self, context: RuleContext) -> bool: return True\n"
        '    def build_prompt(self, context: RuleContext) -> str: return "p"\n'
    )
    (pkg / "_private.py").write_text(concrete_stub, encoding="utf-8")
    (pkg / "base.py").write_text(concrete_stub, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    isolated_registry = discover_rules("base_skip_pkg")
    assert len(isolated_registry) == 0
    assert isolated_registry.all() == []

    registry = discover_rules("logicguard.rules")
    for rule in registry:
        assert type(rule) is not BaseRule
        assert type(rule).__module__ != "logicguard.rules.base"


def test_discover_rules_auto_registers_two_file_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "sample_rules_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "_helper.py").write_text(
        "from abc import ABC\n"
        "from logicguard.rules.base import BaseRule\n"
        "class AbstractHelper(BaseRule, ABC):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (pkg / "silent_except.py").write_text(
        "from logicguard.core.models import RuleContext, Severity\n"
        "from sample_rules_pkg._helper import AbstractHelper\n"
        "class SilentExceptRule(AbstractHelper):\n"
        '    rule_id = "silent-except"\n'
        '    title = "Silent exception swallowing"\n'
        "    default_severity = Severity.HIGH\n"
        '    cwe_id = "CWE-390"\n'
        '    languages = ("python",)\n'
        "    def ast_match(self, context: RuleContext) -> bool:\n"
        "        return (\n"
        "            self.supports_language(context.language)\n"
        '            and "except" in context.source_snippet\n'
        "        )\n"
        "    def build_prompt(self, context: RuleContext) -> str:\n"
        '        return f"Analyze {context.function_name}"\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    registry = discover_rules("sample_rules_pkg")
    assert [r.rule_id for r in registry.all()] == ["silent-except"]
    assert "silent-except" in registry
    rule = registry.get("silent-except")
    assert rule is not None
    assert rule.default_severity == Severity.HIGH
    assert rule.cwe_id == "CWE-390"
    assert rule.languages == ("python",)
    assert rule.supports_language("python") is True
    assert rule.supports_language("javascript") is False
    ctx = RuleContext(
        file_path="app.py",
        language="python",
        function_name="save",
        source_snippet="def save():\n    try:\n        pass\n    except Exception:\n        pass",
    )
    assert [r.rule_id for r in registry.match_candidates(ctx)] == ["silent-except"]


def test_discover_rules_rejects_duplicate_rule_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "dup_rules_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    template = (
        "from logicguard.core.models import RuleContext, Severity\n"
        "from logicguard.rules.base import BaseRule\n"
        "class RuleImpl(BaseRule):\n"
        '    rule_id = "dup-rule"\n'
        '    title = "Duplicate"\n'
        "    default_severity = Severity.MEDIUM\n"
        '    cwe_id = "CWE-284"\n'
        '    languages = ("python",)\n'
        "    def ast_match(self, context: RuleContext) -> bool: return True\n"
        '    def build_prompt(self, context: RuleContext) -> str: return "p"\n'
    )
    (pkg / "rule_one.py").write_text(template, encoding="utf-8")
    (pkg / "rule_two.py").write_text(template, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(DuplicateRuleError):
        discover_rules("dup_rules_pkg")


def test_discover_rules_rejects_missing_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "bad_rules_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "missing_meta.py").write_text(
        "from logicguard.core.models import RuleContext\n"
        "from logicguard.rules.base import BaseRule\n"
        "class MissingMetaRule(BaseRule):\n"
        "    def ast_match(self, context: RuleContext) -> bool: return True\n"
        '    def build_prompt(self, context: RuleContext) -> str: return "p"\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ValueError):
        discover_rules("bad_rules_pkg")
