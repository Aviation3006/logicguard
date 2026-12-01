"""BaseRule contract and automatic rule discovery registry."""

import importlib
import inspect
import pkgutil
from abc import ABC, abstractmethod
from collections.abc import Iterator
from types import ModuleType
from typing import ClassVar

from logicguard.core.models import RuleContext, Severity


class DuplicateRuleError(ValueError):
    """Raised when registering a rule whose rule_id is already registered."""


class BaseRule(ABC):
    """Abstract contract implemented by all LogicGuard security rules."""

    rule_id: ClassVar[str]
    title: ClassVar[str]
    default_severity: ClassVar[Severity] = Severity.MEDIUM
    cwe_id: ClassVar[str] = ""
    description: ClassVar[str] = ""
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def supports_language(self, language: str) -> bool:
        """Return True if this rule supports the given normalized language."""
        return language in self.languages

    @abstractmethod
    def ast_match(self, context: RuleContext) -> bool:
        """Return True if the candidate context matches this rule's static pre-filter."""

    @abstractmethod
    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM reasoning prompt for a matched candidate context."""


class RuleRegistry:
    """In-memory registry holding validated, uniquely identified security rules."""

    def __init__(self) -> None:
        self._rules: dict[str, BaseRule] = {}

    def register(self, rule: BaseRule) -> None:
        """Validate rule metadata and register a concrete rule instance."""
        rule_id = getattr(rule, "rule_id", "")
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise ValueError("Rule must define a non-empty string 'rule_id'")

        title = getattr(rule, "title", "")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"Rule {rule_id!r} must define a non-empty string 'title'")

        default_severity = getattr(rule, "default_severity", None)
        if not isinstance(default_severity, Severity):
            raise ValueError(f"Rule {rule_id!r} must define 'default_severity' as a Severity")

        cwe_id = getattr(rule, "cwe_id", None)
        if not isinstance(cwe_id, str):
            raise ValueError(f"Rule {rule_id!r} must define 'cwe_id' as a string")

        languages = getattr(rule, "languages", None)
        if (
            not isinstance(languages, tuple)
            or not languages
            or not all(isinstance(lang, str) and lang.strip() for lang in languages)
        ):
            raise ValueError(
                f"Rule {rule_id!r} must define 'languages' as a non-empty tuple of strings"
            )

        if rule_id in self._rules:
            raise DuplicateRuleError(f"Duplicate rule_id registered: {rule_id!r}")

        self._rules[rule_id] = rule

    def get(self, rule_id: str) -> BaseRule | None:
        """Return the registered rule for rule_id, or None if not found."""
        return self._rules.get(rule_id)

    def all(self) -> list[BaseRule]:
        """Return all registered rules sorted deterministically by rule_id."""
        return [self._rules[rule_id] for rule_id in sorted(self._rules)]

    def match_candidates(self, context: RuleContext) -> list[BaseRule]:
        """Return all registered rules whose language and AST pre-filter match context."""
        return [
            rule
            for rule in self.all()
            if rule.supports_language(context.language) and rule.ast_match(context)
        ]

    def __len__(self) -> int:
        return len(self._rules)

    def __iter__(self) -> Iterator[BaseRule]:
        return iter(self.all())

    def __contains__(self, rule_id: object) -> bool:
        return isinstance(rule_id, str) and rule_id in self._rules


def discover_rules(package: str | ModuleType = "logicguard.rules") -> RuleRegistry:
    """Import rule modules under a package and register all concrete BaseRule subclasses."""
    importlib.invalidate_caches()
    pkg = importlib.import_module(package) if isinstance(package, str) else package
    pkg_path = getattr(pkg, "__path__", None)
    if pkg_path is None:
        raise ValueError(f"Package {pkg.__name__!r} does not define __path__")

    registry = RuleRegistry()
    for mod_info in pkgutil.iter_modules(pkg_path, prefix=f"{pkg.__name__}."):
        leaf_name = mod_info.name.rsplit(".", maxsplit=1)[-1]
        if mod_info.ispkg or leaf_name.startswith("_") or leaf_name == "base":
            continue

        mod = importlib.import_module(mod_info.name)
        for obj in list(vars(mod).values()):
            if (
                isinstance(obj, type)
                and issubclass(obj, BaseRule)
                and obj is not BaseRule
                and obj.__module__ == mod.__name__
                and not inspect.isabstract(obj)
            ):
                registry.register(obj())

    return registry
