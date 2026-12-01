"""Security rule contracts and automatic rule discovery."""

from logicguard.rules.base import BaseRule, DuplicateRuleError, RuleRegistry, discover_rules

__all__ = [
    "BaseRule",
    "DuplicateRuleError",
    "RuleRegistry",
    "discover_rules",
]
