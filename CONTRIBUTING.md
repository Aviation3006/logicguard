# Contributing to LogicGuard

LogicGuard is built around a **Two-File Contributor Contract**: adding a new security rule requires creating **only two files** with zero edits to central registries or `__init__.py`.

## Adding a New Rule in 2 Files

1. **Rule implementation:** `src/logicguard/rules/<rule_id>.py`
2. **Rule tests:** `tests/rules/test_<rule_id>.py`

`logicguard.rules.base.discover_rules()` automatically imports every non-private module under `src/logicguard/rules/` (skipping `base.py` and `_*` files) and registers every concrete `BaseRule` subclass.

### 1. Implement `src/logicguard/rules/<rule_id>.py`

Subclass `BaseRule` with typed `ClassVar` metadata (`rule_id`, `title`, `default_severity`, `cwe_id`, `description`, `languages`) and implement `ast_match()` and `build_prompt()`:

```python
from __future__ import annotations

from typing import ClassVar

from logicguard.core.models import RuleContext, Severity
from logicguard.rules.base import BaseRule


class ExampleFlawRule(BaseRule):
    """Short description of the business-logic flaw this rule detects."""

    rule_id: ClassVar[str] = "example_flaw"
    title: ClassVar[str] = "Example Business-Logic Flaw"
    default_severity: ClassVar[Severity] = Severity.HIGH
    cwe_id: ClassVar[str] = "CWE-284"
    description: ClassVar[str] = "Detects <specific flaw pattern>."
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        if not self.supports_language(context.language):
            return False
        # Run fast, deterministic AST / diff pre-filtering here.
        # Parse context.source_snippet with tree-sitter to ignore comments and string literals,
        # and guard all context.ast_signals lookups with .get().
        return False

    def build_prompt(self, context: RuleContext) -> str:
        start_line = int(context.ast_signals.get("start_line", 1))
        end_line = int(context.ast_signals.get("end_line", start_line))
        return (
            f"Rule: {self.rule_id} ({self.cwe_id}) - {self.title}\n"
            f"Target: {context.file_path}:{start_line}-{end_line} ({context.function_name})\n\n"
            f"Source:\n{context.source_snippet}\n\n"
            f"Diff:\n{context.diff_hunk}\n"
        )
```

#### `RuleContext` and `ast_signals` Reference

`context` provides:
- `file_path: str`, `language: str` (`"python"`, `"javascript"`, `"typescript"`, `"tsx"`), `function_name: str`
- `source_snippet: str`, `diff_hunk: str`
- `ast_signals: dict[str, Any]` populated by Stage 1 (`start_line`, `end_line`, `kind`, `decorators`, `routes`, `calls`, `parameters`, `is_async`, `changed_lines`). Always use `.get()` so rules also work cleanly when `ast_signals` is empty.

Keep rules self-contained: do not add shared helper modules under `src/logicguard/rules/` or heavy dependencies outside `pyproject.toml`.

### 2. Write Tests in `tests/rules/test_<rule_id>.py`

Every rule test file must verify:
1. `discover_rules("logicguard.rules")` auto-registers `<rule_id>` with expected `ClassVar` metadata.
2. Concrete **true-positive** and **false-positive** fixtures for each supported ecosystem (Python/FastAPI and JS/TS Express/Next.js) via `extract_rule_contexts()` / `slice_diff()`.
3. `ast_match()` and `build_prompt()` behave cleanly even when `ast_signals={}` is empty, and comments/strings do not trigger false positives.

## Local Development & Verification

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -v
```

Every PR must pass `ruff`, strict `mypy`, and the full `pytest` suite.
