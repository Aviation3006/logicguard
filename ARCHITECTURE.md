# LogicGuard Architecture

## Mission
LogicGuard is an open-source, diff-aware static + LLM reasoning engine that catches
business-logic flaws and AI-generated code bugs (broken auth checks, IDOR, TOCTOU races,
silent exception swallowing, inverted guards) that regex linters miss.

## Core Design Principles
1. **Two-Stage Pipeline (Fast Pre-Filter -> Targeted Reasoning):**
   - Stage 1 uses Tree-sitter AST queries and git-diff slicing to isolate only changed
     functions, routes, and their immediate call-site context.
   - Stage 2 runs deterministic heuristic checks first. Only candidate functions matching
     a rule's AST trigger are sent to the configured LLM provider for semantic verification
     and false-positive elimination.
2. **Zero Lock-In Providers:**
   - Must work 100% offline via Ollama (tested down to 6GB VRAM / 4-bit quantized 7B-8B
     models) as well as OpenRouter and Anthropic APIs.
   - All providers enforce strict JSON schema output matching `Finding`.
3. **Native CI & GitHub Security Integration:**
   - Outputs Rich terminal reports, JSON, and valid SARIF 2.1.0 files for GitHub Code Scanning.
4. **Two-File Contributor Contract:**
   - Adding a new rule MUST require creating only:
     1. `src/logicguard/rules/<rule_id>.py` (subclassing `BaseRule`)
     2. `tests/rules/test_<rule_id>.py` (at least 1 true-positive and 1 false-positive fixture)
   - Rules auto-register via module discovery; contributors never edit central registries.

## Data Contracts (`core/models.py`)
- `RuleContext`: `file_path`, `language`, `function_name`, `source_snippet`, `diff_hunk`, `ast_signals`
- `Finding`: `rule_id`, `title`, `severity` (`LOW|MEDIUM|HIGH|CRITICAL`), `confidence` (`0.0-1.0`),
  `file_path`, `start_line`, `end_line`, `explanation`, `remediation`, `cwe_id`
- `ScanResult`: `findings`, `files_scanned`, `candidates_evaluated`, `provider`, `duration_ms`

## Non-Negotiable Standards
- Python 3.11+, managed with `uv`, strict `mypy` and `ruff` clean on every PR.
- No heavy frameworks (no LangChain/LlamaIndex)—use `httpx`, `pydantic>=2`, `typer`, `rich`, `tree-sitter`.
- Exit codes: `0` (clean), `1` (findings >= `--fail-on` threshold), `2` (runtime/config error).
