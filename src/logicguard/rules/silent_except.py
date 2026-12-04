"""Rule detecting bare/broad exception or empty catch blocks swallowing state-change errors."""

from __future__ import annotations

import re
import textwrap
from functools import lru_cache
from typing import ClassVar

import tree_sitter_javascript as tsjavascript
import tree_sitter_python as tspython
import tree_sitter_typescript as tstypescript
from tree_sitter import Language, Node, Parser

from logicguard.core.models import RuleContext, Severity
from logicguard.rules.base import BaseRule

_SKIP_NODE_TYPES: frozenset[str] = frozenset(
    {
        "comment",
        "line_comment",
        "block_comment",
        "string",
        "string_literal",
        "string_fragment",
        "concatenated_string",
    }
)

_BROAD_PYTHON_EXCEPTIONS: frozenset[str] = frozenset({"Exception", "BaseException"})

_STATE_CALL_RE = re.compile(
    r"(?:^|\.)(?:"
    r"commit|rollback|flush|save|create|update\w*|delete\w*|remove|insert\w*|upsert|"
    r"execute\w*|exec|run|debit|credit|charge|refund|transfer|withdraw|deposit|"
    r"write\w*|send\w*|publish|emit|grant|revoke|acquire|release|lock|unlock|"
    r"post|put|patch|fetch|set\w*|add|drop|truncate"
    r")$|"
    r"^(?:db|session|cursor|conn|tx|trx|prisma|stripe|ledger|redis|s3|fs|fspromises)\.",
    re.IGNORECASE,
)

_HTTP_ERROR_STATUS_RE = re.compile(
    r"\b(?:status(?:_code)?\s*[:=]\s*[45]\d{2}|\.\s*status\s*\(\s*[45]\d{2}\s*\)|"
    r"HTTPException|abort)\b"
)

_NEXT_OR_REJECT_RE = re.compile(r"^(?:next|reject)$", re.IGNORECASE)


@lru_cache(maxsize=4)
def _get_language(language: str) -> Language:
    if language == "python":
        return Language(tspython.language())
    if language == "javascript":
        return Language(tsjavascript.language())
    if language == "typescript":
        return Language(tstypescript.language_typescript())
    if language == "tsx":
        return Language(tstypescript.language_tsx())
    raise ValueError(f"Unsupported language: {language!r}")


def _parse_snippet(source: str, language: str) -> tuple[Node, bytes]:
    ts_lang = _get_language(language)
    parser = Parser(ts_lang)
    raw_bytes = source.encode()
    tree = parser.parse(raw_bytes)
    if not tree.root_node.has_error:
        return tree.root_node, raw_bytes

    if language == "python":
        dedented = textwrap.dedent(source).encode()
        retry = parser.parse(dedented)
        if not retry.root_node.has_error:
            return retry.root_node, dedented
        return tree.root_node, raw_bytes

    wrapped = f"class _ {{\n{source}\n}}".encode()
    retry = parser.parse(wrapped)
    if not retry.root_node.has_error:
        return retry.root_node, wrapped
    return tree.root_node, raw_bytes


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _walk_nodes(root: Node, stop_types: frozenset[str] = frozenset()) -> list[Node]:
    nodes: list[Node] = []
    stack: list[Node] = [root]
    while stack:
        current = stack.pop()
        if current is not root and current.type in stop_types:
            continue
        nodes.append(current)
        stack.extend(reversed(current.children))
    return nodes


def _strip_comments_and_strings(node: Node, source_bytes: bytes) -> str:
    skip_spans: list[tuple[int, int]] = []
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type in _SKIP_NODE_TYPES:
            skip_spans.append((current.start_byte, current.end_byte))
            continue
        stack.extend(reversed(current.children))

    if not skip_spans:
        return _node_text(node, source_bytes)

    skip_spans.sort()
    chunks: list[bytes] = []
    cursor = node.start_byte
    for start, end in skip_spans:
        if start > cursor:
            chunks.append(source_bytes[cursor:start])
        chunks.append(b" ")
        cursor = max(cursor, end)
    if cursor < node.end_byte:
        chunks.append(source_bytes[cursor : node.end_byte])
    return b"".join(chunks).decode("utf-8", errors="replace")


def _has_state_operation_python(try_block: Node, source_bytes: bytes) -> bool:
    for node in _walk_nodes(try_block):
        if node.type in {"await", "augmented_assignment"}:
            return True
        if node.type == "assignment":
            left = node.child_by_field_name("left")
            if left is not None and left.type in {"attribute", "subscript"}:
                return True
        if node.type == "call":
            func_node = node.child_by_field_name("function")
            if func_node is not None and _STATE_CALL_RE.search(_node_text(func_node, source_bytes)):
                return True
    return False


def _is_broad_python_except(clause: Node, source_bytes: bytes) -> bool:
    non_body = [child for child in clause.named_children if child.type not in {"block", "comment"}]
    if not non_body:
        return True

    type_nodes: list[Node] = []
    for item in non_body:
        if item.type == "as_pattern":
            if item.named_children:
                type_nodes.append(item.named_children[0])
        else:
            type_nodes.append(item)

    for expr in type_nodes:
        for sub in _walk_nodes(expr):
            if (
                sub.type == "identifier"
                and _node_text(sub, source_bytes) in _BROAD_PYTHON_EXCEPTIONS
            ):
                return True
    return False


def _is_flask_error_tuple_return(return_node: Node, source_bytes: bytes) -> bool:
    for child in return_node.named_children:
        if child.type in {"expression_list", "tuple"} and len(child.named_children) >= 2:
            last = child.named_children[-1]
            if last.type == "integer":
                try:
                    code = int(_node_text(last, source_bytes))
                except ValueError:
                    continue
                if 400 <= code <= 599:
                    return True
    return False


def _python_except_swallows(clause: Node, source_bytes: bytes) -> bool:
    body = next((c for c in clause.named_children if c.type == "block"), None)
    if body is None:
        return False
    for node in _walk_nodes(body):
        if node.type == "raise_statement":
            return False
        if node.type == "return_statement":
            if _is_flask_error_tuple_return(node, source_bytes):
                return False
            stripped = _strip_comments_and_strings(node, source_bytes)
            if _HTTP_ERROR_STATUS_RE.search(stripped):
                return False
        if node.type == "call":
            stripped = _strip_comments_and_strings(node, source_bytes)
            if _HTTP_ERROR_STATUS_RE.search(stripped):
                return False
    return True


def _has_state_operation_js(try_block: Node, source_bytes: bytes) -> bool:
    for node in _walk_nodes(try_block):
        if node.type in {"await_expression", "augmented_assignment_expression"}:
            return True
        if node.type == "assignment_expression":
            left = node.child_by_field_name("left")
            if left is not None and left.type in {"member_expression", "subscript_expression"}:
                return True
        if node.type == "call_expression":
            func_node = node.child_by_field_name("function")
            if func_node is not None:
                callee = _node_text(func_node, source_bytes)
                if _STATE_CALL_RE.search(callee):
                    return True
    return False


def _js_catch_swallows(catch_clause: Node, source_bytes: bytes) -> bool:
    body = catch_clause.child_by_field_name("body")
    if body is None:
        return False

    non_comment_children = [c for c in body.named_children if c.type != "comment"]
    if not non_comment_children:
        return True

    for node in _walk_nodes(body):
        if node.type == "throw_statement":
            return False
        if node.type == "call_expression":
            func_node = node.child_by_field_name("function")
            if func_node is not None and _NEXT_OR_REJECT_RE.match(
                _node_text(func_node, source_bytes)
            ):
                args = node.child_by_field_name("arguments")
                if args is not None and args.named_children:
                    return False
        if node.type in {"return_statement", "call_expression"}:
            stripped = _strip_comments_and_strings(node, source_bytes)
            if _HTTP_ERROR_STATUS_RE.search(stripped):
                return False
    return True


class SilentExceptRule(BaseRule):
    """Detects bare/broad except or empty catch blocks swallowing errors around state changes."""

    rule_id: ClassVar[str] = "silent_except"
    title: ClassVar[str] = "Silent Exception Swallowing Around State Changes"
    default_severity: ClassVar[Severity] = Severity.HIGH
    cwe_id: ClassVar[str] = "CWE-390"
    description: ClassVar[str] = (
        "Detects bare or overly broad exception/catch blocks that swallow errors without "
        "re-raising, propagating, or returning an error around state-changing operations."
    )
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        """Return True when a broad try/except or catch swallows errors around state changes."""
        if not self.supports_language(context.language):
            return False

        root, source_bytes = _parse_snippet(context.source_snippet, context.language)
        if context.language == "python":
            for node in _walk_nodes(root):
                if node.type != "try_statement":
                    continue
                try_body = node.child_by_field_name("body")
                if try_body is None or not _has_state_operation_python(try_body, source_bytes):
                    continue
                for child in node.named_children:
                    if child.type in {"except_clause", "except_group_clause"} and (
                        _is_broad_python_except(child, source_bytes)
                        and _python_except_swallows(child, source_bytes)
                    ):
                        return True
            return False

        for node in _walk_nodes(root):
            if node.type != "try_statement":
                continue
            try_body = node.child_by_field_name("body")
            handler = node.child_by_field_name("handler")
            if (
                try_body is not None
                and handler is not None
                and _has_state_operation_js(try_body, source_bytes)
                and _js_catch_swallows(handler, source_bytes)
            ):
                return True
        return False

    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM semantic verification prompt for a silent_except candidate."""
        start_line = int(context.ast_signals.get("start_line", 1))
        snippet_lines = max(1, len(context.source_snippet.splitlines()))
        end_line = int(context.ast_signals.get("end_line", start_line + snippet_lines - 1))

        diff_section = (
            f"\nDiff hunk:\n```diff\n{context.diff_hunk}\n```\n"
            if context.diff_hunk.strip()
            else ""
        )
        return (
            f"Rule: {self.rule_id} ({self.cwe_id}) - {self.title}\n"
            f"Default severity: {self.default_severity.value}\n"
            f"Target: {context.file_path}:{start_line}-{end_line} "
            f"[{context.language}] `{context.function_name}`\n\n"
            f"Source snippet:\n```{context.language}\n{context.source_snippet}\n```"
            f"{diff_section}\n"
            "Instructions:\n"
            "1. Verify whether the bare/broad exception or catch handler silently discards "
            "failures during database writes, transactions, billing, auth, or state changes.\n"
            "2. Eliminate false positives only if the caught error is strictly best-effort "
            "(e.g. non-critical telemetry) and cannot mask partial state corruption or fake "
            "success.\n"
            "3. Respond strictly matching the Finding JSON schema (rule_id, title, severity, "
            "confidence 0.0-1.0, file_path, start_line, end_line, explanation, remediation, "
            "cwe_id) if vulnerable, or return no finding if safe."
        )
