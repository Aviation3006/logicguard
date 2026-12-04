"""Rule detecting inverted auth conditionals, always-true/dead guards, and no-op checks."""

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
        "template_string",
        "concatenated_string",
    }
)

_AUTH_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"is_?admin|is_?authenticated|is_?authorized|authenticated|authorized|"
    r"has_?permission|can_?access|verify_?token|verify_?jwt|verify_?auth|"
    r"role|roles|permission|permissions|scope|scopes|owner_?id|user_?id|"
    r"ownerId|userId|isAdmin|isAuthenticated|isAuthorized|hasPermission|"
    r"canAccess|current_user|session(?:\.user)?|req\.user|req\.auth"
    r")\b",
    re.IGNORECASE,
)

_DENY_RE = re.compile(
    r"(?:\b(?:401|403|unauthorized|forbidden|HTTPException|PermissionError|"
    r"AuthenticationError|AuthorizationError|abort)\b|"
    r"\.\s*status\s*\(\s*40[13]\s*\)|status(?:_code)?\s*[:=]\s*40[13])",
    re.IGNORECASE,
)

_DISCARDED_PREDICATE_RE = re.compile(
    r"(?:^|\.)(?:"
    r"is_admin|is_authenticated|is_authorized|has_permission|can_access|"
    r"check_password|verify_password|compare_digest|checkpw|timingSafeEqual|"
    r"isAdmin|isAuthenticated|isAuthorized|hasRole|hasPermission|canAccess"
    r")$"
)

_GUARD_FUNC_NAME_RE = re.compile(
    r"^(?:require_|verify_auth|verify_token|verify_admin|check_auth|"
    r"is_admin|is_authorized|authorize|has_permission|can_access)",
    re.IGNORECASE,
)

_LOG_CALL_RE = re.compile(
    r"^(?:logger|logging|log|console)\.|^(?:print|warn)$",
    re.IGNORECASE,
)

_NON_AUTH_ROLE_VALUES: frozenset[str] = frozenset({"guest", "anonymous", "public", "none", "null"})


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


def _walk_nodes(root: Node) -> list[Node]:
    nodes: list[Node] = []
    stack: list[Node] = [root]
    while stack:
        current = stack.pop()
        if current.type in _SKIP_NODE_TYPES:
            continue
        nodes.append(current)
        stack.extend(reversed(current.children))
    return nodes


def _unwrap_parens(node: Node) -> Node:
    current = node
    while current.type == "parenthesized_expression" and current.named_children:
        current = current.named_children[0]
    return current


def _is_non_empty_string_literal(node: Node, source_bytes: bytes) -> bool:
    unwrapped = _unwrap_parens(node)
    if unwrapped.type not in {"string", "string_literal", "template_string"}:
        return False
    raw = _node_text(unwrapped, source_bytes).strip()
    if "${" in raw:
        return False
    inner = raw.strip("'\"`")
    return len(inner) > 0


def _is_tautological_or_dead_condition(cond_node: Node, source_bytes: bytes, language: str) -> bool:
    expr = _unwrap_parens(cond_node)
    cond_text = _node_text(expr, source_bytes).strip()
    if cond_text in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
        return False

    if expr.type in {"true", "false"}:
        return True

    for sub in _walk_nodes(expr):
        u = _unwrap_parens(sub)
        if language == "python" and u.type == "boolean_operator":
            op_node = u.child_by_field_name("operator")
            left = u.child_by_field_name("left")
            right = u.child_by_field_name("right")
            if op_node is not None and left is not None and right is not None:
                op = _node_text(op_node, source_bytes).strip()
                if op == "or" and (
                    _is_non_empty_string_literal(left, source_bytes)
                    or _is_non_empty_string_literal(right, source_bytes)
                ):
                    return True
                if _is_complementary_pair(left, right, source_bytes, language):
                    return True
        elif language != "python" and u.type == "binary_expression":
            op_node = u.child_by_field_name("operator")
            left = u.child_by_field_name("left")
            right = u.child_by_field_name("right")
            if op_node is not None and left is not None and right is not None:
                op = _node_text(op_node, source_bytes).strip()
                if op == "||" and (
                    _is_non_empty_string_literal(left, source_bytes)
                    or _is_non_empty_string_literal(right, source_bytes)
                ):
                    return True
                if op in {"||", "&&"} and _is_complementary_pair(
                    left, right, source_bytes, language
                ):
                    return True
                if op in {"==", "===", "!=", "!=="}:
                    l_txt = re.sub(r"\s+", "", _node_text(_unwrap_parens(left), source_bytes))
                    r_txt = re.sub(r"\s+", "", _node_text(_unwrap_parens(right), source_bytes))
                    if l_txt == r_txt and "(" not in l_txt:
                        return True
        elif (
            language == "python" and u.type == "comparison_operator" and len(u.named_children) == 2
        ):
            left, right = u.named_children[0], u.named_children[1]
            l_txt = re.sub(r"\s+", "", _node_text(_unwrap_parens(left), source_bytes))
            r_txt = re.sub(r"\s+", "", _node_text(_unwrap_parens(right), source_bytes))
            if l_txt == r_txt and "(" not in l_txt:
                return True
    return False


def _is_complementary_pair(left: Node, right: Node, source_bytes: bytes, language: str) -> bool:
    def strip_not(node: Node) -> tuple[bool, str]:
        u = _unwrap_parens(node)
        if language == "python" and u.type == "not_operator":
            arg = u.child_by_field_name("argument")
            if arg is not None:
                return True, re.sub(r"\s+", "", _node_text(_unwrap_parens(arg), source_bytes))
        elif language != "python" and u.type == "unary_expression":
            op = u.child_by_field_name("operator")
            arg = u.child_by_field_name("argument")
            if op is not None and arg is not None and _node_text(op, source_bytes).strip() == "!":
                return True, re.sub(r"\s+", "", _node_text(_unwrap_parens(arg), source_bytes))
        return False, re.sub(r"\s+", "", _node_text(u, source_bytes))

    l_neg, l_base = strip_not(left)
    r_neg, r_base = strip_not(right)
    return l_neg != r_neg and l_base == r_base and bool(l_base)


def _classify_auth_polarity(cond_node: Node, source_bytes: bytes, language: str) -> str | None:
    expr = _unwrap_parens(cond_node)
    text = _node_text(expr, source_bytes)
    if not _AUTH_SUBJECT_RE.search(text):
        return None

    if language == "python" and expr.type == "not_operator":
        return "negative"
    if language != "python" and expr.type == "unary_expression":
        op_node = expr.child_by_field_name("operator")
        if op_node is not None and _node_text(op_node, source_bytes).strip() == "!":
            return "negative"

    if language == "python" and expr.type == "boolean_operator":
        op_node = expr.child_by_field_name("operator")
        left = expr.child_by_field_name("left")
        right = expr.child_by_field_name("right")
        if op_node is not None and left is not None and right is not None:
            op_txt = _node_text(op_node, source_bytes).strip()
            l_pol = _classify_auth_polarity(left, source_bytes, language)
            r_pol = _classify_auth_polarity(right, source_bytes, language)
            if op_txt == "or" and l_pol == "negative" and (r_pol == "negative" or r_pol is None):
                return "negative"
            if op_txt == "and" and l_pol == "positive" and r_pol == "positive":
                return "positive"
            return None

    if language != "python" and expr.type == "binary_expression":
        op_node = expr.child_by_field_name("operator")
        left = expr.child_by_field_name("left")
        right = expr.child_by_field_name("right")
        if op_node is not None and left is not None and right is not None:
            op_txt = _node_text(op_node, source_bytes).strip()
            if op_txt == "||":
                l_pol = _classify_auth_polarity(left, source_bytes, language)
                r_pol = _classify_auth_polarity(right, source_bytes, language)
                if l_pol == "negative" and (r_pol == "negative" or r_pol is None):
                    return "negative"
                return None
            if op_txt == "&&":
                l_pol = _classify_auth_polarity(left, source_bytes, language)
                r_pol = _classify_auth_polarity(right, source_bytes, language)
                if l_pol == "positive" and r_pol == "positive":
                    return "positive"
                return None
            rhs_clean = _node_text(right, source_bytes).strip().strip("'\"").lower()
            if op_txt in {"!=", "!=="}:
                return "positive" if rhs_clean in _NON_AUTH_ROLE_VALUES else "negative"
            if op_txt in {"==", "==="}:
                return "negative" if rhs_clean in _NON_AUTH_ROLE_VALUES else "positive"

    if language == "python" and expr.type == "comparison_operator":
        comp_text = _node_text(expr, source_bytes)
        if re.search(r"\b(?:is\s+None|==\s*(?:None|False))\b", comp_text):
            return "negative"
        if re.search(r"\b(?:is\s+not\s+None|==\s*True)\b", comp_text):
            return "positive"
        if "!=" in comp_text:
            return (
                "positive"
                if any(v in comp_text.lower() for v in _NON_AUTH_ROLE_VALUES)
                else "negative"
            )
        if "==" in comp_text:
            return (
                "negative"
                if any(v in comp_text.lower() for v in _NON_AUTH_ROLE_VALUES)
                else "positive"
            )

    return "positive"


def _block_immediately_denies(block_node: Node | None, source_bytes: bytes, language: str) -> bool:
    if block_node is None:
        return False
    block_text = _node_text(block_node, source_bytes)
    if not _DENY_RE.search(block_text):
        return False
    abort_types = (
        {"raise_statement", "return_statement"}
        if language == "python"
        else {"throw_statement", "return_statement"}
    )
    for node in _walk_nodes(block_node):
        if node.type in abort_types and _DENY_RE.search(_node_text(node, source_bytes)):
            return True
    return False


def _block_is_noop(block_node: Node | None, source_bytes: bytes, language: str) -> bool:
    if block_node is None:
        return False
    effective_statements: list[Node] = [
        c
        for c in block_node.named_children
        if c.type not in {"comment", "line_comment", "block_comment"}
    ]
    if not effective_statements:
        return True

    for stmt in effective_statements:
        if stmt.type in {"pass_statement", "ellipsis", "empty_statement"}:
            continue
        if stmt.type == "expression_statement":
            inner = stmt.named_children[0] if stmt.named_children else None
            if inner is not None and inner.type == "ellipsis":
                continue
            call_type = "call" if language == "python" else "call_expression"
            if inner is not None and inner.type == call_type:
                func_node = inner.child_by_field_name("function")
                if func_node is not None and _LOG_CALL_RE.search(
                    _node_text(func_node, source_bytes)
                ):
                    continue
        return False
    return True


def _has_discarded_predicate_call(root: Node, source_bytes: bytes, language: str) -> bool:
    call_type = "call" if language == "python" else "call_expression"
    for node in _walk_nodes(root):
        if node.type != "expression_statement" or not node.named_children:
            continue
        expr = node.named_children[0]
        if expr.type == call_type:
            func_node = expr.child_by_field_name("function")
            if func_node is not None:
                callee = re.sub(r"\s+", "", _node_text(func_node, source_bytes))
                if _DISCARDED_PREDICATE_RE.search(callee):
                    return True
    return False


def _is_stubbed_guard_function(
    context: RuleContext, root: Node, source_bytes: bytes, language: str
) -> bool:
    if not _GUARD_FUNC_NAME_RE.match(context.function_name):
        return False
    func_types = (
        {"function_definition"}
        if language == "python"
        else {"function_declaration", "arrow_function", "function_expression", "method_definition"}
    )
    for node in _walk_nodes(root):
        if node.type in func_types:
            body = node.child_by_field_name("body")
            if body is None:
                continue
            body_text = re.sub(r"\s+", " ", _node_text(body, source_bytes)).strip()
            if body_text in {"pass", "...", "return", "return True", "{ return true; }", "{}"}:
                return True
    return False


class AiHallucinatedGuardRule(BaseRule):
    """Detects inverted auth conditionals, dead/always-true guards, and no-op security checks."""

    rule_id: ClassVar[str] = "ai_hallucinated_guard"
    title: ClassVar[str] = "Hallucinated, Inverted, or No-Op Security Guard"
    default_severity: ClassVar[Severity] = Severity.HIGH
    cwe_id: ClassVar[str] = "CWE-863"
    description: ClassVar[str] = (
        "Detects inverted authentication/authorization conditionals, tautological or always-true "
        "guards, and no-op security checks commonly hallucinated by LLMs."
    )
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        """Return True if snippet has a dead/tautological, inverted, or no-op security guard."""
        if not self.supports_language(context.language):
            return False

        root, source_bytes = _parse_snippet(context.source_snippet, context.language)
        if _has_discarded_predicate_call(root, source_bytes, context.language):
            return True
        if _is_stubbed_guard_function(context, root, source_bytes, context.language):
            return True

        for node in _walk_nodes(root):
            if node.type not in {"if_statement", "elif_clause"}:
                continue
            cond = node.child_by_field_name("condition")
            if cond is None:
                continue
            if _is_tautological_or_dead_condition(cond, source_bytes, context.language):
                return True

            polarity = _classify_auth_polarity(cond, source_bytes, context.language)
            if polarity is None:
                continue

            consequence = node.child_by_field_name("consequence")
            if _block_is_noop(consequence, source_bytes, context.language):
                return True

            if polarity == "positive" and _block_immediately_denies(
                consequence, source_bytes, context.language
            ):
                return True

            if polarity == "negative" and consequence is not None:
                cons_text = _node_text(consequence, source_bytes)
                has_allow_return = "return" in cons_text and not _block_immediately_denies(
                    consequence, source_bytes, context.language
                )
                alt = node.child_by_field_name("alternative")
                parent_tail = (
                    _node_text(node.parent, source_bytes)[node.end_byte - node.parent.start_byte :]
                    if node.parent is not None
                    else ""
                )
                if has_allow_return and (
                    _block_immediately_denies(alt, source_bytes, context.language)
                    or _DENY_RE.search(parent_tail)
                ):
                    return True

        return False

    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM semantic verification prompt for an ai_hallucinated_guard candidate."""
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
            "1. Inspect every authorization, role, ownership, and token conditional for:\n"
            "   - Inverted boolean logic (denying authorized users or allowing unauthorized),\n"
            "   - Always-true/tautological or dead guards (e.g., `role == 'admin' or 'owner'`),\n"
            "   - No-op security checks (log-only/pass branches or discarded predicate returns).\n"
            "2. Eliminate false positives only if the conditional semantics accurately enforce "
            "access control for the intended role/policy.\n"
            "3. Respond strictly matching the Finding JSON schema (rule_id, title, severity, "
            "confidence 0.0-1.0, file_path, start_line, end_line, explanation, remediation, "
            "cwe_id) if vulnerable, or return no finding if safe."
        )
