"""Rule detecting direct DB/object lookups by user-supplied ID without ownership checks."""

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

_ID_PARAM_RE = re.compile(r"^(?:id|.*_id|.*Id|uuid|slug|record_?id|item_?id)$")
_REQUEST_ID_EXPR_RE = re.compile(
    r"(?:req\.(?:params|query|body)\.|request\.(?:path_params|query_params)\.|"
    r"params\.[A-Za-z_]\w*|searchParams\.get\s*\()",
)

_DB_FETCH_CALL_RE = re.compile(
    r"(?:^|\.)(?:"
    r"get|get_by_id|find_one|find_by_id|scalar|scalars|query|execute|"
    r"filter|filter_by|where|select|get_object_or_404|get_object|"
    r"findUnique|findUniqueOrThrow|findFirst|findFirstOrThrow|findById|findByPk|"
    r"findOne|findOneBy|findOneAndUpdate|findOneAndDelete|"
    r"delete|deleteMany|update|updateMany|destroy|remove"
    r")$",
)
_DB_NAMESPACE_HINT_RE = re.compile(
    r"^(?:db|session|prisma|mongoose|conn|pool|repo|store|s3|select|[A-Z]\w+\.objects)\b"
)
_NON_GUARD_CALL_RE = re.compile(
    r"(?:^|\.)(?:log|logger|info|warn|error|debug|track\w*|audit\w*|metric\w*|emit|publish|"
    r"analytics\w*|telemetry\w*)(?:\.|$)",
    re.IGNORECASE,
)
_QUERY_SCOPING_CALL_RE = re.compile(
    r"(?:^|\.)(?:where|filter|filter_by|findFirst|findFirstOrThrow|findUnique|"
    r"findUniqueOrThrow|findOne|findOneBy|findOneAndUpdate|findOneAndDelete|"
    r"updateMany|deleteMany|query|execute|select|scalar|scalars|get|get_by_id)$",
    re.IGNORECASE,
)

_OWNER_FIELD_RE = re.compile(
    r"\b(?:user_?id|owner_?id|tenant_?id|org_?id|organization_?id|"
    r"workspace_?id|account_?id|author_?id|created_?by|member_?id|customer_?id|"
    r"userId|ownerId|tenantId|orgId|organizationId|workspaceId|"
    r"accountId|authorId|createdBy|memberId|customerId)\b"
)
_ACTOR_RE = re.compile(
    r"\b(?:current_user|session(?:\.user)?|req\.user|req\.auth|request\.user|"
    r"auth(?:\.user)?|actor|ctx\.user|user\.id)\b"
)
_ACTOR_ID_EXPR_RE = re.compile(
    r"\b(?:current_user|session(?:\.user)?|req\.user|req\.auth|request\.user|"
    r"auth(?:\.user)?|actor|ctx\.user)\.(?:id|user_id|userId)\b"
)
_POLICY_HELPER_RE = re.compile(
    r"(?:^|\.)(?:"
    r"verify_ownership|check_ownership|assert_owner(?:ship)?|can_access|"
    r"authorize_resource|has_access|is_owner|require_owner"
    r")$",
    re.IGNORECASE,
)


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


def _strip_comments_and_strings(node: Node, source_bytes: bytes) -> str:
    """Return node text with comments and string contents blanked, preserving ${...}."""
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


def _walk_non_literal(root: Node) -> list[Node]:
    nodes: list[Node] = []
    stack: list[Node] = [root]
    while stack:
        current = stack.pop()
        if current.type in _SKIP_NODE_TYPES:
            continue
        nodes.append(current)
        stack.extend(reversed(current.children))
    return nodes


def _extract_param_names_from_ast(root: Node, source_bytes: bytes, language: str) -> list[str]:
    names: list[str] = []
    param_containers = (
        {"parameters"} if language == "python" else {"formal_parameters", "parameter"}
    )
    for node in _walk_non_literal(root):
        if node.type in param_containers:
            for sub in _walk_non_literal(node):
                if sub.type == "identifier":
                    names.append(_node_text(sub, source_bytes))
            break
    return names


def _extract_id_candidates(context: RuleContext, root: Node, source_bytes: bytes) -> set[str]:
    params = context.ast_signals.get("parameters")
    raw_params = (
        [str(p) for p in params]
        if isinstance(params, list) and params
        else _extract_param_names_from_ast(root, source_bytes, context.language)
    )
    return {name for name in raw_params if _ID_PARAM_RE.match(name)}


def _has_user_supplied_id(
    context: RuleContext, id_candidates: set[str], non_literal_text: str
) -> bool:
    if _REQUEST_ID_EXPR_RE.search(non_literal_text):
        return True
    routes = context.ast_signals.get("routes")
    if isinstance(routes, list):
        for route in routes:
            if isinstance(route, dict):
                path = str(route.get("path", ""))
                if "{" in path or "/:" in path:
                    return True
    norm_file = context.file_path.replace("\\", "/")
    if re.search(r"\[[^\]]+\]", norm_file):
        return True
    return bool(id_candidates)


def _has_direct_id_db_lookup(
    root: Node, source_bytes: bytes, language: str, id_candidates: set[str]
) -> bool:
    call_type = "call" if language == "python" else "call_expression"
    for node in _walk_non_literal(root):
        if node.type != call_type:
            continue
        func_node = node.child_by_field_name("function")
        args_node = node.child_by_field_name("arguments")
        if func_node is None or args_node is None:
            continue
        callee = re.sub(r"\s+", "", _node_text(func_node, source_bytes))
        if not _DB_FETCH_CALL_RE.search(callee) or _NON_GUARD_CALL_RE.search(callee):
            continue

        call_text = _strip_comments_and_strings(node, source_bytes)
        args_text = _strip_comments_and_strings(args_node, source_bytes)
        # Strip actor's own ID references (e.g. current_user.id / session.user.id) for /me.
        args_without_actor_id = _ACTOR_ID_EXPR_RE.sub("", args_text)
        has_id_ref = bool(_REQUEST_ID_EXPR_RE.search(args_without_actor_id)) or any(
            re.search(rf"\b{re.escape(cand)}\b", args_without_actor_id) for cand in id_candidates
        )
        has_db_context = bool(
            _DB_NAMESPACE_HINT_RE.search(callee)
            or "prisma." in call_text
            or "db." in call_text
            or "session." in call_text
            or "select(" in callee
            or ".where" in callee
            or ".filter" in callee
            or "find" in callee.lower()
        )
        if has_id_ref and has_db_context:
            return True
    return False


def _has_ownership_check(root: Node, source_bytes: bytes, language: str) -> bool:
    call_type = "call" if language == "python" else "call_expression"
    cmp_types = {"comparison_operator"} if language == "python" else {"binary_expression"}

    for node in _walk_non_literal(root):
        if node.type == call_type:
            func_node = node.child_by_field_name("function")
            if func_node is None:
                continue
            callee = re.sub(r"\s+", "", _node_text(func_node, source_bytes))
            if _POLICY_HELPER_RE.search(callee):
                return True
            if _NON_GUARD_CALL_RE.search(callee) or not _QUERY_SCOPING_CALL_RE.search(callee):
                continue
            args_node = node.child_by_field_name("arguments")
            if args_node is None:
                continue
            args_text = _strip_comments_and_strings(args_node, source_bytes)
            if _OWNER_FIELD_RE.search(args_text) and _ACTOR_RE.search(args_text):
                return True
        elif node.type in cmp_types:
            cmp_text = _strip_comments_and_strings(node, source_bytes)
            if _OWNER_FIELD_RE.search(cmp_text) and _ACTOR_RE.search(cmp_text):
                return True
    return False


class IdorOwnershipRule(BaseRule):
    """Detects direct DB/object fetches by user-supplied ID without ownership/tenant checks."""

    rule_id: ClassVar[str] = "idor_ownership"
    title: ClassVar[str] = "Insecure Direct Object Reference (Missing Ownership/Tenant Check)"
    default_severity: ClassVar[Severity] = Severity.HIGH
    cwe_id: ClassVar[str] = "CWE-639"
    description: ClassVar[str] = (
        "Detects direct database or object lookups using a user-supplied identifier without "
        "verifying record ownership or tenant membership."
    )
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        """Return True if a handler looks up an object by user ID without ownership verification."""
        if not self.supports_language(context.language):
            return False

        root, source_bytes = _parse_snippet(context.source_snippet, context.language)
        non_literal_text = _strip_comments_and_strings(root, source_bytes)
        id_candidates = _extract_id_candidates(context, root, source_bytes)
        if not _has_user_supplied_id(context, id_candidates, non_literal_text):
            return False

        if not _has_direct_id_db_lookup(root, source_bytes, context.language, id_candidates):
            return False

        return not _has_ownership_check(root, source_bytes, context.language)

    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM semantic verification prompt for an idor_ownership candidate."""
        start_line = int(context.ast_signals.get("start_line", 1))
        snippet_lines = max(1, len(context.source_snippet.splitlines()))
        end_line = int(context.ast_signals.get("end_line", start_line + snippet_lines - 1))
        calls = context.ast_signals.get("calls", [])
        params = context.ast_signals.get("parameters", [])

        diff_section = (
            f"\nDiff hunk:\n```diff\n{context.diff_hunk}\n```\n"
            if context.diff_hunk.strip()
            else ""
        )
        return (
            f"Rule: {self.rule_id} ({self.cwe_id}) - {self.title}\n"
            f"Default severity: {self.default_severity.value}\n"
            f"Target: {context.file_path}:{start_line}-{end_line} "
            f"[{context.language}] `{context.function_name}`\n"
            f"Parameters: {params!r} | Calls: {calls!r}\n\n"
            f"Source snippet:\n```{context.language}\n{context.source_snippet}\n```"
            f"{diff_section}\n"
            "Instructions:\n"
            "1. Verify whether the object lookup or mutation uses a user-controlled ID without "
            "scoping by owner/user/tenant or checking ownership after fetch.\n"
            "2. Eliminate false positives if the resource is intentionally public, admin-only via "
            "role enforcement, or scoped through an injected tenant-aware repository/RLS "
            "dependency.\n"
            "3. Respond strictly matching the Finding JSON schema (rule_id, title, severity, "
            "confidence 0.0-1.0, file_path, start_line, end_line, explanation, remediation, "
            "cwe_id) if vulnerable, or return no finding if safe."
        )
