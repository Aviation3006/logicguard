"""Rule detecting missing or removed authentication and authorization guards."""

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

_AUTH_TOKEN_RE = re.compile(
    r"(?:^|[._/])("
    r"auth\w*|authenticate\w*|authorize\w*|authenticated|"
    r"require_?auth\w*|require_?admin\w*|require_?role\w*|require_?perm\w*|"
    r"login_required|admin_required|permission_required|requires?_role\w*|"
    r"useguards|authguard|role\w*|admin\w*|rbac|acl|scopes?|policy|policies|"
    r"verify_?token\w*|verify_?jwt\w*|verify_?auth\w*|decode_?token\w*|"
    r"get_?current_?user\w*|current_?user|currentuser|getserversession|"
    r"getsession|check_?auth\w*|check_?perm\w*|check_?role\w*|"
    r"ensure_?auth\w*|is_?authenticated|is_?admin|oauth\w*|bearer|jwt|api_?key"
    r")(?:$|\W)",
    re.IGNORECASE,
)

_NON_AUTH_DEP_RE = re.compile(
    r"^(?:get_db|get_db_session|get_async_session|get_session|get_settings|get_config|"
    r"get_redis|get_cache|get_logger|get_client|get_http_client|cors|express\.json|"
    r"json|urlencoded|rate_?limit\w*|validate_?\w*|upload\w*)$",
    re.IGNORECASE,
)

_PUBLIC_ROUTE_RE = re.compile(
    r"(?:^|/)(?:healthz?|readyz?|livez?|ping|status|metrics|version|docs|redoc|"
    r"openapi(?:\.json)?|swagger|favicon\.ico|login|sign-?in|sign-?up|register|"
    r"logout|forgot-password|reset-password|oauth(?:/callback)?|auth/callback)(?:/|$)",
    re.IGNORECASE,
)

_ROUTE_DECORATOR_NAME_RE = re.compile(
    r"^(?:\w+\.)?(?:get|post|put|delete|patch|options|head|route|api_route|websocket|all)$",
    re.IGNORECASE,
)
_PY_ROUTE_DECORATOR_RE = re.compile(
    r"^\s*@\w+\.(?:get|post|put|delete|patch|options|head|route|api_route|websocket)\s*\(",
    re.MULTILINE,
)
_JS_EXPRESS_ROUTE_RE = re.compile(r"\b\w+\s*\.\s*(?:get|post|put|delete|patch|all)\s*\(\s*['\"`/]")
_JS_NEXTJS_EXPORT_RE = re.compile(
    r"\bexport\s+(?:async\s+)?(?:function|const)\s+(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\b"
)
_AUTH_STATUS_RE = re.compile(r"\b(?:401|403|unauthorized|forbidden|httpexception)\b", re.IGNORECASE)
_DEPENDS_RE = re.compile(r"\bDepends\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\)")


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


def _collect_ast_elements(
    root: Node, source_bytes: bytes, language: str
) -> tuple[list[str], list[str], list[str]]:
    """Collect call texts, identifier/member tokens, and decorator texts outside literals."""
    calls: list[str] = []
    tokens: list[str] = []
    decorators: list[str] = []
    call_type = "call" if language == "python" else "call_expression"
    ident_types = (
        {"identifier", "attribute"}
        if language == "python"
        else {"identifier", "property_identifier", "member_expression"}
    )

    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type in _SKIP_NODE_TYPES:
            continue
        if node.type == "decorator":
            decorators.append(_node_text(node, source_bytes).lstrip("@").strip())
        if node.type == call_type:
            calls.append(_node_text(node, source_bytes))
        elif node.type in ident_types:
            tokens.append(_node_text(node, source_bytes))
        stack.extend(reversed(node.children))
    return calls, tokens, decorators


def _strip_inline_comment(line: str, language: str) -> str:
    if language == "python":
        return line.split("#", 1)[0]
    return line.split("//", 1)[0]


def _extract_auth_markers(text: str) -> set[str]:
    markers: set[str] = set()
    for match in _DEPENDS_RE.finditer(text):
        dep_name = match.group(1)
        if not _NON_AUTH_DEP_RE.match(dep_name) and _AUTH_TOKEN_RE.search(dep_name):
            markers.add(dep_name.lower())
    for match in _AUTH_TOKEN_RE.finditer(text):
        token = match.group(1)
        if not _NON_AUTH_DEP_RE.match(token):
            markers.add(token.lower())
    return markers


def _has_deleted_auth_guard(diff_hunk: str, language: str) -> bool:
    if not diff_hunk.strip():
        return False
    removed_markers: set[str] = set()
    added_markers: set[str] = set()
    for line in diff_hunk.splitlines():
        if line.startswith("-") and not line.startswith("--- "):
            cleaned = _strip_inline_comment(line[1:], language)
            removed_markers.update(_extract_auth_markers(cleaned))
        elif line.startswith("+") and not line.startswith("+++ "):
            cleaned = _strip_inline_comment(line[1:], language)
            added_markers.update(_extract_auth_markers(cleaned))
    return bool(removed_markers) and not bool(added_markers)


def _is_route_handler(context: RuleContext) -> bool:
    routes = context.ast_signals.get("routes")
    if isinstance(routes, list) and len(routes) > 0:
        return True
    if context.ast_signals.get("kind") == "route_handler":
        return True

    snippet = context.source_snippet
    if context.language == "python":
        return bool(_PY_ROUTE_DECORATOR_RE.search(snippet))
    if _JS_EXPRESS_ROUTE_RE.search(snippet) or _JS_NEXTJS_EXPORT_RE.search(snippet):
        return True
    norm_path = context.file_path.replace("\\", "/").lower()
    return bool(
        "/api/" in norm_path
        and (
            "nextrequest" in snippet.lower()
            or "nextapirequest" in snippet.lower()
            or ("req" in snippet and "res" in snippet)
        )
    )


def _is_public_route(context: RuleContext) -> bool:
    routes = context.ast_signals.get("routes")
    if isinstance(routes, list):
        for route in routes:
            if isinstance(route, dict):
                path = str(route.get("path", ""))
                if path and _PUBLIC_ROUTE_RE.search(path):
                    return True
    norm_file = context.file_path.replace("\\", "/")
    if "/app/api/" in norm_file.lower() or norm_file.lower().startswith("app/api/"):
        route_dir = norm_file.rsplit("/", 1)[0]
        if _PUBLIC_ROUTE_RE.search(route_dir):
            return True
    first_line = context.source_snippet.splitlines()[0] if context.source_snippet else ""
    return bool(_PUBLIC_ROUTE_RE.search(first_line))


def _is_auth_decorator(dec_str: str) -> bool:
    for match in _DEPENDS_RE.finditer(dec_str):
        dep = match.group(1)
        if not _NON_AUTH_DEP_RE.match(dep) and _AUTH_TOKEN_RE.search(dep):
            return True
    dec_head = dec_str.split("(", 1)[0].strip()
    if _ROUTE_DECORATOR_NAME_RE.match(dec_head):
        # Route decorators like app.delete("/api/admin/...") are endpoints, not auth guards.
        return False
    return bool(_AUTH_TOKEN_RE.search(dec_str) and not _NON_AUTH_DEP_RE.match(dec_head))


def _has_auth_guard(
    context: RuleContext, calls: list[str], tokens: list[str], ast_decorators: list[str]
) -> bool:
    signal_decs = context.ast_signals.get("decorators")
    all_decs = [str(d) for d in signal_decs] if isinstance(signal_decs, list) else []
    all_decs.extend(ast_decorators)
    for dec_str in all_decs:
        if _is_auth_decorator(dec_str):
            return True

    for call_text in calls:
        for match in _DEPENDS_RE.finditer(call_text):
            dep = match.group(1)
            if not _NON_AUTH_DEP_RE.match(dep) and _AUTH_TOKEN_RE.search(dep):
                return True
        callee_head = call_text.split("(", 1)[0].strip()
        if _ROUTE_DECORATOR_NAME_RE.match(callee_head):
            continue
        if not _NON_AUTH_DEP_RE.match(callee_head) and _AUTH_TOKEN_RE.search(callee_head):
            return True

    # Check FastAPI signature Depends(...) in source_snippet (parameters aren't inside body calls).
    for match in _DEPENDS_RE.finditer(context.source_snippet):
        dep = match.group(1)
        if not _NON_AUTH_DEP_RE.match(dep) and _AUTH_TOKEN_RE.search(dep):
            return True

    # Check explicit session/user/token validation paired with 401/403/HTTPException.
    non_literal_text = " ".join(tokens).lower()
    has_actor_token = any(
        t in non_literal_text
        for t in ("req.user", "req.auth", "req.session", "session.user", "current_user", "headers")
    )
    return bool(has_actor_token and _AUTH_STATUS_RE.search(context.source_snippet))


class AuthBypassRule(BaseRule):
    """Detects API routes missing authentication/role checks or diffs removing auth guards."""

    rule_id: ClassVar[str] = "auth_bypass"
    title: ClassVar[str] = "Missing or Removed Authentication/Authorization Guard"
    default_severity: ClassVar[Severity] = Severity.CRITICAL
    cwe_id: ClassVar[str] = "CWE-862"
    description: ClassVar[str] = (
        "Detects API routes and privileged handlers missing authentication or role checks, "
        "or diffs that remove existing auth guards."
    )
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        """Return True if an auth guard was removed or a non-public route lacks auth."""
        if not self.supports_language(context.language):
            return False

        if _has_deleted_auth_guard(context.diff_hunk, context.language):
            return True

        if not _is_route_handler(context) or _is_public_route(context):
            return False

        root, source_bytes = _parse_snippet(context.source_snippet, context.language)
        calls, tokens, ast_decs = _collect_ast_elements(root, source_bytes, context.language)
        return not _has_auth_guard(context, calls, tokens, ast_decs)

    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM semantic verification prompt for an auth_bypass candidate."""
        start_line = int(context.ast_signals.get("start_line", 1))
        snippet_lines = max(1, len(context.source_snippet.splitlines()))
        end_line = int(context.ast_signals.get("end_line", start_line + snippet_lines - 1))
        routes = context.ast_signals.get("routes", [])
        decorators = context.ast_signals.get("decorators", [])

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
            f"Routes: {routes!r} | Decorators/Middleware: {decorators!r}\n\n"
            f"Source snippet:\n```{context.language}\n{context.source_snippet}\n```"
            f"{diff_section}\n"
            "Instructions:\n"
            "1. Determine whether this route or handler performs privileged actions or accesses "
            "sensitive data without authentication/authorization, or if the diff removed an "
            "auth/role guard.\n"
            "2. Eliminate false positives if the endpoint is intentionally public (health, login, "
            "signup, public catalog) or protected by router/app-level middleware.\n"
            "3. Respond strictly matching the Finding JSON schema (rule_id, title, severity, "
            "confidence 0.0-1.0, file_path, start_line, end_line, explanation, remediation, "
            "cwe_id) if vulnerable, or return no finding if safe."
        )
