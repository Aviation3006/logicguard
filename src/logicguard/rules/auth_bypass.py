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
    r"(?:^|\b|[._])("
    r"auth(?:enticat\w*|oriz\w*|enticated|_?\w*guard\w*|_?user\w*|_?token\w*)?|"
    r"require_?(?:auth|admin|role|perm(?:ission)?|user|login|token|jwt|session)\w*|"
    r"requires?_?(?:role|perm(?:ission)?|auth|admin)\w*|"
    r"(?:login|admin|permission|role)_required|"
    r"(?:check|ensure|has|assert)_?(?:auth|admin|role|perm(?:ission)?)\w*|"
    r"useguards|authguard|rbac_?(?:guard|check|middleware)\w*|"
    r"verify_?(?:token|jwt|auth|session|api_?key)\w*|decode_?(?:token|jwt)\w*|"
    r"get_?current_?user\w*|current_?user|currentuser|getserversession|"
    r"get_?session_?user\w*|is_?authenticated|is_?admin|oauth\w*|bearer\w*|jwt\w*"
    r")\b",
    re.IGNORECASE,
)

_GUARD_CALL_OR_DEC_RE = re.compile(
    r"(?:Depends\s*\(|@\s*[A-Za-z_]\w*|\b[A-Za-z_][A-Za-z0-9_.]*\s*\()",
)

_NON_AUTH_DEP_RE = re.compile(
    r"^(?:get_db|get_db_session|get_async_session|get_session|get_settings|get_config|"
    r"get_redis|get_cache|get_logger|get_client|get_http_client|cors|express\.json|"
    r"json|urlencoded|rate_?limit\w*|validate_?\w*|upload\w*)$",
    re.IGNORECASE,
)

_PUBLIC_HEALTH_PATH_RE = re.compile(
    r"^/(?:api(?:/v\d+)?)?(?:/?)(?:healthz?|readyz?|livez?|ping|status|metrics|version|"
    r"docs|redoc|openapi(?:\.json)?|swagger|favicon\.ico)/?$",
    re.IGNORECASE,
)

_PUBLIC_AUTH_PATH_RE = re.compile(
    r"^/(?:api(?:/v\d+)?/)?(?:auth/)?(?:login|sign-?in|sign-?up|register|logout|"
    r"forgot-password|reset-password|oauth(?:/callback)?|callback)/?$",
    re.IGNORECASE,
)

_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})

_ROUTE_DECORATOR_NAME_RE = re.compile(
    r"^(?:\w+\.)?(?:get|post|put|delete|patch|options|head|route|api_route|websocket|all)$",
    re.IGNORECASE,
)
_PY_ROUTE_DECORATOR_RE = re.compile(
    r"^\s*@\w+\.(?:get|post|put|delete|patch|options|head|route|api_route|websocket)\s*\(",
    re.MULTILINE,
)
_PY_ROUTE_DECORATOR_PATH_RE = re.compile(
    r"^\s*@\w+\.(get|post|put|delete|patch|options|head|route|api_route)\s*\(\s*['\"]([^'\"]+)['\"]",
    re.MULTILINE | re.IGNORECASE,
)
_JS_EXPRESS_ROUTE_RE = re.compile(r"\b\w+\s*\.\s*(?:get|post|put|delete|patch|all)\s*\(\s*['\"`/]")
_JS_NEXTJS_EXPORT_RE = re.compile(
    r"\bexport\s+(?:async\s+)?(?:function|const)\s+(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\b"
)
_JS_CALLBACK_TYPES: frozenset[str] = frozenset(
    {"arrow_function", "function_expression", "generator_function"}
)
_AUTH_STATUS_RE = re.compile(
    r"(?:\b(?:401|403|HTTPException|PermissionError|AuthenticationError|"
    r"AuthorizationError|abort)\b|\.\s*status\s*\(\s*40[13]\s*\))",
)
_DEPENDS_RE = re.compile(r"\bDepends\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\)")
_DIFF_STRING_RE = re.compile(r"""(['"`])(?:\\.|(?!\1).)*\1""")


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


def _extract_route_middleware(call_node: Node, source_bytes: bytes) -> list[str]:
    args_node = call_node.child_by_field_name("arguments")
    if args_node is None:
        return []
    args = args_node.named_children
    if len(args) < 3 or args[0].type not in {"string", "template_string"}:
        return []
    callback_idx = next(
        (idx for idx in range(len(args) - 1, 0, -1) if args[idx].type in _JS_CALLBACK_TYPES),
        None,
    )
    if callback_idx is None or callback_idx <= 1:
        return []
    return [_node_text(arg, source_bytes) for arg in args[1:callback_idx]]


def _collect_ast_elements(
    root: Node, source_bytes: bytes, language: str
) -> tuple[list[str], list[str], list[str]]:
    """Collect call texts, identifier/member tokens, and decorator/middleware texts."""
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
            if language != "python":
                func_node = node.child_by_field_name("function")
                callee = re.sub(
                    r"\s+",
                    "",
                    _node_text(func_node, source_bytes) if func_node is not None else "",
                )
                if _ROUTE_DECORATOR_NAME_RE.match(callee):
                    decorators.extend(_extract_route_middleware(node, source_bytes))
        elif node.type in ident_types:
            tokens.append(_node_text(node, source_bytes))
        stack.extend(reversed(node.children))
    return calls, tokens, decorators


def _clean_diff_line(line: str, language: str) -> str:
    no_str = _DIFF_STRING_RE.sub(" ", line)
    if language == "python":
        return no_str.split("#", 1)[0]
    no_block = re.sub(r"/\*.*?\*/", " ", no_str)
    return no_block.split("//", 1)[0]


def _extract_auth_guard_markers(line: str) -> set[str]:
    markers: set[str] = set()
    for match in _DEPENDS_RE.finditer(line):
        dep_name = match.group(1)
        if not _NON_AUTH_DEP_RE.match(dep_name) and _AUTH_TOKEN_RE.search(dep_name):
            markers.add(dep_name.lower())

    # Require guard call/decorator/middleware context, not bare attribute assignments.
    has_guard_syntax = bool(_GUARD_CALL_OR_DEC_RE.search(line)) or bool(
        re.search(r",\s*[A-Za-z_]\w*\s*,", line)
    )
    if not has_guard_syntax:
        return markers

    for match in _AUTH_TOKEN_RE.finditer(line):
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
            cleaned = _clean_diff_line(line[1:], language)
            removed_markers.update(_extract_auth_guard_markers(cleaned))
        elif line.startswith("+") and not line.startswith("+++ "):
            cleaned = _clean_diff_line(line[1:], language)
            added_markers.update(_extract_auth_guard_markers(cleaned))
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


def _is_public_path_and_method(path: str, method: str) -> bool:
    norm_path = "/" + path.strip().lstrip("/")
    if _PUBLIC_AUTH_PATH_RE.match(norm_path):
        return True
    if method.upper() in _MUTATING_METHODS:
        return False
    return bool(_PUBLIC_HEALTH_PATH_RE.match(norm_path))


def _is_public_route(context: RuleContext) -> bool:
    routes = context.ast_signals.get("routes")
    if isinstance(routes, list) and routes:
        for route in routes:
            if not isinstance(route, dict):
                continue
            path = str(route.get("path", ""))
            method = str(route.get("method", "GET"))
            if path and _is_public_path_and_method(path, method):
                return True
            if not path:
                norm_file = context.file_path.replace("\\", "/")
                match = re.search(r"(?:^|/)app(/.+)/route\.[^/]+$", norm_file, re.IGNORECASE)
                if match and _is_public_path_and_method(match.group(1), method):
                    return True
        return False

    for dec_match in _PY_ROUTE_DECORATOR_PATH_RE.finditer(context.source_snippet):
        method, path = dec_match.group(1), dec_match.group(2)
        if _is_public_path_and_method(path, method):
            return True

    js_match = re.search(
        r"\b\w+\s*\.\s*(get|post|put|delete|patch|head|options|all)\s*\(\s*['\"`]([^'\"`]+)['\"`]",
        context.source_snippet,
        re.IGNORECASE,
    )
    if js_match:
        return _is_public_path_and_method(js_match.group(2), js_match.group(1))

    norm_file = context.file_path.replace("\\", "/")
    app_match = re.search(r"(?:^|/)app(/.+)/route\.[^/]+$", norm_file, re.IGNORECASE)
    if app_match:
        export_match = re.search(
            r"\bexport\s+(?:async\s+)?(?:function|const)\s+(GET|POST|PUT|DELETE|PATCH|HEAD)\b",
            context.source_snippet,
        )
        method = export_match.group(1) if export_match else "GET"
        return _is_public_path_and_method(app_match.group(1), method)
    return False


def _is_auth_decorator(dec_str: str) -> bool:
    for match in _DEPENDS_RE.finditer(dec_str):
        dep = match.group(1)
        if not _NON_AUTH_DEP_RE.match(dep) and _AUTH_TOKEN_RE.search(dep):
            return True
    dec_head = dec_str.split("(", 1)[0].strip()
    if _ROUTE_DECORATOR_NAME_RE.match(dec_head):
        return False
    return bool(_AUTH_TOKEN_RE.search(dec_head) and not _NON_AUTH_DEP_RE.match(dec_head))


def _has_auth_guard(
    context: RuleContext,
    calls: list[str],
    tokens: list[str],
    ast_decorators: list[str],
    stripped_text: str,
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

    non_literal_tokens = " ".join(tokens).lower()
    has_actor_token = any(
        t in non_literal_tokens
        for t in ("req.user", "req.auth", "req.session", "session.user", "current_user", "headers")
    )
    return bool(has_actor_token and _AUTH_STATUS_RE.search(stripped_text))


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
        stripped_text = _strip_comments_and_strings(root, source_bytes)
        return not _has_auth_guard(context, calls, tokens, ast_decs, stripped_text)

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
