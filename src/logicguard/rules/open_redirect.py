"""Rule detecting redirects to a user-controlled target without path or allowlist checks."""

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

_COMMENT_TYPES: frozenset[str] = frozenset({"comment", "line_comment", "block_comment"})

# Redirect sinks: Flask/Starlette/Django helpers, Express res.redirect, Next.js redirects.
_REDIRECT_CALL_RE = re.compile(
    r"(?:^|\.)(?:redirect|RedirectResponse|HttpResponseRedirect|HttpResponsePermanentRedirect)$"
)

# Request parameters that conventionally carry the post-login or post-action destination.
_TARGET_PARAM = (
    r"(?:next|redirect|redirect_?url|redirect_?uri|return_?to|returnTo|returnUrl|return_url"
    r"|continue|url|dest|destination|goto|callback)"
)
_USER_TARGET_RE = re.compile(
    r"\b(?:request|req)\.(?:args|GET|POST|query|params|body|query_params|form|values)"
    r"(?:\.get\(\s*['\"]"
    + _TARGET_PARAM
    + r"['\"]|\[\s*['\"]"
    + _TARGET_PARAM
    + r"['\"]\s*\]|\."
    + _TARGET_PARAM
    + r"\b)"
    r"|\bsearchParams\.get\(\s*['\"]" + _TARGET_PARAM + r"['\"]",
    re.IGNORECASE,
)
_TARGET_VAR_RE = re.compile(r"^\s*" + _TARGET_PARAM + r"\s*$", re.IGNORECASE)

# Validation that keeps the redirect on this site.
_VALIDATION_RE = re.compile(
    r"\burl_has_allowed_host_and_scheme\s*\(|\bis_safe_url\s*\(|\bis_safe_redirect\w*\s*\("
    r"|\burlparse\s*\(|\burlsplit\s*\(|\.netloc\b|\bnew URL\s*\(|\.origin\b|\.host(?:name)?\b"
    r"|\.startswith\s*\(\s*['\"]/['\"]|\.startsWith\s*\(\s*['\"]/['\"]"
    r"|\bin\s+[A-Z_]*ALLOW|\bALLOWED_\w*\.(?:has|includes)\s*\(|\ballowlist\b|\bsafeRedirect\w*\s*\(",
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
    parser = Parser(_get_language(language))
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


def _walk(root: Node) -> list[Node]:
    nodes: list[Node] = []
    stack: list[Node] = [root]
    while stack:
        current = stack.pop()
        if current.type in _COMMENT_TYPES:
            continue
        nodes.append(current)
        stack.extend(reversed(current.children))
    return nodes


def _code_text(root: Node, source_bytes: bytes) -> str:
    """The snippet with comments blanked, so a commented-out check does not count."""
    out = bytearray(source_bytes[root.start_byte : root.end_byte])
    stack: list[Node] = [root]
    while stack:
        current = stack.pop()
        if current.type in _COMMENT_TYPES:
            for i in range(current.start_byte, current.end_byte):
                out[i - root.start_byte] = 0x20
            continue
        stack.extend(current.children)
    return out.decode("utf-8", errors="replace")


def _user_redirects(root: Node, source_bytes: bytes, language: str) -> list[Node]:
    call_type = "call" if language == "python" else "call_expression"
    assign_type = "assignment" if language == "python" else "variable_declarator"
    # Local names assigned straight from a redirect-target request parameter.
    tainted: set[str] = set()
    for node in _walk(root):
        if node.type != assign_type:
            continue
        target = node.child_by_field_name("left" if language == "python" else "name")
        value = node.child_by_field_name("right" if language == "python" else "value")
        if (
            target is not None
            and value is not None
            and target.type == "identifier"
            and _USER_TARGET_RE.search(_node_text(value, source_bytes))
        ):
            tainted.add(_node_text(target, source_bytes))
    hits: list[Node] = []
    for node in _walk(root):
        if node.type != call_type:
            continue
        func = node.child_by_field_name("function")
        args = node.child_by_field_name("arguments")
        if func is None or args is None:
            continue
        callee = re.sub(r"\s+", "", _node_text(func, source_bytes))
        if not _REDIRECT_CALL_RE.search(callee):
            continue
        args_text = _node_text(args, source_bytes)
        if _USER_TARGET_RE.search(args_text) or any(
            re.search(rf"(?<![\w.]){re.escape(name)}(?![\w(])", args_text) for name in tainted
        ):
            hits.append(node)
    return hits


class OpenRedirectRule(BaseRule):
    """Detects redirects whose target comes from a request parameter without validation."""

    rule_id: ClassVar[str] = "open_redirect"
    title: ClassVar[str] = "Open Redirect via Unvalidated Redirect Target"
    default_severity: ClassVar[Severity] = Severity.MEDIUM
    cwe_id: ClassVar[str] = "CWE-601"
    description: ClassVar[str] = (
        "Detects redirect responses built from user-controlled next/redirect_url/returnTo "
        "parameters without a relative-path or allowlist check."
    )
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        """Return True if a request-supplied target reaches a redirect with no validation."""
        if not self.supports_language(context.language):
            return False
        root, source_bytes = _parse_snippet(context.source_snippet, context.language)
        if not _user_redirects(root, source_bytes, context.language):
            return False
        return not _VALIDATION_RE.search(_code_text(root, source_bytes))

    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM semantic verification prompt for an open_redirect candidate."""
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
            "1. Verify whether a client-controlled parameter (next, redirect_url, returnTo, ...) "
            "is used as the redirect location, so an attacker can send users to another site "
            "(including scheme-relative //evil.example and backslash variants).\n"
            "2. Eliminate false positives if the target is restricted to relative paths that do "
            "not start with // or \\\\, checked against an allowlist of hosts, or validated with "
            "a helper such as url_has_allowed_host_and_scheme.\n"
            "3. Respond strictly matching the Finding JSON schema (rule_id, title, severity, "
            "confidence 0.0-1.0, file_path, start_line, end_line, explanation, remediation, "
            "cwe_id) if vulnerable, or return no finding if safe."
        )
