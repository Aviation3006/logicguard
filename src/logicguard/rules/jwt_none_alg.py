"""Rule detecting JWT verification that does not pin algorithms or allows ``alg=none``."""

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

# Python verifiers: PyJWT / python-jose ``jwt.decode`` and python-jose ``jws.verify``.
_PY_VERIFY_CALL_RE = re.compile(r"(?:^|\.)(?:jwt\.decode|jws\.verify)$")
# JS/TS verifiers: jsonwebtoken ``jwt.verify`` and jose ``jwtVerify``.
_JS_VERIFY_CALL_RE = re.compile(r"(?:^|\.)(?:(?:jwt|jsonwebtoken)\.verify|jwtVerify)$")

_NONE_ALG_RE = re.compile(r"""['"]none['"]""", re.IGNORECASE)
_PY_SKIP_SIGNATURE_RE = re.compile(
    r"""verify_signature['"]\s*:\s*False|\bverify\s*=\s*False""", re.IGNORECASE
)
_PY_ALGORITHMS_RE = re.compile(r"\balgorithms\s*=")
_JS_ALGORITHMS_RE = re.compile(r"\balgorithms\b")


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


def _strip_comments(node: Node, source_bytes: bytes) -> str:
    """Return the node text with comments blanked out."""
    out = bytearray(source_bytes[node.start_byte : node.end_byte])
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type in _COMMENT_TYPES:
            for i in range(current.start_byte, current.end_byte):
                out[i - node.start_byte] = 0x20
            continue
        stack.extend(current.children)
    return out.decode("utf-8", errors="replace")


def _python_call_is_unsafe(args_text: str) -> bool:
    if _PY_SKIP_SIGNATURE_RE.search(args_text):
        return True
    if not _PY_ALGORITHMS_RE.search(args_text):
        return True
    return bool(_NONE_ALG_RE.search(args_text))


def _js_call_is_unsafe(args: Node, source_bytes: bytes) -> bool:
    arguments = [child for child in args.named_children if child.type not in _COMMENT_TYPES]
    args_text = _strip_comments(args, source_bytes)
    if _NONE_ALG_RE.search(args_text):
        return True
    options = arguments[2] if len(arguments) > 2 else None
    if options is None:
        return True
    if options.type == "object":
        return not _JS_ALGORITHMS_RE.search(_strip_comments(options, source_bytes))
    # A variable holding the options, or a callback: only a callback proves nothing is pinned.
    return options.type in {"arrow_function", "function_expression", "function"}


def _unsafe_verifications(root: Node, source_bytes: bytes, language: str) -> list[Node]:
    is_python = language == "python"
    call_type = "call" if is_python else "call_expression"
    call_re = _PY_VERIFY_CALL_RE if is_python else _JS_VERIFY_CALL_RE
    hits: list[Node] = []
    for node in _walk(root):
        if node.type != call_type:
            continue
        func = node.child_by_field_name("function")
        args = node.child_by_field_name("arguments")
        if func is None or args is None:
            continue
        callee = re.sub(r"\s+", "", _node_text(func, source_bytes))
        if not call_re.search(callee):
            continue
        if is_python:
            unsafe = _python_call_is_unsafe(_strip_comments(args, source_bytes))
        else:
            unsafe = _js_call_is_unsafe(args, source_bytes)
        if unsafe:
            hits.append(node)
    return hits


class JwtNoneAlgRule(BaseRule):
    """Detects JWT verification without algorithm pinning or that accepts ``alg=none``."""

    rule_id: ClassVar[str] = "jwt_none_alg"
    title: ClassVar[str] = "JWT Verified Without Algorithm Pinning (alg=none)"
    default_severity: ClassVar[Severity] = Severity.HIGH
    cwe_id: ClassVar[str] = "CWE-347"
    description: ClassVar[str] = (
        "Detects JWT verification calls that omit an explicit algorithms allowlist, list "
        "'none' as an accepted algorithm, or turn signature verification off."
    )
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        """Return True if a JWT verify call lacks pinning or accepts alg=none."""
        if not self.supports_language(context.language):
            return False
        root, source_bytes = _parse_snippet(context.source_snippet, context.language)
        return bool(_unsafe_verifications(root, source_bytes, context.language))

    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM semantic verification prompt for a jwt_none_alg candidate."""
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
            "1. Verify whether the token is verified without an explicit algorithms allowlist, "
            "with 'none' accepted, or with signature verification disabled, so an attacker can "
            "forge a token (alg=none, or an HS256/RS256 key-confusion downgrade).\n"
            "2. Eliminate false positives if the algorithms are pinned elsewhere (for example in "
            "a shared options constant passed in), if the decode is only used to read claims of "
            "an already verified token, or if verification is intentionally delegated.\n"
            "3. Respond strictly matching the Finding JSON schema (rule_id, title, severity, "
            "confidence 0.0-1.0, file_path, start_line, end_line, explanation, remediation, "
            "cwe_id) if vulnerable, or return no finding if safe."
        )
