"""Rule detecting user-supplied file names joined onto a base directory without containment."""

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

# Path building calls: os.path.join / posixpath.join, pathlib's joinpath, Node's path.join/resolve.
_JOIN_CALL_RE = re.compile(
    r"(?:^|\.)(?:join|joinpath|resolve)$|^(?:os\.path|posixpath|ntpath|path)\.(?:join|resolve)$"
)

# Values an attacker controls: upload file names and request parameters.
_USER_PATH_RE = re.compile(
    r"\.(?:filename|originalname|original_filename|originalFilename)\b"
    r"|\b(?:request|req)\.(?:args|form|files|values|json|params|query|body|file|files|path_params)\b"
    r"|\bfile_?name\b",
    re.IGNORECASE,
)

# Sanitizers that drop directory parts, and checks that keep the result inside the base dir.
_SANITIZER_RE = re.compile(
    r"\b(?:secure_filename|basename|sanitize_filename|sanitizeFilename)\s*\("
)
_CONTAINMENT_RE = re.compile(
    r"\.(?:is_relative_to|relative_to)\s*\(|\bcommonpath\s*\(|\.startswith\s*\(|\.startsWith\s*\("
    r"|\bpath\.relative\s*\(",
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


def _user_path_joins(root: Node, source_bytes: bytes, language: str) -> list[Node]:
    call_type = "call" if language == "python" else "call_expression"
    hits: list[Node] = []
    for node in _walk(root):
        if node.type == call_type:
            func = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            if func is None or args is None:
                continue
            callee = re.sub(r"\s+", "", _node_text(func, source_bytes))
            args_text = _node_text(args, source_bytes)
            if _JOIN_CALL_RE.search(callee) and _USER_PATH_RE.search(args_text):
                hits.append(node)
        elif language == "python" and node.type == "binary_operator":
            # pathlib: UPLOAD_DIR / file.filename
            op = node.child_by_field_name("operator")
            right = node.child_by_field_name("right")
            if (
                op is not None
                and _node_text(op, source_bytes) == "/"
                and right is not None
                and _USER_PATH_RE.search(_node_text(right, source_bytes))
            ):
                hits.append(node)
    return hits


class PathTraversalUploadRule(BaseRule):
    """Detects upload/download paths built from user file names without containment checks."""

    rule_id: ClassVar[str] = "path_traversal_upload"
    title: ClassVar[str] = "Path Traversal via User-Supplied File Name"
    default_severity: ClassVar[Severity] = Severity.HIGH
    cwe_id: ClassVar[str] = "CWE-22"
    description: ClassVar[str] = (
        "Detects file upload/download handlers that join a user-supplied file name onto a base "
        "directory without stripping directory parts or checking the result stays inside it."
    )
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        """Return True if a user file name reaches a path join with no sanitizer or containment."""
        if not self.supports_language(context.language):
            return False
        root, source_bytes = _parse_snippet(context.source_snippet, context.language)
        if not _user_path_joins(root, source_bytes, context.language):
            return False
        code = _code_text(root, source_bytes)
        return not (_SANITIZER_RE.search(code) or _CONTAINMENT_RE.search(code))

    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM semantic verification prompt for a path_traversal_upload candidate."""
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
            "1. Verify whether a client-controlled file name or path parameter is joined onto a "
            "base directory and then read, written, served or deleted, so that `../` segments or "
            "an absolute path can escape the directory.\n"
            "2. Eliminate false positives if the name is reduced to its base name "
            "(secure_filename, basename), replaced by a server-generated name, or the resolved "
            "path is checked to stay inside the base directory (is_relative_to, commonpath, "
            "realpath + startswith, path.relative).\n"
            "3. Respond strictly matching the Finding JSON schema (rule_id, title, severity, "
            "confidence 0.0-1.0, file_path, start_line, end_line, explanation, remediation, "
            "cwe_id) if vulnerable, or return no finding if safe."
        )
