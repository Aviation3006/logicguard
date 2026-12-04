"""Rule detecting check-then-act TOCTOU race conditions outside locks or transactions."""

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

_STATE_FIELD_RE = re.compile(
    r"(?:\b|\.)(?:"
    r"balance|credits?|funds?|stock|inventory|qty|quantity|seats?|quota|limit|"
    r"remaining|available|redeemed|used|claimed|exists|is_file|status|count|nonce"
    r")\b",
    re.IGNORECASE,
)

_STATE_READ_CALL_RE = re.compile(
    r"(?:^|\.)(?:"
    r"get|get_by_id|scalar|scalars|query|findUnique|findFirst|findById|findByPk|"
    r"findOne|getWallet|exists|existsSync|is_file|fetch_one|fetchone"
    r")$",
    re.IGNORECASE,
)

_MUTATION_CALL_RE = re.compile(
    r"(?:^|\.)(?:"
    r"save|commit|update|updateMany|updateOne|findOneAndUpdate|create|insert|upsert|"
    r"delete|remove|destroy|debit|credit|charge|refund|withdraw|deposit|write|writeFile|"
    r"writeFileSync|set|put|execute"
    r")$",
    re.IGNORECASE,
)

_SYNC_CALL_RE = re.compile(
    r"(?:\.\$?transaction|\.runExclusive|\.withLock|\.acquire|\.lock)$",
    re.IGNORECASE,
)

_SYNC_WITH_RE = re.compile(
    r"(?:lock|mutex|rlock|semaphore|begin(?:_nested)?|transaction|atomic)",
    re.IGNORECASE,
)

_ATOMIC_CALL_RE = re.compile(
    r"(?:^|\.)(?:with_for_update|compare_and_swap|decrby|incrby|setnx)$",
    re.IGNORECASE,
)
_ATOMIC_UPDATEMANY_PRED_RE = re.compile(
    r"\b(?:gte|gt|lte|lt|decrement|increment)\b",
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


def _strip_comments_only(start_byte: int, end_byte: int, root: Node, source_bytes: bytes) -> str:
    comment_spans: list[tuple[int, int]] = []
    stack: list[Node] = [root]
    while stack:
        current = stack.pop()
        if current.end_byte <= start_byte or current.start_byte >= end_byte:
            continue
        if current.type in {"comment", "line_comment", "block_comment"}:
            comment_spans.append(
                (max(start_byte, current.start_byte), min(end_byte, current.end_byte))
            )
            continue
        stack.extend(reversed(current.children))

    if not comment_spans:
        return source_bytes[start_byte:end_byte].decode("utf-8", errors="replace")

    comment_spans.sort()
    chunks: list[bytes] = []
    cursor = start_byte
    for s, e in comment_spans:
        if s > cursor:
            chunks.append(source_bytes[cursor:s])
        chunks.append(b" ")
        cursor = max(cursor, e)
    if cursor < end_byte:
        chunks.append(source_bytes[cursor:end_byte])
    return b"".join(chunks).decode("utf-8", errors="replace")


def _collect_read_vars(root: Node, source_bytes: bytes, language: str) -> set[str]:
    read_vars: set[str] = set()
    assign_type = "assignment" if language == "python" else "variable_declarator"
    call_type = "call" if language == "python" else "call_expression"
    for node in _walk_nodes(root):
        if node.type != assign_type:
            continue
        target = node.child_by_field_name("left" if language == "python" else "name")
        value = node.child_by_field_name("right" if language == "python" else "value")
        if target is None or value is None or target.type != "identifier":
            continue
        for sub in _walk_nodes(value):
            if sub.type == call_type:
                func_node = sub.child_by_field_name("function")
                if func_node is not None and _STATE_READ_CALL_RE.search(
                    _node_text(func_node, source_bytes)
                ):
                    read_vars.add(_node_text(target, source_bytes))
                    break
    return read_vars


def _is_atomic_mutation_call(node: Node, source_bytes: bytes, language: str) -> bool:
    func_node = node.child_by_field_name("function")
    if func_node is None:
        return False
    callee = re.sub(r"\s+", "", _node_text(func_node, source_bytes))
    if _ATOMIC_CALL_RE.search(callee):
        return True
    full_text = _strip_comments_and_strings(node, source_bytes)
    if callee.endswith("updateMany") and _ATOMIC_UPDATEMANY_PRED_RE.search(full_text):
        return True
    if language == "python" and (
        ".where(" in full_text
        and ".values(" in full_text
        and any(op in full_text for op in (">=", "<=", ">", "<"))
    ):
        return True
    raw_call = _node_text(node, source_bytes)
    return bool(re.search(r"\bFOR\s+UPDATE\b", raw_call, re.IGNORECASE))


def _has_row_lock_in_sync(root: Node, source_bytes: bytes, sync_ids: set[int]) -> bool:
    for node in _walk_nodes(root):
        if node.id not in sync_ids:
            continue
        raw = _node_text(node, source_bytes)
        if re.search(r"(?:\.with_for_update\s*\(|\bFOR\s+UPDATE\b)", raw, re.IGNORECASE):
            return True
    return False


def _is_state_check(
    if_node: Node, source_bytes: bytes, read_vars: set[str]
) -> tuple[Node, set[str]] | None:
    cond_node = if_node.child_by_field_name("condition")
    if cond_node is None:
        return None
    cond_text = _strip_comments_and_strings(cond_node, source_bytes)
    if not _STATE_FIELD_RE.search(cond_text):
        return None
    has_member = "." in cond_text
    matched_vars = {v for v in read_vars if re.search(rf"\b{re.escape(v)}\b", cond_text)}
    if not (has_member or matched_vars):
        return None

    # Ignore post-update affected-row checks like `if (updated.count === 0)` on atomic calls.
    if re.search(r"\b(?:updated|res|result)\.count\b", cond_text):
        return None

    targets = set(matched_vars)
    for ident in re.findall(r"\b([A-Za-z_]\w*)\.", cond_text):
        if ident not in {"req", "request", "body", "params", "query", "self"}:
            targets.add(ident)
    return cond_node, targets


def _find_mutations(root: Node, source_bytes: bytes, language: str) -> list[Node]:
    mutations: list[Node] = []
    call_type = "call" if language == "python" else "call_expression"
    aug_type = "augmented_assignment" if language == "python" else "augmented_assignment_expression"
    assign_type = "assignment" if language == "python" else "assignment_expression"
    member_types = (
        {"attribute", "subscript"}
        if language == "python"
        else {"member_expression", "subscript_expression"}
    )

    for node in _walk_nodes(root):
        if node.type == aug_type:
            mutations.append(node)
        elif node.type == assign_type:
            left = node.child_by_field_name("left")
            if left is not None and left.type in member_types:
                mutations.append(node)
        elif node.type == call_type:
            func_node = node.child_by_field_name("function")
            if func_node is None:
                continue
            callee = re.sub(r"\s+", "", _node_text(func_node, source_bytes))
            if _is_atomic_mutation_call(node, source_bytes, language):
                continue
            if _MUTATION_CALL_RE.search(callee):
                mutations.append(node)
    return mutations


def _sync_ancestors(node: Node, source_bytes: bytes, language: str) -> list[int]:
    ancestors: list[int] = []
    current = node.parent
    while current is not None:
        if language == "python" and current.type == "with_statement":
            body = current.child_by_field_name("body")
            header_end = body.start_byte if body is not None else current.end_byte
            header_text = _strip_comments_only(
                current.start_byte, header_end, current, source_bytes
            )
            if _SYNC_WITH_RE.search(header_text):
                ancestors.append(current.id)
        elif language != "python" and current.type == "call_expression":
            func_node = current.child_by_field_name("function")
            if func_node is not None:
                callee = re.sub(r"\s+", "", _node_text(func_node, source_bytes))
                if _SYNC_CALL_RE.search(callee):
                    ancestors.append(current.id)
        current = current.parent
    return ancestors


def _has_enclosing_sync(
    check_node: Node, mutation_node: Node, source_bytes: bytes, language: str
) -> bool:
    check_syncs = set(_sync_ancestors(check_node, source_bytes, language))
    if not check_syncs:
        return False
    mutation_syncs = set(_sync_ancestors(mutation_node, source_bytes, language))
    return bool(check_syncs & mutation_syncs)


def _mutation_touches_targets(mut_node: Node, targets: set[str], source_bytes: bytes) -> bool:
    if not targets:
        return True
    mut_text = _strip_comments_and_strings(mut_node, source_bytes)
    return any(re.search(rf"\b{re.escape(t)}\b", mut_text) for t in targets)


class RaceToctouRule(BaseRule):
    """Detects check-then-act state mutations executed outside a lock or transaction."""

    rule_id: ClassVar[str] = "race_toctou"
    title: ClassVar[str] = "Time-of-Check to Time-of-Use (TOCTOU) Race Condition"
    default_severity: ClassVar[Severity] = Severity.HIGH
    cwe_id: ClassVar[str] = "CWE-367"
    description: ClassVar[str] = (
        "Detects read-check-modify patterns on balances, inventory, quotas, or shared state "
        "executed without locks, transactions, or atomic updates."
    )
    languages: ClassVar[tuple[str, ...]] = ("python", "javascript", "typescript", "tsx")

    def ast_match(self, context: RuleContext) -> bool:
        """Return True if a check-then-act mutation occurs outside an enclosing lock or tx."""
        if not self.supports_language(context.language):
            return False

        root, source_bytes = _parse_snippet(context.source_snippet, context.language)
        read_vars = _collect_read_vars(root, source_bytes, context.language)
        mutations = _find_mutations(root, source_bytes, context.language)
        if not mutations:
            return False

        for node in _walk_nodes(root):
            if node.type not in {"if_statement", "elif_clause"}:
                continue
            check_info = _is_state_check(node, source_bytes, read_vars)
            if check_info is None:
                continue
            cond_node, check_targets = check_info
            check_syncs = set(_sync_ancestors(node, source_bytes, context.language))
            for mut in mutations:
                if mut.start_byte <= cond_node.end_byte:
                    continue
                if _has_enclosing_sync(node, mut, source_bytes, context.language):
                    continue
                if check_syncs and not _mutation_touches_targets(mut, check_targets, source_bytes):
                    # Check is locked/in-tx; ignore unrelated post-lock calls like audit.create().
                    continue
                return True
        return False

    def build_prompt(self, context: RuleContext) -> str:
        """Build the LLM semantic verification prompt for a race_toctou candidate."""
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
            "1. Verify whether concurrent requests can interleave between reading/checking the "
            "balance, stock, quota, or status and mutating it without an enclosing lock, "
            "row-level lock, transaction, or atomic conditional update.\n"
            "2. Eliminate false positives if concurrency is enforced by unique constraints, "
            "serializable/pessimistic locking, or atomic conditional predicates.\n"
            "3. Respond strictly matching the Finding JSON schema (rule_id, title, severity, "
            "confidence 0.0-1.0, file_path, start_line, end_line, explanation, remediation, "
            "cwe_id) if vulnerable, or return no finding if safe."
        )
