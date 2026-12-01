"""Stage 1 unified git diff parser and AST-scoped context slicer."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from logicguard.core.ast_parser import ParsedSymbol, detect_language, parse_source
from logicguard.core.models import RuleContext

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

_ESCAPE_BYTES: dict[str, int] = {
    "a": 0x07,
    "b": 0x08,
    "f": 0x0C,
    "n": 0x0A,
    "r": 0x0D,
    "t": 0x09,
    "v": 0x0B,
    "\\": ord("\\"),
    '"': ord('"'),
}


class DiffHunk(BaseModel):
    """Single unified diff hunk with 1-based new-file changed line numbers."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    raw_text: str
    changed_lines: list[int] = Field(default_factory=list)


class FileDiff(BaseModel):
    """Parsed unified diff metadata and hunks for a single file."""

    file_path: str
    old_path: str | None = None
    is_new: bool = False
    is_deleted: bool = False
    hunks: list[DiffHunk] = Field(default_factory=list)


@dataclass
class _FileDiffBuilder:
    file_path: str = ""
    old_candidate: str | None = None
    is_new: bool = False
    is_deleted: bool = False
    has_git_header: bool = False
    hunks: list[DiffHunk] = field(default_factory=list)

    def build(self) -> FileDiff | None:
        resolved_path = self.file_path or (self.old_candidate or "")
        if not resolved_path:
            return None
        old_path = (
            self.old_candidate
            if self.old_candidate is not None and self.old_candidate != resolved_path
            else None
        )
        return FileDiff(
            file_path=resolved_path,
            old_path=old_path,
            is_new=self.is_new,
            is_deleted=self.is_deleted,
            hunks=self.hunks,
        )


def _unquote_git_path(raw: str) -> str:
    """Decode a git C-quoted path literal into a UTF-8 string."""
    if len(raw) < 2 or not (raw.startswith('"') and raw.endswith('"')):
        return raw

    inner = raw[1:-1]
    buf = bytearray()
    idx = 0
    while idx < len(inner):
        ch = inner[idx]
        if ch != "\\":
            buf.extend(ch.encode("utf-8"))
            idx += 1
            continue
        if idx + 1 >= len(inner):
            buf.append(ord("\\"))
            idx += 1
            continue
        nxt = inner[idx + 1]
        if nxt in _ESCAPE_BYTES:
            buf.append(_ESCAPE_BYTES[nxt])
            idx += 2
        elif nxt in "01234567":
            oct_digits = nxt
            for offset in (2, 3):
                if idx + offset < len(inner) and inner[idx + offset] in "01234567":
                    oct_digits += inner[idx + offset]
                else:
                    break
            buf.append(int(oct_digits, 8) & 0xFF)
            idx += 1 + len(oct_digits)
        else:
            buf.extend(nxt.encode("utf-8"))
            idx += 2

    return buf.decode("utf-8", errors="replace")


def _read_diff_token(text: str, pos: int) -> tuple[str, int]:
    """Read one possibly C-quoted token starting at or after `pos`."""
    while pos < len(text) and text[pos] == " ":
        pos += 1
    if pos >= len(text):
        return "", pos

    if text[pos] == '"':
        end = pos + 1
        while end < len(text):
            if text[end] == "\\" and end + 1 < len(text):
                end += 2
            elif text[end] == '"':
                end += 1
                break
            else:
                end += 1
        return _unquote_git_path(text[pos:end]), end

    end = text.find(" ", pos)
    if end == -1:
        return text[pos:], len(text)
    return text[pos:end], end


def _parse_diff_git_paths(rest: str) -> tuple[str, str]:
    """Extract `(old_path, new_path)` from the remainder of a `diff --git ` line."""
    if '"' not in rest:
        parts = rest.split(" ")
        if len(parts) == 2:
            return parts[0].removeprefix("a/"), parts[1].removeprefix("b/")
        # Unquoted paths containing spaces: try symmetric `a/<p> b/<p>` split first.
        if len(rest) >= 5 and len(rest) % 2 == 1:
            mid = len(rest) // 2
            left_cand = rest[:mid]
            right_cand = rest[mid + 1 :]
            if (
                rest[mid] == " "
                and left_cand.startswith("a/")
                and right_cand.startswith("b/")
                and left_cand[2:] == right_cand[2:]
            ):
                return left_cand.removeprefix("a/"), right_cand.removeprefix("b/")
        marker = rest.find(" b/")
        if marker != -1 and rest.startswith("a/"):
            return rest[:marker].removeprefix("a/"), rest[marker + 1 :].removeprefix("b/")

    if not rest.startswith('"') and ' "' in rest:
        boundary = rest.find(' "')
        left_raw = rest[:boundary]
        right_raw, _ = _read_diff_token(rest, boundary + 1)
        return left_raw.removeprefix("a/"), right_raw.removeprefix("b/")

    left_raw, next_pos = _read_diff_token(rest, 0)
    if next_pos < len(rest) and rest[next_pos:].lstrip(" ").startswith('"'):
        right_raw, _ = _read_diff_token(rest, next_pos)
    else:
        right_raw = rest[next_pos:].lstrip(" ")
    return left_raw.removeprefix("a/"), right_raw.removeprefix("b/")


def _parse_header_path(rest: str, *, strip_prefix: str | None = None) -> str | None:
    """Parse a path from `---`, `+++`, `rename from/to`, or `copy from/to` lines."""
    if rest.startswith('"'):
        raw_path, _ = _read_diff_token(rest, 0)
    else:
        raw_path = rest.split("\t", 1)[0]

    if raw_path == "/dev/null":
        return None
    if strip_prefix is not None:
        return raw_path.removeprefix(strip_prefix)
    return raw_path


def _split_diff_lines(diff_text: str) -> list[str]:
    if not diff_text:
        return []
    raw_lines = diff_text.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()
    return [line.removesuffix("\r") for line in raw_lines]


def _apply_header_line(current_file: _FileDiffBuilder, line: str) -> None:
    """Update `_FileDiffBuilder` metadata from a pre-hunk diff header line."""
    if line.startswith("--- "):
        parsed_old = _parse_header_path(line[4:], strip_prefix="a/")
        if parsed_old is None:
            current_file.is_new = True
            current_file.old_candidate = None
        else:
            current_file.old_candidate = parsed_old
        return
    if line.startswith("+++ "):
        parsed_new = _parse_header_path(line[4:], strip_prefix="b/")
        if parsed_new is None:
            current_file.is_deleted = True
        else:
            current_file.file_path = parsed_new
        return
    if line.startswith("new file mode "):
        current_file.is_new = True
        return
    if line.startswith("deleted file mode "):
        current_file.is_deleted = True
        return
    for prefix in ("rename from ", "copy from "):
        if line.startswith(prefix):
            current_file.old_candidate = _parse_header_path(line[len(prefix) :])
            return
    for prefix in ("rename to ", "copy to "):
        if line.startswith(prefix):
            parsed_dst = _parse_header_path(line[len(prefix) :])
            if parsed_dst is not None:
                current_file.file_path = parsed_dst
            return
    if line.startswith("Binary files "):
        if line.startswith("Binary files /dev/null and "):
            current_file.is_new = True
        elif line.endswith(" and /dev/null differ"):
            current_file.is_deleted = True


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse unified `git diff` (or standalone `---`/`+++`) output into `FileDiff` models."""
    lines = _split_diff_lines(diff_text)
    if not lines:
        return []

    results: list[FileDiff] = []
    current_file: _FileDiffBuilder | None = None
    hunk_header: tuple[int, int, int, int] | None = None
    hunk_lines: list[str] = []
    hunk_added_lines: list[int] = []
    hunk_new_line = 0

    def flush_hunk() -> None:
        nonlocal hunk_header, hunk_lines, hunk_added_lines, hunk_new_line
        if current_file is not None and hunk_header is not None:
            old_start, old_count, new_start, new_count = hunk_header
            changed = list(hunk_added_lines) if hunk_added_lines else [max(1, new_start)]
            current_file.hunks.append(
                DiffHunk(
                    old_start=old_start,
                    old_count=old_count,
                    new_start=new_start,
                    new_count=new_count,
                    raw_text="\n".join(hunk_lines),
                    changed_lines=changed,
                )
            )
        hunk_header = None
        hunk_lines = []
        hunk_added_lines = []
        hunk_new_line = 0

    def flush_file() -> None:
        nonlocal current_file
        flush_hunk()
        if current_file is not None:
            built = current_file.build()
            if built is not None:
                results.append(built)
            current_file = None

    for idx, line in enumerate(lines):
        if line.startswith("diff --git "):
            flush_file()
            old_p, new_p = _parse_diff_git_paths(line[len("diff --git ") :])
            current_file = _FileDiffBuilder(
                file_path=new_p,
                old_candidate=old_p,
                has_git_header=True,
            )
            continue

        has_following_plus = idx + 1 < len(lines) and lines[idx + 1].startswith("+++ ")
        if current_file is None:
            if line.startswith("--- ") and has_following_plus:
                current_file = _FileDiffBuilder(has_git_header=False)
            else:
                continue
        elif (
            not current_file.has_git_header
            and (hunk_header is not None or current_file.file_path or current_file.is_deleted)
            and line.startswith("--- ")
            and has_following_plus
        ):
            flush_file()
            current_file = _FileDiffBuilder(has_git_header=False)

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match is not None:
            flush_hunk()
            old_start = int(hunk_match.group(1))
            old_count = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            new_start = int(hunk_match.group(3))
            new_count = int(hunk_match.group(4)) if hunk_match.group(4) is not None else 1
            hunk_header = (old_start, old_count, new_start, new_count)
            hunk_lines = [line]
            hunk_added_lines = []
            hunk_new_line = new_start
            continue

        if hunk_header is None:
            _apply_header_line(current_file, line)
            continue

        if line.startswith("\\"):
            hunk_lines.append(line)
        elif line.startswith("+"):
            hunk_lines.append(line)
            hunk_added_lines.append(hunk_new_line)
            hunk_new_line += 1
        elif line.startswith("-"):
            hunk_lines.append(line)
        elif line.startswith(" ") or line == "":
            hunk_lines.append(line)
            hunk_new_line += 1
        else:
            flush_hunk()

    flush_file()
    return results


def _resolve_source(
    file_path: str,
    *,
    repo_root: Path | None,
    file_sources: Mapping[str, str] | None,
) -> str | None:
    """Resolve file contents from `file_sources` or safely under `repo_root`."""
    if "\x00" in file_path:
        return None
    if file_sources is not None and file_path in file_sources:
        return file_sources[file_path]
    if repo_root is None:
        return None

    try:
        resolved_root = repo_root.resolve()
        candidate = (repo_root / file_path).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_relative_to(resolved_root):
        return None
    try:
        if not candidate.is_file():
            return None
        return candidate.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return None


def _match_symbols_to_hunks(
    symbols: list[ParsedSymbol],
    hunks: list[DiffHunk],
) -> list[RuleContext]:
    """Attach overlapping hunks and changed line numbers to each enclosing symbol."""
    contexts: list[RuleContext] = []
    for sym in symbols:
        overlapping_hunks: list[DiffHunk] = []
        sym_changed_lines: list[int] = []
        for hunk in hunks:
            hits = [ln for ln in hunk.changed_lines if sym.start_line <= ln <= sym.end_line]
            if hits:
                overlapping_hunks.append(hunk)
                sym_changed_lines.extend(hits)
        if not overlapping_hunks:
            continue
        joined_hunk = "\n".join(hunk.raw_text for hunk in overlapping_hunks)
        ctx = sym.to_rule_context(diff_hunk=joined_hunk)
        ctx.ast_signals["changed_lines"] = list(dict.fromkeys(sym_changed_lines))
        contexts.append(ctx)
    return contexts


def slice_diff(
    diff_text: str,
    *,
    repo_root: Path | None = None,
    file_sources: Mapping[str, str] | None = None,
) -> list[RuleContext]:
    """Slice a unified diff into deduplicated AST-scoped `RuleContext` objects."""
    effective_root = Path.cwd() if repo_root is None and file_sources is None else repo_root
    contexts: list[RuleContext] = []

    for file_diff in parse_unified_diff(diff_text):
        if file_diff.is_deleted or not file_diff.hunks:
            continue
        language = detect_language(file_diff.file_path)
        if language is None:
            continue
        source = _resolve_source(
            file_diff.file_path,
            repo_root=effective_root,
            file_sources=file_sources,
        )
        if source is None:
            continue
        symbols = parse_source(source, language, file_path=file_diff.file_path)
        if not symbols:
            continue
        contexts.extend(_match_symbols_to_hunks(symbols, file_diff.hunks))

    return contexts
