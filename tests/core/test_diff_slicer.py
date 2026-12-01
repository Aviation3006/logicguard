from pathlib import Path

import pytest

from logicguard.core.diff_slicer import parse_unified_diff, slice_diff


def test_parse_unified_diff_omitted_count_and_no_newline_marker() -> None:
    diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old = 1\n"
        "+new = 2\n"
        "\\ No newline at end of file\n"
    )
    files = parse_unified_diff(diff)
    assert len(files) == 1
    assert files[0].hunks[0].new_start == 1
    assert files[0].hunks[0].new_count == 1
    assert files[0].hunks[0].changed_lines == [1]


def test_parse_unified_diff_deleted_binary_and_quoted_paths() -> None:
    diff = (
        "diff --git a/gone.py b/gone.py\n"
        "deleted file mode 100644\n"
        "--- a/gone.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-def gone(): pass\n"
        'diff --git "a/my app/auth.py" "b/my app/auth.py"\n'
        '--- "a/my app/auth.py"\n'
        '+++ "b/my app/auth.py"\n'
        "@@ -1,2 +1,3 @@\n"
        " def login():\n"
        "+    verify()\n"
        "     return True\n"
        "diff --git a/logo.png b/logo.png\n"
        "Binary files a/logo.png and b/logo.png differ\n"
    )
    files = parse_unified_diff(diff)
    assert files[0].is_deleted is True
    assert files[1].file_path == "my app/auth.py"
    assert files[1].hunks[0].changed_lines == [2]
    assert files[2].hunks == []


def test_slice_diff_ignores_context_only_neighbor_and_merges_hunks() -> None:
    src = (
        "def func_a(x):\n"
        "    a = x + 1\n"
        "    b = a + 2\n"
        "    return b\n\n"
        "def func_b(y):\n"
        "    return y * 2\n"
    )
    diff = (
        "diff --git a/calc.py b/calc.py\n"
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def func_a(x):\n"
        "+    a = x + 1\n"
        "@@ -3,5 +3,5 @@\n"
        "     b = a + 2\n"
        "+    return b\n"
        " \n"
        " def func_b(y):\n"
        "     return y * 2\n"
    )
    contexts = slice_diff(diff, file_sources={"calc.py": src})
    assert [c.function_name for c in contexts] == ["func_a"]
    assert contexts[0].ast_signals["changed_lines"] == [2, 4]
    assert "@@ -1,2 +1,2 @@" in contexts[0].diff_hunk
    assert "@@ -3,5 +3,5 @@" in contexts[0].diff_hunk


def test_slice_diff_pure_deletion_hunk_still_captures_enclosing_function() -> None:
    src = "def delete_user(user, uid):\n    db.delete(uid)\n"
    diff = (
        "diff --git a/users.py b/users.py\n"
        "--- a/users.py\n"
        "+++ b/users.py\n"
        "@@ -1,3 +1,2 @@\n"
        " def delete_user(user, uid):\n"
        "-    require_admin(user)\n"
        "     db.delete(uid)\n"
        "diff --git a/admin.py b/admin.py\n"
        "--- a/admin.py\n"
        "+++ b/admin.py\n"
        "@@ -2,2 +2,0 @@\n"
        "-    require_admin(user)\n"
        "-    audit()\n"
    )
    contexts = slice_diff(
        diff,
        file_sources={
            "users.py": src,
            "admin.py": "def wipe(user):\n    db.wipe()\n",
        },
    )
    assert [c.function_name for c in contexts] == ["delete_user", "wipe"]


def test_slice_diff_reads_repo_root_and_blocks_traversal(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text("def run():\n    return ok()\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# docs\n", encoding="utf-8")
    diff = (
        "diff --git a/svc.py b/svc.py\n"
        "--- a/svc.py\n"
        "+++ b/svc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def run():\n"
        "+    return ok()\n"
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "+# docs\n"
        "diff --git a/../../secret.py b/../../secret.py\n"
        "--- a/../../secret.py\n"
        "+++ b/../../secret.py\n"
        "@@ -1 +1 @@\n"
        "+def leak(): pass\n"
    )
    contexts = slice_diff(diff, repo_root=tmp_path)
    assert [c.file_path for c in contexts] == ["svc.py"]


def test_parse_unified_diff_standalone_rename_new_crlf_and_octal_quotes() -> None:
    assert parse_unified_diff("") == []
    assert parse_unified_diff("   \n\n") == []

    standalone = (
        "--- a/first.py\t2026-01-01 00:00:00 +0000\r\n"
        "+++ b/first.py\t2026-01-01 00:00:00 +0000\r\n"
        "@@ -1,3 +1,2 @@ def keep():\r\n"
        " def keep():\r\n"
        "--- old sql comment\r\n"
        "+    return 1\r\n"
        "--- /dev/null\r\n"
        '+++ "b/caf\\303\\251.py"\r\n'
        "@@ -0,0 +1,2 @@\r\n"
        "+def greet():\r\n"
        "+    return 'hi'\r\n"
        "diff --git a/old_mod.py b/new_mod.py\r\n"
        "similarity index 90%\r\n"
        "rename from old_mod.py\r\n"
        "rename to new_mod.py\r\n"
        "--- a/old_mod.py\r\n"
        "+++ b/new_mod.py\r\n"
        "@@ -1 +1 @@\r\n"
        "-x = 1\r\n"
        "+x = 2\r\n"
    )
    files = parse_unified_diff(standalone)
    assert len(files) == 3

    assert files[0].file_path == "first.py"
    assert files[0].old_path is None
    assert files[0].hunks[0].changed_lines == [2]

    assert files[1].file_path == "café.py"
    assert files[1].is_new is True
    assert files[1].old_path is None
    assert files[1].hunks[0].changed_lines == [1, 2]

    assert files[2].file_path == "new_mod.py"
    assert files[2].old_path == "old_mod.py"
    assert files[2].hunks[0].changed_lines == [1]

    zero_start = (
        "diff --git a/emptied.py b/emptied.py\n"
        "--- a/emptied.py\n"
        "+++ b/emptied.py\n"
        "@@ -1 +0,0 @@\n"
        "-x = 1\n"
    )
    emptied_files = parse_unified_diff(zero_start)
    assert emptied_files[0].hunks[0].new_start == 0
    assert emptied_files[0].hunks[0].changed_lines == [1]


def test_slice_diff_precedence_cwd_default_dedupe_and_absolute_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("def leak(): pass\n", encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def disk_only():\n    return 0\n",
        encoding="utf-8",
    )

    diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,5 +1,6 @@\n"
        " def outer(x):\n"
        "+    a = x + 1\n"
        "+    def inner(y):\n"
        "+        return y + a\n"
        "     return inner(1)\n"
        f"diff --git a/{outside} b/{outside}\n"
        f"--- a/{outside}\n"
        f"+++ b/{outside}\n"
        "@@ -1 +1 @@\n"
        "+def leak(): pass\n"
    )
    mem_src = (
        "def outer(x):\n"
        "    a = x + 1\n"
        "    def inner(y):\n"
        "        return y + a\n"
        "    return inner(1)\n"
    )
    contexts = slice_diff(diff, repo_root=repo, file_sources={"app.py": mem_src})
    assert [c.function_name for c in contexts] == ["outer", "inner"]
    assert contexts[0].ast_signals["changed_lines"] == [2, 3, 4]
    assert contexts[0].diff_hunk.count("@@ -1,5 +1,6 @@") == 1
    assert contexts[1].ast_signals["changed_lines"] == [3, 4]

    # When file_sources is provided and repo_root is None, missing files are not read from CWD.
    monkeypatch.chdir(repo)
    missing_diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def disk_only():\n"
        "+    return 0\n"
    )
    assert slice_diff(missing_diff, file_sources={}) == []

    # When both repo_root and file_sources are None, defaults to Path.cwd().
    cwd_contexts = slice_diff(missing_diff)
    assert [c.function_name for c in cwd_contexts] == ["disk_only"]
    assert cwd_contexts[0].ast_signals["changed_lines"] == [2]


def test_slice_diff_typescript_route_and_empty_context_line() -> None:
    ts_src = (
        'app.post("/pay", requireAuth, async (req, res) => {\n\n    return charge(req.body);\n});\n'
    )
    ts_diff = (
        "diff --git a/routes.ts b/routes.ts\n"
        "--- a/routes.ts\n"
        "+++ b/routes.ts\n"
        "@@ -1,4 +1,4 @@\n"
        ' app.post("/pay", requireAuth, async (req, res) => {\n'
        "\n"
        "+    return charge(req.body);\n"
        " });\n"
    )
    contexts = slice_diff(ts_diff, file_sources={"routes.ts": ts_src})
    assert len(contexts) == 1
    assert contexts[0].language == "typescript"
    assert contexts[0].function_name == "POST /pay"
    assert contexts[0].ast_signals["routes"] == [{"method": "POST", "path": "/pay"}]
    assert contexts[0].ast_signals["changed_lines"] == [3]


def test_slice_diff_ignores_embedded_nul_path(tmp_path: Path) -> None:
    (tmp_path / "ok.py").write_text("def safe():\n    return 1\n", encoding="utf-8")
    diff = (
        'diff --git "a/bad\\000.py" "b/bad\\000.py"\n'
        '--- "a/bad\\000.py"\n'
        '+++ "b/bad\\000.py"\n'
        "@@ -1 +1 @@\n"
        "+def evil(): pass\n"
        "diff --git a/ok.py b/ok.py\n"
        "--- a/ok.py\n"
        "+++ b/ok.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def safe():\n"
        "+    return 1\n"
    )
    contexts = slice_diff(diff, repo_root=tmp_path)
    assert [c.file_path for c in contexts] == ["ok.py"]
    assert [c.function_name for c in contexts] == ["safe"]


def test_slice_diff_standalone_hunkless_deletion_does_not_leak_to_next_file() -> None:
    diff = (
        "--- a/gone.py\n"
        "+++ /dev/null\n"
        "--- a/kept.py\n"
        "+++ kept.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def keep():\n"
        "+    return verify()\n"
    )
    parsed = parse_unified_diff(diff)
    assert [(f.file_path, f.is_deleted) for f in parsed] == [
        ("gone.py", True),
        ("kept.py", False),
    ]

    contexts = slice_diff(
        diff,
        file_sources={"kept.py": "def keep():\n    return verify()\n"},
    )
    assert len(contexts) == 1
    assert contexts[0].file_path == "kept.py"
    assert contexts[0].function_name == "keep"
    assert contexts[0].ast_signals["changed_lines"] == [2]
