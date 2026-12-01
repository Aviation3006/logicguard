from pathlib import Path

import pytest

from logicguard.core.ast_parser import (
    SUPPORTED_EXTENSIONS,
    detect_language,
    extract_rule_contexts,
    parse_file,
    parse_source,
)


def test_detect_language_maps_extensions_and_unknown() -> None:
    assert SUPPORTED_EXTENSIONS[".pyi"] == "python"
    assert SUPPORTED_EXTENSIONS[".mjs"] == "javascript"
    assert SUPPORTED_EXTENSIONS[".cjs"] == "javascript"
    assert SUPPORTED_EXTENSIONS[".mts"] == "typescript"
    assert SUPPORTED_EXTENSIONS[".cts"] == "typescript"
    assert detect_language("api/views.py") == "python"
    assert detect_language("WEB/Index.JSX") == "javascript"
    assert detect_language("routes.ts") == "typescript"
    assert detect_language("App.tsx") == "tsx"
    assert detect_language("README.md") is None


def test_parse_python_decorated_route_no_duplicate_and_full_span() -> None:
    source = (
        '@app.get("/users/{user_id}")\n'
        "@require_auth\n"
        "async def get_user(user_id: int, db=Depends(get_db)):\n"
        "    return await db.fetch_one(user_id)\n\n"
        "class UserService:\n"
        "    def delete_user(self, uid: str) -> None:\n"
        "        audit_log(uid)\n"
    )
    symbols = parse_source(source, "python", "api.py")
    assert [s.function_name for s in symbols] == ["get_user", "UserService.delete_user"]
    route_sym, method_sym = symbols
    assert route_sym.kind == "route_handler"
    assert route_sym.is_async is True
    assert route_sym.start_line == 1
    assert route_sym.end_line == 4
    assert route_sym.decorators == ['app.get("/users/{user_id}")', "require_auth"]
    assert route_sym.routes == [{"method": "GET", "path": "/users/{user_id}"}]
    assert route_sym.calls == ["db.fetch_one"]
    assert route_sym.parameters == ["user_id", "db"]
    assert method_sym.kind == "method"
    assert method_sym.calls == ["audit_log"]


def test_parse_python_flask_route_methods() -> None:
    source = (
        '@bp.route("/orders", methods=["GET", "POST"])\ndef orders():\n    return list_orders()\n'
    )
    symbols = parse_source(source, "python", "orders.py")
    assert len(symbols) == 1
    assert symbols[0].routes == [
        {"method": "GET", "path": "/orders"},
        {"method": "POST", "path": "/orders"},
    ]


def test_parse_python_multibyte_utf8_preserves_exact_snippet() -> None:
    source = "# 🚀 café security check\ndef check(x):\n    return verify(x)\n"
    symbols = parse_source(source, "python", "utf8.py")
    assert len(symbols) == 1
    assert symbols[0].source_snippet == "def check(x):\n    return verify(x)"
    assert symbols[0].start_line == 2


def test_parse_python_scopes_calls_to_own_body_and_deduplicates() -> None:
    source = (
        "def outer(items):\n"
        "    validate(items)\n"
        "    def inner(x):\n"
        "        inner_only(x)\n"
        "    validate(items)\n"
        "    return save(items)\n"
    )
    symbols = parse_source(source, "python", "scoped.py")
    assert [s.function_name for s in symbols] == ["outer", "inner"]
    assert symbols[0].calls == ["validate", "save"]
    assert symbols[1].calls == ["inner_only"]


def test_parse_javascript_express_inline_route() -> None:
    source = (
        'app.post("/transfer", requireAuth, async (req, res) => {\n'
        "    return ledger.move(req.body);\n"
        "});\n"
        "const helper = (id) => db.find(id);\n"
    )
    symbols = parse_source(source, "javascript", "server.js")
    assert len(symbols) == 2
    route_sym, helper_sym = symbols
    assert route_sym.kind == "route_handler"
    assert route_sym.is_async is True
    assert route_sym.routes == [{"method": "POST", "path": "/transfer"}]
    assert "requireAuth" in route_sym.decorators
    assert route_sym.calls == ["ledger.move"]
    assert helper_sym.function_name == "helper"
    assert helper_sym.kind == "arrow_function"
    assert helper_sym.calls == ["db.find"]


def test_parse_typescript_decorated_controller_and_nextjs_route() -> None:
    source = (
        '@Controller("/admin")\n'
        "class AdminController {\n"
        '  @Post("ban")\n'
        "  async banUser(id: string) {\n"
        "    return users.ban(id);\n"
        "  }\n"
        "}\n"
        "export async function GET(req: Request) {\n"
        "  return fetchUser(req);\n"
        "}\n"
    )
    symbols = parse_source(source, "typescript", "admin.ts")
    assert [s.function_name for s in symbols] == ["AdminController.banUser", "GET"]
    assert symbols[0].routes == [{"method": "POST", "path": "ban"}]
    assert symbols[0].decorators == ['Post("ban")']
    assert symbols[0].calls == ["users.ban"]
    assert symbols[1].kind == "route_handler"
    assert symbols[1].routes == [{"method": "GET", "path": ""}]


def test_parse_tsx_jsx_syntax_and_to_rule_context(tmp_path: Path) -> None:
    tsx_file = tmp_path / "Panel.tsx"
    tsx_file.write_text(
        "export function Panel({ user }: Props) {\n"
        "  trackView(user.id);\n"
        "  return <Dashboard user={user} />;\n"
        "}\n",
        encoding="utf-8",
    )
    symbols = parse_file(tsx_file)
    assert len(symbols) == 1
    assert symbols[0].calls == ["trackView"]
    contexts = extract_rule_contexts(
        tsx_file.read_text(encoding="utf-8"),
        "tsx",
        str(tsx_file),
        diff_hunk="@@ -1 +1 @@\n+trackView(user.id);",
    )
    assert len(contexts) == 1
    assert contexts[0].diff_hunk == "@@ -1 +1 @@\n+trackView(user.id);"
    assert set(contexts[0].ast_signals) == {
        "start_line",
        "end_line",
        "kind",
        "decorators",
        "routes",
        "calls",
        "parameters",
        "is_async",
    }
    assert contexts[0].ast_signals["start_line"] == 1
    assert contexts[0].ast_signals["calls"] == ["trackView"]
    with pytest.raises(ValueError):
        parse_source("def x(): pass", "ruby")


def test_parse_file_handles_missing_and_unsupported_extensions(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.py"
    with pytest.raises(FileNotFoundError):
        parse_file(missing)

    readme = tmp_path / "README.md"
    readme.write_text("# LogicGuard\n", encoding="utf-8")
    assert parse_file(readme) == []


def test_parse_javascript_variants_and_empty_source() -> None:
    assert parse_source("", "python") == []
    source = (
        "const inc = x => addOne(x);\n"
        "const runner = async function runTask(a, b = 1) { return execTask(a, b); };\n"
        "export default function* streamItems(limit) { yield fetchChunk(limit); }\n"
    )
    symbols = parse_source(source, "javascript", "variants.js")
    assert [(s.function_name, s.kind, s.is_async) for s in symbols] == [
        ("inc", "arrow_function", False),
        ("runner", "function", True),
        ("streamItems", "function", False),
    ]
    assert symbols[0].parameters == ["x"]
    assert symbols[0].calls == ["addOne"]
    assert symbols[1].parameters == ["a", "b"]
    assert symbols[1].calls == ["execTask"]
    assert symbols[2].parameters == ["limit"]
    assert symbols[2].calls == ["fetchChunk"]


def test_parse_typescript_multiple_decorators_and_nested_isolation() -> None:
    source = (
        "export class ItemController {\n"
        '  @Get("/items")\n'
        "  @UseGuards(AuthGuard)\n"
        "  // fetch items\n"
        "  getItems(opt?: string, ...rest: number[]) {\n"
        "    const inner = () => hiddenCall();\n"
        "    return service?.load(opt, rest);\n"
        "  }\n"
        "}\n"
    )
    symbols = parse_source(source, "typescript", "items.ts")
    assert [s.function_name for s in symbols] == ["ItemController.getItems", "inner"]
    method_sym, inner_sym = symbols
    assert method_sym.kind == "route_handler"
    assert method_sym.start_line == 2
    assert method_sym.end_line == 8
    assert method_sym.decorators == ['Get("/items")', "UseGuards(AuthGuard)"]
    assert method_sym.routes == [{"method": "GET", "path": "/items"}]
    assert method_sym.parameters == ["opt", "rest"]
    assert method_sym.calls == ["service?.load"]
    assert inner_sym.kind == "arrow_function"
    assert inner_sym.calls == ["hiddenCall"]


@pytest.mark.parametrize("language", ["javascript", "typescript"])
def test_parse_js_ts_chained_route_calls(language: str) -> None:
    source = (
        "app\n"
        "  .get('/a', authA, (req, res) => {\n"
        "    doA();\n"
        "  })\n"
        "  .post('/b', authB, (req, res) => {\n"
        "    doB();\n"
        "  });\n"
    )
    file_name = "chained.ts" if language == "typescript" else "chained.js"
    symbols = parse_source(source, language, file_name)
    assert [s.function_name for s in symbols] == ["GET /a", "POST /b"]

    get_sym, post_sym = symbols
    assert get_sym.kind == "route_handler"
    assert get_sym.routes == [{"method": "GET", "path": "/a"}]
    assert get_sym.decorators == ["authA"]
    assert get_sym.calls == ["doA"]

    assert post_sym.kind == "route_handler"
    assert post_sym.routes == [{"method": "POST", "path": "/b"}]
    assert post_sym.decorators == ["authB"]
    assert post_sym.calls == ["doB"]
