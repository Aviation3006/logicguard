"""Stage 1 Tree-sitter AST parser for Python, JavaScript, TypeScript, and TSX."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Literal

import tree_sitter_javascript as tsjavascript
import tree_sitter_python as tspython
import tree_sitter_typescript as tstypescript
from pydantic import BaseModel, Field
from tree_sitter import Language, Node, Parser

from logicguard.core.models import RuleContext

SymbolKind = Literal["function", "method", "arrow_function", "route_handler"]

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
}

_PYTHON_ROUTE_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "delete", "patch", "options", "head", "websocket"}
)
_PYTHON_MULTI_ROUTE_METHODS: frozenset[str] = frozenset({"route", "api_route"})
_JS_ROUTE_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "delete", "patch", "options", "head", "all"}
)
_NEXTJS_HTTP_METHODS: frozenset[str] = frozenset(
    {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"}
)

_PYTHON_STOP_TYPES: frozenset[str] = frozenset(
    {"function_definition", "class_definition", "lambda"}
)
_JS_STOP_TYPES: frozenset[str] = frozenset(
    {
        "function_declaration",
        "generator_function_declaration",
        "function_expression",
        "generator_function",
        "arrow_function",
        "method_definition",
        "class_declaration",
        "class",
    }
)
_JS_CALLBACK_TYPES: frozenset[str] = frozenset(
    {"arrow_function", "function_expression", "generator_function"}
)


class ParsedSymbol(BaseModel):
    """AST-extracted symbol metadata for a function, method, or route handler."""

    file_path: str
    language: str
    function_name: str
    kind: SymbolKind
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    source_snippet: str
    decorators: list[str] = Field(default_factory=list)
    routes: list[dict[str, str]] = Field(default_factory=list)
    calls: list[str] = Field(default_factory=list)
    parameters: list[str] = Field(default_factory=list)
    is_async: bool = False

    def to_rule_context(self, diff_hunk: str = "") -> RuleContext:
        """Convert this symbol into a `RuleContext` for Stage 2 rule evaluation."""
        return RuleContext(
            file_path=self.file_path,
            language=self.language,
            function_name=self.function_name,
            source_snippet=self.source_snippet,
            diff_hunk=diff_hunk,
            ast_signals={
                "start_line": self.start_line,
                "end_line": self.end_line,
                "kind": self.kind,
                "decorators": list(self.decorators),
                "routes": [dict(route) for route in self.routes],
                "calls": list(self.calls),
                "parameters": list(self.parameters),
                "is_async": self.is_async,
            },
        )


def detect_language(file_path: str | Path) -> str | None:
    """Map a file extension to its supported parser language, or `None`."""
    return SUPPORTED_EXTENSIONS.get(Path(file_path).suffix.lower())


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


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _line_span(start_node: Node, end_node: Node | None = None) -> tuple[int, int]:
    end = end_node if end_node is not None else start_node
    return start_node.start_point.row + 1, end.end_point.row + 1


def _is_async_node(node: Node) -> bool:
    return any(child.type == "async" for child in node.children)


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def _strip_decorator_prefix(dec_node: Node, source_bytes: bytes) -> str:
    return _node_text(dec_node, source_bytes).lstrip("@").strip()


def _unquote_string_node(node: Node, source_bytes: bytes) -> str | None:
    if node.type == "string":
        if any(c.type == "interpolation" for c in node.children):
            return None
        parts = [
            _node_text(c, source_bytes)
            for c in node.children
            if c.type in {"string_content", "string_fragment"}
        ]
        if parts:
            return "".join(parts)
        if any(c.type in {"string_start", '"', "'"} for c in node.children):
            return ""
        return None
    if node.type == "template_string":
        if any(c.type == "template_substitution" for c in node.children):
            return None
        parts = [_node_text(c, source_bytes) for c in node.children if c.type == "string_fragment"]
        return "".join(parts)
    return None


def _is_pure_callee_chain(node: Node) -> bool:
    if node.type in {"identifier", "property_identifier", "this", "super"}:
        return True
    if node.type == "attribute":
        obj = node.child_by_field_name("object")
        attr = node.child_by_field_name("attribute")
        return obj is not None and attr is not None and _is_pure_callee_chain(obj)
    if node.type == "member_expression":
        obj = node.child_by_field_name("object")
        prop = node.child_by_field_name("property")
        return obj is not None and prop is not None and _is_pure_callee_chain(obj)
    return False


def _callable_name(func_node: Node | None, source_bytes: bytes) -> str | None:
    if func_node is None or not _is_pure_callee_chain(func_node):
        return None
    return re.sub(r"\s+", "", _node_text(func_node, source_bytes))


def _extract_calls(
    body_node: Node | None,
    source_bytes: bytes,
    *,
    call_type: str,
    stop_types: frozenset[str],
) -> list[str]:
    if body_node is None or body_node.type in stop_types:
        return []
    calls: list[str] = []
    stack: list[Node] = [body_node]
    while stack:
        current = stack.pop()
        if current is not body_node and current.type in stop_types:
            continue
        if current.type == call_type:
            callee = _callable_name(current.child_by_field_name("function"), source_bytes)
            if callee:
                calls.append(callee)
        stack.extend(reversed(current.children))
    return _dedupe_preserve_order(calls)


def _qualify_name(name: str, class_name: str | None) -> str:
    return f"{class_name}.{name}" if class_name else name


# --- Python extraction -----------------------------------------------------


def _extract_python_param_names(node: Node, source_bytes: bytes) -> list[str]:
    if node.type == "identifier":
        return [_node_text(node, source_bytes)]
    if node.type in {"default_parameter", "typed_default_parameter"}:
        name_node = node.child_by_field_name("name")
        return _extract_python_param_names(name_node, source_bytes) if name_node else []
    if node.type == "typed_parameter":
        for child in node.named_children:
            if child.type != "type":
                return _extract_python_param_names(child, source_bytes)
        return []
    if node.type in {"list_splat_pattern", "dictionary_splat_pattern"}:
        for child in node.named_children:
            if child.type == "identifier":
                return [_node_text(child, source_bytes)]
        return []
    if node.type in {"tuple_pattern", "list_pattern"}:
        names: list[str] = []
        for child in node.named_children:
            names.extend(_extract_python_param_names(child, source_bytes))
        return names
    return []


def _extract_python_parameters(func_node: Node, source_bytes: bytes) -> list[str]:
    params_node = func_node.child_by_field_name("parameters")
    if params_node is None:
        return []
    names: list[str] = []
    for child in params_node.named_children:
        names.extend(_extract_python_param_names(child, source_bytes))
    return names


def _extract_python_route_path(arg_list: Node, source_bytes: bytes) -> str:
    checked_positional = False
    for arg in arg_list.named_children:
        if arg.type == "keyword_argument":
            kw_name = arg.child_by_field_name("name")
            kw_val = arg.child_by_field_name("value")
            if (
                kw_name is not None
                and kw_val is not None
                and _node_text(kw_name, source_bytes) in {"path", "rule"}
            ):
                unquoted = _unquote_string_node(kw_val, source_bytes)
                if unquoted is not None:
                    return unquoted
        elif not checked_positional:
            checked_positional = True
            unquoted = _unquote_string_node(arg, source_bytes)
            if unquoted is not None:
                return unquoted
    return ""


def _extract_python_route_methods(arg_list: Node, source_bytes: bytes) -> list[str]:
    for arg in arg_list.named_children:
        if arg.type != "keyword_argument":
            continue
        kw_name = arg.child_by_field_name("name")
        kw_val = arg.child_by_field_name("value")
        if kw_name is None or kw_val is None or _node_text(kw_name, source_bytes) != "methods":
            continue
        if kw_val.type in {"list", "tuple", "set"}:
            methods: list[str] = []
            for item in kw_val.named_children:
                text = _unquote_string_node(item, source_bytes)
                if text:
                    methods.append(text.upper())
            return methods or ["GET"]
        single = _unquote_string_node(kw_val, source_bytes)
        if single:
            return [single.upper()]
    return ["GET"]


def _parse_python_route_decorator(dec_node: Node, source_bytes: bytes) -> list[dict[str, str]]:
    call_node = next((c for c in dec_node.named_children if c.type == "call"), None)
    if call_node is None:
        return []
    func_node = call_node.child_by_field_name("function")
    if func_node is None or func_node.type != "attribute":
        return []
    attr_node = func_node.child_by_field_name("attribute")
    arg_list = call_node.child_by_field_name("arguments")
    if attr_node is None or arg_list is None:
        return []

    verb = _node_text(attr_node, source_bytes).lower()
    if verb in _PYTHON_ROUTE_METHODS:
        path = _extract_python_route_path(arg_list, source_bytes)
        return [{"method": verb.upper(), "path": path}]
    if verb in _PYTHON_MULTI_ROUTE_METHODS:
        path = _extract_python_route_path(arg_list, source_bytes)
        return [
            {"method": method, "path": path}
            for method in _extract_python_route_methods(arg_list, source_bytes)
        ]
    return []


def _build_python_symbol(
    span_node: Node,
    func_node: Node,
    decorator_nodes: list[Node],
    source_bytes: bytes,
    file_path: str,
    class_name: str | None,
) -> ParsedSymbol | None:
    name_node = func_node.child_by_field_name("name")
    if name_node is None or name_node.is_missing:
        return None
    raw_name = _node_text(name_node, source_bytes)
    if not raw_name:
        return None

    decorators = [_strip_decorator_prefix(d, source_bytes) for d in decorator_nodes]
    routes: list[dict[str, str]] = []
    for dec_node in decorator_nodes:
        routes.extend(_parse_python_route_decorator(dec_node, source_bytes))

    kind: SymbolKind
    if routes:
        kind = "route_handler"
    elif class_name is not None:
        kind = "method"
    else:
        kind = "function"

    start_line, end_line = _line_span(span_node)
    body_node = func_node.child_by_field_name("body")
    return ParsedSymbol(
        file_path=file_path,
        language="python",
        function_name=_qualify_name(raw_name, class_name),
        kind=kind,
        start_line=start_line,
        end_line=end_line,
        source_snippet=_node_text(span_node, source_bytes),
        decorators=decorators,
        routes=routes,
        calls=_extract_calls(
            body_node, source_bytes, call_type="call", stop_types=_PYTHON_STOP_TYPES
        ),
        parameters=_extract_python_parameters(func_node, source_bytes),
        is_async=_is_async_node(func_node),
    )


def _walk_python(
    node: Node,
    source_bytes: bytes,
    file_path: str,
    class_name: str | None,
    out: list[ParsedSymbol],
) -> None:
    for child in node.children:
        if child.type == "decorated_definition":
            decorator_nodes = [c for c in child.children if c.type == "decorator"]
            inner = child.child_by_field_name("definition")
            if inner is not None:
                _handle_python_definition(
                    child, inner, decorator_nodes, source_bytes, file_path, class_name, out
                )
        elif child.type in {"function_definition", "class_definition"}:
            _handle_python_definition(child, child, [], source_bytes, file_path, class_name, out)
        else:
            _walk_python(child, source_bytes, file_path, class_name, out)


def _handle_python_definition(
    span_node: Node,
    def_node: Node,
    decorator_nodes: list[Node],
    source_bytes: bytes,
    file_path: str,
    class_name: str | None,
    out: list[ParsedSymbol],
) -> None:
    if def_node.type == "function_definition":
        sym = _build_python_symbol(
            span_node, def_node, decorator_nodes, source_bytes, file_path, class_name
        )
        if sym is not None:
            out.append(sym)
        body = def_node.child_by_field_name("body")
        if body is not None:
            _walk_python(body, source_bytes, file_path, None, out)
    elif def_node.type == "class_definition":
        cls_name_node = def_node.child_by_field_name("name")
        next_cls = _node_text(cls_name_node, source_bytes) if cls_name_node is not None else None
        body = def_node.child_by_field_name("body")
        if body is not None:
            _walk_python(body, source_bytes, file_path, next_cls, out)


# --- JavaScript / TypeScript / TSX extraction ------------------------------


def _extract_js_pattern_names(node: Node | None, source_bytes: bytes) -> list[str]:
    if node is None:
        return []
    if node.type in {"identifier", "shorthand_property_identifier_pattern"}:
        return [_node_text(node, source_bytes)]
    if node.type in {"required_parameter", "optional_parameter"}:
        return _extract_js_pattern_names(node.child_by_field_name("pattern"), source_bytes)
    if node.type in {"assignment_pattern", "object_assignment_pattern"}:
        return _extract_js_pattern_names(node.child_by_field_name("left"), source_bytes)
    if node.type == "pair_pattern":
        return _extract_js_pattern_names(node.child_by_field_name("value"), source_bytes)
    if node.type == "rest_pattern":
        for child in node.named_children:
            return _extract_js_pattern_names(child, source_bytes)
        return []
    if node.type in {"object_pattern", "array_pattern"}:
        names: list[str] = []
        for child in node.named_children:
            names.extend(_extract_js_pattern_names(child, source_bytes))
        return names
    return []


def _extract_js_parameters(func_node: Node, source_bytes: bytes) -> list[str]:
    single_param = func_node.child_by_field_name("parameter")
    if single_param is not None:
        return _extract_js_pattern_names(single_param, source_bytes)
    params_node = func_node.child_by_field_name("parameters")
    if params_node is None:
        return []
    names: list[str] = []
    for child in params_node.named_children:
        names.extend(_extract_js_pattern_names(child, source_bytes))
    return names


def _collect_js_decorators(node: Node) -> tuple[list[Node], Node]:
    preceding: list[Node] = []
    sib = node.prev_named_sibling
    while sib is not None and sib.type in {"decorator", "comment"}:
        if sib.type == "decorator":
            preceding.append(sib)
        sib = sib.prev_named_sibling
    preceding.reverse()
    child_decorators = [c for c in node.children if c.type == "decorator"]
    all_decorators = [*preceding, *child_decorators]
    span_start = preceding[0] if preceding else node
    return all_decorators, span_start


def _parse_ts_route_decorator(dec_node: Node, source_bytes: bytes) -> list[dict[str, str]]:
    call_node = next((c for c in dec_node.named_children if c.type == "call_expression"), None)
    if call_node is None:
        return []
    func_node = call_node.child_by_field_name("function")
    if func_node is None:
        return []
    if func_node.type == "identifier":
        verb = _node_text(func_node, source_bytes).lower()
    elif func_node.type == "member_expression":
        prop = func_node.child_by_field_name("property")
        if prop is None:
            return []
        verb = _node_text(prop, source_bytes).lower()
    else:
        return []

    if verb not in _JS_ROUTE_METHODS:
        return []

    args_node = call_node.child_by_field_name("arguments")
    path = ""
    if args_node is not None and args_node.named_children:
        unquoted = _unquote_string_node(args_node.named_children[0], source_bytes)
        if unquoted is not None:
            path = unquoted
    return [{"method": verb.upper(), "path": path}]


def _is_exported_js_declaration(node: Node) -> bool:
    parent = node.parent
    if parent is None:
        return False
    if parent.type == "export_statement":
        return True
    if parent.type == "variable_declarator" and parent.parent is not None:
        decl = parent.parent
        return decl.parent is not None and decl.parent.type == "export_statement"
    return False


def _build_js_symbol(
    span_start_node: Node,
    span_end_node: Node,
    func_node: Node,
    raw_name: str,
    base_kind: SymbolKind,
    decorator_nodes: list[Node],
    source_bytes: bytes,
    language: str,
    file_path: str,
    class_name: str | None,
) -> ParsedSymbol | None:
    if not raw_name:
        return None
    decorators = [_strip_decorator_prefix(d, source_bytes) for d in decorator_nodes]
    routes: list[dict[str, str]] = []
    for dec_node in decorator_nodes:
        routes.extend(_parse_ts_route_decorator(dec_node, source_bytes))

    if not routes and raw_name in _NEXTJS_HTTP_METHODS and _is_exported_js_declaration(func_node):
        routes = [{"method": raw_name, "path": ""}]

    kind: SymbolKind = "route_handler" if routes else base_kind
    start_line, end_line = _line_span(span_start_node, span_end_node)
    snippet = source_bytes[span_start_node.start_byte : span_end_node.end_byte].decode(
        "utf-8", errors="replace"
    )
    body_node = func_node.child_by_field_name("body")
    return ParsedSymbol(
        file_path=file_path,
        language=language,
        function_name=_qualify_name(raw_name, class_name),
        kind=kind,
        start_line=start_line,
        end_line=end_line,
        source_snippet=snippet,
        decorators=decorators,
        routes=routes,
        calls=_extract_calls(
            body_node, source_bytes, call_type="call_expression", stop_types=_JS_STOP_TYPES
        ),
        parameters=_extract_js_parameters(func_node, source_bytes),
        is_async=_is_async_node(func_node),
    )


def _extract_js_route_call(
    call_node: Node,
    source_bytes: bytes,
    language: str,
    file_path: str,
) -> tuple[ParsedSymbol, Node | None] | None:
    func_node = call_node.child_by_field_name("function")
    if func_node is None or func_node.type != "member_expression":
        return None
    prop_node = func_node.child_by_field_name("property")
    if prop_node is None:
        return None
    verb = _node_text(prop_node, source_bytes).lower()
    if verb not in _JS_ROUTE_METHODS:
        return None

    args_node = call_node.child_by_field_name("arguments")
    if args_node is None:
        return None
    args = args_node.named_children
    if len(args) < 2:
        return None

    path = _unquote_string_node(args[0], source_bytes)
    if path is None:
        return None

    callback_idx: int | None = None
    for idx in range(len(args) - 1, 0, -1):
        if args[idx].type in _JS_CALLBACK_TYPES:
            callback_idx = idx
            break
    if callback_idx is None:
        return None

    callback_node = args[callback_idx]
    middleware = [
        _node_text(arg, source_bytes)
        for idx, arg in enumerate(args[1:], start=1)
        if idx != callback_idx
    ]
    callback_name_node = callback_node.child_by_field_name("name")
    if callback_name_node is not None and not callback_name_node.is_missing:
        func_name = _node_text(callback_name_node, source_bytes)
    else:
        func_name = f"{verb.upper()} {path}"

    start_line, end_line = _line_span(call_node)
    body_node = callback_node.child_by_field_name("body")
    sym = ParsedSymbol(
        file_path=file_path,
        language=language,
        function_name=func_name,
        kind="route_handler",
        start_line=start_line,
        end_line=end_line,
        source_snippet=_node_text(call_node, source_bytes),
        decorators=middleware,
        routes=[{"method": verb.upper(), "path": path}],
        calls=_extract_calls(
            body_node, source_bytes, call_type="call_expression", stop_types=_JS_STOP_TYPES
        ),
        parameters=_extract_js_parameters(callback_node, source_bytes),
        is_async=_is_async_node(callback_node),
    )
    return sym, body_node


def _extract_js_named_callable(
    node: Node,
    base_kind: SymbolKind,
    source_bytes: bytes,
    language: str,
    file_path: str,
    class_name: str | None,
    out: list[ParsedSymbol],
) -> None:
    name_node = node.child_by_field_name("name")
    raw_name = (
        _node_text(name_node, source_bytes)
        if name_node is not None and not name_node.is_missing
        else ""
    )
    decorator_nodes, span_start = _collect_js_decorators(node)
    sym = _build_js_symbol(
        span_start,
        node,
        node,
        raw_name,
        base_kind,
        decorator_nodes,
        source_bytes,
        language,
        file_path,
        class_name,
    )
    if sym is not None:
        out.append(sym)
    body = node.child_by_field_name("body")
    if body is not None:
        _walk_js(body, source_bytes, language, file_path, None, out)


def _walk_js(
    node: Node,
    source_bytes: bytes,
    language: str,
    file_path: str,
    class_name: str | None,
    out: list[ParsedSymbol],
) -> None:
    for child in node.children:
        if child.type == "call_expression":
            route_match = _extract_js_route_call(child, source_bytes, language, file_path)
            if route_match is not None:
                route_sym, callback_body = route_match
                func_node = child.child_by_field_name("function")
                if func_node is not None:
                    _walk_js(func_node, source_bytes, language, file_path, None, out)
                out.append(route_sym)
                if callback_body is not None:
                    _walk_js(callback_body, source_bytes, language, file_path, None, out)
                continue
            _walk_js(child, source_bytes, language, file_path, class_name, out)
        elif child.type in {"function_declaration", "generator_function_declaration"}:
            _extract_js_named_callable(
                child, "function", source_bytes, language, file_path, None, out
            )
        elif child.type == "method_definition":
            _extract_js_named_callable(
                child, "method", source_bytes, language, file_path, class_name, out
            )
        elif child.type == "variable_declarator":
            name_node = child.child_by_field_name("name")
            value_node = child.child_by_field_name("value")
            if (
                name_node is not None
                and name_node.type == "identifier"
                and value_node is not None
                and value_node.type in _JS_CALLBACK_TYPES
            ):
                base_kind: SymbolKind = (
                    "arrow_function" if value_node.type == "arrow_function" else "function"
                )
                var_sym = _build_js_symbol(
                    child,
                    child,
                    value_node,
                    _node_text(name_node, source_bytes),
                    base_kind,
                    [],
                    source_bytes,
                    language,
                    file_path,
                    None,
                )
                if var_sym is not None:
                    out.append(var_sym)
                body = value_node.child_by_field_name("body")
                if body is not None:
                    _walk_js(body, source_bytes, language, file_path, None, out)
            else:
                _walk_js(child, source_bytes, language, file_path, class_name, out)
        elif child.type in {"class_declaration", "class"}:
            cls_name_node = child.child_by_field_name("name")
            next_cls = (
                _node_text(cls_name_node, source_bytes)
                if cls_name_node is not None and not cls_name_node.is_missing
                else None
            )
            body = child.child_by_field_name("body")
            if body is not None:
                _walk_js(body, source_bytes, language, file_path, next_cls, out)
        else:
            _walk_js(child, source_bytes, language, file_path, class_name, out)


# --- Public parsing API ----------------------------------------------------


def parse_source(source: str, language: str, file_path: str = "<memory>") -> list[ParsedSymbol]:
    """Parse source code into a list of `ParsedSymbol` objects."""
    ts_language = _get_language(language)
    parser = Parser(ts_language)
    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    symbols: list[ParsedSymbol] = []
    if language == "python":
        _walk_python(tree.root_node, source_bytes, file_path, None, symbols)
    else:
        _walk_js(tree.root_node, source_bytes, language, file_path, None, symbols)
    return symbols


def parse_file(file_path: str | Path) -> list[ParsedSymbol]:
    """Parse a file on disk if supported; raise `FileNotFoundError` if missing."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    language = detect_language(path)
    if language is None:
        return []
    source = path.read_text(encoding="utf-8", errors="replace")
    return parse_source(source, language, file_path=str(path))


def extract_rule_contexts(
    source: str,
    language: str,
    file_path: str = "<memory>",
    diff_hunk: str = "",
) -> list[RuleContext]:
    """Parse source and convert all extracted symbols into `RuleContext` objects."""
    return [
        symbol.to_rule_context(diff_hunk=diff_hunk)
        for symbol in parse_source(source, language, file_path=file_path)
    ]
