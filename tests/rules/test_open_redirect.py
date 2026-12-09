from logicguard.core.ast_parser import extract_rule_contexts
from logicguard.core.models import Severity
from logicguard.rules.base import BaseRule, discover_rules


def _rule() -> BaseRule:
    rule = discover_rules("logicguard.rules").get("open_redirect")
    assert rule is not None
    return rule


def test_open_redirect_auto_registered_and_metadata() -> None:
    rule = _rule()
    assert rule.rule_id == "open_redirect"
    assert rule.title
    assert rule.default_severity == Severity.MEDIUM
    assert rule.cwe_id == "CWE-601"
    assert rule.languages == ("python", "javascript", "typescript", "tsx")
    assert rule.supports_language("rust") is False


def test_open_redirect_python_true_positives() -> None:
    rule = _rule()
    src = (
        '@app.route("/login", methods=["POST"])\n'
        "def login():\n"
        "    login_user(user)\n"
        '    return redirect(request.args.get("next"))\n\n'
        '@app.get("/after")\n'
        "def after():\n"
        '    target = request.args["redirect_url"]\n'
        "    return redirect(target)\n\n"
        "def django_view(request):\n"
        '    return HttpResponseRedirect(request.GET.get("next"))\n\n'
        '@router.get("/sso/callback")\n'
        "async def sso_callback(request: Request):\n"
        '    return RedirectResponse(request.query_params["returnTo"])\n'
    )
    contexts = extract_rule_contexts(src, "python", "app/auth.py")
    assert len(contexts) == 4
    assert [rule.ast_match(c) for c in contexts] == [True, True, True, True]


def test_open_redirect_python_false_positives() -> None:
    rule = _rule()
    src = (
        "def django_safe(request):\n"
        '    nxt = request.GET.get("next")\n'
        "    if not url_has_allowed_host_and_scheme(nxt, allowed_hosts={request.get_host()}):\n"
        '        nxt = "/"\n'
        "    return HttpResponseRedirect(nxt)\n\n"
        "def relative_only():\n"
        '    nxt = request.args.get("next", "/")\n'
        '    if not nxt.startswith("/") or nxt.startswith("//"):\n'
        '        nxt = "/"\n'
        "    return redirect(nxt)\n\n"
        "def fixed_target():\n"
        '    return redirect(url_for("index"))\n\n'
        "def unrelated_param():\n"
        '    page = request.args.get("page")\n'
        '    return redirect(url_for("list", page=page))\n'
    )
    contexts = extract_rule_contexts(src, "python", "app/auth.py")
    assert len(contexts) == 4
    assert [rule.ast_match(c) for c in contexts] == [False, False, False, False]


def test_open_redirect_comment_is_not_validation() -> None:
    rule = _rule()
    src = (
        "def login():\n"
        "    # TODO: url_has_allowed_host_and_scheme(...)\n"
        '    return redirect(request.args.get("next"))\n'
    )
    (context,) = extract_rule_contexts(src, "python", "app/auth.py")
    assert rule.ast_match(context) is True


def test_open_redirect_javascript_true_and_false_positives() -> None:
    rule = _rule()
    src = (
        "function afterLogin(req, res) {\n"
        "  res.redirect(req.query.returnTo);\n"
        "}\n"
        "function afterLogout(req, res) {\n"
        "  const next = req.query.next;\n"
        "  res.redirect(302, next);\n"
        "}\n"
        "function afterLoginSafe(req, res) {\n"
        "  const next = req.query.next;\n"
        "  if (!next.startsWith('/') || next.startsWith('//')) return res.redirect('/');\n"
        "  res.redirect(next);\n"
        "}\n"
        "function allowlisted(req, res) {\n"
        "  const target = new URL(req.query.url);\n"
        "  if (!ALLOWED_HOSTS.has(target.host)) return res.redirect('/');\n"
        "  res.redirect(target.href);\n"
        "}\n"
    )
    contexts = extract_rule_contexts(src, "javascript", "server.js")
    matched = {c.function_name: rule.ast_match(c) for c in contexts}
    assert matched["afterLogin"] is True
    assert matched["afterLogout"] is True
    assert matched["afterLoginSafe"] is False
    assert matched["allowlisted"] is False


def test_open_redirect_typescript_next_route() -> None:
    rule = _rule()
    src = (
        "export async function GET(request: NextRequest): Promise<NextResponse> {\n"
        "  const dest = request.nextUrl.searchParams.get('callback') ?? '/';\n"
        "  return NextResponse.redirect(dest);\n"
        "}\n"
    )
    (context,) = extract_rule_contexts(src, "typescript", "app/api/cb/route.ts")
    assert rule.ast_match(context) is True


def test_open_redirect_prompt_mentions_rule_and_snippet() -> None:
    rule = _rule()
    (context,) = extract_rule_contexts(
        'def login():\n    return redirect(request.args.get("next"))\n', "python", "a.py"
    )
    prompt = rule.build_prompt(context)
    assert "open_redirect" in prompt and "CWE-601" in prompt
    assert 'redirect(request.args.get("next"))' in prompt
