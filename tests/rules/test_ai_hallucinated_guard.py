from logicguard.core.ast_parser import extract_rule_contexts
from logicguard.core.models import RuleContext, Severity
from logicguard.rules.base import discover_rules


def test_ai_hallucinated_guard_auto_registered_and_all_five_rules_present() -> None:
    registry = discover_rules("logicguard.rules")
    expected_ids = {
        "auth_bypass",
        "silent_except",
        "idor_ownership",
        "race_toctou",
        "ai_hallucinated_guard",
        "path_traversal_upload",
        "open_redirect",
    }
    assert {r.rule_id for r in registry.all()} == expected_ids
    rule = registry.get("ai_hallucinated_guard")
    assert rule is not None
    assert rule.rule_id == "ai_hallucinated_guard"
    assert rule.title
    assert rule.default_severity == Severity.HIGH
    assert rule.cwe_id == "CWE-863"
    assert rule.languages == ("python", "javascript", "typescript", "tsx")
    assert rule.supports_language("cpp") is False


def test_ai_hallucinated_guard_python_fastapi_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("ai_hallucinated_guard")
    assert rule is not None

    src = (
        '@app.post("/admin/wipe")\n'
        "async def wipe_inverted(\n"
        "    current_user: User = Depends(get_current_user), db=Depends(get_db)\n"
        "):\n"
        "    if current_user.is_admin:\n"
        '        raise HTTPException(status_code=403, detail="Forbidden")\n'
        "    return await db.wipe_all()\n\n"
        '@app.post("/admin/settings")\n'
        "def update_settings(current_user: User = Depends(get_current_user)):\n"
        '    if current_user.role == "admin" or "superuser":\n'
        "        return save_settings()\n"
        "    raise HTTPException(status_code=403)\n\n"
        '@app.delete("/users/{user_id}")\n'
        "def delete_noop(\n"
        "    user_id: int, current_user: User = Depends(get_current_user), db=Depends(get_db)\n"
        "):\n"
        "    if not current_user.is_admin:\n"
        '        logger.warning("non-admin access")\n'
        "    return db.delete(user_id)\n\n"
        '@app.post("/webhook")\n'
        "def verify_webhook(sig: str, expected: str):\n"
        "    hmac.compare_digest(sig, expected)\n"
        '    return {"secret": "top-secret"}\n'
    )
    contexts = extract_rule_contexts(src, "python", "api/admin.py")
    assert len(contexts) == 4
    assert all(rule.ast_match(ctx) is True for ctx in contexts)


def test_ai_hallucinated_guard_python_fastapi_false_positives() -> None:
    rule = discover_rules("logicguard.rules").get("ai_hallucinated_guard")
    assert rule is not None

    src = (
        '@app.post("/admin/wipe")\n'
        "async def wipe_safe(current_user: User = Depends(get_current_user), db=Depends(get_db)):\n"
        "    if not current_user.is_admin:\n"
        '        raise HTTPException(status_code=403, detail="Forbidden")\n'
        "    return await db.wipe_all()\n\n"
        '@app.get("/admin/audit")\n'
        "async def audit_safe(\n"
        "    current_user: User = Depends(get_current_user), db=Depends(get_db)\n"
        "):\n"
        "    if current_user.is_admin:\n"
        "        return await db.get_all()\n"
        '    raise HTTPException(status_code=403, detail="Forbidden")\n\n'
        "def helper_with_comments_and_enforcer(current_user: User):\n"
        "    # if current_user.is_admin: raise HTTPException(403)\n"
        "    if TYPE_CHECKING:\n"
        "        pass\n"
        "    require_admin(current_user)\n"
        '    return "if not current_user.is_admin: pass"\n'
    )
    contexts = extract_rule_contexts(src, "python", "api/admin.py")
    assert len(contexts) == 3
    assert all(rule.ast_match(ctx) is False for ctx in contexts)


def test_ai_hallucinated_guard_js_ts_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("ai_hallucinated_guard")
    assert rule is not None

    nextjs_inverted = (
        "export async function GET(req: NextRequest) {\n"
        "  const session = await getServerSession(authOptions);\n"
        '  if (session.user.role === "admin") {\n'
        '    return NextResponse.json({ error: "Forbidden" }, { status: 403 });\n'
        "  }\n"
        "  return NextResponse.json(await prisma.auditLog.findMany());\n"
        "}\n"
    )
    inverted_ctxs = extract_rule_contexts(
        nextjs_inverted, "typescript", "app/api/admin/audit/route.ts"
    )
    assert len(inverted_ctxs) == 1
    assert rule.ast_match(inverted_ctxs[0]) is True

    express_tautology = (
        "const adminGuard = (req, res, next) => {\n"
        '  if (req.user.role === "admin" || "owner") {\n'
        "    return next();\n"
        "  }\n"
        '  return res.status(403).json({ error: "Forbidden" });\n'
        "};\n"
    )
    taut_ctxs = extract_rule_contexts(express_tautology, "javascript", "middleware/admin.js")
    assert len(taut_ctxs) == 1
    assert rule.ast_match(taut_ctxs[0]) is True

    express_noop = (
        'app.delete("/users", async (req: Request, res: Response) => {\n'
        "  if (!req.user?.isAdmin) {\n"
        '    console.warn("unauthorized");\n'
        "  }\n"
        "  await db.users.deleteAll();\n"
        "  res.json({ ok: true });\n"
        "});\n"
    )
    noop_ctxs = extract_rule_contexts(express_noop, "typescript", "routes/admin.ts")
    assert len(noop_ctxs) == 1
    assert rule.ast_match(noop_ctxs[0]) is True


def test_ai_hallucinated_guard_js_ts_false_positives_and_prompt() -> None:
    rule = discover_rules("logicguard.rules").get("ai_hallucinated_guard")
    assert rule is not None

    nextjs_safe = (
        "export async function GET(req: NextRequest) {\n"
        "  const session = await getServerSession(authOptions);\n"
        '  if (session?.user?.role !== "admin") {\n'
        '    return NextResponse.json({ error: "Forbidden" }, { status: 403 });\n'
        "  }\n"
        "  return NextResponse.json(await prisma.auditLog.findMany());\n"
        "}\n"
    )
    safe_ctxs = extract_rule_contexts(nextjs_safe, "typescript", "app/api/admin/audit/route.ts")
    assert len(safe_ctxs) == 1
    assert rule.ast_match(safe_ctxs[0]) is False

    express_safe = (
        'app.get("/secrets", requireAuth, (req, res) => {\n'
        "  if (req.user?.isAdmin) {\n"
        "    return res.json(secrets);\n"
        "  }\n"
        '  return res.status(403).json({ error: "Forbidden" });\n'
        "});\n"
    )
    exp_ctxs = extract_rule_contexts(express_safe, "javascript", "routes/secrets.js")
    assert len(exp_ctxs) == 1
    assert rule.ast_match(exp_ctxs[0]) is False

    sparse_ctx = RuleContext(
        file_path="api/admin.py",
        language="python",
        function_name="wipe_all",
        source_snippet=(
            "def wipe_all(user, db):\n"
            "    if user.is_admin:\n"
            "        raise HTTPException(status_code=403)\n"
            "    return db.wipe()\n"
        ),
        diff_hunk="@@ -1,4 +1,4 @@\n+    if user.is_admin:",
    )
    assert rule.ast_match(sparse_ctx) is True
    prompt = rule.build_prompt(sparse_ctx)
    assert "ai_hallucinated_guard" in prompt
    assert "CWE-863" in prompt
    assert "api/admin.py" in prompt
    assert "wipe_all" in prompt
    assert "if user.is_admin:" in prompt
    assert "+    if user.is_admin:" in prompt


def test_ai_hallucinated_guard_review_edge_cases() -> None:
    rule = discover_rules("logicguard.rules").get("ai_hallucinated_guard")
    assert rule is not None

    # C5a/C5b/C5c: Safe patterns that must NOT falsely trigger.
    py_safe_patterns = (
        "def check_role_membership(current_user):\n"
        '    if current_user.role not in {"admin", "mod"}:\n'
        "        raise HTTPException(status_code=403)\n"
        "    return ok()\n\n"
        "def check_fallback_role(user):\n"
        '    if (user.role or "guest") == "admin":\n'
        "        return allow()\n"
        "    raise HTTPException(status_code=403)\n\n"
        "def string_and_comment_fp(msg: str, current_user, target_locked: bool):\n"
        '    if msg == "if not user.is_admin: pass":\n'
        '        logger.warning("matched")\n'
        "    if current_user.is_admin:\n"
        '        return {"status": "ok", "note": "not 403"}\n'
        "    if not current_user.is_admin:\n"
        "        return public_profile()\n"
        "    if target_locked:\n"
        "        raise HTTPException(status_code=403)\n"
    )
    for ctx in extract_rule_contexts(py_safe_patterns, "python", "api/guards.py"):
        assert rule.ast_match(ctx) is False

    js_safe_patterns = (
        "export function safeChecks(req: Request, res: Response, roles: string[]) {\n"
        '  if (roles.indexOf("admin") === -1) {\n'
        "    return res.status(403).end();\n"
        "  }\n"
        '  if ((req.user?.role || "guest") === "admin") {\n'
        "    return res.json({ ok: true });\n"
        "  }\n"
        "  return res.status(403).end();\n"
        "}\n\n"
        "export function requireAuthWithHelper(req: Request, res: Response) {\n"
        "  const noop = () => {};\n"
        "  if (!req.user) {\n"
        "    noop();\n"
        "    return res.status(401).end();\n"
        "  }\n"
        "  return res.json({ ok: true });\n"
        "}\n"
    )
    for ctx in extract_rule_contexts(js_safe_patterns, "typescript", "middleware/auth.ts"):
        assert rule.ast_match(ctx) is False

    # I4: Stubbed guard with docstring and `or True` / contradictory `!= "a" or != "b"` must match.
    py_bad_guards = (
        "def require_admin(user):\n"
        '    """TODO implement admin check."""\n'
        "    pass\n\n"
        "def always_true_or_literal(user):\n"
        '    if user.role == "admin" or True:\n'
        "        return allow()\n"
        "    raise HTTPException(status_code=403)\n\n"
        "def contradictory_neq(user):\n"
        '    if user.role != "admin" or user.role != "owner":\n'
        "        raise HTTPException(status_code=403)\n"
        "    return allow()\n"
    )
    for ctx in extract_rule_contexts(py_bad_guards, "python", "api/bad_guards.py"):
        assert rule.ast_match(ctx) is True
