from logicguard.core.ast_parser import extract_rule_contexts
from logicguard.core.diff_slicer import slice_diff
from logicguard.core.models import RuleContext, Severity
from logicguard.rules.base import discover_rules


def test_auth_bypass_auto_registered_and_metadata() -> None:
    registry = discover_rules("logicguard.rules")
    rule = registry.get("auth_bypass")
    assert rule is not None
    assert rule.rule_id == "auth_bypass"
    assert rule.title
    assert rule.default_severity == Severity.CRITICAL
    assert rule.cwe_id == "CWE-862"
    assert rule.languages == ("python", "javascript", "typescript", "tsx")
    assert rule.supports_language("ruby") is False

    ruby_ctx = RuleContext(
        file_path="routes.rb",
        language="ruby",
        function_name="delete_user",
        source_snippet="def delete_user; User.destroy_all; end",
    )
    assert rule.ast_match(ruby_ctx) is False


def test_auth_bypass_python_fastapi_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("auth_bypass")
    assert rule is not None

    # Depends(get_db) is DB injection, not an authentication guard; comment is not a guard.
    source = (
        '@app.delete("/api/admin/users/{user_id}")\n'
        "async def delete_user(user_id: int, db: Session = Depends(get_db)):\n"
        "    # TODO: require_auth(current_user)\n"
        "    return db.delete(User, user_id)\n"
    )
    contexts = extract_rule_contexts(source, "python", "api/users.py")
    assert len(contexts) == 1
    ctx = contexts[0]
    assert rule.ast_match(ctx) is True

    prompt = rule.build_prompt(ctx)
    assert "auth_bypass" in prompt
    assert "CWE-862" in prompt
    assert "api/users.py" in prompt
    assert "delete_user" in prompt
    assert "db.delete(User, user_id)" in prompt

    # Deleted auth guard in diff hunk must trigger even on a plain handler/helper.
    surviving_source = (
        "def remove_member(current_user, member_id, db):\n    return db.delete(member_id)\n"
    )
    diff = (
        "diff --git a/api/members.py b/api/members.py\n"
        "--- a/api/members.py\n"
        "+++ b/api/members.py\n"
        "@@ -1,3 +1,2 @@\n"
        " def remove_member(current_user, member_id, db):\n"
        "-    require_admin(current_user)\n"
        "     return db.delete(member_id)\n"
    )
    diff_contexts = slice_diff(diff, file_sources={"api/members.py": surviving_source})
    assert len(diff_contexts) == 1
    assert rule.ast_match(diff_contexts[0]) is True
    assert diff_contexts[0].diff_hunk in rule.build_prompt(diff_contexts[0])


def test_auth_bypass_python_fastapi_false_positives() -> None:
    rule = discover_rules("logicguard.rules").get("auth_bypass")
    assert rule is not None

    protected_source = (
        '@app.post("/users/{user_id}/ban")\n'
        "async def ban_user(\n"
        "    user_id: int,\n"
        "    admin: User = Depends(require_admin),\n"
        "    db: Session = Depends(get_db),\n"
        "):\n"
        "    return db.ban(user_id, actor=admin.id)\n\n"
        '@app.get("/health")\n'
        "def health_check():\n"
        '    return {"status": "ok"}\n'
    )
    contexts = extract_rule_contexts(protected_source, "python", "api/users.py")
    assert len(contexts) == 2
    assert rule.ast_match(contexts[0]) is False
    assert rule.ast_match(contexts[1]) is False

    # Upgrading an auth check in a diff must not be treated as deleting auth.
    upgraded_source = (
        '@app.post("/users/{user_id}/promote")\n'
        "def promote_user(user_id: int, current_user: User = Depends(get_current_user)):\n"
        "    require_admin(current_user)\n"
        "    return promote(user_id)\n"
    )
    upgrade_diff = (
        "diff --git a/api/users.py b/api/users.py\n"
        "--- a/api/users.py\n"
        "+++ b/api/users.py\n"
        "@@ -1,4 +1,4 @@\n"
        ' @app.post("/users/{user_id}/promote")\n'
        " def promote_user(user_id: int, current_user: User = Depends(get_current_user)):\n"
        "-    require_auth(current_user)\n"
        "+    require_admin(current_user)\n"
        "     return promote(user_id)\n"
    )
    upgrade_contexts = slice_diff(upgrade_diff, file_sources={"api/users.py": upgraded_source})
    assert len(upgrade_contexts) == 1
    assert rule.ast_match(upgrade_contexts[0]) is False


def test_auth_bypass_js_ts_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("auth_bypass")
    assert rule is not None

    express_src = (
        'app.post("/api/admin/promote", async (req, res) => {\n'
        '  await db.users.updateRole(req.body.userId, "admin");\n'
        "  res.json({ ok: true });\n"
        "});\n"
    )
    express_ctxs = extract_rule_contexts(express_src, "javascript", "routes/admin.js")
    assert len(express_ctxs) == 1
    assert rule.ast_match(express_ctxs[0]) is True

    nextjs_src = (
        "export async function DELETE(req: NextRequest) {\n"
        "  const { id } = await req.json();\n"
        "  await prisma.user.delete({ where: { id } });\n"
        "  return NextResponse.json({ deleted: true });\n"
        "}\n"
    )
    nextjs_ctxs = extract_rule_contexts(nextjs_src, "typescript", "app/api/users/route.ts")
    assert len(nextjs_ctxs) == 1
    assert rule.ast_match(nextjs_ctxs[0]) is True

    express_surviving = (
        'app.post("/transfer", async (req, res) => {\n'
        "  await ledger.move(req.body);\n"
        "  res.json({ ok: true });\n"
        "});\n"
    )
    express_diff = (
        "diff --git a/routes/payments.js b/routes/payments.js\n"
        "--- a/routes/payments.js\n"
        "+++ b/routes/payments.js\n"
        "@@ -1,4 +1,4 @@\n"
        '-app.post("/transfer", requireAuth, async (req, res) => {\n'
        '+app.post("/transfer", async (req, res) => {\n'
        "   await ledger.move(req.body);\n"
        "   res.json({ ok: true });\n"
        " });\n"
    )
    diff_ctxs = slice_diff(express_diff, file_sources={"routes/payments.js": express_surviving})
    assert len(diff_ctxs) == 1
    assert rule.ast_match(diff_ctxs[0]) is True


def test_auth_bypass_js_ts_false_positives_and_sparse_context() -> None:
    rule = discover_rules("logicguard.rules").get("auth_bypass")
    assert rule is not None

    express_protected = (
        'router.post("/transfer", requireAuth, requireRole("user"), '
        "async (req: Request, res: Response) => {\n"
        "  await ledger.move(req.body);\n"
        "  res.json({ ok: true });\n"
        "});\n"
        'app.get("/healthz", (_req, res) => res.json({ ok: true }));\n'
    )
    express_ctxs = extract_rule_contexts(express_protected, "typescript", "routes/payments.ts")
    assert len(express_ctxs) == 2
    assert rule.ast_match(express_ctxs[0]) is False
    assert rule.ast_match(express_ctxs[1]) is False

    nextjs_protected = (
        "export async function POST(req: NextRequest) {\n"
        "  const session = await getServerSession(authOptions);\n"
        "  if (!session?.user) {\n"
        '    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });\n'
        "  }\n"
        "  await prisma.user.create({ data: await req.json() });\n"
        "  return NextResponse.json({ ok: true });\n"
        "}\n"
    )
    nextjs_ctxs = extract_rule_contexts(nextjs_protected, "typescript", "app/api/users/route.ts")
    assert len(nextjs_ctxs) == 1
    assert rule.ast_match(nextjs_ctxs[0]) is False

    nextjs_health = (
        'export async function GET() {\n  return NextResponse.json({ status: "ok" });\n}\n'
    )
    health_ctxs = extract_rule_contexts(nextjs_health, "typescript", "app/api/health/route.ts")
    assert len(health_ctxs) == 1
    assert rule.ast_match(health_ctxs[0]) is False

    sparse_ctx = RuleContext(
        file_path="routes.py",
        language="python",
        function_name="wipe_all",
        source_snippet='@app.post("/admin/wipe")\ndef wipe_all(db):\n    return db.truncate()',
    )
    assert rule.ast_match(sparse_ctx) is True
    prompt = rule.build_prompt(sparse_ctx)
    assert "auth_bypass" in prompt and "wipe_all" in prompt


def test_auth_bypass_review_edge_cases() -> None:
    rule = discover_rules("logicguard.rules").get("auth_bypass")
    assert rule is not None

    # C1: Comments and string literals must not suppress auth_bypass.
    comment_bypass = (
        '@app.delete("/api/admin/users/{user_id}")\n'
        "async def delete_with_comment(user_id: int, request: Request, db=Depends(get_db)):\n"
        "    # TODO: add Depends(get_current_user) and raise 401\n"
        '    ua = request.headers.get("User-Agent")\n'
        '    note = "unauthorized"\n'
        "    return db.delete(user_id, ua, note)\n"
    )
    assert rule.ast_match(extract_rule_contexts(comment_bypass, "python", "api/u.py")[0]) is True

    # C2: Non-auth domain calls (db.admin_users.create, db.roles.assign) and mutating /status.
    domain_calls = (
        '@app.post("/api/admin/create")\n'
        "def create_admin(payload: dict, db=Depends(get_db)):\n"
        "    db.admin_users.create(payload)\n"
        '    return db.roles.assign(payload["id"], "admin")\n\n'
        '@app.patch("/api/orders/{order_id}/status")\n'
        "def patch_order_status(order_id: int, db=Depends(get_db)):\n"
        '    return db.update_status(order_id, "shipped")\n'
    )
    for ctx in extract_rule_contexts(domain_calls, "python", "api/orders.py"):
        assert rule.ast_match(ctx) is True

    nextjs_status = (
        "export async function PATCH(req: NextRequest) {\n"
        "  await prisma.order.update({ where: { id: 1 }, data: { status: 'paid' } });\n"
        "  return NextResponse.json({ ok: true });\n"
        "}\n"
    )
    assert (
        rule.ast_match(
            extract_rule_contexts(
                nextjs_status, "typescript", "app/api/orders/[id]/status/route.ts"
            )[0]
        )
        is True
    )

    # C3: Sparse Express route with requireAuth middleware must not falsely trigger.
    sparse_express = RuleContext(
        file_path="routes/pay.ts",
        language="typescript",
        function_name="POST /transfer",
        source_snippet=(
            'router.post("/transfer", requireAuth, async (req, res) => {\n'
            "  await ledger.move(req.body);\n"
            "  res.json({ ok: true });\n"
            "});"
        ),
    )
    assert rule.ast_match(sparse_express) is False

    # I2: Diff deleting require_admin while adding non-guard attribute assignment must trigger;
    # deleting a URL string literal in a plain helper must not trigger.
    deleted_guard_diff = (
        "@@ -1,3 +1,3 @@\n"
        " def remove_member(self, current_user, member_id, db):\n"
        "-    require_admin(current_user)\n"
        "+    self.current_user = current_user\n"
        "     return db.delete(member_id)\n"
    )
    assert (
        rule.ast_match(
            RuleContext(
                file_path="api/members.py",
                language="python",
                function_name="remove_member",
                source_snippet="def remove_member(self, current_user, member_id, db): pass",
                diff_hunk=deleted_guard_diff,
            )
        )
        is True
    )
    string_diff = (
        '@@ -1,2 +1,2 @@\n def legacy():\n-    return "/api/admin/users"\n+    return "/v2/ok"'
    )
    assert (
        rule.ast_match(
            RuleContext(
                file_path="api/legacy.py",
                language="python",
                function_name="legacy",
                source_snippet='def legacy():\n    return "/v2/ok"',
                diff_hunk=string_diff,
            )
        )
        is False
    )

    # I6: Sparse multi-decorator Python health route must still be recognized as public.
    sparse_multi_dec = RuleContext(
        file_path="api/health.py",
        language="python",
        function_name="health",
        source_snippet=(
            '@limiter.limit("10/m")\n@app.get("/health")\ndef health():\n    return {"ok": True}'
        ),
    )
    assert rule.ast_match(sparse_multi_dec) is False
