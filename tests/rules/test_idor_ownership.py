from logicguard.core.ast_parser import extract_rule_contexts
from logicguard.core.models import RuleContext, Severity
from logicguard.rules.base import discover_rules


def test_idor_ownership_auto_registered_and_metadata() -> None:
    registry = discover_rules("logicguard.rules")
    rule = registry.get("idor_ownership")
    assert rule is not None
    assert rule.rule_id == "idor_ownership"
    assert rule.title
    assert rule.default_severity == Severity.HIGH
    assert rule.cwe_id == "CWE-639"
    assert rule.languages == ("python", "javascript", "typescript", "tsx")
    assert rule.supports_language("java") is False


def test_idor_ownership_python_fastapi_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("idor_ownership")
    assert rule is not None

    src = (
        '@app.get("/orders/{order_id}")\n'
        "async def get_order(\n"
        "    order_id: int,\n"
        "    current_user: User = Depends(get_current_user),\n"
        "    db: Session = Depends(get_db),\n"
        "):\n"
        "    return db.get(Order, order_id)\n\n"
        '@app.delete("/documents/{doc_id}")\n'
        "def delete_document(\n"
        "    doc_id: str,\n"
        "    current_user: User = Depends(get_current_user),\n"
        "    db: Session = Depends(get_db),\n"
        "):\n"
        "    doc = db.scalar(select(Document).where(Document.id == doc_id))\n"
        "    db.delete(doc)\n"
        '    return {"deleted": True}\n'
    )
    contexts = extract_rule_contexts(src, "python", "api/orders.py")
    assert len(contexts) == 2
    assert rule.ast_match(contexts[0]) is True
    assert rule.ast_match(contexts[1]) is True


def test_idor_ownership_python_fastapi_false_positives() -> None:
    rule = discover_rules("logicguard.rules").get("idor_ownership")
    assert rule is not None

    src = (
        '@app.get("/orders/{order_id}")\n'
        "async def get_order_checked(\n"
        "    order_id: int,\n"
        "    current_user: User = Depends(get_current_user),\n"
        "    db: Session = Depends(get_db),\n"
        "):\n"
        "    order = db.get(Order, order_id)\n"
        "    if not order or order.user_id != current_user.id:\n"
        '        raise HTTPException(status_code=403, detail="Forbidden")\n'
        "    return order\n\n"
        '@app.get("/orders/scoped/{order_id}")\n'
        "async def get_order_scoped(\n"
        "    order_id: int,\n"
        "    current_user: User = Depends(get_current_user),\n"
        "    db: Session = Depends(get_db),\n"
        "):\n"
        "    return db.scalar(\n"
        "        select(Order).where(Order.id == order_id, Order.user_id == current_user.id)\n"
        "    )\n\n"
        "def format_order_id(order_id: str) -> str:\n"
        "    return order_id.strip().upper()\n"
    )
    contexts = extract_rule_contexts(src, "python", "api/orders.py")
    assert len(contexts) == 3
    assert all(rule.ast_match(ctx) is False for ctx in contexts)


def test_idor_ownership_js_ts_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("idor_ownership")
    assert rule is not None

    express_src = (
        'router.get("/invoices/:id", requireAuth, async (req, res) => {\n'
        "  const invoice = await prisma.invoice.findUnique({ where: { id: req.params.id } });\n"
        "  return res.json(invoice);\n"
        "});\n"
    )
    express_ctxs = extract_rule_contexts(express_src, "javascript", "routes/invoices.js")
    assert len(express_ctxs) == 1
    assert rule.ast_match(express_ctxs[0]) is True

    nextjs_src = (
        "export async function DELETE(\n"
        "  req: NextRequest,\n"
        "  { params }: { params: { id: string } },\n"
        ") {\n"
        "  const session = await getServerSession(authOptions);\n"
        "  if (!session) return NextResponse.json({}, { status: 401 });\n"
        "  await prisma.document.delete({ where: { id: params.id } });\n"
        "  return NextResponse.json({ ok: true });\n"
        "}\n"
    )
    nextjs_ctxs = extract_rule_contexts(nextjs_src, "typescript", "app/api/documents/[id]/route.ts")
    assert len(nextjs_ctxs) == 1
    assert rule.ast_match(nextjs_ctxs[0]) is True


def test_idor_ownership_js_ts_false_positives_and_prompt() -> None:
    rule = discover_rules("logicguard.rules").get("idor_ownership")
    assert rule is not None

    express_scoped = (
        'router.get("/invoices/:id", requireAuth, async (req, res) => {\n'
        "  const invoice = await prisma.invoice.findFirst({\n"
        "    where: { id: req.params.id, userId: req.user.id },\n"
        "  });\n"
        "  return res.json(invoice);\n"
        "});\n"
    )
    express_ctxs = extract_rule_contexts(express_scoped, "javascript", "routes/invoices.js")
    assert len(express_ctxs) == 1
    assert rule.ast_match(express_ctxs[0]) is False

    nextjs_checked = (
        "export async function GET(\n"
        "  req: NextRequest,\n"
        "  { params }: { params: { id: string } },\n"
        ") {\n"
        "  const session = await getServerSession(authOptions);\n"
        "  if (!session) return NextResponse.json({}, { status: 401 });\n"
        "  const doc = await prisma.document.findUnique({ where: { id: params.id } });\n"
        "  if (!doc || doc.ownerId !== session.user.id) {\n"
        '    return NextResponse.json({ error: "Forbidden" }, { status: 403 });\n'
        "  }\n"
        "  return NextResponse.json(doc);\n"
        "}\n"
    )
    nextjs_ctxs = extract_rule_contexts(
        nextjs_checked, "typescript", "app/api/documents/[id]/route.ts"
    )
    assert len(nextjs_ctxs) == 1
    assert rule.ast_match(nextjs_ctxs[0]) is False

    sparse_ctx = RuleContext(
        file_path="api/orders.py",
        language="python",
        function_name="get_order",
        source_snippet=(
            '@app.get("/orders/{order_id}")\n'
            "def get_order(order_id: int, db):\n"
            "    return db.get(Order, order_id)\n"
        ),
        diff_hunk="@@ -1,3 +1,3 @@\n+    return db.get(Order, order_id)",
    )
    assert rule.ast_match(sparse_ctx) is True
    prompt = rule.build_prompt(sparse_ctx)
    assert "idor_ownership" in prompt
    assert "CWE-639" in prompt
    assert "api/orders.py" in prompt
    assert "get_order" in prompt
    assert "db.get(Order, order_id)" in prompt
    assert "+    return db.get(Order, order_id)" in prompt
