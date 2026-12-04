from logicguard.core.ast_parser import extract_rule_contexts
from logicguard.core.models import RuleContext, Severity
from logicguard.rules.base import discover_rules


def test_race_toctou_auto_registered_and_metadata() -> None:
    registry = discover_rules("logicguard.rules")
    rule = registry.get("race_toctou")
    assert rule is not None
    assert rule.rule_id == "race_toctou"
    assert rule.title
    assert rule.default_severity == Severity.HIGH
    assert rule.cwe_id == "CWE-367"
    assert rule.languages == ("python", "javascript", "typescript", "tsx")
    assert rule.supports_language("rust") is False


def test_race_toctou_python_fastapi_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("race_toctou")
    assert rule is not None

    src = (
        '@app.post("/wallets/{wallet_id}/withdraw")\n'
        "async def withdraw(wallet_id: int, amount: float, db: AsyncSession = Depends(get_db)):\n"
        "    wallet = await db.get(Wallet, wallet_id)\n"
        "    if wallet.balance < amount:\n"
        '        raise HTTPException(status_code=400, detail="Insufficient funds")\n'
        "    wallet.balance -= amount\n"
        "    await db.commit()\n"
        '    return {"balance": wallet.balance}\n\n'
        '@app.post("/inventory/{item_id}/reserve")\n'
        "async def reserve_split_lock(item_id: int, qty: int, store, stock_lock):\n"
        "    item = await store.get(item_id)\n"
        "    if item.stock < qty:\n"
        '        raise HTTPException(status_code=409, detail="Out of stock")\n'
        "    async with stock_lock:\n"
        "        item.stock -= qty\n"
        "        await store.save(item)\n"
    )
    contexts = extract_rule_contexts(src, "python", "api/wallets.py")
    assert len(contexts) == 2
    assert rule.ast_match(contexts[0]) is True
    assert rule.ast_match(contexts[1]) is True


def test_race_toctou_python_fastapi_false_positives() -> None:
    rule = discover_rules("logicguard.rules").get("race_toctou")
    assert rule is not None

    src = (
        '@app.post("/wallets/{wallet_id}/withdraw/tx")\n'
        "async def withdraw_tx(\n"
        "    wallet_id: int, amount: float, db: AsyncSession = Depends(get_db)\n"
        "):\n"
        "    async with db.begin():\n"
        "        wallet = await db.scalar(\n"
        "            select(Wallet).where(Wallet.id == wallet_id).with_for_update()\n"
        "        )\n"
        "        if wallet.balance < amount:\n"
        '            raise HTTPException(status_code=400, detail="Insufficient funds")\n'
        "        wallet.balance -= amount\n\n"
        '@app.post("/wallets/{wallet_id}/withdraw/locked")\n'
        "async def withdraw_locked(wallet_id: int, amount: float, store, wallet_lock):\n"
        "    async with wallet_lock:\n"
        "        wallet = await store.get(wallet_id)\n"
        "        if wallet.balance < amount:\n"
        '            raise HTTPException(status_code=400, detail="Insufficient funds")\n'
        "        wallet.balance -= amount\n"
        "        await store.save(wallet)\n\n"
        '@app.post("/wallets/{wallet_id}/withdraw/atomic")\n'
        "async def withdraw_atomic(\n"
        "    wallet_id: int, amount: float, db: AsyncSession = Depends(get_db)\n"
        "):\n"
        "    if amount <= 0:\n"
        '        raise HTTPException(status_code=400, detail="Invalid amount")\n'
        "    res = await db.execute(\n"
        "        update(Wallet)\n"
        "        .where(Wallet.id == wallet_id, Wallet.balance >= amount)\n"
        "        .values(balance=Wallet.balance - amount)\n"
        "    )\n"
        "    return res\n"
    )
    contexts = extract_rule_contexts(src, "python", "api/wallets.py")
    assert len(contexts) == 3
    assert all(rule.ast_match(ctx) is False for ctx in contexts)


def test_race_toctou_js_ts_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("race_toctou")
    assert rule is not None

    express_src = (
        'app.post("/coupons/redeem", async (req, res) => {\n'
        "  const coupon = await Coupon.findById(req.body.code);\n"
        "  if (!coupon || coupon.used) {\n"
        '    return res.status(409).json({ error: "Used" });\n'
        "  }\n"
        "  coupon.used = true;\n"
        "  await coupon.save();\n"
        "  res.json({ ok: true });\n"
        "});\n"
    )
    express_ctxs = extract_rule_contexts(express_src, "javascript", "routes/coupons.js")
    assert len(express_ctxs) == 1
    assert rule.ast_match(express_ctxs[0]) is True

    nextjs_src = (
        "export async function POST(req: NextRequest) {\n"
        "  const { itemId, qty } = await req.json();\n"
        "  const item = await prisma.inventory.findUnique({ where: { id: itemId } });\n"
        "  if (!item || item.stock < qty) {\n"
        '    return NextResponse.json({ error: "Out of stock" }, { status: 409 });\n'
        "  }\n"
        "  await prisma.inventory.update({\n"
        "    where: { id: itemId },\n"
        "    data: { stock: item.stock - qty },\n"
        "  });\n"
        "  return NextResponse.json({ ok: true });\n"
        "}\n"
    )
    nextjs_ctxs = extract_rule_contexts(nextjs_src, "typescript", "app/api/inventory/route.ts")
    assert len(nextjs_ctxs) == 1
    assert rule.ast_match(nextjs_ctxs[0]) is True


def test_race_toctou_js_ts_false_positives_and_prompt() -> None:
    rule = discover_rules("logicguard.rules").get("race_toctou")
    assert rule is not None

    nextjs_tx = (
        "export async function POST(req: NextRequest) {\n"
        "  const { itemId, qty } = await req.json();\n"
        "  await prisma.$transaction(async (tx) => {\n"
        "    const item = await tx.inventory.findUnique({ where: { id: itemId } });\n"
        "    if (!item || item.stock < qty) {\n"
        '      throw new Error("Out of stock");\n'
        "    }\n"
        "    await tx.inventory.update({\n"
        "      where: { id: itemId },\n"
        "      data: { stock: item.stock - qty },\n"
        "    });\n"
        "  });\n"
        "  return NextResponse.json({ ok: true });\n"
        "}\n"
    )
    tx_ctxs = extract_rule_contexts(nextjs_tx, "typescript", "app/api/inventory/route.ts")
    assert len(tx_ctxs) == 1
    assert rule.ast_match(tx_ctxs[0]) is False

    express_atomic = (
        'app.post("/inventory/reserve", async (req, res) => {\n'
        "  const { itemId, qty } = req.body;\n"
        "  const updated = await prisma.inventory.updateMany({\n"
        "    where: { id: itemId, stock: { gte: qty } },\n"
        "    data: { stock: { decrement: qty } },\n"
        "  });\n"
        "  if (updated.count === 0) {\n"
        '    return res.status(409).json({ error: "Out of stock" });\n'
        "  }\n"
        "  return res.json({ ok: true });\n"
        "});\n"
    )
    atomic_ctxs = extract_rule_contexts(express_atomic, "javascript", "routes/inventory.js")
    assert len(atomic_ctxs) == 1
    assert rule.ast_match(atomic_ctxs[0]) is False

    express_mutex = (
        'app.post("/wallet/debit", async (req: Request, res: Response) => {\n'
        "  await mutex.runExclusive(async () => {\n"
        "    const wallet = await db.getWallet(req.body.id);\n"
        "    if (wallet.balance < req.body.amount) {\n"
        '      throw new Error("Insufficient funds");\n'
        "    }\n"
        "    wallet.balance -= req.body.amount;\n"
        "    await db.saveWallet(wallet);\n"
        "  });\n"
        "  return res.json({ ok: true });\n"
        "});\n"
    )
    mutex_ctxs = extract_rule_contexts(express_mutex, "typescript", "routes/wallet.ts")
    assert len(mutex_ctxs) == 1
    assert rule.ast_match(mutex_ctxs[0]) is False

    sparse_ctx = RuleContext(
        file_path="api/wallets.py",
        language="python",
        function_name="withdraw",
        source_snippet=(
            "async def withdraw(wallet_id, amount, db):\n"
            "    wallet = await db.get(Wallet, wallet_id)\n"
            "    if wallet.balance < amount:\n"
            "        raise ValueError('low balance')\n"
            "    wallet.balance -= amount\n"
            "    await db.commit()\n"
        ),
        diff_hunk="@@ -1,6 +1,6 @@\n+    wallet.balance -= amount",
    )
    assert rule.ast_match(sparse_ctx) is True
    prompt = rule.build_prompt(sparse_ctx)
    assert "race_toctou" in prompt
    assert "CWE-367" in prompt
    assert "api/wallets.py" in prompt
    assert "withdraw" in prompt
    assert "wallet.balance -= amount" in prompt


def test_race_toctou_review_edge_cases() -> None:
    rule = discover_rules("logicguard.rules").get("race_toctou")
    assert rule is not None

    # I3a: Python elif branch check-then-act outside lock/tx must match.
    py_elif = (
        "async def withdraw_elif(wallet_id: int, amount: float, db: AsyncSession):\n"
        "    wallet = await db.get(Wallet, wallet_id)\n"
        "    if amount <= 0:\n"
        "        raise HTTPException(status_code=400)\n"
        "    elif wallet.balance < amount:\n"
        "        raise HTTPException(status_code=400)\n"
        "    wallet.balance -= amount\n"
        "    await db.commit()\n"
    )
    assert rule.ast_match(extract_rule_contexts(py_elif, "python", "api/wallets.py")[0]) is True

    # I3b: Locked check-then-act followed by post-lock audit.create must NOT falsely trigger.
    locked_plus_audit = (
        "async def withdraw_locked_audit(\n"
        "    wallet_id: int, amount: float, store, wallet_lock, audit\n"
        "):\n"
        "    async with wallet_lock:\n"
        "        wallet = await store.get(wallet_id)\n"
        "        if wallet.balance < amount:\n"
        "            raise HTTPException(status_code=400)\n"
        "        wallet.balance -= amount\n"
        "        await store.save(wallet)\n"
        "    await audit.create(wallet_id=wallet_id, amount=amount)\n"
    )
    assert (
        rule.ast_match(extract_rule_contexts(locked_plus_audit, "python", "api/wallets.py")[0])
        is False
    )

    # I3c: Nested call inside updateMany(...) + preceding param validation must not trigger,
    # while a comment `# TODO: lock` in `with open(p)` must NOT suppress TOCTOU.
    js_nested_atomic = (
        'app.post("/inventory/reserve", async (req, res) => {\n'
        "  if (req.body.qty <= 0) return res.status(400).end();\n"
        "  const updated = await prisma.inventory.updateMany({\n"
        "    where: { id: normalizeId(req.body.itemId), stock: { gte: req.body.qty } },\n"
        "    data: { stock: { decrement: req.body.qty } },\n"
        "  });\n"
        "  if (updated.count === 0) return res.status(409).end();\n"
        "  return res.json({ ok: true });\n"
        "});\n"
    )
    assert (
        rule.ast_match(
            extract_rule_contexts(js_nested_atomic, "javascript", "routes/inventory.js")[0]
        )
        is False
    )

    comment_lock_bypass = (
        "async def redeem_with_comment_lock(code: str, db, tmp_path):\n"
        "    coupon = await db.get(Coupon, code)\n"
        "    if coupon.used:\n"
        "        raise HTTPException(status_code=409)\n"
        "    with open(tmp_path) as f:  # TODO: lock\n"
        "        f.write(code)\n"
        "    coupon.used = True\n"
        "    await db.commit()\n"
    )
    assert (
        rule.ast_match(extract_rule_contexts(comment_lock_bypass, "python", "api/coupons.py")[0])
        is True
    )
