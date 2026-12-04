from logicguard.core.ast_parser import extract_rule_contexts
from logicguard.core.models import RuleContext, Severity
from logicguard.rules.base import discover_rules


def test_silent_except_auto_registered_and_metadata() -> None:
    registry = discover_rules("logicguard.rules")
    rule = registry.get("silent_except")
    assert rule is not None
    assert rule.rule_id == "silent_except"
    assert rule.title
    assert rule.default_severity == Severity.HIGH
    assert rule.cwe_id == "CWE-390"
    assert rule.languages == ("python", "javascript", "typescript", "tsx")
    assert rule.supports_language("go") is False


def test_silent_except_python_fastapi_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("silent_except")
    assert rule is not None

    fastapi_src = (
        '@app.post("/orders")\n'
        "async def create_order(payload: dict, db: AsyncSession = Depends(get_db)):\n"
        "    try:\n"
        "        await db.execute(insert_order(payload))\n"
        "        await db.commit()\n"
        "    except Exception:\n"
        "        pass\n"
        '    return {"status": "created"}\n\n'
        "def transfer_funds(ledger, db, src, dst, amount):\n"
        "    try:\n"
        "        ledger.debit(src, amount)\n"
        "        db.commit()\n"
        "    except:\n"
        '        logger.warning("ignored")\n'
    )
    contexts = extract_rule_contexts(fastapi_src, "python", "api/orders.py")
    assert len(contexts) == 2
    assert rule.ast_match(contexts[0]) is True
    assert rule.ast_match(contexts[1]) is True


def test_silent_except_python_fastapi_false_positives() -> None:
    rule = discover_rules("logicguard.rules").get("silent_except")
    assert rule is not None

    safe_src = (
        '@app.post("/orders")\n'
        "async def create_order(payload: dict, db: AsyncSession = Depends(get_db)):\n"
        "    try:\n"
        "        await db.execute(insert_order(payload))\n"
        "        await db.commit()\n"
        "    except Exception:\n"
        "        await db.rollback()\n"
        '        logger.exception("failed")\n'
        "        raise\n\n"
        "def parse_limit(raw: str) -> int | None:\n"
        "    try:\n"
        "        return int(raw)\n"
        "    except ValueError:\n"
        "        return None\n\n"
        "def comment_only_helper() -> str:\n"
        "    # except Exception: pass\n"
        '    return "except: pass"\n'
    )
    contexts = extract_rule_contexts(safe_src, "python", "api/orders.py")
    assert len(contexts) == 3
    assert all(rule.ast_match(ctx) is False for ctx in contexts)


def test_silent_except_js_ts_true_positives() -> None:
    rule = discover_rules("logicguard.rules").get("silent_except")
    assert rule is not None

    express_src = (
        'app.post("/payments", async (req, res) => {\n'
        "  try {\n"
        "    await stripe.charges.create(req.body);\n"
        "    await db.payments.insert(req.body);\n"
        "  } catch (err) {}\n"
        "  res.json({ ok: true });\n"
        "});\n"
    )
    express_ctxs = extract_rule_contexts(express_src, "javascript", "routes/payments.js")
    assert len(express_ctxs) == 1
    assert rule.ast_match(express_ctxs[0]) is True

    nextjs_src = (
        "export async function POST(req: NextRequest) {\n"
        "  const { id } = await req.json();\n"
        "  try {\n"
        "    await prisma.order.update({ where: { id }, data: { paid: true } });\n"
        "  } catch (e) {\n"
        "    console.error(e);\n"
        "  }\n"
        "  return NextResponse.json({ ok: true });\n"
        "}\n"
    )
    nextjs_ctxs = extract_rule_contexts(nextjs_src, "typescript", "app/api/orders/route.ts")
    assert len(nextjs_ctxs) == 1
    assert rule.ast_match(nextjs_ctxs[0]) is True


def test_silent_except_js_ts_false_positives_and_prompt() -> None:
    rule = discover_rules("logicguard.rules").get("silent_except")
    assert rule is not None

    express_rethrow = (
        'app.post("/payments", async (req: Request, res: Response) => {\n'
        "  try {\n"
        "    await prisma.payment.create({ data: req.body });\n"
        "  } catch (err) {\n"
        "    logger.error(err);\n"
        "    throw err;\n"
        "  }\n"
        "});\n"
    )
    rethrow_ctxs = extract_rule_contexts(express_rethrow, "typescript", "routes/payments.ts")
    assert len(rethrow_ctxs) == 1
    assert rule.ast_match(rethrow_ctxs[0]) is False

    nextjs_error_resp = (
        "export async function POST(req: NextRequest) {\n"
        "  try {\n"
        "    await prisma.payment.create({ data: await req.json() });\n"
        "  } catch (err) {\n"
        '    return NextResponse.json({ error: "failed" }, { status: 500 });\n'
        "  }\n"
        "}\n"
    )
    resp_ctxs = extract_rule_contexts(nextjs_error_resp, "typescript", "app/api/payments/route.ts")
    assert len(resp_ctxs) == 1
    assert rule.ast_match(resp_ctxs[0]) is False

    parse_fallback = (
        "export function safeParse(raw: string) {\n"
        "  try {\n"
        "    return JSON.parse(raw);\n"
        "  } catch {\n"
        "    return null;\n"
        "  }\n"
        "}\n"
    )
    parse_ctxs = extract_rule_contexts(parse_fallback, "typescript", "lib/json.ts")
    assert len(parse_ctxs) == 1
    assert rule.ast_match(parse_ctxs[0]) is False

    sparse_ctx = RuleContext(
        file_path="billing.py",
        language="python",
        function_name="charge_card",
        source_snippet=(
            "def charge_card(card, amount):\n"
            "    try:\n"
            "        stripe.charge(card, amount)\n"
            "    except Exception:\n"
            "        pass\n"
        ),
        diff_hunk="@@ -1,5 +1,5 @@\n+    except Exception:\n+        pass",
    )
    assert rule.ast_match(sparse_ctx) is True
    prompt = rule.build_prompt(sparse_ctx)
    assert "silent_except" in prompt
    assert "CWE-390" in prompt
    assert "billing.py" in prompt
    assert "charge_card" in prompt
    assert "stripe.charge(card, amount)" in prompt
    assert "except Exception:" in prompt


def test_silent_except_review_edge_cases() -> None:
    rule = discover_rules("logicguard.rules").get("silent_except")
    assert rule is not None

    # I1a: String literals mentioning "abort" or "HTTPException" in logs must still match.
    py_log_literal = (
        "def save_item(db, item):\n"
        "    try:\n"
        "        db.save(item)\n"
        "    except Exception:\n"
        '        logger.warning("abort ignored")\n'
    )
    assert rule.ast_match(extract_rule_contexts(py_log_literal, "python", "svc.py")[0]) is True

    js_log_literal = (
        "export async function POST(req: NextRequest) {\n"
        "  try {\n"
        "    await prisma.order.update({ where: { id: 1 }, data: { paid: true } });\n"
        "  } catch (err) {\n"
        '    console.error("HTTPException swallowed", err);\n'
        "  }\n"
        "  return NextResponse.json({ ok: true });\n"
        "}\n"
    )
    assert (
        rule.ast_match(
            extract_rule_contexts(js_log_literal, "typescript", "app/api/orders/route.ts")[0]
        )
        is True
    )

    # I1b: Flask-style rollback + (response, 500) tuple properly propagates error.
    flask_error_tuple = (
        '@bp.route("/orders", methods=["POST"])\n'
        "def create_order():\n"
        "    try:\n"
        "        db.session.commit()\n"
        "    except Exception:\n"
        "        db.session.rollback()\n"
        '        return jsonify({"error": "failed"}), 500\n'
    )
    assert (
        rule.ast_match(extract_rule_contexts(flask_error_tuple, "python", "views.py")[0]) is False
    )
