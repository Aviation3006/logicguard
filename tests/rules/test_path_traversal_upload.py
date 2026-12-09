from logicguard.core.ast_parser import extract_rule_contexts
from logicguard.core.models import Severity
from logicguard.rules.base import BaseRule, discover_rules


def _rule() -> BaseRule:
    rule = discover_rules("logicguard.rules").get("path_traversal_upload")
    assert rule is not None
    return rule


def test_path_traversal_upload_auto_registered_and_metadata() -> None:
    rule = _rule()
    assert rule.rule_id == "path_traversal_upload"
    assert rule.title
    assert rule.default_severity == Severity.HIGH
    assert rule.cwe_id == "CWE-22"
    assert rule.languages == ("python", "javascript", "typescript", "tsx")
    assert rule.supports_language("rust") is False


def test_path_traversal_upload_python_true_positives() -> None:
    rule = _rule()
    src = (
        '@app.post("/upload")\n'
        "def upload():\n"
        '    f = request.files["file"]\n'
        "    f.save(os.path.join(UPLOAD_DIR, f.filename))\n"
        '    return "ok"\n\n'
        '@app.get("/download")\n'
        "def download():\n"
        '    return send_file(os.path.join(BASE, request.args["name"]))\n\n'
        '@router.post("/avatar")\n'
        "async def avatar(file: UploadFile):\n"
        "    dest = MEDIA_ROOT / file.filename\n"
        "    dest.write_bytes(await file.read())\n"
    )
    contexts = extract_rule_contexts(src, "python", "app/files.py")
    assert len(contexts) == 3
    assert [rule.ast_match(c) for c in contexts] == [True, True, True]


def test_path_traversal_upload_python_false_positives() -> None:
    rule = _rule()
    src = (
        '@app.post("/upload")\n'
        "def upload_secure():\n"
        '    f = request.files["file"]\n'
        "    f.save(os.path.join(UPLOAD_DIR, secure_filename(f.filename)))\n\n"
        '@app.get("/download")\n'
        "def download_contained():\n"
        '    target = (BASE / request.args["name"]).resolve()\n'
        "    if not target.is_relative_to(BASE):\n"
        "        abort(400)\n"
        "    return send_file(target)\n\n"
        "def generated_name(f):\n"
        "    return os.path.join(UPLOAD_DIR, uuid4().hex)\n\n"
        "def commented_check(f):\n"
        "    # secure_filename(f.filename) would fix this\n"
        "    return os.path.join(UPLOAD_DIR, 'static.txt')\n"
    )
    contexts = extract_rule_contexts(src, "python", "app/files.py")
    assert len(contexts) == 4
    assert [rule.ast_match(c) for c in contexts] == [False, False, False, False]


def test_path_traversal_upload_comment_does_not_count_as_a_fix() -> None:
    rule = _rule()
    src = (
        "def upload(f):\n"
        "    # TODO: secure_filename(f.filename)\n"
        "    f.save(os.path.join(UPLOAD_DIR, f.filename))\n"
    )
    (context,) = extract_rule_contexts(src, "python", "app/files.py")
    assert rule.ast_match(context) is True


def test_path_traversal_upload_javascript_true_and_false_positives() -> None:
    rule = _rule()
    src = (
        "app.get('/files/:name', (req, res) => {\n"
        "  res.sendFile(path.join(__dirname, 'uploads', req.params.name));\n"
        "});\n"
        "function saveUpload(req) {\n"
        "  const dest = path.resolve(UPLOAD_DIR, req.file.originalname);\n"
        "  fs.writeFileSync(dest, req.file.buffer);\n"
        "}\n"
        "function saveSafe(req) {\n"
        "  const safe = path.basename(req.file.originalname);\n"
        "  fs.writeFileSync(path.join(UPLOAD_DIR, safe), req.file.buffer);\n"
        "}\n"
        "function serveContained(req, res) {\n"
        "  const target = path.resolve(ROOT, req.query.file);\n"
        "  if (!target.startsWith(ROOT + path.sep)) return res.sendStatus(400);\n"
        "  res.sendFile(target);\n"
        "}\n"
    )
    contexts = extract_rule_contexts(src, "javascript", "server.js")
    matched = {c.function_name: rule.ast_match(c) for c in contexts}
    assert matched.get("saveUpload") is True
    assert matched.get("saveSafe") is False
    assert matched.get("serveContained") is False
    assert any(
        v for k, v in matched.items() if k not in {"saveUpload", "saveSafe", "serveContained"}
    )


def test_path_traversal_upload_typescript_true_positive() -> None:
    rule = _rule()
    src = (
        "export async function download(req: Request, res: Response): Promise<void> {\n"
        "  const name = req.query.file as string;\n"
        "  res.sendFile(path.join(STORAGE_DIR, req.query.file as string));\n"
        "}\n"
    )
    (context,) = extract_rule_contexts(src, "typescript", "src/download.ts")
    assert rule.ast_match(context) is True


def test_path_traversal_upload_prompt_mentions_rule_and_snippet() -> None:
    rule = _rule()
    (context,) = extract_rule_contexts(
        "def upload(f):\n    f.save(os.path.join(UPLOAD_DIR, f.filename))\n", "python", "a.py"
    )
    prompt = rule.build_prompt(context)
    assert "path_traversal_upload" in prompt and "CWE-22" in prompt
    assert "os.path.join(UPLOAD_DIR, f.filename)" in prompt
