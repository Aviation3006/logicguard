from logicguard.core.ast_parser import extract_rule_contexts
from logicguard.core.models import Severity
from logicguard.rules.base import BaseRule, discover_rules


def _rule() -> BaseRule:
    rule = discover_rules("logicguard.rules").get("jwt_none_alg")
    assert rule is not None
    return rule


def test_jwt_none_alg_auto_registered_and_metadata() -> None:
    rule = _rule()
    assert rule.rule_id == "jwt_none_alg"
    assert rule.title
    assert rule.default_severity == Severity.HIGH
    assert rule.cwe_id == "CWE-347"
    assert rule.languages == ("python", "javascript", "typescript", "tsx")
    assert rule.supports_language("rust") is False


def test_jwt_none_alg_python_true_positives() -> None:
    rule = _rule()
    src = (
        "def no_pinning(token):\n"
        "    return jwt.decode(token, SECRET)\n\n"
        "def allows_none(token):\n"
        '    return jwt.decode(token, SECRET, algorithms=["HS256", "none"])\n\n'
        "def skips_verification(token):\n"
        '    return jwt.decode(token, options={"verify_signature": False})\n\n'
        "def jose_legacy(token):\n"
        "    return jose.jwt.decode(token, SECRET, verify=False)\n\n"
        "def jws_unpinned(token):\n"
        "    return jws.verify(token, SECRET)\n"
    )
    contexts = extract_rule_contexts(src, "python", "app/auth.py")
    assert len(contexts) == 5
    assert [rule.ast_match(c) for c in contexts] == [True] * 5


def test_jwt_none_alg_python_false_positives() -> None:
    rule = _rule()
    src = (
        "def pinned(token):\n"
        '    return jwt.decode(token, SECRET, algorithms=["HS256"])\n\n'
        "def pinned_rs(token):\n"
        '    return jwt.decode(token, PUBLIC_KEY, algorithms=["RS256", "ES256"])\n\n'
        "def commented(token):\n"
        '    # jwt.decode(token, SECRET, algorithms=["none"])\n'
        '    return jwt.decode(token, SECRET, algorithms=["HS256"])\n\n'
        "def other_decode(blob):\n"
        "    return base64.decode(blob)\n\n"
        "def string_only():\n"
        '    return "jwt.decode(token, SECRET)"\n'
    )
    contexts = extract_rule_contexts(src, "python", "app/auth.py")
    assert len(contexts) == 5
    assert [rule.ast_match(c) for c in contexts] == [False] * 5


def test_jwt_none_alg_comment_is_not_pinning() -> None:
    rule = _rule()
    src = "def check(token):\n    # algorithms=['HS256']\n    return jwt.decode(token, SECRET)\n"
    (context,) = extract_rule_contexts(src, "python", "app/auth.py")
    assert rule.ast_match(context) is True


def test_jwt_none_alg_javascript_true_and_false_positives() -> None:
    rule = _rule()
    src = (
        "function unpinned(token) {\n"
        "  return jwt.verify(token, secret);\n"
        "}\n"
        "function callbackOnly(token) {\n"
        "  return jwt.verify(token, secret, (err, payload) => payload);\n"
        "}\n"
        "function allowsNone(token) {\n"
        "  return jwt.verify(token, secret, { algorithms: ['HS256', 'none'] });\n"
        "}\n"
        "function noAlgorithmsOption(token) {\n"
        "  return jwt.verify(token, secret, { issuer: 'me' });\n"
        "}\n"
        "function pinned(token) {\n"
        "  return jwt.verify(token, secret, { algorithms: ['HS256'] });\n"
        "}\n"
        "function sharedOptions(token) {\n"
        "  return jwt.verify(token, secret, VERIFY_OPTIONS);\n"
        "}\n"
        "function readOnly(token) {\n"
        "  return jwt.decode(token);\n"
        "}\n"
    )
    contexts = extract_rule_contexts(src, "javascript", "server.js")
    matched = {c.function_name: rule.ast_match(c) for c in contexts}
    assert matched["unpinned"] is True
    assert matched["callbackOnly"] is True
    assert matched["allowsNone"] is True
    assert matched["noAlgorithmsOption"] is True
    assert matched["pinned"] is False
    assert matched["sharedOptions"] is False
    assert matched["readOnly"] is False


def test_jwt_none_alg_typescript_jose() -> None:
    rule = _rule()
    src = (
        "export async function unsafe(token: string) {\n"
        "  return await jwtVerify(token, key);\n"
        "}\n"
        "export async function safe(token: string) {\n"
        "  return await jwtVerify(token, key, { algorithms: ['RS256'] });\n"
        "}\n"
    )
    contexts = extract_rule_contexts(src, "typescript", "src/auth.ts")
    matched = {c.function_name: rule.ast_match(c) for c in contexts}
    assert matched == {"unsafe": True, "safe": False}


def test_jwt_none_alg_prompt_with_empty_signals() -> None:
    rule = _rule()
    (context,) = extract_rule_contexts(
        "def check(token):\n    return jwt.decode(token, SECRET)\n", "python", "a.py"
    )
    prompt = rule.build_prompt(context)
    assert "jwt_none_alg" in prompt and "CWE-347" in prompt
    assert "jwt.decode(token, SECRET)" in prompt
