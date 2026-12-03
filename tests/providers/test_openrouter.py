import asyncio
import json
from typing import Any

import httpx
import pytest

from logicguard.core.models import RuleContext, Severity
from logicguard.providers.base import ProviderConfigError, ProviderResponseError
from logicguard.providers.openrouter import DEFAULT_OPENROUTER_MODEL, OpenRouterProvider
from logicguard.rules.base import BaseRule


class _Rule(BaseRule):
    rule_id = "idor"
    title = "Insecure direct object reference"
    default_severity = Severity.HIGH
    cwe_id = "CWE-639"
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return True

    def build_prompt(self, context: RuleContext) -> str:
        return f"Check {context.function_name}"


def test_openrouter_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ProviderConfigError):
        OpenRouterProvider()


def test_openrouter_sync_strict_schema_and_async_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    captured: dict[str, Any] = {}
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        payload = {
            "is_vulnerable": True,
            "finding": {
                "rule_id": "idor",
                "title": "Insecure direct object reference",
                "severity": "HIGH",
                "confidence": 0.91,
                "file_path": "api.py",
                "start_line": 5,
                "end_line": 9,
                "explanation": "Fetches user record without ownership check.",
                "remediation": "Verify current_user.id == record.owner_id.",
                "cwe_id": "CWE-639",
            },
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    async def no_sleep(_: float) -> None:
        return None

    provider = OpenRouterProvider(
        jitter=False,
        async_transport=httpx.MockTransport(handler),
        async_sleep_fn=no_sleep,
    )
    assert provider.provider_id == f"openrouter:{DEFAULT_OPENROUTER_MODEL}"
    ctx = RuleContext(
        file_path="api.py",
        language="python",
        function_name="get_doc",
        source_snippet="def get_doc(): pass",
    )
    finding = asyncio.run(provider.averify(ctx, _Rule()))
    assert finding is not None
    assert finding.cwe_id == "CWE-639"
    assert attempts == 2
    assert captured["url"].endswith("/chat/completions")
    assert captured["auth"] == "Bearer or-test-key"
    assert captured["body"]["response_format"]["type"] == "json_schema"
    assert captured["body"]["response_format"]["json_schema"]["strict"] is True


def test_openrouter_refusal_raises_provider_response_error() -> None:
    def refusal_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": None, "refusal": "Policy refusal"}}]},
        )

    provider = OpenRouterProvider(
        api_key="or-key",
        transport=httpx.MockTransport(refusal_handler),
    )
    ctx = RuleContext(
        file_path="api.py",
        language="python",
        function_name="get_doc",
        source_snippet="def get_doc(): pass",
    )
    with pytest.raises(ProviderResponseError):
        provider.verify(ctx, _Rule())


def test_openrouter_400_strict_schema_rejected_falls_back_to_plain_json_with_fences() -> None:
    requests_seen: list[dict[str, Any]] = []

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        if "response_format" in body:
            return httpx.Response(
                400, json={"error": {"message": "response_format json_schema unsupported"}}
            )
        fenced = (
            "```json\n"
            + json.dumps(
                {
                    "is_vulnerable": True,
                    "finding": {
                        "rule_id": "idor",
                        "title": "Insecure direct object reference",
                        "severity": "HIGH",
                        "confidence": 0.88,
                        "file_path": "api.py",
                        "start_line": 5,
                        "end_line": 9,
                        "explanation": "Missing ownership check.",
                        "remediation": "Verify owner.",
                        "cwe_id": "CWE-639",
                    },
                }
            )
            + "\n```"
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": fenced}}]})

    provider = OpenRouterProvider(
        api_key="or-key",
        transport=httpx.MockTransport(fallback_handler),
        async_transport=httpx.MockTransport(fallback_handler),
    )
    ctx = RuleContext(
        file_path="api.py",
        language="python",
        function_name="get_doc",
        source_snippet="def get_doc(): pass",
    )
    finding = provider.verify(ctx, _Rule())
    assert finding is not None
    assert finding.rule_id == "idor"
    assert len(requests_seen) == 2
    assert "response_format" in requests_seen[0]
    assert "response_format" not in requests_seen[1]

    requests_seen.clear()
    async_finding = asyncio.run(provider.averify(ctx, _Rule()))
    assert async_finding is not None
    assert len(requests_seen) == 2


def test_openrouter_non_400_does_not_fallback_and_bad_fallback_json_raises() -> None:
    requests_401: list[dict[str, Any]] = []

    def unauthorized_handler(request: httpx.Request) -> httpx.Response:
        requests_401.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(401, json={"error": "invalid api key"})

    ctx = RuleContext(
        file_path="api.py",
        language="python",
        function_name="get_doc",
        source_snippet="def get_doc(): pass",
    )
    provider_401 = OpenRouterProvider(
        api_key="bad-key",
        transport=httpx.MockTransport(unauthorized_handler),
    )
    with pytest.raises(ProviderResponseError) as exc_401:
        provider_401.verify(ctx, _Rule())
    assert exc_401.value.status_code == 401
    assert len(requests_401) == 1

    def bad_fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "response_format" in body:
            return httpx.Response(400, json={"error": "schema unsupported"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "```json\n{bad"}}]})

    provider_bad = OpenRouterProvider(
        api_key="or-key",
        transport=httpx.MockTransport(bad_fallback_handler),
    )
    with pytest.raises(ProviderResponseError):
        provider_bad.verify(ctx, _Rule())


def test_openrouter_invalid_temperature_raises_config_error() -> None:
    for bad_temp in (-0.1, float("nan"), float("inf"), True, False):
        with pytest.raises(ProviderConfigError):
            OpenRouterProvider(api_key="or-key", temperature=bad_temp)
