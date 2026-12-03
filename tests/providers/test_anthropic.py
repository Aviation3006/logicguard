import asyncio
import json
from typing import Any

import httpx
import pytest

from logicguard.core.models import RuleContext, Severity
from logicguard.providers.anthropic import (
    ANTHROPIC_API_VERSION,
    DEFAULT_ANTHROPIC_MODEL,
    AnthropicProvider,
)
from logicguard.providers.base import ProviderConfigError, ProviderResponseError
from logicguard.rules.base import BaseRule


class _Rule(BaseRule):
    rule_id = "toctou"
    title = "TOCTOU race condition"
    default_severity = Severity.HIGH
    cwe_id = "CWE-367"
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return True

    def build_prompt(self, context: RuleContext) -> str:
        return f"Check {context.function_name}"


def test_anthropic_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderConfigError):
        AnthropicProvider()


def test_anthropic_forced_tool_use_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test-key")
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["x_api_key"] = request.headers.get("x-api-key")
        captured["version"] = request.headers.get("anthropic-version")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "tool_use",
                        "name": "submit_verification",
                        "input": {"is_vulnerable": False, "finding": None},
                    }
                ]
            },
        )

    provider = AnthropicProvider(
        transport=httpx.MockTransport(handler),
        async_transport=httpx.MockTransport(handler),
    )
    assert provider.provider_id == f"anthropic:{DEFAULT_ANTHROPIC_MODEL}"
    ctx = RuleContext(
        file_path="fs.py",
        language="python",
        function_name="write_safe",
        source_snippet="def write_safe(): pass",
    )
    assert provider.verify(ctx, _Rule()) is None
    assert asyncio.run(provider.averify(ctx, _Rule())) is None
    assert captured["url"].endswith("/v1/messages")
    assert captured["x_api_key"] == "ant-test-key"
    assert captured["version"] == ANTHROPIC_API_VERSION
    assert captured["body"]["tool_choice"] == {"type": "tool", "name": "submit_verification"}
    assert "properties" in captured["body"]["tools"][0]["input_schema"]


def test_anthropic_missing_tool_use_or_invalid_schema_raises_response_error() -> None:
    def no_tool_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"content": [{"type": "text", "text": "plain text"}]})

    provider = AnthropicProvider(api_key="ant-key", transport=httpx.MockTransport(no_tool_handler))
    ctx = RuleContext(
        file_path="fs.py",
        language="python",
        function_name="write_safe",
        source_snippet="def write_safe(): pass",
    )
    with pytest.raises(ProviderResponseError):
        provider.verify(ctx, _Rule())

    def bad_schema_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "tool_use",
                        "name": "submit_verification",
                        "input": {
                            "is_vulnerable": True,
                            "finding": {
                                "rule_id": "toctou",
                                "title": "TOCTOU",
                                "severity": "HIGH",
                                "confidence": 1.8,
                                "file_path": "fs.py",
                                "start_line": 1,
                                "end_line": 2,
                                "explanation": "Race.",
                                "remediation": "Lock.",
                                "cwe_id": "CWE-367",
                            },
                        },
                    }
                ]
            },
        )

    bad_provider = AnthropicProvider(
        api_key="ant-key", transport=httpx.MockTransport(bad_schema_handler)
    )
    with pytest.raises(ProviderResponseError):
        bad_provider.verify(ctx, _Rule())
