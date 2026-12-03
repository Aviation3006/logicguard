import asyncio
import json
from typing import Any

import httpx
import pytest

from logicguard.core.models import RuleContext, Severity
from logicguard.providers.base import ProviderConfigError, ProviderResponseError
from logicguard.providers.ollama import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_KEEP_ALIVE,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_NUM_CTX,
    DEFAULT_OLLAMA_NUM_PREDICT,
    DEFAULT_OLLAMA_TEMPERATURE,
    DEFAULT_OLLAMA_TIMEOUT,
    OllamaProvider,
)
from logicguard.rules.base import BaseRule


class _SampleRule(BaseRule):
    rule_id = "silent-except"
    title = "Silent exception swallowing"
    default_severity = Severity.MEDIUM
    cwe_id = "CWE-390"
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return True

    def build_prompt(self, context: RuleContext) -> str:
        return f"Inspect {context.function_name}:\n{context.source_snippet}"


def _sample_context() -> RuleContext:
    return RuleContext(
        file_path="svc.py",
        language="python",
        function_name="sync_data",
        source_snippet=(
            "def sync_data():\n    try:\n        pass\n    except Exception:\n        pass"
        ),
    )


def test_ollama_defaults_tuned_for_6gb_vram_and_env_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11435")
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        finding_payload = {
            "is_vulnerable": True,
            "finding": {
                "rule_id": "silent-except",
                "title": "Silent exception swallowing",
                "severity": "MEDIUM",
                "confidence": 0.85,
                "file_path": "svc.py",
                "start_line": 10,
                "end_line": 14,
                "explanation": "Bare except passes silently.",
                "remediation": "Log and re-raise unexpected exceptions.",
                "cwe_id": "CWE-390",
            },
        }
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(finding_payload)}},
        )

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    assert provider.model == DEFAULT_OLLAMA_MODEL
    assert provider.timeout == DEFAULT_OLLAMA_TIMEOUT
    assert provider.provider_id == f"ollama:{DEFAULT_OLLAMA_MODEL}"

    ctx = _sample_context()
    finding = provider.verify(ctx, _SampleRule())
    assert finding is not None
    assert finding.rule_id == "silent-except"
    assert captured["url"] == "http://127.0.0.1:11435/api/chat"
    assert captured["body"]["model"] == DEFAULT_OLLAMA_MODEL
    assert captured["body"]["stream"] is False
    assert captured["body"]["keep_alive"] == DEFAULT_OLLAMA_KEEP_ALIVE
    assert captured["body"]["options"]["num_ctx"] == DEFAULT_OLLAMA_NUM_CTX
    assert captured["body"]["options"]["num_predict"] == DEFAULT_OLLAMA_NUM_PREDICT
    assert captured["body"]["options"]["temperature"] == DEFAULT_OLLAMA_TEMPERATURE
    assert "properties" in captured["body"]["format"]
    assert captured["body"]["messages"][0]["role"] == "system"
    assert captured["body"]["messages"][1]["role"] == "user"


def test_ollama_async_malformed_json_raises_provider_response_error() -> None:
    def bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "Here is my analysis: {broken"}},
        )

    provider = OllamaProvider(async_transport=httpx.MockTransport(bad_json))
    ctx = RuleContext(
        file_path="svc.py",
        language="python",
        function_name="sync_data",
        source_snippet="def sync_data(): pass",
    )
    with pytest.raises(ProviderResponseError):
        asyncio.run(provider.averify(ctx, _SampleRule()))


def test_ollama_blank_env_host_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "   ")
    provider = OllamaProvider()
    assert provider.base_url == DEFAULT_OLLAMA_BASE_URL


def test_ollama_env_host_with_scheme_and_explicit_base_url_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "https://ollama.internal:11434/")
    from_env = OllamaProvider()
    assert from_env.base_url == "https://ollama.internal:11434"

    override = OllamaProvider(base_url="http://localhost:22434/")
    assert override.base_url == "http://localhost:22434"


def test_ollama_safe_response_returns_none() -> None:
    def safe_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"is_vulnerable": False, "finding": None}),
                }
            },
        )

    provider = OllamaProvider(transport=httpx.MockTransport(safe_handler))
    assert provider.verify(_sample_context(), _SampleRule()) is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": "not-a-dict"},
        {"message": {}},
        {"message": {"role": "assistant", "content": 123}},
        {"message": {"role": "assistant", "content": ""}},
        {"message": {"role": "assistant", "content": "   \n\t "}},
    ],
)
def test_ollama_missing_or_non_string_message_content_raises_error(
    payload: dict[str, Any],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderResponseError):
        provider.verify(_sample_context(), _SampleRule())


def test_ollama_invalid_generation_options_raise_config_error() -> None:
    with pytest.raises(ProviderConfigError):
        OllamaProvider(num_ctx=0)
    with pytest.raises(ProviderConfigError):
        OllamaProvider(num_ctx=True)
    with pytest.raises(ProviderConfigError):
        OllamaProvider(num_predict=0)
    with pytest.raises(ProviderConfigError):
        OllamaProvider(num_predict=True)
    for bad_temp in (-0.1, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ProviderConfigError):
            OllamaProvider(temperature=bad_temp)
    with pytest.raises(ProviderConfigError):
        OllamaProvider(keep_alive="   ")
