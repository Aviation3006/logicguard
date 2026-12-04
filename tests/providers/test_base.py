import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, Field, ValidationError

from logicguard.core.models import Finding, RuleContext, Severity
from logicguard.providers.base import (
    SYSTEM_PROMPT,
    HTTPJSONProvider,
    OfflineASTProvider,
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderResponseError,
    VerificationResponse,
    build_strict_json_schema,
)
from logicguard.rules.base import BaseRule


class _DummyRule(BaseRule):
    rule_id = "dummy-auth"
    title = "Missing auth check"
    default_severity = Severity.HIGH
    cwe_id = ""
    description = "Route lacks authorization check."
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return "delete" in context.source_snippet

    def build_prompt(self, context: RuleContext) -> str:
        return f"Check {context.function_name}"


class _EchoHTTPProvider(HTTPJSONProvider):
    provider_name = "echo"

    def _build_request(
        self, context: RuleContext, rule: BaseRule
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return (
            f"{self.base_url}/verify",
            {"Content-Type": "application/json"},
            {"prompt": rule.build_prompt(context)},
        )

    def _parse_response(self, payload: dict[str, Any]) -> Finding | None:
        return self._validate_verification(payload)


def _sample_context(*, source_snippet: str = "def remove_user(): delete()") -> RuleContext:
    return RuleContext(
        file_path="routes.py",
        language="python",
        function_name="remove_user",
        source_snippet=source_snippet,
    )


def test_build_strict_json_schema_enforces_required_and_no_additional_props() -> None:
    schema = build_strict_json_schema(VerificationResponse)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"is_vulnerable", "finding"}
    finding_def = schema["$defs"]["VerificationFinding"]
    assert finding_def["additionalProperties"] is False
    assert set(finding_def["required"]) == set(finding_def["properties"])


def test_build_strict_json_schema_handles_nested_objects_and_property_named_properties() -> None:
    class _Nested(BaseModel):
        properties: str
        count: int = 1

    class _Container(BaseModel):
        items_list: list[_Nested] = Field(default_factory=list)

    schema = build_strict_json_schema(_Container)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["items_list"]
    nested_def = schema["$defs"]["_Nested"]
    assert nested_def["additionalProperties"] is False
    assert set(nested_def["required"]) == {"properties", "count"}
    assert nested_def["properties"]["properties"]["type"] == "string"


def test_verification_response_rejects_vulnerable_without_finding_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        VerificationResponse.model_validate({"is_vulnerable": True, "finding": None})
    with pytest.raises(ValidationError):
        VerificationResponse.model_validate({"is_vulnerable": False, "extra": 1})


def test_system_prompt_specifies_json_contract() -> None:
    assert "is_vulnerable" in SYSTEM_PROMPT
    assert "finding" in SYSTEM_PROMPT


def test_offline_ast_provider_synthesizes_finding_and_coerces_blank_cwe() -> None:
    provider = OfflineASTProvider()
    assert provider.provider_id == "offline-ast"
    assert provider.model == "deterministic"
    rule = _DummyRule()
    matched_ctx = RuleContext(
        file_path="routes.py",
        language="python",
        function_name="remove_user",
        source_snippet="def remove_user(): delete()",
        ast_signals={"start_line": 12, "end_line": 14},
    )
    finding = provider.verify(matched_ctx, rule)
    assert finding is not None
    assert finding.rule_id == "dummy-auth"
    assert finding.severity == Severity.HIGH
    assert finding.confidence == 0.5
    assert finding.start_line == 12
    assert finding.end_line == 14
    assert finding.cwe_id is None

    unmatched_ctx = RuleContext(
        file_path="routes.py",
        language="python",
        function_name="ping",
        source_snippet="def ping(): return 'ok'",
    )
    assert asyncio.run(provider.averify(matched_ctx, rule)) == finding
    assert asyncio.run(provider.averify(unmatched_ctx, rule)) is None


def test_offline_ast_provider_clamps_lines_and_respects_language_and_cwe() -> None:
    class _CWERule(_DummyRule):
        cwe_id = "  CWE-862  "
        description = ""

    provider = OfflineASTProvider()
    rule = _CWERule()

    wrong_lang = RuleContext(
        file_path="routes.js",
        language="javascript",
        function_name="removeUser",
        source_snippet="function removeUser() { delete(); }",
    )
    assert provider.verify(wrong_lang, rule) is None

    bad_lines_ctx = RuleContext(
        file_path="routes.py",
        language="python",
        function_name="remove_user",
        source_snippet="def remove_user(): delete()",
        ast_signals={"start_line": 0, "end_line": -5},
    )
    finding = provider.verify(bad_lines_ctx, rule)
    assert finding is not None
    assert finding.start_line == 1
    assert finding.end_line == 1
    assert finding.cwe_id == "CWE-862"
    assert len(finding.explanation) >= 1
    assert len(finding.remediation) >= 1

    inverted_lines_ctx = RuleContext(
        file_path="routes.py",
        language="python",
        function_name="remove_user",
        source_snippet="def remove_user(): delete()",
        ast_signals={"start_line": 15, "end_line": 3},
    )
    finding2 = provider.verify(inverted_lines_ctx, rule)
    assert finding2 is not None
    assert finding2.start_line == 15
    assert finding2.end_line == 15


def test_http_json_provider_exponential_backoff_on_429_and_5xx() -> None:
    attempts = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        if attempts == 2:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json={"is_vulnerable": False, "finding": None})

    with _EchoHTTPProvider(
        model="test-model",
        base_url="https://example.test/",
        max_retries=3,
        backoff_base=0.5,
        jitter=False,
        transport=httpx.MockTransport(handler),
        sleep_fn=delays.append,
    ) as provider:
        assert provider.provider_id == "echo:test-model"
        assert provider.base_url == "https://example.test"
        assert provider.verify(_sample_context(), _DummyRule()) is None
    assert attempts == 3
    assert delays == [0.5, 1.0]


def test_http_json_provider_exhausted_429_raises_rate_limit_and_400_no_retry() -> None:
    attempts_429 = 0

    def always_429(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_429
        attempts_429 += 1
        return httpx.Response(429, json={"error": "still limited"})

    async def no_sleep(_: float) -> None:
        return None

    async def run_429() -> None:
        async with _EchoHTTPProvider(
            model="test-model",
            base_url="https://example.test",
            max_retries=2,
            backoff_base=0.1,
            jitter=False,
            async_transport=httpx.MockTransport(always_429),
            async_sleep_fn=no_sleep,
        ) as provider_429:
            with pytest.raises(ProviderRateLimitError) as exc_429:
                await provider_429.averify(ctx, _DummyRule())
            assert exc_429.value.status_code == 429

    ctx = _sample_context()
    asyncio.run(run_429())
    assert attempts_429 == 3

    attempts_400 = 0

    def always_400(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_400
        attempts_400 += 1
        return httpx.Response(400, json={"error": "bad request"})

    with _EchoHTTPProvider(
        model="test-model",
        base_url="https://example.test",
        max_retries=3,
        transport=httpx.MockTransport(always_400),
    ) as provider_400:
        with pytest.raises(ProviderResponseError) as exc_400:
            provider_400.verify(ctx, _DummyRule())
        assert exc_400.value.status_code == 400
    assert attempts_400 == 1


def test_http_json_provider_retry_after_cap_and_transport_error_retry() -> None:
    delays: list[float] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "120"}, json={"error": "slow down"})
        if attempts == 2:
            raise httpx.ConnectError("transient failure", request=request)
        if attempts == 3:
            return httpx.Response(502, headers={"Retry-After": "not-a-number"}, text="bad gateway")
        return httpx.Response(
            200,
            json={
                "is_vulnerable": True,
                "finding": {
                    "rule_id": "dummy-auth",
                    "title": "Missing auth check",
                    "severity": "HIGH",
                    "confidence": 0.9,
                    "file_path": "routes.py",
                    "start_line": 1,
                    "end_line": 1,
                    "explanation": "Deletes without auth check.",
                    "remediation": "Add auth dependency.",
                    "cwe_id": None,
                },
            },
        )

    with _EchoHTTPProvider(
        model="test-model",
        base_url="https://example.test",
        max_retries=3,
        backoff_base=0.5,
        backoff_max=5.0,
        jitter=False,
        transport=httpx.MockTransport(handler),
        sleep_fn=delays.append,
    ) as provider:
        finding = provider.verify(_sample_context(), _DummyRule())
    assert type(finding) is Finding
    assert finding.rule_id == "dummy-auth"
    assert attempts == 4
    assert delays == [5.0, 1.0, 2.0]


def test_http_json_provider_exhausted_5xx_and_transport_errors_and_invalid_json() -> None:
    def always_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    with _EchoHTTPProvider(
        model="m",
        base_url="https://example.test",
        max_retries=1,
        backoff_base=0.0,
        jitter=False,
        transport=httpx.MockTransport(always_500),
        sleep_fn=lambda _: None,
    ) as provider_500:
        with pytest.raises(ProviderResponseError) as exc_500:
            provider_500.verify(_sample_context(), _DummyRule())
        assert exc_500.value.status_code == 500

    def always_transport_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with _EchoHTTPProvider(
        model="m",
        base_url="https://example.test",
        max_retries=1,
        backoff_base=0.0,
        jitter=False,
        transport=httpx.MockTransport(always_transport_err),
        sleep_fn=lambda _: None,
    ) as provider_net:
        with pytest.raises(ProviderResponseError) as exc_net:
            provider_net.verify(_sample_context(), _DummyRule())
        assert exc_net.value.status_code is None

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-json")

    with (
        _EchoHTTPProvider(
            model="m",
            base_url="https://example.test",
            transport=httpx.MockTransport(bad_json_handler),
        ) as provider_bad_json,
        pytest.raises(ProviderResponseError),
    ):
        provider_bad_json.verify(_sample_context(), _DummyRule())


def test_http_json_provider_protected_post_helpers_and_validate_verification() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"echo": body})

    async def run() -> None:
        async with _EchoHTTPProvider(
            model="m",
            base_url="https://example.test",
            transport=httpx.MockTransport(handler),
            async_transport=httpx.MockTransport(handler),
        ) as provider:
            sync_res = provider._post_sync("https://example.test/v", {}, {"hello": "sync"})
            async_res = await provider._post_async("https://example.test/v", {}, {"hello": "async"})
            assert sync_res == {"echo": {"hello": "sync"}}
            assert async_res == {"echo": {"hello": "async"}}
            assert (
                provider._validate_verification(
                    json.dumps({"is_vulnerable": False, "finding": None})
                )
                is None
            )
            with pytest.raises(ProviderResponseError):
                provider._validate_verification("{bad")
            with pytest.raises(ProviderResponseError):
                provider._validate_verification({"is_vulnerable": True, "finding": None})
            provider.close()

    asyncio.run(run())


def test_http_json_provider_rejects_invalid_config_and_supports_jitter() -> None:
    with pytest.raises(ProviderConfigError):
        _EchoHTTPProvider(model=" ", base_url="https://example.test")
    with pytest.raises(ProviderConfigError):
        _EchoHTTPProvider(model="m", base_url="")
    with pytest.raises(ProviderConfigError):
        _EchoHTTPProvider(model="m", base_url="https://example.test", timeout=0)
    with pytest.raises(ProviderConfigError):
        _EchoHTTPProvider(model="m", base_url="https://example.test", max_retries=-1)

    delays: list[float] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"is_vulnerable": False, "finding": None})

    with _EchoHTTPProvider(
        model="m",
        base_url="https://example.test",
        backoff_base=1.0,
        backoff_max=2.0,
        jitter=True,
        transport=httpx.MockTransport(handler),
        sleep_fn=delays.append,
    ) as provider:
        assert provider.verify(_sample_context(), _DummyRule()) is None
    assert len(delays) == 1
    assert 1.0 <= delays[0] <= 2.0


def test_create_provider_factory_dispatches_and_offline_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from logicguard.providers import (
        AnthropicProvider,
        OllamaProvider,
        OpenRouterProvider,
        ProviderConfigError,
        create_provider,
    )

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    offline = create_provider("openrouter", offline_only=True)
    assert isinstance(offline, OfflineASTProvider)

    ollama = create_provider("ollama", model="llama3.1:8b")
    assert isinstance(ollama, OllamaProvider)
    assert ollama.provider_id == "ollama:llama3.1:8b"

    openrouter = create_provider(
        "openrouter", api_key="or-key", model="anthropic/claude-3.5-sonnet"
    )
    assert isinstance(openrouter, OpenRouterProvider)
    assert openrouter.provider_id == "openrouter:anthropic/claude-3.5-sonnet"

    anthropic = create_provider("anthropic", api_key="ant-key", timeout=45.0)
    assert isinstance(anthropic, AnthropicProvider)
    assert anthropic.timeout == 45.0

    with pytest.raises(ProviderConfigError):
        create_provider("unknown-provider")


def test_http_json_provider_invalid_url_raises_config_error_sync_and_async() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"is_vulnerable": False, "finding": None})

    async def run() -> None:
        async with _EchoHTTPProvider(
            model="m",
            base_url="http://[::1",
            transport=httpx.MockTransport(handler),
            async_transport=httpx.MockTransport(handler),
        ) as provider:
            with pytest.raises(ProviderConfigError, match="invalid URL"):
                provider.verify(_sample_context(), _DummyRule())
            with pytest.raises(ProviderConfigError, match="invalid URL"):
                await provider.averify(_sample_context(), _DummyRule())

    asyncio.run(run())


def test_http_json_provider_non_object_json_payload_and_client_ownership() -> None:
    def array_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[])

    with (
        _EchoHTTPProvider(
            model="m",
            base_url="https://example.test",
            transport=httpx.MockTransport(array_handler),
        ) as provider,
        pytest.raises(ProviderResponseError, match="non-object JSON payload"),
    ):
        provider.verify(_sample_context(), _DummyRule())

    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"is_vulnerable": False, "finding": None})

    ext_client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    ext_async_client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))

    async def run_ownership() -> None:
        provider_ext = _EchoHTTPProvider(
            model="m",
            base_url="https://example.test",
            client=ext_client,
            async_client=ext_async_client,
        )
        assert provider_ext.verify(_sample_context(), _DummyRule()) is None
        assert await provider_ext.averify(_sample_context(), _DummyRule()) is None
        provider_ext.close()
        await provider_ext.aclose()
        assert not ext_client.is_closed
        assert not ext_async_client.is_closed
        await ext_async_client.aclose()

        provider_owned = _EchoHTTPProvider(
            model="m",
            base_url="https://example.test",
            transport=httpx.MockTransport(ok_handler),
            async_transport=httpx.MockTransport(ok_handler),
        )
        assert provider_owned.verify(_sample_context(), _DummyRule()) is None
        assert await provider_owned.averify(_sample_context(), _DummyRule()) is None
        assert provider_owned._client is not None
        assert provider_owned._async_client is not None
        provider_owned.close()
        await provider_owned.aclose()
        assert provider_owned._client is None
        assert provider_owned._async_client is None

    try:
        asyncio.run(run_ownership())
    finally:
        ext_client.close()


def test_provider_validation_helpers_bool_rejection_and_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logicguard.providers as providers_pkg
    from logicguard.providers.base import resolve_api_key, validate_temperature

    assert "DEFAULT_ANTHROPIC_TIMEOUT" in providers_pkg.__all__
    assert "DEFAULT_OPENROUTER_TIMEOUT" in providers_pkg.__all__

    monkeypatch.setenv("TEST_PROVIDER_KEY", "  env-secret  ")
    assert resolve_api_key(None, env_var="TEST_PROVIDER_KEY", provider_name="Test") == "env-secret"
    assert (
        resolve_api_key("  direct-secret ", env_var="TEST_PROVIDER_KEY", provider_name="Test")
        == "direct-secret"
    )
    with pytest.raises(ProviderConfigError):
        resolve_api_key("   ", env_var="TEST_PROVIDER_KEY", provider_name="Test")
    monkeypatch.delenv("TEST_PROVIDER_KEY", raising=False)
    with pytest.raises(ProviderConfigError):
        resolve_api_key(None, env_var="TEST_PROVIDER_KEY", provider_name="Test")

    assert validate_temperature(0, provider_name="Test") == 0.0
    assert validate_temperature(0.7, provider_name="Test") == 0.7
    for bad_temp in (-0.1, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ProviderConfigError):
            validate_temperature(bad_temp, provider_name="Test")

    for bad_retries in (True, False, -1):
        with pytest.raises(ProviderConfigError):
            _EchoHTTPProvider(
                model="m",
                base_url="https://example.test",
                max_retries=bad_retries,
            )
