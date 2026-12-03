"""OpenRouter chat completions provider with strict JSON schema and 400 fallback."""

import math
import os
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar

import httpx

from logicguard.core.models import Finding, RuleContext
from logicguard.providers.base import (
    SYSTEM_PROMPT,
    HTTPJSONProvider,
    ProviderConfigError,
    ProviderResponseError,
    VerificationResponse,
    build_strict_json_schema,
)
from logicguard.rules.base import BaseRule

DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_TIMEOUT = 60.0


def _resolve_api_key(api_key: str | None, env_var: str, label: str) -> str:
    raw = api_key if api_key is not None else os.environ.get(env_var, "")
    cleaned = raw.strip()
    if not cleaned:
        raise ProviderConfigError(
            f"{label} API key is required (pass api_key or set {env_var})"
        )
    return cleaned


def _strip_markdown_fences(raw: str) -> str:
    text = raw.strip()
    if not text.startswith("```"):
        return text
    first_newline = text.find("\n")
    if first_newline != -1:
        text = text[first_newline + 1 :]
    else:
        text = text[3:]
        if text[:4].lower() == "json" and (len(text) == 4 or text[4].isspace()):
            text = text[4:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


class OpenRouterProvider(HTTPJSONProvider):
    """OpenRouter /chat/completions provider with strict schema and plain-JSON fallback."""

    provider_name: ClassVar[str] = "openrouter"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_OPENROUTER_MODEL,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        temperature: float = 0.0,
        timeout: float = DEFAULT_OPENROUTER_TIMEOUT,
        max_retries: int = 3,
        backoff_base: float = 1.0,
        backoff_max: float = 30.0,
        jitter: bool = True,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        async_sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        resolved_key = _resolve_api_key(api_key, "OPENROUTER_API_KEY", "OpenRouter")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ProviderConfigError("OpenRouter temperature must be a non-negative finite number")

        super().__init__(
            model=model,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            backoff_base=backoff_base,
            backoff_max=backoff_max,
            jitter=jitter,
            transport=transport,
            async_transport=async_transport,
            client=client,
            async_client=async_client,
            sleep_fn=sleep_fn,
            async_sleep_fn=async_sleep_fn,
        )
        self._api_key = resolved_key
        self.temperature = temperature
        self._schema = build_strict_json_schema(VerificationResponse)

    def _build_chat_request(
        self,
        context: RuleContext,
        rule: BaseRule,
        *,
        use_strict_schema: bool,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": rule.build_prompt(context)},
            ],
            "temperature": self.temperature,
        }
        if use_strict_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "verification_response",
                    "strict": True,
                    "schema": self._schema,
                },
            }
        return (
            f"{self.base_url}/chat/completions",
            {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            payload,
        )

    def _build_request(
        self, context: RuleContext, rule: BaseRule
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build an OpenRouter /chat/completions request enforcing strict JSON schema."""
        return self._build_chat_request(context, rule, use_strict_schema=True)

    def _parse_response(
        self, payload: dict[str, Any], *, strip_fences: bool = False
    ) -> Finding | None:
        """Extract and validate VerificationResponse from choices[0].message."""
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderResponseError("openrouter response missing 'choices[0]' object")

        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ProviderResponseError("openrouter response missing 'choices[0].message' object")

        refusal = message.get("refusal")
        if refusal is not None and str(refusal).strip():
            raise ProviderResponseError(f"openrouter model refused request: {refusal}")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("openrouter response missing string 'message.content'")

        cleaned = _strip_markdown_fences(content) if strip_fences else content
        return self._validate_verification(cleaned)

    def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        """Verify synchronously, falling back once to plain JSON on HTTP 400 schema rejection."""
        url, headers, payload = self._build_chat_request(context, rule, use_strict_schema=True)
        try:
            response_payload = self._post_sync(url, headers, payload)
        except ProviderResponseError as exc:
            if exc.status_code != 400:
                raise
            fb_url, fb_headers, fb_payload = self._build_chat_request(
                context, rule, use_strict_schema=False
            )
            fb_response = self._post_sync(fb_url, fb_headers, fb_payload)
            return self._parse_response(fb_response, strip_fences=True)
        return self._parse_response(response_payload)

    async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        """Verify asynchronously, falling back once to plain JSON on HTTP 400 schema rejection."""
        url, headers, payload = self._build_chat_request(context, rule, use_strict_schema=True)
        try:
            response_payload = await self._post_async(url, headers, payload)
        except ProviderResponseError as exc:
            if exc.status_code != 400:
                raise
            fb_url, fb_headers, fb_payload = self._build_chat_request(
                context, rule, use_strict_schema=False
            )
            fb_response = await self._post_async(fb_url, fb_headers, fb_payload)
            return self._parse_response(fb_response, strip_fences=True)
        return self._parse_response(response_payload)
