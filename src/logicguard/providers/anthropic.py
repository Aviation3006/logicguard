"""Anthropic Messages API provider using forced tool_use for structured verification."""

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

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_API_VERSION = "2023-06-01"
DEFAULT_ANTHROPIC_MAX_TOKENS = 1024
DEFAULT_ANTHROPIC_TIMEOUT = 60.0
_VERIFICATION_TOOL_NAME = "submit_verification"


class AnthropicProvider(HTTPJSONProvider):
    """Anthropic /v1/messages provider forcing a structured submit_verification tool call."""

    provider_name: ClassVar[str] = "anthropic"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        base_url: str = DEFAULT_ANTHROPIC_BASE_URL,
        max_tokens: int = DEFAULT_ANTHROPIC_MAX_TOKENS,
        temperature: float = 0.0,
        timeout: float = DEFAULT_ANTHROPIC_TIMEOUT,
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
        raw_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        cleaned_key = raw_key.strip()
        if not cleaned_key:
            raise ProviderConfigError(
                "Anthropic API key is required (pass api_key or set ANTHROPIC_API_KEY)"
            )
        if max_tokens <= 0:
            raise ProviderConfigError("Anthropic max_tokens must be positive")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ProviderConfigError("Anthropic temperature must be a non-negative finite number")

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
        self._api_key = cleaned_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._schema = build_strict_json_schema(VerificationResponse)

    def _build_request(
        self, context: RuleContext, rule: BaseRule
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build an Anthropic /v1/messages request with forced submit_verification tool use."""
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": SYSTEM_PROMPT,
            "messages": [
                {"role": "user", "content": rule.build_prompt(context)},
            ],
            "tools": [
                {
                    "name": _VERIFICATION_TOOL_NAME,
                    "description": "Submit the structured LogicGuard security verification result.",
                    "input_schema": self._schema,
                }
            ],
            "tool_choice": {"type": "tool", "name": _VERIFICATION_TOOL_NAME},
        }
        return (
            f"{self.base_url}/v1/messages",
            {
                "x-api-key": self._api_key,
                "anthropic-version": ANTHROPIC_API_VERSION,
                "Content-Type": "application/json",
            },
            payload,
        )

    def _parse_response(self, payload: dict[str, Any]) -> Finding | None:
        """Extract submit_verification tool_use input and validate via VerificationResponse."""
        content = payload.get("content")
        if not isinstance(content, list):
            raise ProviderResponseError("anthropic response missing 'content' list")

        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_use"
                and block.get("name") == _VERIFICATION_TOOL_NAME
            ):
                tool_input = block.get("input")
                if not isinstance(tool_input, dict):
                    raise ProviderResponseError(
                        "anthropic tool_use block missing object 'input'"
                    )
                return self._validate_verification(tool_input)

        raise ProviderResponseError(
            f"anthropic response missing '{_VERIFICATION_TOOL_NAME}' tool_use block"
        )
