"""Local Ollama provider tuned for 6GB VRAM quantized 7B-8B models."""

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
    validate_temperature,
)
from logicguard.rules.base import BaseRule

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"
DEFAULT_OLLAMA_NUM_CTX = 4096
DEFAULT_OLLAMA_NUM_PREDICT = 512
DEFAULT_OLLAMA_TEMPERATURE = 0.0
DEFAULT_OLLAMA_KEEP_ALIVE = "5m"
DEFAULT_OLLAMA_TIMEOUT = 120.0


def _resolve_ollama_base_url(base_url: str | None) -> str:
    if base_url is not None:
        candidate = base_url.strip()
    else:
        env_host = (os.environ.get("OLLAMA_HOST") or "").strip()
        candidate = env_host if env_host else DEFAULT_OLLAMA_BASE_URL

    if candidate and "://" not in candidate:
        return f"http://{candidate}"
    return candidate


class OllamaProvider(HTTPJSONProvider):
    """Ollama /api/chat provider with 6GB VRAM defaults and strict JSON schema format."""

    provider_name: ClassVar[str] = "ollama"

    def __init__(
        self,
        *,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str | None = None,
        num_ctx: int = DEFAULT_OLLAMA_NUM_CTX,
        num_predict: int = DEFAULT_OLLAMA_NUM_PREDICT,
        temperature: float = DEFAULT_OLLAMA_TEMPERATURE,
        keep_alive: str = DEFAULT_OLLAMA_KEEP_ALIVE,
        timeout: float = DEFAULT_OLLAMA_TIMEOUT,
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
        if isinstance(num_ctx, bool) or num_ctx <= 0:
            raise ProviderConfigError("Ollama num_ctx must be positive")
        if isinstance(num_predict, bool) or num_predict <= 0:
            raise ProviderConfigError("Ollama num_predict must be positive")
        validated_temperature = validate_temperature(temperature, provider_name="Ollama")
        cleaned_keep_alive = keep_alive.strip()
        if not cleaned_keep_alive:
            raise ProviderConfigError("Ollama keep_alive must not be blank")

        resolved_url = _resolve_ollama_base_url(base_url)
        super().__init__(
            model=model,
            base_url=resolved_url,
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
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.temperature = validated_temperature
        self.keep_alive = cleaned_keep_alive
        self._schema = build_strict_json_schema(VerificationResponse)

    def _build_request(
        self, context: RuleContext, rule: BaseRule
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build an Ollama /api/chat request enforcing VerificationResponse JSON schema."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": rule.build_prompt(context)},
            ],
            "stream": False,
            "format": self._schema,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        return (
            f"{self.base_url}/api/chat",
            {"Content-Type": "application/json"},
            payload,
        )

    def _parse_response(self, payload: dict[str, Any]) -> Finding | None:
        """Extract and strictly validate assistant message content from /api/chat JSON."""
        message = payload.get("message")
        if not isinstance(message, dict):
            raise ProviderResponseError("ollama response missing 'message' object")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("ollama response missing string 'message.content'")
        return self._validate_verification(content)
