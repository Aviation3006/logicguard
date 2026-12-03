"""LLM and offline AST verification providers and factory dispatch."""

from typing import Literal

from logicguard.providers.anthropic import (
    ANTHROPIC_API_VERSION,
    DEFAULT_ANTHROPIC_BASE_URL,
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_ANTHROPIC_TIMEOUT,
    AnthropicProvider,
)
from logicguard.providers.base import (
    SYSTEM_PROMPT,
    BaseProvider,
    HTTPJSONProvider,
    OfflineASTProvider,
    ProviderConfigError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    VerificationFinding,
    VerificationResponse,
    build_strict_json_schema,
)
from logicguard.providers.ollama import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_TIMEOUT,
    OllamaProvider,
)
from logicguard.providers.openrouter import (
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_OPENROUTER_TIMEOUT,
    OpenRouterProvider,
)

ProviderName = Literal["ollama", "openrouter", "anthropic"]

__all__ = [
    "ANTHROPIC_API_VERSION",
    "DEFAULT_ANTHROPIC_BASE_URL",
    "DEFAULT_ANTHROPIC_MODEL",
    "DEFAULT_ANTHROPIC_TIMEOUT",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_TIMEOUT",
    "DEFAULT_OPENROUTER_BASE_URL",
    "DEFAULT_OPENROUTER_MODEL",
    "DEFAULT_OPENROUTER_TIMEOUT",
    "SYSTEM_PROMPT",
    "AnthropicProvider",
    "BaseProvider",
    "HTTPJSONProvider",
    "OfflineASTProvider",
    "OllamaProvider",
    "OpenRouterProvider",
    "ProviderConfigError",
    "ProviderError",
    "ProviderName",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "VerificationFinding",
    "VerificationResponse",
    "build_strict_json_schema",
    "create_provider",
]


def create_provider(
    provider: str = "ollama",
    *,
    model: str | None = None,
    offline_only: bool = False,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
) -> BaseProvider:
    """Instantiate a verification provider, forcing OfflineASTProvider when offline_only=True."""
    if offline_only:
        return OfflineASTProvider()

    normalized = provider.strip().lower()
    if normalized == "ollama":
        return OllamaProvider(
            model=model if model is not None else DEFAULT_OLLAMA_MODEL,
            base_url=base_url,
            timeout=timeout if timeout is not None else DEFAULT_OLLAMA_TIMEOUT,
        )
    if normalized == "openrouter":
        return OpenRouterProvider(
            api_key=api_key,
            model=model if model is not None else DEFAULT_OPENROUTER_MODEL,
            base_url=base_url if base_url is not None else DEFAULT_OPENROUTER_BASE_URL,
            timeout=timeout if timeout is not None else DEFAULT_OPENROUTER_TIMEOUT,
        )
    if normalized == "anthropic":
        return AnthropicProvider(
            api_key=api_key,
            model=model if model is not None else DEFAULT_ANTHROPIC_MODEL,
            base_url=base_url if base_url is not None else DEFAULT_ANTHROPIC_BASE_URL,
            timeout=timeout if timeout is not None else DEFAULT_ANTHROPIC_TIMEOUT,
        )

    raise ProviderConfigError(
        f"Unsupported provider '{provider}'. Expected one of: ollama, openrouter, anthropic."
    )
