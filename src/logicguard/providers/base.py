"""Provider base contracts, strict schema validation, HTTP retry base, and offline AST mode."""

import asyncio
import math
import os
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Any, ClassVar, NoReturn, Self

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from logicguard.core.models import Finding, RuleContext
from logicguard.rules.base import BaseRule

SYSTEM_PROMPT: str = (
    "You are LogicGuard, a senior application security auditor evaluating a candidate code "
    "snippet and git diff against a specific security rule.\n"
    "Analyze carefully for false positives and only report genuine vulnerabilities supported "
    "by the provided code and diff.\n"
    "Respond ONLY with a single JSON object conforming to the VerificationResponse schema:\n"
    '- If safe or a false positive: {"is_vulnerable": false, "finding": null}\n'
    '- If vulnerable: {"is_vulnerable": true, "finding": {"rule_id": ..., "title": ..., '
    '"severity": "LOW|MEDIUM|HIGH|CRITICAL", "confidence": 0.0-1.0, "file_path": ..., '
    '"start_line": <int >= 1>, "end_line": <int >= start_line>, "explanation": ..., '
    '"remediation": ..., "cwe_id": <string or null>}}\n'
    "Do not include markdown code fences, prose outside JSON, or extra fields."
)

_SCHEMA_MAP_KEYS: tuple[str, ...] = ("properties", "$defs", "definitions", "patternProperties")
_SCHEMA_SEQ_KEYS: tuple[str, ...] = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_NODE_KEYS: tuple[str, ...] = (
    "items",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "additionalProperties",
)


class ProviderError(RuntimeError):
    """Base exception for all provider configuration, transport, and validation failures."""


class ProviderConfigError(ProviderError):
    """Raised when provider settings or credentials are missing or invalid."""


class ProviderResponseError(ProviderError):
    """Raised when a provider returns an HTTP error, transport failure, or invalid payload."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ProviderRateLimitError(ProviderResponseError):
    """Raised when HTTP 429 rate-limit responses persist after exhausting retries."""


class VerificationFinding(Finding):
    """Strict Finding schema disallowing unexpected fields in LLM outputs."""

    model_config = ConfigDict(extra="forbid")


class VerificationResponse(BaseModel):
    """Strict top-level structured response required from LLM verification providers."""

    model_config = ConfigDict(extra="forbid")

    is_vulnerable: bool
    finding: VerificationFinding | None = None

    @model_validator(mode="after")
    def _validate_finding_presence(self) -> Self:
        if self.is_vulnerable and self.finding is None:
            raise ValueError("finding must be provided when is_vulnerable is True")
        return self


def _apply_strict_schema(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _apply_strict_schema(item)
        return
    if not isinstance(node, dict):
        return

    properties = node.get("properties")
    if node.get("type") == "object" or isinstance(properties, dict):
        node["additionalProperties"] = False
        if isinstance(properties, dict):
            node["required"] = list(properties.keys())

    for key in _SCHEMA_MAP_KEYS:
        mapping = node.get(key)
        if isinstance(mapping, dict):
            for subschema in mapping.values():
                _apply_strict_schema(subschema)

    for key in _SCHEMA_SEQ_KEYS:
        sequence = node.get(key)
        if isinstance(sequence, list):
            _apply_strict_schema(sequence)

    for key in _SCHEMA_NODE_KEYS:
        child = node.get(key)
        if isinstance(child, (dict, list)):
            _apply_strict_schema(child)


def build_strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Build a strict JSON Schema setting closed objects and all-required properties."""
    schema = model.model_json_schema()
    _apply_strict_schema(schema)
    return schema


def _coerce_line_number(raw: Any, default: int) -> int:
    if isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        return max(1, raw)
    if isinstance(raw, str):
        try:
            return max(1, int(raw.strip()))
        except ValueError:
            return default
    return default


def _parse_retry_after(response: httpx.Response | None) -> float | None:
    if response is None:
        return None
    header = response.headers.get("Retry-After")
    if header is None:
        return None
    try:
        seconds = float(header.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0.0:
        return None
    return seconds


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        text = response.text.strip()
    except Exception:
        return "<unreadable body>"
    if not text:
        return "<empty body>"
    return f"{text[:300]}..." if len(text) > 300 else text


def resolve_api_key(api_key: str | None, *, env_var: str, provider_name: str) -> str:
    """Resolve a non-blank API key from an explicit argument or environment variable."""
    raw = api_key if api_key is not None else os.environ.get(env_var, "")
    cleaned = raw.strip()
    if not cleaned:
        raise ProviderConfigError(
            f"{provider_name} API key is required (pass api_key or set {env_var})"
        )
    return cleaned


def validate_temperature(temperature: float, *, provider_name: str) -> float:
    """Validate that temperature is a non-boolean, finite, non-negative number."""
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature < 0.0:
        raise ProviderConfigError(
            f"{provider_name} temperature must be a non-negative finite number"
        )
    return float(temperature)


class BaseProvider(ABC):
    """Abstract verification provider contract consumed by LogicGuardEngine."""

    provider_name: ClassVar[str]
    model: str

    @property
    def provider_id(self) -> str:
        """Return stable '<provider>:<model>' identifier for ScanResult telemetry."""
        return f"{self.provider_name}:{self.model}" if self.model else self.provider_name

    @abstractmethod
    def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        """Synchronously verify whether context triggers a finding for rule."""

    @abstractmethod
    async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        """Asynchronously verify whether context triggers a finding for rule."""


class OfflineASTProvider(BaseProvider):
    """Deterministic zero-network provider using only rule language and AST matching."""

    provider_name: ClassVar[str] = "offline-ast"

    def __init__(self, *, model: str = "deterministic") -> None:
        self.model = model

    @property
    def provider_id(self) -> str:
        """Return 'offline-ast' without a model suffix."""
        return self.provider_name

    def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        """Synthesize a deterministic Finding when rule matches language and AST pre-filter."""
        if not (rule.supports_language(context.language) and rule.ast_match(context)):
            return None

        start_line = _coerce_line_number(context.ast_signals.get("start_line"), 1)
        raw_end = _coerce_line_number(context.ast_signals.get("end_line"), start_line)
        end_line = max(start_line, raw_end)
        description = rule.description.strip()
        explanation = (
            description
            if description
            else f"AST pre-filter matched rule '{rule.rule_id}' in '{context.function_name}'."
        )
        remediation = (
            f"Review '{context.function_name}' in '{context.file_path}' for '{rule.title}' "
            "and verify appropriate security controls."
        )
        return Finding(
            rule_id=rule.rule_id,
            title=rule.title,
            severity=rule.default_severity,
            confidence=0.5,
            file_path=context.file_path,
            start_line=start_line,
            end_line=end_line,
            explanation=explanation,
            remediation=remediation,
            cwe_id=rule.cwe_id.strip() or None,
        )

    async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        """Return the deterministic AST finding asynchronously without I/O."""
        return self.verify(context, rule)


class HTTPJSONProvider(BaseProvider, ABC):
    """Shared sync/async HTTP JSON transport with exponential backoff and strict validation."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        timeout: float = 60.0,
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
        if not model.strip():
            raise ProviderConfigError("Provider model must not be blank")
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ProviderConfigError("Provider base_url must not be blank")
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0.0:
            raise ProviderConfigError("Provider timeout must be a positive finite number")
        if isinstance(max_retries, bool) or max_retries < 0:
            raise ProviderConfigError("Provider max_retries must be non-negative")
        if isinstance(backoff_base, bool) or not math.isfinite(backoff_base) or backoff_base < 0.0:
            raise ProviderConfigError("Provider backoff_base must be a non-negative finite number")
        if isinstance(backoff_max, bool) or not math.isfinite(backoff_max) or backoff_max < 0.0:
            raise ProviderConfigError("Provider backoff_max must be a non-negative finite number")

        self.model = model.strip()
        self.base_url = cleaned_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.jitter = jitter
        self._transport = transport
        self._async_transport = async_transport
        self._client = client
        self._async_client = async_client
        self._owns_client = client is None
        self._owns_async_client = async_client is None
        self._sleep_fn: Callable[[float], None] = sleep_fn or time.sleep
        self._async_sleep_fn: Callable[[float], Awaitable[None]] = async_sleep_fn or asyncio.sleep

    @abstractmethod
    def _build_request(
        self, context: RuleContext, rule: BaseRule
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build (url, headers, json_payload) for verifying context against rule."""

    @abstractmethod
    def _parse_response(self, payload: dict[str, Any]) -> Finding | None:
        """Extract and validate a Finding (or None) from a parsed JSON response object."""

    def verify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        """Synchronously send verification request and validate the returned Finding."""
        url, headers, payload = self._build_request(context, rule)
        response_payload = self._post_sync(url, headers, payload)
        return self._parse_response(response_payload)

    async def averify(self, context: RuleContext, rule: BaseRule) -> Finding | None:
        """Asynchronously send verification request and validate the returned Finding."""
        url, headers, payload = self._build_request(context, rule)
        response_payload = await self._post_async(url, headers, payload)
        return self._parse_response(response_payload)

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout, transport=self._transport)
            self._owns_client = True
        return self._client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=self.timeout,
                transport=self._async_transport,
            )
            self._owns_async_client = True
        return self._async_client

    def _compute_backoff(self, attempt: int, response: httpx.Response | None = None) -> float:
        retry_after = _parse_retry_after(response)
        if retry_after is not None:
            delay = min(retry_after, self.backoff_max)
        else:
            delay = min(self.backoff_base * (2**attempt), self.backoff_max)

        if self.jitter and delay > 0.0:
            delay = min(delay * random.uniform(1.0, 1.25), self.backoff_max)
        return delay

    def _raise_for_status(self, response: httpx.Response) -> NoReturn:
        detail = _extract_error_detail(response)
        if response.status_code == 429:
            raise ProviderRateLimitError(
                f"{self.provider_name} rate limited (HTTP 429): {detail}",
                status_code=response.status_code,
            )
        raise ProviderResponseError(
            f"{self.provider_name} HTTP {response.status_code}: {detail}",
            status_code=response.status_code,
        )

    def _decode_json_object(self, response: httpx.Response) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderResponseError(
                f"{self.provider_name} returned invalid JSON: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise ProviderResponseError(
                f"{self.provider_name} returned non-object JSON payload: {type(data).__name__}"
            )
        return data

    def _interpret_response(
        self, response: httpx.Response, attempt: int
    ) -> tuple[dict[str, Any] | None, float | None]:
        status = response.status_code
        is_retryable = status == 429 or 500 <= status < 600
        if is_retryable and attempt < self.max_retries:
            return None, self._compute_backoff(attempt, response=response)
        if not response.is_success:
            self._raise_for_status(response)
        return self._decode_json_object(response), None

    def _handle_transport_error(self, exc: httpx.TransportError, attempt: int) -> float:
        if attempt >= self.max_retries:
            raise ProviderResponseError(
                f"{self.provider_name} request failed after {self.max_retries + 1} attempts: {exc}"
            ) from exc
        return self._compute_backoff(attempt)

    def _post_sync(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Post JSON synchronously with retry/backoff on 429, 5xx, and transport failures."""
        client = self._get_client()
        for attempt in range(self.max_retries + 1):
            try:
                response = client.post(url, headers=headers, json=payload)
            except httpx.InvalidURL as exc:
                raise ProviderConfigError(
                    f"{self.provider_name} invalid URL {url!r}: {exc}"
                ) from exc
            except httpx.TransportError as exc:
                self._sleep_fn(self._handle_transport_error(exc, attempt))
                continue

            parsed, retry_delay = self._interpret_response(response, attempt)
            if retry_delay is not None:
                self._sleep_fn(retry_delay)
                continue
            if parsed is not None:
                return parsed

        raise ProviderResponseError(f"{self.provider_name} exhausted retries without response")

    async def _post_async(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Post JSON asynchronously with retry/backoff on 429, 5xx, and transport failures."""
        client = self._get_async_client()
        for attempt in range(self.max_retries + 1):
            try:
                response = await client.post(url, headers=headers, json=payload)
            except httpx.InvalidURL as exc:
                raise ProviderConfigError(
                    f"{self.provider_name} invalid URL {url!r}: {exc}"
                ) from exc
            except httpx.TransportError as exc:
                await self._async_sleep_fn(self._handle_transport_error(exc, attempt))
                continue

            parsed, retry_delay = self._interpret_response(response, attempt)
            if retry_delay is not None:
                await self._async_sleep_fn(retry_delay)
                continue
            if parsed is not None:
                return parsed

        raise ProviderResponseError(f"{self.provider_name} exhausted retries without response")

    def _validate_verification(self, raw: str | dict[str, Any]) -> Finding | None:
        """Strictly validate model output via VerificationResponse and return Finding or None."""
        try:
            if isinstance(raw, str):
                parsed = VerificationResponse.model_validate_json(raw)
            elif isinstance(raw, dict):
                parsed = VerificationResponse.model_validate(raw)
            else:
                raise ProviderResponseError(
                    f"{self.provider_name} expected str or dict verification payload, "
                    f"got {type(raw).__name__}"
                )
        except ValidationError as exc:
            raise ProviderResponseError(
                f"{self.provider_name} returned invalid verification response: {exc}"
            ) from exc

        if not parsed.is_vulnerable:
            return None
        if parsed.finding is None:
            raise ProviderResponseError(
                f"{self.provider_name} returned is_vulnerable=True with empty finding"
            )
        return Finding.model_validate(parsed.finding.model_dump())

    def close(self) -> None:
        """Close the internally managed synchronous httpx client if open."""
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    async def aclose(self) -> None:
        """Close the internally managed asynchronous httpx client if open."""
        if self._async_client is not None and self._owns_async_client:
            await self._async_client.aclose()
            self._async_client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()
