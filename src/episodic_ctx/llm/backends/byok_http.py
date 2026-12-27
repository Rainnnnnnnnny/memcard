"""BYOK HTTP backend (OpenAI-compatible + native Anthropic Messages + Ollama) & legacy adapter."""

from __future__ import annotations

import time
from typing import Any

from episodic_ctx.config import BackendConfig, ModelEndpointConfig, ModelsConfig
from episodic_ctx.llm.backends.base import (
    BackendJSONResult,
    BackendProbeResult,
    BackendTier,
    LLMBackend,
)
from episodic_ctx.llm.client import OpenAICompatClient
from episodic_ctx.models import estimate_tokens, extract_text_content


class LegacyClientBackendAdapter(LLMBackend):
    """Wraps an existing OpenAICompatClient or test AsyncMock without altering v0.2.x behavior."""

    name = "legacy_http"

    def __init__(
        self,
        llm_client: Any,
        *,
        lightweight_endpoint: ModelEndpointConfig,
        primary_endpoint: ModelEndpointConfig,
    ) -> None:
        self.llm_client = llm_client
        self.lightweight_endpoint = lightweight_endpoint
        self.primary_endpoint = primary_endpoint

    def _endpoint_for(self, tier: BackendTier) -> ModelEndpointConfig:
        return self.primary_endpoint if tier == "primary" else self.lightweight_endpoint

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: BackendTier,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        effort_override: str | None = None,
        model_override: str | None = None,
    ) -> BackendJSONResult:
        endpoint = self._endpoint_for(tier)
        started = time.perf_counter()
        kwargs: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        data = await self.llm_client.chat_json(endpoint, messages, **kwargs)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        in_tok = sum(estimate_tokens(extract_text_content(m.get("content"))) for m in messages)
        out_tok = estimate_tokens(str(data))
        return BackendJSONResult(
            data=data,
            model=endpoint.model,
            backend_name=self.name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            usage_estimated=True,
        )

    async def probe(self) -> BackendProbeResult:
        return BackendProbeResult(
            backend_name=self.name,
            available=True,
            detail=f"endpoint={self.primary_endpoint.base_url}",
        )


class ByokHttpBackend(LLMBackend):
    """Unified BYOK backend supporting OpenAI Chat Completions, Ollama, and native Anthropic Messages.

    Behavior:
    - Implement OpenAI-compatible path capturing real `usage` tokens when returned.
    - Implement pure native Anthropic `/v1/messages` structured JSON path (`x-api-key`,
      `anthropic-version: 2023-06-01`, no extended thinking, `tool_choice` with `json_schema`
      + fallback to text `extract_json_object` on 400/422) when `endpoint.resolved_protocol() == "anthropic"`.
    """

    name = "byok_http"

    def __init__(self, llm_client: OpenAICompatClient, models: ModelsConfig,
                 backend_config: BackendConfig | None = None) -> None:
        self.config = backend_config or BackendConfig()
        self.llm_client = llm_client
        self.models = models

    def model_for(self, tier: BackendTier) -> str:
        return self.endpoint_for(tier).model

    def effort_for(self, tier: BackendTier) -> str:
        if tier == "primary" and self.models.primary.resolved_protocol() == "openai":
            return self.config.byok_primary_reasoning_effort or "provider_default"
        return "provider_default"

    def endpoint_for(self, tier: BackendTier) -> ModelEndpointConfig:
        return self.models.primary if tier == "primary" else self.models.gatekeeper

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: BackendTier,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        effort_override: str | None = None,
        model_override: str | None = None,
    ) -> BackendJSONResult:
        from urllib.parse import urlsplit
        from episodic_ctx.llm.backends.base import BackendError, completion_result

        started = time.perf_counter()
        endpoint = self.endpoint_for(tier)
        if getattr(self.llm_client, "_transport", None) is None and not endpoint.resolve_api_key():
            host = (urlsplit(endpoint.base_url).hostname or "").lower()
            if host not in ("127.0.0.1", "localhost", "::1"):
                raise BackendError(
                    f"BYOK API key ({endpoint.api_key_env}) is not configured; refusing unauthenticated remote call"
                )
        if timeout_seconds:
            endpoint = endpoint.model_copy(update={"timeout_seconds": timeout_seconds})
        kwargs = dict(temperature=temperature, max_tokens=max_tokens)
        if endpoint.resolved_protocol() == "anthropic":
            data, usage = await self.llm_client.anthropic_json_with_usage(
                endpoint, messages, json_schema=json_schema, **kwargs)
        else:
            if tier == "primary" and self.config.byok_primary_reasoning_effort:
                kwargs["reasoning_effort"] = self.config.byok_primary_reasoning_effort
            data, usage = await self.llm_client.chat_json_with_usage(endpoint, messages, **kwargs)
        return completion_result(data, usage, endpoint.model, self.name, messages, started)

    async def probe(self) -> BackendProbeResult:
        primary = self.models.primary
        has_key = bool(primary.resolve_api_key())
        is_local = "127.0.0.1" in primary.base_url or "localhost" in primary.base_url
        return BackendProbeResult(
            backend_name=self.name,
            available=has_key or is_local, extra=self.tier_summary(),
            detail=f"protocol={primary.resolved_protocol()} url={primary.base_url} key_set={has_key}",
        )
