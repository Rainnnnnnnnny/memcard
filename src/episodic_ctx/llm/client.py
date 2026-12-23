"""Unified OpenAI-compatible async LLM client using httpx.

Strictly BYOK: sends standard OpenAI-compatible HTTP requests to configured API endpoints
or local Ollama (`http://127.0.0.1:11434/v1`). Supports custom httpx transport injection for
deterministic offline Mock testing.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from episodic_ctx.config import ModelEndpointConfig
from episodic_ctx.models import extract_text_content

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class UpstreamLLMError(RuntimeError):
    """Raised when an upstream OpenAI-compatible API call fails or returns invalid data."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from an LLM text response (handling optional markdown fences)."""
    text = (raw_text or "").strip()
    if not text:
        raise UpstreamLLMError("Empty response text when expecting JSON object")

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise UpstreamLLMError(f"Failed to parse JSON object from LLM response: {text[:240]!r}")


class OpenAICompatClient:
    """Async OpenAI-compatible client supporting both SSE streaming passthrough and structured JSON calls."""

    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport
        self._pool = None

    @property
    def _client(self):
        if self._pool is None:
            self._pool = httpx.AsyncClient(transport=self._transport)
        return self._pool

    async def aclose(self) -> None:
        if self._pool is not None:
            await self._pool.aclose()

    @staticmethod
    def _build_headers(
        endpoint: ModelEndpointConfig,
        *,
        fallback_auth_header: str | None = None,
    ) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = endpoint.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        elif fallback_auth_header:
            headers["Authorization"] = fallback_auth_header
        return headers

    def _native_headers(self, endpoint, path, incoming):
        if path == "messages":
            headers = {"Content-Type": "application/json",
                       "anthropic-version": incoming.get("anthropic-version", "2023-06-01")}
            key = endpoint.resolve_api_key() or incoming.get("x-api-key")
            if key:
                headers["x-api-key"] = key
            if incoming.get("anthropic-beta"):
                headers["anthropic-beta"] = incoming["anthropic-beta"]
            return headers
        return self._build_headers(endpoint, fallback_auth_header=incoming.get("authorization"))

    async def native_completion(self, endpoint, path, payload, incoming):
        """Forward native Messages/Responses or an untouched fallback payload."""
        url = f"{endpoint.base_url}/{path}"
        try:
            response = await self._client.post(url, json=payload, timeout=endpoint.timeout_seconds,
                                               headers=self._native_headers(endpoint, path, incoming))
            if response.is_error:
                raise UpstreamLLMError(response.text[:400], status_code=response.status_code)
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise UpstreamLLMError(str(exc)) from exc

    async def stream_native_completion(self, endpoint, path, payload, incoming) -> AsyncIterator[str]:
        url = f"{endpoint.base_url}/{path}"
        try:
            async with self._client.stream("POST", url, json=payload, timeout=endpoint.timeout_seconds,
                                           headers=self._native_headers(endpoint, path, incoming)) as response:
                if response.is_error:
                    raise UpstreamLLMError((await response.aread())[:400].decode(errors="replace"),
                                           status_code=response.status_code)
                async for line in response.aiter_lines():
                    yield line
        except httpx.HTTPError as exc:
            raise UpstreamLLMError(str(exc)) from exc

    async def chat_completion(
        self,
        endpoint: ModelEndpointConfig,
        payload: dict[str, Any],
        *,
        fallback_auth_header: str | None = None,
    ) -> dict[str, Any]:
        """Execute a non-streaming POST /chat/completions call."""
        url = f"{endpoint.base_url}/chat/completions"
        req_payload = dict(payload)
        req_payload.setdefault("model", endpoint.model)
        req_payload["stream"] = False
        headers = self._build_headers(endpoint, fallback_auth_header=fallback_auth_header)

        try:
            resp = await self._client.post(
                url,
                json=req_payload,
                headers=headers,
                timeout=endpoint.timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise UpstreamLLMError(f"Upstream HTTP error ({url}): {exc}") from exc

        if resp.status_code >= 400:
            raise UpstreamLLMError(
                f"Upstream returned HTTP {resp.status_code}: {resp.text[:400]}",
                status_code=resp.status_code,
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise UpstreamLLMError(f"Upstream returned non-JSON body: {resp.text[:240]}") from exc
        if not isinstance(data, dict):
            raise UpstreamLLMError("Upstream chat completion response was not a JSON object")
        return data

    async def stream_chat_completion(
        self,
        endpoint: ModelEndpointConfig,
        payload: dict[str, Any],
        *,
        fallback_auth_header: str | None = None,
    ) -> AsyncIterator[str]:
        """Execute a streaming POST /chat/completions call and yield SSE lines immediately."""
        url = f"{endpoint.base_url}/chat/completions"
        req_payload = dict(payload)
        req_payload.setdefault("model", endpoint.model)
        req_payload["stream"] = True
        headers = self._build_headers(endpoint, fallback_auth_header=fallback_auth_header)

        try:
            async with self._client.stream(
                "POST",
                url,
                json=req_payload,
                headers=headers,
                timeout=endpoint.timeout_seconds,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise UpstreamLLMError(
                        f"Upstream stream returned HTTP {resp.status_code}: {body[:400]}",
                        status_code=resp.status_code,
                    )
                async for line in resp.aiter_lines():
                    yield line
        except httpx.HTTPError as exc:
            raise UpstreamLLMError(f"Upstream streaming error ({url}): {exc}") from exc

    async def chat_json(
        self,
        endpoint: ModelEndpointConfig,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        fallback_auth_header: str | None = None,
    ) -> dict[str, Any]:
        return (await self.chat_json_with_usage(endpoint, messages, temperature=temperature,
                    max_tokens=max_tokens, fallback_auth_header=fallback_auth_header))[0]

    async def chat_json_with_usage(
        self,
        endpoint: ModelEndpointConfig,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        fallback_auth_header: str | None = None,
    ) -> tuple[dict, dict | None]:
        """Request a structured JSON object from an OpenAI-compatible endpoint."""
        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        try:
            data = await self.chat_completion(
                endpoint,
                payload,
                fallback_auth_header=fallback_auth_header,
            )
        except UpstreamLLMError as exc:
            # Fallback for local/legacy endpoints (e.g. certain Ollama models) rejecting response_format
            if exc.status_code in (400, 422):
                payload.pop("response_format", None)
                data = await self.chat_completion(
                    endpoint,
                    payload,
                    fallback_auth_header=fallback_auth_header,
                )
            else:
                raise

        choices = data.get("choices") or []
        if not choices or not isinstance(choices, list):
            raise UpstreamLLMError(f"No choices returned from structured JSON call: {data}")
        message = choices[0].get("message") or {}
        content = extract_text_content(message.get("content"))
        return extract_json_object(content), data.get("usage")

    async def list_models(
        self,
        endpoint: ModelEndpointConfig,
        *,
        fallback_auth_header: str | None = None,
    ) -> dict[str, Any]:
        """Query GET /models on the upstream endpoint."""
        url = f"{endpoint.base_url}/models"
        headers = self._build_headers(endpoint, fallback_auth_header=fallback_auth_header)
        try:
            resp = await self._client.get(url, headers=headers, timeout=endpoint.timeout_seconds)
        except httpx.HTTPError as exc:
            raise UpstreamLLMError(f"Upstream /models HTTP error ({url}): {exc}") from exc
        if resp.status_code >= 400:
            raise UpstreamLLMError(
                f"Upstream /models returned HTTP {resp.status_code}: {resp.text[:400]}",
                status_code=resp.status_code,
            )
        return resp.json()

    async def anthropic_json_with_usage(self, endpoint, messages, *, json_schema=None,
                                        temperature=0.0, max_tokens=None) -> tuple[dict, dict | None]:
        url = endpoint.base_url.rstrip("/")
        endpoint = endpoint.model_copy(update={"base_url": url if url.endswith("/v1") else url+"/v1"})
        system, chat = [], []
        for m in messages:
            text = extract_text_content(m.get("content"))
            if not text.strip():
                continue
            role = m["role"]
            if role == "system":
                system.append(text)
            elif chat and chat[-1]["role"] == role:
                chat[-1]["content"] += "\n" + text
            else:
                chat.append({"role": role, "content": text})
        payload = dict(model=endpoint.model, messages=chat, max_tokens=max_tokens or 4096,
                       temperature=temperature)
        if system:
            payload["system"] = "\n".join(system)
        if json_schema:
            payload.update(tools=[dict(name="emit_structured_json", input_schema=json_schema)],
                           tool_choice=dict(type="tool", name="emit_structured_json"))
        try:
            data = await self.native_completion(endpoint, "messages", payload, {})
        except UpstreamLLMError as exc:
            if not json_schema or exc.status_code not in (400, 422):
                raise
            del payload["tools"], payload["tool_choice"]
            payload["system"] = (payload.get("system", "") + "\nReturn JSON only.").strip()
            data = await self.native_completion(endpoint, "messages", payload, {})
        content = data.get("content") or []
        if not content:
            raise UpstreamLLMError("Empty Anthropic response content")
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and isinstance(block.get("input"), dict):
                return block["input"], data.get("usage")
        return extract_json_object(extract_text_content(content)), data.get("usage")
