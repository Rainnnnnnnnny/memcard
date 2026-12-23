"""Factory and auto-detection precedence for MemCard compute backends."""

from __future__ import annotations

import shutil

from episodic_ctx.config import AppConfig, ModelEndpointConfig, ModelsConfig
from episodic_ctx.llm.backends.antigravity import AntigravityBackend
from episodic_ctx.llm.backends.base import LLMBackend, resolve_cli_binary
from episodic_ctx.llm.backends.byok_http import ByokHttpBackend
from episodic_ctx.llm.backends.claude_cli import ClaudeCliBackend
from episodic_ctx.llm.backends.codex_cli import CodexCliBackend
from episodic_ctx.llm.client import OpenAICompatClient
from episodic_ctx.models import HarnessKind

_PROVIDER_ALLOWED_HARNESS: dict[str, HarnessKind] = {
    "claude_cli": "claude_code",
    "codex_cli": "codex",
    "antigravity": "antigravity",
}


def create_backend(
    config: AppConfig,
    *,
    llm_client: OpenAICompatClient,
    preferred_harness: HarnessKind | None = None,
    has_custom_transport: bool = False,
) -> LLMBackend:
    """Resolve the active LLMBackend under strict Zero-Cross-Host compliance boundaries.

    Locked precedence & compliance guardrails:
    1. When `has_custom_transport=True` (offline MockTransport tests) or `provider == "byok_http"`,
       return ByokHttpBackend — NEVER invoke local CLIs in HTTP tests.
    2. Explicit subscription CLI provider (`"claude_cli"` | `"codex_cli"` | `"antigravity"`):
       COMPLIANCE HARD LOCK: refuses to serve a mismatched external harness or `/v1/*` proxy
       (`"proxy"`), ensuring no subscription CLI is ever repurposed as a raw model proxy for
       another vendor's agent loop.
    3. `"auto"` detection order:
       (a) Explicit BYOK API key present in env/override -> `ByokHttpBackend`
       (b) Strict same-host isolation when `preferred_harness` is specified:
           - `"proxy"`       -> ALWAYS `ByokHttpBackend` (never touches subscription CLIs)
           - `"antigravity"` -> `AntigravityBackend` (`agy -p`) if installed, else `ByokHttpBackend`
           - `"claude_code"` -> `ClaudeCliBackend` (`claude -p`) if installed, else `ByokHttpBackend`
           - `"codex"`       -> `CodexCliBackend` (`codex exec`) if installed, else `ByokHttpBackend`
       (c) Unscoped standalone CLI (`preferred_harness is None`, e.g. `memcard doctor`):
           `claude` -> `codex` -> `ByokHttpBackend` (NEVER auto-picks `antigravity`).
    """
    provider = config.backend.provider
    if has_custom_transport or provider == "byok_http":
        return ByokHttpBackend(llm_client, config.models, config.backend)
    if provider in _PROVIDER_ALLOWED_HARNESS:
        expected = _PROVIDER_ALLOWED_HARNESS[provider]
        if preferred_harness in ("claude_code", "codex", "antigravity", "proxy") and preferred_harness != expected:
            raise ValueError(
                f"Backend {provider!r} cannot serve external harness {preferred_harness!r} "
                f"(strictly same-host {expected!r} sessions only)."
            )
        if provider == "antigravity":
            return AntigravityBackend(config.backend)
        if provider == "claude_cli":
            return ClaudeCliBackend(config.backend)
        return CodexCliBackend(config.backend)
    if provider == "ollama":
        ollama_models = ModelsConfig(
            primary=ModelEndpointConfig(
                base_url=config.backend.ollama_base_url,
                api_key_env="OLLAMA_API_KEY",
                model=config.backend.ollama_primary_model,
                protocol="openai",
            ),
            gatekeeper=ModelEndpointConfig(
                base_url=config.backend.ollama_base_url,
                api_key_env="OLLAMA_API_KEY",
                model=config.backend.ollama_lightweight_model,
                protocol="openai",
            ),
        )
        return ByokHttpBackend(llm_client, ollama_models, config.backend)

    # provider == "auto"
    if config.models.primary.resolve_api_key():
        return ByokHttpBackend(llm_client, config.models, config.backend)

    if preferred_harness == "proxy":
        return ByokHttpBackend(llm_client, config.models, config.backend)
    if preferred_harness == "antigravity":
        if resolve_cli_binary(config.backend.antigravity_binary) is not None:
            return AntigravityBackend(config.backend)
        return ByokHttpBackend(llm_client, config.models, config.backend)

    has_claude = shutil.which(config.backend.claude_binary) is not None
    has_codex = resolve_cli_binary(config.backend.codex_binary) is not None
    if preferred_harness == "claude_code":
        return ClaudeCliBackend(config.backend) if has_claude else ByokHttpBackend(llm_client, config.models, config.backend)
    if preferred_harness == "codex":
        return CodexCliBackend(config.backend) if has_codex else ByokHttpBackend(llm_client, config.models, config.backend)

    # Unscoped standalone CLI (`preferred_harness is None` or `"cli"`):
    if has_claude:
        return ClaudeCliBackend(config.backend)
    if has_codex:
        return CodexCliBackend(config.backend)

    return ByokHttpBackend(llm_client, config.models, config.backend)
