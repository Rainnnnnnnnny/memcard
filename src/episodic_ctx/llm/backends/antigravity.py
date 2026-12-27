"""Zero-extra-key Antigravity CLI backend (Stage 2 — Official Compliance Edition).

Strictly uses the unmodified, officially permitted headless Antigravity CLI (`agy -p`) ONLY.

Locked compliance & safety guardrails (DO NOT relax):
1. NEVER reads, extracts, or relays OAuth tokens or `ANTIGRAVITY_CSRF_TOKEN`.
2. NEVER modifies or bypasses the Antigravity runtime or wraps internal LS RPCs as a raw model proxy.
3. Strictly same-host scoped in `factory.py`: `AntigravityBackend` may ONLY serve Antigravity's own
   sessions (`preferred_harness == "antigravity"`), NEVER Codex, Claude Code, or `/v1/*` proxy loops.
4. Executes in an isolated empty neutral `cwd` with `MEMCARD_INTERNAL=1`, UTF-8 stdin prompt piping,
   and Windows Job Object process-tree cleanup.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from episodic_ctx.config import BackendConfig
from episodic_ctx.llm.backends.base import (
    MEMCARD_INTERNAL_ENV,
    BackendError,
    BackendJSONResult,
    BackendProbeResult,
    BackendTier,
    LLMBackend,
    completion_result,
    ensure_neutral_cwd,
    resolve_cli_binary,
    run_cli,
)
from episodic_ctx.llm.client import extract_json_object


class AntigravityBackend(LLMBackend):
    """Runs unmodified headless `agy -p` structured JSON completions strictly for Antigravity sessions."""

    name = "antigravity"
    INTERNAL_ENV_OVERRIDES: dict[str, str] = {
        MEMCARD_INTERNAL_ENV: "1",
    }

    def __init__(self, config: BackendConfig) -> None:
        self.config = config

    def effort_for(self, tier: BackendTier) -> str:
        return "cli_default"

    def model_for(self, tier: BackendTier) -> str:
        return (
            self.config.antigravity_primary_model
            if tier == "primary"
            else self.config.antigravity_lightweight_model
        )

    def neutral_cwd(self) -> Path:
        return ensure_neutral_cwd(self.config.neutral_cwd)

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
        """Execute structured JSON completion via unmodified official `agy -p` headless CLI."""
        started = time.perf_counter()
        binary = resolve_cli_binary(self.config.antigravity_binary)
        if not binary:
            raise BackendError(
                f"Antigravity CLI {self.config.antigravity_binary!r} not found. "
                "On Antigravity Desktop without `agy`, use native `memcard_commit_card` MCP folding "
                "or configure BYOK/Ollama."
            )
        model = self.model_for(tier)
        text = await run_cli(self, binary, ["-p", "--model", model], messages, tier, timeout_seconds)
        return completion_result(extract_json_object(text), None, model, self.name, messages, started)

    async def probe(self) -> BackendProbeResult:
        """Zero-cost, zero-network local binary check for unmodified `agy` CLI."""
        binary = resolve_cli_binary(self.config.antigravity_binary)
        return BackendProbeResult(
            backend_name=self.name,
            available=binary is not None,
            detail="agy" if binary else f"{self.config.antigravity_binary!r} not found (native MCP commit available)",
            binary_path=binary,
            extra={**self.tier_summary(), "native_commit_effort": "follows_conversation"},
        )
