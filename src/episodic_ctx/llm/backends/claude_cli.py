"""Zero-extra-key Claude Pro/Max subscription backend via headless `claude -p`."""

from __future__ import annotations

import shutil
import time
import re
import json
from episodic_ctx.llm.client import extract_json_object
from episodic_ctx.llm.backends.base import (
    BackendError,
    completion_result,
    get_cli_flag_cache,
    run_cli,
)
from pathlib import Path
from typing import Any

from episodic_ctx.config import BackendConfig
from episodic_ctx.llm.backends.base import (
    MEMCARD_INTERNAL_ENV,
    BackendJSONResult,
    BackendProbeResult,
    BackendTier,
    LLMBackend,
    ensure_neutral_cwd,
)


def align_claude_model(host_model: str | None) -> str | None:
    """Align unlocked Claude Code primary consolidation to the active transcript host model tier."""
    if not host_model:
        return None
    low = host_model.strip().lower()
    if not low or ("claude" not in low and low not in ("opus", "sonnet", "haiku")):
        return None
    if "opus" in low:
        return "opus"
    if "sonnet" in low:
        return "sonnet"
    if "haiku" in low:
        return "haiku"
    return None


class ClaudeCliBackend(LLMBackend):
    """Runs headless `claude -p` with strict anti-amplification guardrails.

    Locked guardrails (DO NOT relax):
    1. Injects `MEMCARD_INTERNAL=1` and `MAX_THINKING_TOKENS=0` in subprocess env.
    2. Executes in an isolated empty neutral `cwd` (zero CLAUDE.md system prompt tax).
    3. Disables tools and project settings (`--tools ""`, `--no-session-persistence`, `--setting-sources ""`,
       `--effort low`), with bounded fallback if an older CLI rejects an optional flag.
    4. Pipes UTF-8 prompt over `stdin` (never positional argv, avoiding Windows 8,191-char limit).
    5. Enforces timeout and kills process cleanly on timeout/cancellation.
    """

    name = "claude_cli"
    INTERNAL_ENV_OVERRIDES: dict[str, str] = {
        MEMCARD_INTERNAL_ENV: "1",
        "MAX_THINKING_TOKENS": "0",
    }

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self._cache = get_cli_flag_cache(self.name, self.config.claude_binary)
        self._unsupported_flags: set[str] = self._cache["unsupported_flags"]

    def env_overrides_for(self, tier: BackendTier, *, effort_override: str | None = None) -> dict[str, str]:
        if self.effort_for(tier, effort_override=effort_override) == "low":
            return self.INTERNAL_ENV_OVERRIDES.copy()
        return {MEMCARD_INTERNAL_ENV: "1"}

    def effort_for(self, tier: BackendTier, *, effort_override: str | None = None) -> str:
        if tier == "primary":
            if self.config.claude_primary_effort:
                return self.config.claude_primary_effort
            if effort_override:
                return effort_override
        return self.config.claude_effort

    def model_for(self, tier: BackendTier, *, model_override: str | None = None) -> str:
        if tier == "primary":
            configured = (self.config.claude_primary_model or "").strip()
            if configured and configured.lower() != "auto":
                return configured
            return align_claude_model(model_override) or "sonnet"
        return self.config.claude_lightweight_model

    def neutral_cwd(self) -> Path:
        return ensure_neutral_cwd(self.config.neutral_cwd)

    def build_args(
        self,
        *,
        tier: BackendTier,
        json_schema: dict[str, Any] | None = None,
        effort_override: str | None = None,
        model_override: str | None = None,
    ) -> list[str]:
        """Build `claude -p` CLI argument list (prompt is piped via stdin, not appended here)."""
        args = [
            "-p",
            "--model",
            self.model_for(tier, model_override=model_override),
            "--output-format",
            "json",
        ]
        if "--tools" not in self._unsupported_flags:
            args.extend(["--tools", ""])
        if "--no-session-persistence" not in self._unsupported_flags:
            args.append("--no-session-persistence")
        if "--setting-sources" not in self._unsupported_flags:
            args.extend(["--setting-sources", ""])
        if "--effort" not in self._unsupported_flags:
            args.extend(["--effort", self.effort_for(tier, effort_override=effort_override)])
        if json_schema is not None and "--json-schema" not in self._unsupported_flags:
            args.extend(["--json-schema", json.dumps(json_schema, ensure_ascii=False, separators=(",", ":"))])
        return args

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
        started = time.perf_counter()
        env_overrides = self.env_overrides_for(tier, effort_override=effort_override)
        for attempt in range(5):
            args = self.build_args(
                tier=tier,
                json_schema=json_schema,
                effort_override=effort_override,
                model_override=model_override,
            )
            try:
                text = await run_cli(
                    self,
                    self.config.claude_binary,
                    args,
                    messages,
                    tier,
                    timeout_seconds,
                    env_overrides=env_overrides,
                )
                break
            except BackendError as exc:
                flag = re.search(r"(?:unknown|unsupported|unrecognized).*?(--[a-z-]+)", str(exc), re.I)
                if attempt == 4 or not flag or flag[1] not in args or flag[1] not in {
                    "--no-session-persistence","--setting-sources","--effort","--json-schema"}:
                    raise
                self._unsupported_flags.add(flag[1])
        obj = extract_json_object(text)
        if obj.get("is_error"):
            raise BackendError("Claude returned an error")
        data = obj.get("structured_output") or obj.get("result", obj)
        if not isinstance(data, dict):
            data = extract_json_object(data)
        return completion_result(
            data,
            obj.get("usage"),
            obj.get("model") or self.model_for(tier, model_override=model_override),
            self.name,
            messages,
            started,
        )

    async def probe(self) -> BackendProbeResult:
        binary = shutil.which(self.config.claude_binary)
        return BackendProbeResult(
            backend_name=self.name,
            available=binary is not None,
            detail="found" if binary else f"{self.config.claude_binary!r} not found in PATH",
            binary_path=binary, extra=self.tier_summary(),
        )
