"""Zero-extra-key ChatGPT Plus/Pro subscription backend via headless `codex exec`."""

from __future__ import annotations

import re
import time
import tempfile
import tomllib
import json
from episodic_ctx.llm.client import extract_json_object
from episodic_ctx.llm.backends.base import BackendError, run_cli, completion_result, resolve_cli_binary
from pathlib import Path
from typing import Any


def resolve_codex_configured_model(*, codex_home: Path | None = None) -> str | None:
    """Read the active model string from `~/.codex/config.toml` (read-only, zero credentials)."""
    path = (codex_home or (Path.home() / ".codex")) / "config.toml"
    try:
        if not path.is_file():
            return None
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        model = data.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
    except (OSError, ValueError, TypeError):
        return None
    return None

from episodic_ctx.config import BackendConfig
from episodic_ctx.llm.backends.base import (
    MEMCARD_INTERNAL_ENV,
    BackendJSONResult,
    BackendProbeResult,
    BackendTier,
    LLMBackend,
    ensure_neutral_cwd,
)


class CodexCliBackend(LLMBackend):
    """Runs headless `codex exec` with strict anti-amplification guardrails.

    Locked guardrails (DO NOT relax):
    1. Injects `MEMCARD_INTERNAL=1` in subprocess env.
    2. Executes in an isolated empty neutral `cwd` (zero AGENTS.md system prompt tax).
    3. Disables MCP servers (`-c mcp_servers={}`) and sets minimal reasoning
       (`-c model_reasoning_effort=low`), plus `--ephemeral --skip-git-repo-check`.
    4. Writes strict JSON schema to a temp file (`--output-schema <file>`) and reads output
       from `-o <file>` (with stdout fallback), cleaning temp files in `finally`.
    5. Pipes UTF-8 prompt over `stdin` (`codex exec ... -`), avoiding Windows argv length limits.
    """

    name = "codex_cli"
    INTERNAL_ENV_OVERRIDES: dict[str, str] = {
        MEMCARD_INTERNAL_ENV: "1",
    }

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self._unsupported_flags: set[str] = set()
        self._omit_model: bool = False

    def effort_for(self, tier: BackendTier) -> str:
        if tier == "primary" and self.config.codex_primary_reasoning_effort:
            return self.config.codex_primary_reasoning_effort
        return self.config.codex_reasoning_effort

    def model_for(self, tier: BackendTier) -> str:
        configured = (
            self.config.codex_primary_model
            if tier == "primary"
            else self.config.codex_lightweight_model
        )
        if configured and configured.strip().lower() != "auto":
            return configured.strip()
        return resolve_codex_configured_model() or "cli_default"

    def neutral_cwd(self) -> Path:
        return ensure_neutral_cwd(self.config.neutral_cwd)

    def build_args(
        self,
        *,
        tier: BackendTier,
        schema_path: Path | None,
        output_path: Path,
    ) -> list[str]:
        """Build `codex exec` CLI argument list (prompt is read from stdin via trailing `-`)."""
        model = self.model_for(tier)
        args = ["exec"]
        if not self._omit_model and model and model != "cli_default":
            args.extend(["-m", model])
        args.extend([
            "-o",
            str(output_path),
            "-c",
            f"model_reasoning_effort={self.effort_for(tier)}",
            "-c",
            "mcp_servers={}",
        ])
        if "--ephemeral" not in self._unsupported_flags:
            args.append("--ephemeral")
        if "--skip-git-repo-check" not in self._unsupported_flags:
            args.append("--skip-git-repo-check")
        if "--ignore-user-config" not in self._unsupported_flags:
            args.append("--ignore-user-config")
        if "--ignore-rules" not in self._unsupported_flags:
            args.append("--ignore-rules")
        if schema_path is not None:
            args.extend(["--output-schema", str(schema_path)])
        args.append("-")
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
    ) -> BackendJSONResult:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output.json"
            schema = Path(tmp) / "schema.json" if json_schema else None
            if schema:
                schema.write_text(json.dumps(json_schema), encoding="utf8")
            binary = resolve_cli_binary(self.config.codex_binary) or self.config.codex_binary
            for attempt in range(6):
                args = self.build_args(tier=tier, schema_path=schema, output_path=output)
                try:
                    text = await run_cli(self, binary, args, messages, tier, timeout_seconds)
                    break
                except BackendError as exc:
                    err = str(exc)
                    if (attempt < 5 and not self._omit_model and "-m" in args
                            and re.search(r"model.*(?:not found|unsupported|invalid|not supported|does not exist|unavailable)", err, re.I)):
                        self._omit_model = True
                        continue
                    flag = re.search(r"(?:unknown|unsupported|unrecognized|unexpected).*?(--[a-z-]+)", err, re.I)
                    if (attempt == 5 or not flag or flag[1] not in args
                            or flag[1] not in {"--ephemeral", "--skip-git-repo-check",
                                               "--ignore-user-config", "--ignore-rules"}):
                        raise
                    self._unsupported_flags.add(flag[1])
            if output.exists():
                text = output.read_text(encoding="utf8").strip() or text
            used_model = "cli_default" if self._omit_model else self.model_for(tier)
            return completion_result(extract_json_object(text), None, used_model,
                                     self.name, messages, started)

    async def probe(self) -> BackendProbeResult:
        binary = resolve_cli_binary(self.config.codex_binary)
        return BackendProbeResult(
            backend_name=self.name,
            available=binary is not None,
            detail="found" if binary else f"{self.config.codex_binary!r} not found",
            binary_path=binary, extra=self.tier_summary(),
        )
