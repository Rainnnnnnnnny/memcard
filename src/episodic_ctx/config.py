"""Configuration loading from YAML + environment variables (.env)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    host: str = "127.0.0.1"
    port: int = Field(default=8787, ge=1, le=65535)
    default_session_header: str = "X-Episodic-Session-Id"


class ModelEndpointConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    base_url: str = "https://api.deepseek.com/v1"
    api_key_env: str = "PRIMARY_API_KEY"
    model: str = "deepseek-chat"
    protocol: Literal["auto", "openai", "anthropic"] = "auto"
    timeout_seconds: float = Field(default=120.0, gt=0)
    api_key_override: str | None = Field(default=None, exclude=True, repr=False)

    def resolved_protocol(self) -> Literal["openai", "anthropic"]:
        if self.protocol in ("openai", "anthropic"):
            return self.protocol
        url_l = self.base_url.lower()
        model_l = self.model.lower()
        if "anthropic.com" in url_l or (
            self.api_key_env == "ANTHROPIC_API_KEY" and model_l.startswith("claude")
        ):
            return "anthropic"
        return "openai"

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        return value.strip().rstrip("/")

    def resolve_api_key(self) -> str:
        """Resolve API key strictly from override (tests) or configured env var (BYOK)."""
        if self.api_key_override is not None:
            return self.api_key_override
        return os.getenv(self.api_key_env, "").strip()


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    primary: ModelEndpointConfig = Field(
        default_factory=lambda: ModelEndpointConfig(
            base_url="https://api.deepseek.com/v1",
            api_key_env="PRIMARY_API_KEY",
            model="deepseek-chat",
            timeout_seconds=120.0,
        )
    )
    gatekeeper: ModelEndpointConfig = Field(
        default_factory=lambda: ModelEndpointConfig(
            base_url="https://api.deepseek.com/v1",
            api_key_env="GATEKEEPER_API_KEY",
            model="deepseek-chat",
            timeout_seconds=15.0,
        )
    )


class ProfileSpec(BaseModel):
    preflight_mode_default: Literal["off", "auto", "on"] = "off"
    consolidator_focus: str = ""
    snapshot_focus: str = ""
    tool_stub_io_watermark_override: int | None = None


PROFILE_SPECS = {
    "general": ProfileSpec(),
    "creative": ProfileSpec(preflight_mode_default="auto", consolidator_focus="关注人物核心设定、台词反例黑名单。",
                             snapshot_focus="记录人物信息差和道具位置。"),
    "engineering": ProfileSpec(consolidator_focus="关注文件路径、性能基线、失败假设。",
                                snapshot_focus="记录最近可用版本与生效配置。", tool_stub_io_watermark_override=6000),
}


class OrchestrationConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gatekeeper_mode: Literal["semantic_llm", "async_llm", "piggyback", "manual_only"] = "async_llm"
    gatekeeper_window_turns: int = Field(default=3, ge=1, le=10)
    tool_stub_enabled: bool = True
    tool_stub_io_watermark: int = Field(default=8000, ge=500)
    tool_stub_after_turns: int = Field(default=3, ge=1)
    tool_stub_min_chars: int = Field(default=1500, ge=100)
    two_tier_trigger_cards: int = Field(default=20, ge=0)
    hot_card_window: int = Field(default=15, ge=3)
    enable_entity_recall: bool = True
    max_recalled_cards: int = Field(default=3, ge=0, le=10)
    enable_model_unfold_tool: bool = False
    max_auto_unfold_hops: int = Field(default=2, ge=1, le=5)
    fingerprint_mode: Literal["denoised_system_and_user", "first_user_only"] = "denoised_system_and_user"
    fingerprint_denoise_patterns: list[str] = Field(default_factory=list)
    enable_prefix_diff_sync: bool = True
    default_profile: Literal["general", "creative", "engineering"] = "general"
    preflight_mode: Literal["off", "auto", "on"] | None = None
    preflight_max_chars: int = Field(default=500, ge=100)
    cjk_tokens_per_char: float = Field(default=0.75, gt=0.1, le=2.0)
    enable_pinned_canon: bool = True
    pinned_canon_max_chars: int = Field(default=500, ge=100)
    enable_state_snapshot: bool = True
    state_snapshot_max_chars: int = Field(default=400, ge=100)
    detox_early_fold_enabled: bool = True
    detox_min_turns: int = Field(default=2, ge=1)
    detox_min_draft_chars: int = Field(default=800, ge=100)
    enable_integrity_validator: bool = True
    integrity_auto_escalate_primary: bool = True
    min_turns_before_fold: int = Field(default=3, ge=1)
    context_window_tokens: int = Field(default=128000, ge=1024)
    emergency_ratio: float = Field(default=0.9, gt=0, le=1)
    safety_turn_limit: int = Field(default=12, ge=2)
    safety_token_limit: int = Field(default=16000, ge=500)
    high_complexity_turn_threshold: int = Field(default=6, ge=2)
    high_complexity_char_threshold: int = Field(default=8000, ge=500)
    fallback_passthrough_on_error: bool = True
    ledger_injection_mode: Literal["system", "user_assistant_pair"] = "system"
    auto_unfold_episode_refs: bool = True

    # v0.3 MemCard orchestration controls (backward-compatible defaults for v0.2 proxy tests)
    budget_tier: Literal["balanced", "eco", "proxy"] = "proxy"
    rhythm_enabled: bool = False
    rhythm_wake_ratio: float = Field(default=0.35, gt=0.05, lt=1.0)
    eco_wake_stride: int = Field(default=1, ge=1, le=4)
    max_open_pending_tasks: int = Field(default=300, ge=1, le=1000)
    pre_compact_timeout_seconds: float = Field(default=45.0, gt=0.0)
    pre_compact_rendezvous_seconds: float = Field(default=8.0, ge=0.0)
    handoff_auto_inject_existing_window: bool = False
    handoff_max_tokens: int = Field(default=2200, ge=400)
    card_language: Literal["auto", "zh", "en"] = "auto"


    @field_validator("fingerprint_denoise_patterns")
    @classmethod
    def _check_patterns(cls, patterns):
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid fingerprint pattern: {exc}") from exc
        return patterns

    @model_validator(mode="after")
    def _check_tiers(self):
        limit = self.two_tier_trigger_cards
        if limit and limit < 5:
            raise ValueError("two_tier_trigger_cards must be 0 (off) or at least 5")
        if limit and self.hot_card_window > limit:
            if "hot_card_window" in self.model_fields_set:
                raise ValueError("hot_card_window cannot exceed two_tier_trigger_cards")
            self.hot_card_window = limit
        return self


class BackendConfig(BaseModel):
    """Pluggable compute backend configuration for Gatekeeper (When) and Consolidator (What).

    Defaults to `byok_http` on bare `AppConfig()` to preserve 100% backward compatibility
    with existing v0.2.x proxy tests and BYOK configs; MemCard companion mode uses `auto`.
    """

    model_config = ConfigDict(extra="ignore")

    provider: Literal["byok_http", "auto", "claude_cli", "codex_cli", "antigravity", "ollama"] = "byok_http"
    claude_binary: str = "claude"
    claude_lightweight_model: str = "haiku"
    claude_primary_model: str = "auto"
    codex_primary_reasoning_effort: Literal["low", "medium", "high"] | None = None
    claude_primary_effort: Literal["low", "medium", "high"] | None = None
    byok_primary_reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    claude_effort: Literal["low", "medium", "high"] = "low"
    codex_binary: str = "codex"
    codex_lightweight_model: str = "auto"
    codex_primary_model: str = "auto"
    codex_reasoning_effort: Literal["low", "medium", "high"] = "low"
    antigravity_binary: str = "agy"
    antigravity_lightweight_model: str = "flash"
    antigravity_primary_model: str = "pro"
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_lightweight_model: str = "qwen2.5:7b"
    ollama_primary_model: str = "qwen2.5:14b"
    timeout_lightweight_seconds: float = Field(default=20.0, gt=0)
    timeout_primary_seconds: float = Field(default=45.0, gt=0)
    neutral_cwd: Path | None = None


class DaemonConfig(BaseModel):
    """Local single-process daemon settings (dynamic port discovery + CSRF token guard)."""

    model_config = ConfigDict(extra="ignore")

    host: str = "127.0.0.1"
    preferred_port: int = Field(default=8787, ge=1, le=65535)
    port_scan_max: int = Field(default=8799, ge=1, le=65535)
    enable_byok_proxy: bool = False
    require_local_token: bool = True


class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    root_dir: Path = Path("./sessions")
    sqlite_path: Path = Path("./sessions/index.db")


Mode = Literal["standard", "enhanced"]
ModeHarness = Literal["antigravity", "claude_code", "codex"]
Executor = Literal["subagent_inherit", "silent_cli_primary"]


class StandardModeProfile(BaseModel):
    budget_tier: Literal["balanced", "eco", "proxy"] = "balanced"
    rhythm_enabled: bool = True
    consolidation_tier: Literal["routed", "primary"] = "routed"


class EnhancedExecutorsConfig(BaseModel):
    antigravity: Executor = "subagent_inherit"
    claude_code: Executor = "silent_cli_primary"
    codex: Executor = "silent_cli_primary"


class EnhancedModeProfile(BaseModel):
    max_concurrent_workers: int = Field(default=2, ge=1, le=2, strict=True)
    canon_sync: Literal["on_change", "off"] = "on_change"
    rollover_assist: bool = True
    smart_pre_gate: bool = True
    executors: EnhancedExecutorsConfig = Field(default_factory=EnhancedExecutorsConfig)

    @field_validator("canon_sync", mode="before")
    @classmethod
    def yaml_off(cls, value):
        return "off" if value is False else value


class ModesConfig(BaseModel):
    active: Mode = "standard"
    per_harness: dict[ModeHarness, Mode] = Field(default_factory=dict)
    per_project_harness: dict[str, Mode] = Field(default_factory=dict)
    standard: StandardModeProfile = Field(default_factory=StandardModeProfile)
    enhanced: EnhancedModeProfile = Field(default_factory=EnhancedModeProfile)

    @field_validator("per_project_harness")
    @classmethod
    def validate_project_keys(cls, entries):
        for key in entries:
            project, _, host = key.rpartition("::")
            if not project.strip() or host not in EnhancedExecutorsConfig.model_fields:
                raise ValueError("Expected project_id::harness")
        return entries


class HandoffConfig(BaseModel):
    on_downgrade: Literal["drain", "cancel"] = "drain"
    stale_head_policy: Literal["auto_augment", "prompt_sync"] = "auto_augment"
    accept_cross_mode_tickets: bool = True
    preload_canon_hash_in_standard: bool = True
    auto_delta_return: bool = True


class AppConfig(BaseModel):
    modes: ModesConfig = Field(default_factory=ModesConfig)
    handoff: HandoffConfig = Field(default_factory=HandoffConfig)
    model_config = ConfigDict(extra="ignore")

    server: ServerConfig = Field(default_factory=ServerConfig)
    daemon: DaemonConfig = Field(default_factory=DaemonConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    orchestration: OrchestrationConfig = Field(default_factory=OrchestrationConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def get_memcard_home() -> Path:
    """Resolve MemCard home directory (`MEMCARD_HOME` env override or `~/.memcard`)."""
    override = os.getenv("MEMCARD_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".memcard").resolve()


def build_memcard_default_config(*, memcard_home: Path | None = None) -> AppConfig:
    """Build companion-mode MemCard defaults (zero-key auto backend, balanced fidelity, rhythm ON)."""
    home = (memcard_home or get_memcard_home()).resolve()
    return AppConfig(
        backend=BackendConfig(provider="auto", neutral_cwd=home / "tmp" / "neutral_cwd",
                              timeout_lightweight_seconds=35.0,
                              timeout_primary_seconds=120.0),
        orchestration=OrchestrationConfig(
            gatekeeper_mode="semantic_llm",
            default_profile="engineering",
            budget_tier="balanced",
            rhythm_enabled=True,
            rhythm_wake_ratio=0.35,
            pre_compact_timeout_seconds=45.0,
            pre_compact_rendezvous_seconds=8.0,
        ),
        storage=StorageConfig(
            root_dir=home / "projects",
            sqlite_path=home / "index.db",
        ),
    )


def load_config(
    config_path: str | Path | None = None,
    *,
    env_file: str | Path | None = ".env",
) -> AppConfig:
    """Load AppConfig from YAML and .env.

    Search order when `config_path` is omitted:
    1. `EPISODIC_CTX_CONFIG` environment variable
    2. `./config.yaml`
    3. Built-in defaults
    """
    if env_file is not None:
        env_path = Path(env_file)
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)

    resolved_path: Path | None = None
    if config_path is not None:
        resolved_path = Path(config_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Config file not found: {resolved_path}")
    else:
        env_cfg = os.getenv("EPISODIC_CTX_CONFIG", "").strip()
        if env_cfg:
            candidate = Path(env_cfg)
            if not candidate.exists():
                raise FileNotFoundError(f"EPISODIC_CTX_CONFIG file not found: {candidate}")
            resolved_path = candidate
        elif Path("config.yaml").exists():
            resolved_path = Path("config.yaml")

    raw_data: dict = {}
    if resolved_path is not None:
        text = resolved_path.read_text(encoding="utf-8")
        loaded = yaml.safe_load(text)
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"Config root in {resolved_path} must be a YAML mapping")
            raw_data = loaded

    cfg = AppConfig.model_validate(raw_data)

    # Resolve relative storage paths against the config file directory when explicitly loaded
    if resolved_path is not None:
        base_dir = resolved_path.resolve().parent
        if not cfg.storage.root_dir.is_absolute():
            cfg.storage.root_dir = (base_dir / cfg.storage.root_dir).resolve()
        if not cfg.storage.sqlite_path.is_absolute():
            cfg.storage.sqlite_path = (base_dir / cfg.storage.sqlite_path).resolve()

    return cfg
