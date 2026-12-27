"""Core Pydantic v2 data contracts for episodic_ctx.

Hard Invariant 3:
- EpisodeCard uses a fixed 4-slot semantic schema (confirmed / constraints / rejected / open_questions)
  plus topic and immutable audit metadata. Dynamic schema expansion is forbidden (`extra="forbid"`).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

HarnessKind = Literal["proxy", "claude_code", "codex", "antigravity", "cli"]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def estimate_tokens(text: str, *, cjk_factor: float = 0.75) -> int:
    """Lightweight, deterministic, CJK-aware token estimator without external tokenizers.

    Heuristic:
    - CJK / non-ASCII characters roughly map to ~0.75-1.0 tokens each (default 0.75).
    - ASCII text roughly maps to ~1 token per 4 characters.
    """
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    estimate = int(round(non_ascii * cjk_factor)) + (ascii_chars + 3) // 4
    return max(1, estimate)


def extract_text_content(content: Any) -> str:
    """Extract plain text from OpenAI message `content` (string or multi-part list)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


class Turn(BaseModel):
    """A single lossless user+assistant conversation turn."""

    model_config = ConfigDict(extra="forbid")

    turn_id: int = Field(..., ge=1)
    session_id: str = Field(..., min_length=1)
    user_content: str
    assistant_content: str
    episode_id: str | None = None
    char_count: int = Field(default=0, ge=0)
    token_estimate: int = Field(default=0, ge=0)
    created_at: str = Field(default_factory=utc_now_iso)

    prose_token_estimate: int = Field(default=0, ge=0)
    io_token_estimate: int = Field(default=0, ge=0)
    raw_messages: list[dict[str, Any]] | None = None
    has_tool_calls: bool = False
    source_kind: str = "normal"
    continued_from_episode: str | None = None

    def model_post_init(self, __context: Any) -> None:
        combined = f"{self.user_content}\n{self.assistant_content}"
        if self.char_count == 0 and combined.strip():
            object.__setattr__(self, "char_count", len(self.user_content) + len(self.assistant_content))
        if self.token_estimate == 0 and combined.strip():
            object.__setattr__(
                self,
                "token_estimate",
                estimate_tokens(self.user_content) + estimate_tokens(self.assistant_content),
            )
        if not self.prose_token_estimate and not self.io_token_estimate:
            self.prose_token_estimate = self.token_estimate


class EpisodeSlots(BaseModel):
    """Strict 4-slot semantic extraction payload returned by the Consolidator LLM.

    Schema drift is structurally blocked via `extra="forbid"`.
    """

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(..., min_length=1)
    confirmed: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)

    entities: list[str] = Field(default_factory=list)

    @field_validator("entities")
    @classmethod
    def _entities(cls, items: list[str]) -> list[str]:
        return cls._clean_items(items)[:12]

    @field_validator("topic")
    @classmethod
    def _strip_topic(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("topic must not be empty")
        return cleaned

    @field_validator("confirmed", "constraints", "rejected", "open_questions")
    @classmethod
    def _clean_items(cls, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in items:
            text = str(raw).strip()
            if text and text not in seen:
                cleaned.append(text)
                seen.add(text)
        return cleaned


class EpisodeCard(BaseModel):
    """Immutable frozen memory card for a closed semantic episode.

    Hard Invariant 3 & 4:
    - Fixed 4 core semantic slots: confirmed, constraints, rejected, open_questions.
    - Once persisted (`frozen=True`), automated recursive re-summarization is forbidden.
    - Manual user edits to the white-box file set `user_verified=True` upon hot-reload.
    """

    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(..., pattern=r"^ep_\d{3,}$")
    session_id: str = Field(..., min_length=1)
    turn_range: tuple[int, int]
    topic: str = Field(..., min_length=1)
    confirmed: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    revision: int = Field(default=1, ge=1)
    prose_token_estimate: int | None = Field(default=None, ge=0)
    raw_pointer: str = Field(..., min_length=1)
    token_estimate: int = Field(..., ge=0)
    consolidator_model: str = Field(..., min_length=1)
    frozen: bool = True
    user_verified: bool = False
    source_harness: HarnessKind = "proxy"
    project_id: str | None = None
    git_branch: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)

    updated_at: str = ""

    def priced(self):
        import json
        fields = {"topic","confirmed","constraints","open_questions","rejected","entities"}
        cost = estimate_tokens(json.dumps(self.model_dump(include=fields), ensure_ascii=False))
        return self.model_copy(update={"token_estimate":cost})

    @field_validator("turn_range")
    @classmethod
    def _validate_turn_range(cls, value: tuple[int, int]) -> tuple[int, int]:
        start_turn, end_turn = value
        if start_turn < 1 or end_turn < start_turn:
            raise ValueError(f"Invalid turn_range {value}: require 1 <= start <= end")
        return (start_turn, end_turn)


class GateDecision(BaseModel):
    """Boundary detection output produced by a Gatekeeper or safety guardrail."""

    model_config = ConfigDict(extra="forbid")

    should_fold: bool
    is_close: bool
    topic_shift: bool
    complexity: Literal["low", "high"]
    trigger_source: Literal["llm_gatekeeper", "piggyback", "safety_guardrail", "manual_cmd"]
    reason: str
    draft_invalidated: bool = False
    invalidation_target: str = ""
    milestone_prefix: bool = False


class SessionMeta(BaseModel):
    """Lightweight session metadata indexed in SQLite."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    parent_session_id: str | None = None
    branch_turn_id: int | None = None
    profile: str = "general"
    last_static_prefix_sha: str = ""
    fingerprint: str | None = None
    turn_count: int = 0
    episode_count: int = 0
    active_start_turn: int = 1
    boundary_damping_active: bool = False
    project_id: str | None = None
    git_branch: str | None = None
    source_harness: HarnessKind = "proxy"
    external_session_id: str | None = None
    transcript_path: str | None = None
    transcript_offset: int = Field(default=0, ge=0)
    is_internal_worker: bool = False
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class ParsedCommand(BaseModel):
    """Result of inspecting a user prompt for slash commands or episode references."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["none", "unfold", "fold", "cards", "status", "pin", "snapshot", "refold"] = "none"
    subcommand: str = ""
    blob_ids: list[str] = Field(default_factory=list)
    episode_ids: list[str] = Field(default_factory=list)
    argument: str = ""
    cleaned_prompt: str = ""
    is_standalone: bool = False


class BuiltContext(BaseModel):
    """Assembled U-shaped context ready to forward to the primary LLM."""

    model_config = ConfigDict(extra="forbid")

    messages: list[dict[str, Any]]
    card_ids_used: list[str] = Field(default_factory=list)
    unfolded_episode_ids: list[str] = Field(default_factory=list)
    active_turn_ids: list[int] = Field(default_factory=list)
    boundary_damping_applied: bool = False
    prefix_sha256: str = ""
    static_prefix_sha256: str = ""
    pinned_canon_used: bool = False
    snapshot_used: bool = False
    recalled_card_ids: list[str] = Field(default_factory=list)
    cold_index_card_ids: list[str] = Field(default_factory=list)
    estimated_prompt_tokens: int = 0
    estimated_full_linear_tokens: int = 0
    cache_breakpoint_index: int | None = None


class CorrectionAnchor(BaseModel):
    """Reserved audit record capturing an explicit user correction event."""

    model_config = ConfigDict(extra="forbid")

    anchor_id: int | None = None
    session_id: str
    turn_id: int = Field(..., ge=1)
    violated_rule_hint: str
    domain: str = "general"
    created_at: str = Field(default_factory=utc_now_iso)


class QuotaSummary(BaseModel):
    """White-box accounting of background LLM calls and estimated quota share."""

    model_config = ConfigDict(extra="forbid")

    flash_calls: int = Field(default=0, ge=0)
    pro_calls: int = Field(default=0, ge=0)
    refold_calls: int = Field(default=0, ge=0)
    bg_input_tokens: int = Field(default=0, ge=0)
    bg_output_tokens: int = Field(default=0, ge=0)
    main_session_tokens: int = Field(default=0, ge=0)
    estimated_overhead_pct: float | None = Field(default=None, ge=0.0)
    usage_estimated_calls: int = Field(default=0, ge=0)
    by_backend: dict[str, int] = Field(default_factory=dict)


TaskType = Literal["engineering", "creative", "general"]


class PendingTask(BaseModel):
    """High-priority open task pinned in Branch HEAD state_snapshot (max 300 open)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    priority: Literal["P0", "P1", "P2"] = "P1"
    status: Literal["open", "done"] = "open"
    source_turn: int | None = Field(default=None, ge=1)
    updated_at: str = Field(default_factory=utc_now_iso)


class PinProposal(BaseModel):
    """Deterministic proposal to promote a repeatedly stated prohibition to pinned_canon.md."""

    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    project_id: str = Field(..., min_length=1)
    rule_text: str = Field(..., min_length=1)
    normalized_key: str = Field(..., min_length=1)
    hit_count: int = Field(default=1, ge=1)
    evidence_turns: list[int] = Field(default_factory=list)
    status: Literal["pending", "accepted", "dismissed"] = "pending"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class RhythmBaseline(BaseModel):
    """White-box snapshot of a user's adaptive attention rhythm for one task type."""

    model_config = ConfigDict(extra="forbid")

    task_type: TaskType
    t_hat: float = Field(..., ge=4.0, le=24.0)
    k_hat: float = Field(..., ge=3000.0, le=32000.0)
    sample_count: int = Field(default=0, ge=0)
    locked: bool = False
    wake_ratio: float = Field(default=0.35, gt=0.0, lt=1.0)
