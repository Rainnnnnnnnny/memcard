"""Tiered complexity router preventing the 'small-model IQ bottlecap' on dense episodes.

Hard Invariant 5:
- Simple/routine episodes route to the lightweight gatekeeper model.
- Dense, long, or heavily-revised episodes route to the primary high-capability model for
  single-pass high-fidelity consolidation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from episodic_ctx.config import ModelEndpointConfig, ModelsConfig, OrchestrationConfig
from episodic_ctx.models import GateDecision, Turn

_REVISION_KEYWORDS = (
    "作废", "重写", "废弃", "重来", "scrap", "rewrite",
    "否决",
    "推翻",
    "废除",
    "删掉",
    "改成",
    "不要用",
    "取消",
    "放弃",
    "不对",
    "改一下",
    "reject",
    "discard",
    "abandon",
    "instead",
    "actually no",
    "drop ",
)


@dataclass(frozen=True)
class RoutingDecision:
    tier: Literal["lightweight", "primary"]
    endpoint: ModelEndpointConfig
    reason: str


class ConsolidationRouter:
    """Decides whether a closing episode should be consolidated by the lightweight or primary model."""

    def __init__(self, models: ModelsConfig, orchestration: OrchestrationConfig) -> None:
        self.models = models
        self.orchestration = orchestration

    @staticmethod
    def count_revision_turns(turns: list[Turn]) -> int:
        count = 0
        for turn in turns:
            lowered = turn.user_content.lower()
            if any(kw in lowered for kw in _REVISION_KEYWORDS):
                count += 1
        return count

    def route(self, turns: list[Turn], decision: GateDecision) -> RoutingDecision:
        turn_count = len(turns)
        total_chars = sum(t.char_count for t in turns)
        revision_turns = self.count_revision_turns(turns)

        reasons: list[str] = []
        if self.orchestration.gatekeeper_mode == "semantic_llm":
            reasons.append("semantic_llm: primary consolidation")
        if decision.draft_invalidated:
            reasons.append("detox early fold: draft_invalidated=True")
        if decision.complexity == "high":
            reasons.append("gatekeeper marked complexity=high")
        if decision.trigger_source == "safety_guardrail":
            reasons.append("triggered by safety_guardrail ceiling")
        if turn_count >= self.orchestration.high_complexity_turn_threshold:
            reasons.append(
                f"turn_count {turn_count} >= {self.orchestration.high_complexity_turn_threshold}"
            )
        if total_chars >= self.orchestration.high_complexity_char_threshold:
            reasons.append(
                f"total_chars {total_chars} >= {self.orchestration.high_complexity_char_threshold}"
            )
        if revision_turns >= 2:
            reasons.append(f"high revision density ({revision_turns} turns with overturn/rejection cues)")

        if reasons:
            return RoutingDecision(
                tier="primary",
                endpoint=self.models.primary,
                reason="; ".join(reasons),
            )

        return RoutingDecision(
            tier="lightweight",
            endpoint=self.models.gatekeeper,
            reason=f"routine episode ({turn_count} turns, {total_chars} chars, {revision_turns} revision cues)",
        )
