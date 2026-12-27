"""Tiered complexity router preventing the 'small-model IQ bottlecap' on dense episodes.

Hard Invariant 5:
- Simple/routine episodes route to the lightweight gatekeeper model.
- Dense, long, or heavily-revised episodes route to the primary high-capability model for
  single-pass high-fidelity consolidation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from episodic_ctx.config import ModelEndpointConfig, ModelsConfig, OrchestrationConfig
from episodic_ctx.models import GateDecision, Turn

def user_statements(text):
    text = re.sub(r"<!--\s*MEMCARD_CONTEXT_START\s*-->.*?(?:<!--\s*MEMCARD_CONTEXT_END\s*-->|\Z)|\x60\x60\x60.*?(?:\x60\x60\x60|\Z)", "", text or "", flags=re.S)
    text = re.sub(r"(?<!\w)'[^'\n]+'(?!\w)|‘[^’]*’|『[^』]*』", "", text)
    text = re.sub(r'(?m)^\s*>.*$|“[^”]*”|「[^」]*」|"[^"\n]*"|\x60[^\x60]*\x60', "", text)
    for line in re.findall(r"[^。！？!?\n]+[。！？!?]?", text):
        if not re.search(r"[?？]|吗[。！!]?$|没(?:有)?说|并非|不是说|是否|引用|举例|例如",line):
            yield line.strip()


_REVISION_KEYWORDS = (
    "是错的","说错了","搞错了","记错了","有误","不成立","记反了","is wrong",
    "that's wrong","incorrect","改为","恢复","do not use","禁止使用","别用",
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
    def has_revision_cue(text: str) -> bool:
        return any(kw in line.lower() for line in user_statements(text) for kw in _REVISION_KEYWORDS)

    @staticmethod
    def count_revision_turns(turns: list[Turn]) -> int:
        return sum(1 for turn in turns if ConsolidationRouter.has_revision_cue(turn.user_content))

    def route(
        self,
        turns: list[Turn],
        decision: GateDecision,
        *,
        force_primary: bool = False,
    ) -> RoutingDecision:
        turn_count = len(turns)
        total_chars = sum(t.char_count for t in turns)
        revision_turns = self.count_revision_turns(turns)

        reasons: list[str] = []
        if force_primary:
            reasons.append("enhanced_mode: primary consolidation")
        elif (
            self.orchestration.gatekeeper_mode == "semantic_llm"
            and self.orchestration.budget_tier == "proxy"
        ):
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
