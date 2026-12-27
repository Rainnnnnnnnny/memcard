"""Static safety guardrails: minimum fold floor, turn/token density ceilings, and boundary damping."""

from __future__ import annotations

from episodic_ctx.config import OrchestrationConfig
from episodic_ctx.consolidator.router import ConsolidationRouter
from episodic_ctx.models import GateDecision, Turn


class SafetyGuardrails:
    """Enforces anti-fragmentation floor and token/turn density safety ceilings.

    Anti-pattern guard (engineering_handoff.md §2.2):
    - Never hard-cut on a fixed N-turn mechanical clock for normal episodes.
    - Protect against micro-fragmentation (`min_turns_before_fold`) AND high-density silent-drift
      runaways (`safety_turn_limit` / `safety_token_limit`).
    """

    def __init__(self, config: OrchestrationConfig) -> None:
        self.config = config

    @staticmethod
    def active_token_total(active_turns: list[Turn]) -> int:
        return sum(t.prose_token_estimate for t in active_turns)

    @staticmethod
    def active_char_total(active_turns: list[Turn]) -> int:
        return sum(t.char_count for t in active_turns)

    def has_detox_pre_trigger(self, active_turns: list[Turn]) -> bool:
        cfg = self.config
        return (
            cfg.detox_early_fold_enabled and len(active_turns) >= cfg.detox_min_turns
            and ConsolidationRouter.count_revision_turns(active_turns[-1:]) > 0
            and any(len(t.assistant_content) >= cfg.detox_min_draft_chars for t in active_turns[:-1])
        )

    def check_safety_ceiling(self, active_turns: list[Turn], *, context_tokens: int | None = None,
                             context_window_tokens: int | None = None) -> GateDecision | None:
        """Return a safety_guardrail fold decision if turn or token density hits configured ceilings."""
        turn_count = len(active_turns)
        token_total = self.active_token_total(active_turns)

        if self.config.gatekeeper_mode == "semantic_llm":
            # Prefer the assembled context after tool compaction, including frozen memory.
            used = context_tokens if context_tokens is not None else sum(
                t.prose_token_estimate + t.io_token_estimate for t in active_turns
            )
            window = context_window_tokens or self.config.context_window_tokens
            if used < window * self.config.emergency_ratio:
                return None
            return GateDecision(
                should_fold=True, is_close=False, topic_shift=False, complexity="high",
                trigger_source="safety_guardrail",
                reason=f"Context pressure {used}/{window} tokens",
            )

        if turn_count >= self.config.safety_turn_limit:
            return GateDecision(
                should_fold=True,
                is_close=False,
                topic_shift=False,
                complexity="high",
                trigger_source="safety_guardrail",
                reason=(
                    f"Active episode reached safety_turn_limit "
                    f"({turn_count} >= {self.config.safety_turn_limit})"
                ),
            )

        if token_total >= self.config.safety_token_limit:
            return GateDecision(
                should_fold=True,
                is_close=False,
                topic_shift=False,
                complexity="high",
                trigger_source="safety_guardrail",
                reason=(
                    f"Active episode reached safety_token_limit "
                    f"({token_total} >= {self.config.safety_token_limit} tokens)"
                ),
            )

        return None

    def apply(self, decision: GateDecision, active_turns: list[Turn], *, context_tokens: int | None = None,
              context_window_tokens: int | None = None) -> GateDecision:
        """Combine a raw Gatekeeper decision with safety ceilings and min-turn anti-fragmentation floor."""
        # Manual commands always bypass automatic guardrails
        if decision.trigger_source == "manual_cmd":
            return decision

        if decision.draft_invalidated and self.config.detox_early_fold_enabled and (
            len(active_turns) >= self.config.detox_min_turns
            or any(len(t.assistant_content) >= self.config.detox_min_draft_chars for t in active_turns[:-1])
        ):
            return decision.model_copy(update={"should_fold": True, "complexity": "high"})

        # 1. Safety ceiling always takes priority to prevent silent drift in marathon episodes
        ceiling = self.check_safety_ceiling(active_turns, context_tokens=context_tokens,
                                            context_window_tokens=context_window_tokens)
        if ceiling is not None:
            # Preserve topic_shift signal if the LLM also detected one so boundary damping triggers
            if decision.topic_shift:
                return ceiling.model_copy(
                    update={
                        "topic_shift": True,
                        "reason": f"{ceiling.reason}; topic_shift also detected",
                    }
                )
            return ceiling

        # 2. Enforce anti-fragmentation minimum turn floor for automatic folds
        turn_count = len(active_turns)
        if decision.should_fold and turn_count < self.config.min_turns_before_fold:
            return decision.model_copy(
                update={
                    "should_fold": False,
                    "reason": (
                        f"Suppressed auto-fold below min_turns_before_fold "
                        f"({turn_count} < {self.config.min_turns_before_fold}); "
                        f"raw_reason={decision.reason}"
                    ),
                }
            )

        # 3. Escalate complexity flag if active episode crosses high-complexity thresholds
        char_total = self.active_char_total(active_turns)
        if (
            decision.should_fold
            and decision.complexity == "low"
            and (
                turn_count >= self.config.high_complexity_turn_threshold
                or char_total >= self.config.high_complexity_char_threshold
            )
        ):
            return decision.model_copy(update={"complexity": "high"})

        return decision
