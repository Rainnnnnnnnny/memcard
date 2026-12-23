"""Budget tier wake policy (`balanced` default / optional `eco` / `proxy`).

Locked Decision (Option B — 2026-12-21):
- `balanced` (MemCard companion default): Once `len(active_turns) >= min_turns_before_fold` (3)
  OR Detox pre-trigger fires, invoke the Flash LLM Gatekeeper on EVERY turn using personalized
  `(T_hat, K_hat)` pressure ratios (zero silent skip, maximum boundary fidelity).
- `eco` (opt-in quota saver): Silent accumulation only when `max(p_turn, p_tok) < wake_ratio` (0.35)
  AND neither Detox pre-trigger nor deterministic break-ice signals (explicit close/shift keywords
  or Git dirty-file-set switch) fired; above 0.35x, invoke Flash Gatekeeper (respecting `eco_wake_stride`,
  always waking immediately on Detox or `p_max >= 0.85`).
- `proxy`: Full BYOK transparent proxy mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from episodic_ctx.models import RhythmBaseline, Turn

BREAK_ICE_KEYWORDS: tuple[str, ...] = (
    "定稿",
    "就这么定",
    "搞定了",
    "先这样",
    "下一个",
    "换个话题",
    "顺便问下",
    "另外",
    "done",
    "ship it",
    "looks good",
    "next task",
    "switching to",
    "unrelated",
    "new topic",
)


@dataclass(frozen=True)
class WakeDecision:
    should_call_gatekeeper: bool
    turn_pressure: float
    token_pressure: float
    reason: str
    break_ice_triggered: bool = False


class WakePolicy:
    """Determines whether the Flash Gatekeeper should run on the current active buffer."""

    def __init__(
        self,
        *,
        budget_tier: Literal["balanced", "eco", "proxy"] = "balanced",
        min_turns_before_fold: int = 3,
        eco_wake_stride: int = 1,
    ) -> None:
        self.budget_tier = budget_tier
        self.min_turns_before_fold = min_turns_before_fold
        self.eco_wake_stride = eco_wake_stride

    @staticmethod
    def has_break_ice_signal(
        active_turns: list[Turn],
        *,
        previous_dirty_files: frozenset[str] | None = None,
        current_dirty_files: frozenset[str] | None = None,
    ) -> bool:
        """Deterministic 0-LLM check for explicit close/topic-shift cues or Git working-set jump."""
        if not active_turns:
            return False
        latest = active_turns[-1].user_content.lower()
        if any(kw in latest for kw in BREAK_ICE_KEYWORDS):
            return True
        if (
            previous_dirty_files
            and current_dirty_files
            and not (previous_dirty_files & current_dirty_files)
        ):
            return True
        return False

    def evaluate(
        self,
        active_turns: list[Turn],
        baseline: RhythmBaseline,
        *,
        has_detox_pre_trigger: bool = False,
        has_break_ice_signal: bool = False,
        turns_since_last_gate: int = 1,
    ) -> WakeDecision:
        t = len(active_turns)/baseline.t_hat
        k = sum(x.prose_token_estimate for x in active_turns)/baseline.k_hat
        if has_detox_pre_trigger:
            return WakeDecision(True,t,k,"detox")
        if len(active_turns) < self.min_turns_before_fold:
            return WakeDecision(False, t, k, "below_min_turns")
        if self.budget_tier == "eco":
            if has_break_ice_signal:
                return WakeDecision(True,t,k,"break_ice",True)
            if max(t,k) < baseline.wake_ratio:
                return WakeDecision(False,t,k,"gate_skipped_eco_silent")
            if max(t,k) < .85 and turns_since_last_gate < self.eco_wake_stride:
                return WakeDecision(False,t,k,"eco_stride")
            return WakeDecision(True,t,k,"pressure")
        return WakeDecision(True, t, k, self.budget_tier)
