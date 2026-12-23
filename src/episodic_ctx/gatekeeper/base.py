"""Abstract Gatekeeper interface ([When] layer — completely decoupled from Consolidator [What])."""

from __future__ import annotations

from abc import ABC, abstractmethod

from episodic_ctx.models import GateDecision, Turn


class BaseGatekeeper(ABC):
    """Determines *when* the active working buffer should be closed and folded into an EpisodeCard."""

    def system_prompt_suffix(self) -> str | None:
        """Optional deterministic instruction appended to the System Prompt (used by piggyback mode)."""
        return None

    @abstractmethod
    async def evaluate(
        self,
        *,
        active_turns: list[Turn],
        latest_assistant_raw: str | None = None,
    ) -> GateDecision:
        """Evaluate recent active turns and return a structured GateDecision."""


class ManualOnlyGatekeeper(BaseGatekeeper):
    """Disables automatic boundary folding; episodes fold only on `/fold` or safety limits if enforced."""

    async def evaluate(
        self,
        *,
        active_turns: list[Turn],
        latest_assistant_raw: str | None = None,
    ) -> GateDecision:
        return GateDecision(
            should_fold=False,
            is_close=False,
            topic_shift=False,
            complexity="low",
            trigger_source="manual_cmd",
            reason="manual_only mode active; waiting for explicit /fold command",
        )
