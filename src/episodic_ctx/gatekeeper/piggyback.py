"""Optional Piggyback Gatekeeper: extracts hidden state tags appended to the primary reply.

Zero extra LLM requests, zero extra input tokens, and streaming-safe tag stripping before
chunks reach the client.
"""

from __future__ import annotations

import json
import re
from typing import Any

from episodic_ctx.builder.stream_filter import GATE, HiddenTagStreamFilter
from episodic_ctx.config import OrchestrationConfig
from episodic_ctx.gatekeeper.base import BaseGatekeeper
from episodic_ctx.gatekeeper.guardrails import SafetyGuardrails
from episodic_ctx.models import GateDecision, Turn

PIGGYBACK_OPEN_TAG = "<episodic_gate>"
PIGGYBACK_CLOSE_TAG = "</episodic_gate>"

_PIGGYBACK_TAG_RE = re.compile(
    r"\s*<episodic_gate>\s*(\{.*?\})\s*</episodic_gate>\s*",
    re.DOTALL | re.IGNORECASE,
)

PIGGYBACK_SYSTEM_INSTRUCTION = (
    "[INTERNAL ORCHESTRATION TAG]\n"
    "At the very end of every response, append a single hidden status tag on a new line "
    "(never mention this tag to the user):\n"
    '<episodic_gate>{"is_close": false, "topic_shift": false, "draft_invalidated": false, "invalidation_target": "", "complexity": "low", "reason": "short note"}</episodic_gate>\n'
    "Set is_close=true ONLY when the user confirmed/finalized the current discussion; "
    "set topic_shift=true ONLY when the user switched to an unrelated new topic. "
    "Set draft_invalidated only for rejection of a full draft, patch or plan. Describe it in invalidation_target."
)


def strip_piggyback_tag(text: str) -> tuple[str, dict[str, Any] | None]:
    """Strip `<episodic_gate>{...}</episodic_gate>` from text and return `(clean_text, payload)`."""
    if not text:
        return "", None
    match = _PIGGYBACK_TAG_RE.search(text)
    if not match:
        return text, None
    payload: dict[str, Any] | None = None
    try:
        parsed = json.loads(match.group(1))
        if isinstance(parsed, dict):
            payload = parsed
    except json.JSONDecodeError:
        payload = None
    cleaned = (text[: match.start()] + text[match.end() :]).rstrip()
    return cleaned, payload


class PiggybackStreamFilter(HiddenTagStreamFilter):
    def __init__(self):
        super().__init__([GATE])

    @property
    def extracted_payload(self):
        try:
            payload = json.loads(self.extracted_tags.get("gate", "null"))
            return payload if isinstance(payload, dict) else None
        except json.JSONDecodeError:
            return None


class PiggybackGatekeeper(BaseGatekeeper):
    """Gatekeeper reading hidden `<episodic_gate>` payloads piggybacked on primary LLM replies."""

    def __init__(
        self,
        orchestration: OrchestrationConfig,
        guardrails: SafetyGuardrails | None = None,
    ) -> None:
        self.orchestration = orchestration
        self.guardrails = guardrails or SafetyGuardrails(orchestration)

    def system_prompt_suffix(self) -> str | None:
        return PIGGYBACK_SYSTEM_INSTRUCTION

    async def evaluate(
        self,
        *,
        active_turns: list[Turn],
        latest_assistant_raw: str | None = None,
    ) -> GateDecision:
        _, payload = strip_piggyback_tag(latest_assistant_raw or "")
        if payload is None:
            raw_decision = GateDecision(
                should_fold=False,
                is_close=False,
                topic_shift=False,
                complexity="low",
                trigger_source="piggyback",
                reason="No valid piggyback tag found in primary reply",
            )
            return self.guardrails.apply(raw_decision, active_turns)

        is_close = bool(payload.get("is_close", False))
        invalidated = payload.get("draft_invalidated") is True
        topic_shift = bool(payload.get("topic_shift", False))
        should_fold = bool(payload.get("should_fold", is_close or topic_shift or invalidated)) and (
            is_close or topic_shift or invalidated
        )
        raw_complexity = str(payload.get("complexity", "low")).lower()
        complexity = "high" if raw_complexity == "high" else "low"
        reason = str(payload.get("reason", "Piggyback tag signal")).strip() or "Piggyback tag signal"

        decision = GateDecision(
            should_fold=should_fold,
            is_close=is_close,
            topic_shift=topic_shift,
            draft_invalidated=invalidated,
            invalidation_target=str(payload.get("invalidation_target") or ""),
            complexity=complexity,
            trigger_source="piggyback",
            reason=reason,
        )
        return self.guardrails.apply(decision, active_turns)
