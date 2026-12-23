"""Asynchronous lightweight-LLM Gatekeeper scanning only the latest 2-3 turns."""

from __future__ import annotations

from episodic_ctx.llm.backends import LLMBackend, LegacyClientBackendAdapter
from episodic_ctx.llm import schemas

from typing import Any

from episodic_ctx.config import ModelEndpointConfig, OrchestrationConfig
from episodic_ctx.consolidator.prompts import build_gatekeeper_messages
from episodic_ctx.gatekeeper.base import BaseGatekeeper
from episodic_ctx.gatekeeper.guardrails import SafetyGuardrails
from episodic_ctx.llm.client import OpenAICompatClient
from episodic_ctx.models import GateDecision, Turn


class AsyncLLMGatekeeper(BaseGatekeeper):
    """Calls a lightweight OpenAI-compatible model asynchronously on the trailing N-turn window."""

    def __init__(
        self,
        *,
        llm_client: OpenAICompatClient | None = None,
        backend: LLMBackend | None = None,
        usage_recorder=None, rhythm_estimator=None,
        endpoint: ModelEndpointConfig,
        orchestration: OrchestrationConfig,
        guardrails: SafetyGuardrails | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.usage_recorder = usage_recorder
        self.backend = backend or LegacyClientBackendAdapter(llm_client,
            lightweight_endpoint=endpoint, primary_endpoint=endpoint)
        self.rhythm_estimator = rhythm_estimator
        self._last_gate = {}
        self.endpoint = endpoint
        self.orchestration = orchestration
        self.guardrails = guardrails or SafetyGuardrails(orchestration)

    async def evaluate(
        self,
        *,
        active_turns: list[Turn],
        latest_assistant_raw: str | None = None,
        context_tokens: int | None = None,
        previous_dirty_files=None, current_dirty_files=None,
    ) -> GateDecision:
        if not active_turns:
            return GateDecision(
                should_fold=False,
                is_close=False,
                topic_shift=False,
                complexity="low",
                trigger_source="llm_gatekeeper",
                reason="Active buffer is empty",
            )

        ceiling = self.guardrails.check_safety_ceiling(active_turns, context_tokens=context_tokens)
        detox = self.guardrails.has_detox_pre_trigger(active_turns)
        if ceiling is not None and not detox:
            return ceiling

        cfg = self.orchestration
        t_limit,k_limit = cfg.safety_turn_limit,cfg.safety_token_limit
        if cfg.rhythm_enabled and self.rhythm_estimator:
            from episodic_ctx.rhythm.wake_policy import WakePolicy
            sid = active_turns[-1].session_id
            meta = self.rhythm_estimator.repo.get_session(sid)
            baseline = self.rhythm_estimator.get_baseline(meta.profile if meta else cfg.default_profile)
            t_limit,k_limit = baseline.t_hat,baseline.k_hat
            policy = WakePolicy(budget_tier=cfg.budget_tier,min_turns_before_fold=cfg.min_turns_before_fold,
                                eco_wake_stride=cfg.eco_wake_stride)
            signal = policy.has_break_ice_signal(active_turns,previous_dirty_files=previous_dirty_files,
                                                 current_dirty_files=current_dirty_files)
            wake = policy.evaluate(active_turns,baseline,has_detox_pre_trigger=detox,
                has_break_ice_signal=signal, turns_since_last_gate=active_turns[-1].turn_id-self._last_gate.get(sid,-10))
            if not wake.should_call_gatekeeper:
                if meta and wake.reason == "gate_skipped_eco_silent":
                    self.rhythm_estimator.repo.record_audit_event(sid,wake.reason,{})
                return GateDecision(should_fold=False,is_close=False,topic_shift=False,complexity="low",
                                    trigger_source="llm_gatekeeper",reason=wake.reason)
            self._last_gate[sid] = active_turns[-1].turn_id
        elif len(active_turns) < self.orchestration.min_turns_before_fold and not detox:
            return GateDecision(
                should_fold=False,
                is_close=False,
                topic_shift=False,
                complexity="low",
                trigger_source="llm_gatekeeper",
                reason=(
                    f"Skipped LLM gatekeeper below min_turns_before_fold "
                    f"({len(active_turns)} < {self.orchestration.min_turns_before_fold})"
                ),
            )

        window = active_turns[-self.orchestration.gatekeeper_window_turns :]
        messages = build_gatekeeper_messages(window, total_active_turns=len(active_turns))
        cfg = self.orchestration
        if cfg.gatekeeper_mode == "semantic_llm":
            tokens = self.guardrails.active_token_total(active_turns)
            messages[0]["content"] += (
                f"\n活跃区轮数压力={len(active_turns) / t_limit:.4f}，"
                f"正文压力={tokens / k_limit:.4f}（正文 {tokens} Token）。"
                "两个独立比值越高，越需留意自然边界。达到或超过 1 也不能单独触发封包。"
                "仍在推演或等待验证时继续保留原文。"
            )
        try:
            result = await self.backend.complete_json(messages, tier="lightweight",
                json_schema=schemas.GATEKEEPER_JSON_SCHEMA, max_tokens=256)
            if self.usage_recorder:
                self.usage_recorder(active_turns[-1].session_id, "gatekeeper", "lightweight", result)
            raw = result.data
            if cfg.gatekeeper_mode == "semantic_llm":
                flags = ("is_close", "topic_shift", "draft_invalidated", "should_fold")
                if any(key in raw and not isinstance(raw[key], bool) for key in flags):
                    raise ValueError("Expected boolean gate flags")
        except Exception:
            if ceiling is None or not detox:
                raise
            # Keep the rewrite active even when the lightweight model is down.
            return ceiling.model_copy(update={
                "draft_invalidated": True,
                "reason": f"{ceiling.reason}, revision pre-trigger (gate unavailable)",
            })

        is_close = bool(raw.get("is_close", False))
        invalidated = raw.get("draft_invalidated") is True
        topic_shift = bool(raw.get("topic_shift", False))
        should_fold_flag = bool(raw.get("should_fold", is_close or topic_shift or invalidated))
        # Conservative rule: only fold when semantic closure or topic shift is confirmed
        should_fold = should_fold_flag and (is_close or topic_shift or invalidated)
        raw_complexity = str(raw.get("complexity", raw.get("episode_complexity", "low"))).lower()
        complexity = "high" if raw_complexity == "high" else "low"
        reason = str(raw.get("reason", "LLM gatekeeper evaluation")).strip() or "LLM gatekeeper evaluation"

        decision = GateDecision(
            should_fold=should_fold,
            is_close=is_close,
            topic_shift=topic_shift,
            draft_invalidated=invalidated,
            invalidation_target=str(raw.get("invalidation_target") or ""),
            complexity=complexity,
            trigger_source="llm_gatekeeper",
            reason=reason,
        )
        return self.guardrails.apply(decision, active_turns, context_tokens=context_tokens)
