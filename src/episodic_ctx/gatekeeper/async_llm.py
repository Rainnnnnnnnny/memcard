"""Asynchronous lightweight-LLM Gatekeeper scanning only the latest 2-3 turns."""

from __future__ import annotations

from episodic_ctx.llm.backends import LLMBackend, LegacyClientBackendAdapter
from episodic_ctx.llm import schemas

from typing import Any

from episodic_ctx.config import ModelEndpointConfig, OrchestrationConfig
from episodic_ctx.consolidator.prompts import build_gatekeeper_messages
from episodic_ctx.consolidator.router import ConsolidationRouter
from episodic_ctx.gatekeeper.base import BaseGatekeeper
from episodic_ctx.gatekeeper.guardrails import SafetyGuardrails
from episodic_ctx.harnesses.base import select_safe_prefix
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
        context_window_tokens: int | None = None,
        previous_dirty_files=None, current_dirty_files=None,
        smart_pre_gate: bool = False,
        allow_milestone_prefix: bool = False,
        harness: str | None = None,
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

        pressure_threshold = context_window_tokens // 2 if (context_window_tokens or 0) > 260_000 else 120_000
        usage = dict(context_tokens=context_tokens, context_window_tokens=context_window_tokens)
        ceiling = self.guardrails.check_safety_ceiling(active_turns, **usage)
        detox = self.guardrails.has_detox_pre_trigger(active_turns)
        if ceiling is not None and not detox:
            return ceiling

        cfg = self.orchestration
        t_limit, k_limit = cfg.safety_turn_limit, cfg.safety_token_limit
        break_ice_signal = False
        if cfg.rhythm_enabled and self.rhythm_estimator:
            from episodic_ctx.rhythm.wake_policy import WakePolicy
            sid = active_turns[-1].session_id
            meta = self.rhythm_estimator.repo.get_session(sid)
            baseline = self.rhythm_estimator.get_baseline(meta.profile if meta else cfg.default_profile)
            t_limit, k_limit = baseline.t_hat, baseline.k_hat
            policy = WakePolicy(budget_tier=cfg.budget_tier, min_turns_before_fold=cfg.min_turns_before_fold,
                                eco_wake_stride=cfg.eco_wake_stride)
            break_ice_signal = policy.has_break_ice_signal(
                active_turns, previous_dirty_files=previous_dirty_files,
                current_dirty_files=current_dirty_files,
            )
            wake = policy.evaluate(
                active_turns, baseline, has_detox_pre_trigger=detox,
                has_break_ice_signal=break_ice_signal,
                turns_since_last_gate=active_turns[-1].turn_id - self._last_gate.get(sid, -10),
            )
            if not wake.should_call_gatekeeper:
                if meta and wake.reason == "gate_skipped_eco_silent":
                    self.rhythm_estimator.repo.record_audit_event(sid, wake.reason, {})
                return GateDecision(should_fold=False, is_close=False, topic_shift=False, complexity="low",
                                    trigger_source="llm_gatekeeper", reason=wake.reason)
            if smart_pre_gate and not detox:
                prose_tok = self.guardrails.active_token_total(active_turns)
                ctx_tok = context_tokens or 0
                if (
                    len(active_turns) < 0.75 * t_limit
                    and prose_tok < 0.75 * k_limit
                    and ctx_tok < pressure_threshold
                    and not break_ice_signal
                ):
                    return GateDecision(
                        should_fold=False, is_close=False, topic_shift=False, complexity="low",
                        trigger_source="llm_gatekeeper", reason="smart_pre_gate",
                    )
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
        elif smart_pre_gate and not detox:
            from episodic_ctx.rhythm.wake_policy import WakePolicy
            break_ice_signal = WakePolicy.has_break_ice_signal(
                active_turns, previous_dirty_files=previous_dirty_files,
                current_dirty_files=current_dirty_files,
            )
            prose_tok = self.guardrails.active_token_total(active_turns)
            ctx_tok = context_tokens or 0
            if (
                len(active_turns) < 0.75 * t_limit
                and prose_tok < 0.75 * k_limit
                and ctx_tok < pressure_threshold
                and not break_ice_signal
            ):
                return GateDecision(
                    should_fold=False, is_close=False, topic_shift=False, complexity="low",
                    trigger_source="llm_gatekeeper", reason="smart_pre_gate",
                )

        window = active_turns[-self.orchestration.gatekeeper_window_turns :]
        earlier_turns = active_turns[: -len(window)] if len(active_turns) > len(window) else None
        messages = build_gatekeeper_messages(
            window,
            total_active_turns=len(active_turns),
            earlier_turns=earlier_turns,
        )
        cfg = self.orchestration
        milestone_unlocked = False
        if cfg.gatekeeper_mode == "semantic_llm":
            tokens = self.guardrails.active_token_total(active_turns)
            ctx_tok = context_tokens or 0
            ctx_note = (
                f"，当前上下文={ctx_tok}/{context_window_tokens} Token（{ctx_tok / context_window_tokens:.0%}）"
                if ctx_tok > 0 and context_window_tokens
                else ""
            )
            messages[0]["content"] += (
                f"\n活跃区轮数压力={len(active_turns) / t_limit:.4f}，"
                f"正文压力={tokens / k_limit:.4f}（正文 {tokens} Token）{ctx_note}。"
                "轮数、正文或上下文占比越高，越应积极识别自然边界、路线切换或阶段里程碑；"
                "单靠压力达到或超过 1 不能强行腰斩同一未完结推演，仍在推演或等待验证时继续保留原文。"
            )
            milestone_unlocked = bool(
                allow_milestone_prefix
                and len(active_turns) >= 3
                and (len(active_turns) >= max(4.0, float(t_limit)) or tokens >= k_limit or ctx_tok >= pressure_threshold)
            )
            if milestone_unlocked:
                messages[0]["content"] += (
                    "\n【压力解锁 · 阶段性 T-1 回看规则】当前已进入压力区。当前序轮次（倒数第2轮及之前）"
                    "已形成阶段成果或已证伪并结束前一试验路线（如回归通过/构建落盘/独立文档/Bug验证修复/"
                    "关键帧或样片产出/淘汰旧技术或低清试拍路线并转入新阶段），且最新一轮已推进至下一子任务或新阶段、"
                    "未对刚定型的结论提出返工质疑时，应输出 milestone_prefix=true（同时设 should_fold=true, "
                    "is_close=false, topic_shift=false），系统将仅归档前序轮次并将最新一轮留在活跃区。"
                    "若最新一轮仍在质疑、纠错或继续修改同一未完成稿件，milestone_prefix 必须为 false。"
                )
        gate_schema = (
            schemas.GATEKEEPER_MILESTONE_JSON_SCHEMA
            if milestone_unlocked
            else schemas.GATEKEEPER_JSON_SCHEMA
        )
        try:
            result = await self.backend.complete_json(messages, tier="lightweight",
                json_schema=gate_schema, max_tokens=256)
            if self.usage_recorder:
                self.usage_recorder(active_turns[-1].session_id, "gatekeeper", "lightweight", result)
            raw = result.data
            if cfg.gatekeeper_mode == "semantic_llm":
                flags = ("is_close", "topic_shift", "draft_invalidated", "should_fold", "milestone_prefix")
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
        raw_milestone = bool(
            milestone_unlocked
            and raw.get("milestone_prefix") is True
            and not (is_close or topic_shift or invalidated)
        )
        milestone_prefix = False
        veto_note = ""
        if raw_milestone:
            prior_turns = active_turns[:-1]
            safe_prior = select_safe_prefix(prior_turns, harness=harness)
            if len(safe_prior) < 2 or len(safe_prior) != len(prior_turns):
                veto_note = "milestone_prefix vetoed (unsafe_or_short_prefix)"
            elif ConsolidationRouter.count_revision_turns(active_turns[-1:]) > 0:
                veto_note = "milestone_prefix vetoed (revision_cue_in_latest_turn)"
            else:
                milestone_prefix = True

        should_fold_flag = bool(raw.get("should_fold", is_close or topic_shift or invalidated or milestone_prefix))
        # Conservative rule: only fold when semantic closure, topic shift, detox, or validated milestone prefix holds
        should_fold = should_fold_flag and (is_close or topic_shift or invalidated or milestone_prefix)
        raw_complexity = str(raw.get("complexity", raw.get("episode_complexity", "low"))).lower()
        complexity = "high" if raw_complexity == "high" else "low"
        reason = str(raw.get("reason", "LLM gatekeeper evaluation")).strip() or "LLM gatekeeper evaluation"
        if veto_note:
            reason = f"{reason}; {veto_note}"

        decision = GateDecision(
            should_fold=should_fold,
            is_close=is_close,
            topic_shift=topic_shift,
            draft_invalidated=invalidated,
            invalidation_target=str(raw.get("invalidation_target") or ""),
            milestone_prefix=milestone_prefix,
            complexity=complexity,
            trigger_source="llm_gatekeeper",
            reason=reason,
        )
        return self.guardrails.apply(decision, active_turns, **usage)
