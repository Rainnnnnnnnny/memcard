"""Single-pass fixed-4-slot episode consolidator with strict schema & immutability enforcement."""

from __future__ import annotations

from episodic_ctx.llm.backends import LLMBackend, LegacyClientBackendAdapter
from episodic_ctx.llm import schemas

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, ValidationError

from episodic_ctx.consolidator.validator import HARD_INTEGRITY_ISSUES, IntegrityReport, IntegrityValidator

from episodic_ctx.consolidator.prompts import build_consolidator_messages, extract_decision_signals
from episodic_ctx.consolidator.router import ConsolidationRouter, RoutingDecision
from episodic_ctx.llm.client import OpenAICompatClient
from episodic_ctx.models import EpisodeCard, EpisodeSlots, GateDecision, Turn, utc_now_iso


class _Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    episode: EpisodeSlots
    state_snapshot: str | None = None
    pending_tasks: list[str] | None = None
    corrections: list[dict] | None = None


@dataclass(frozen=True)
class ConsolidationOutcome:
    card: EpisodeCard
    routing: RoutingDecision
    state_snapshot: str | None = None
    integrity_report: IntegrityReport | None = None
    escalated: bool = False
    pending_tasks: list[str] | None = None
    corrections: list[dict] | None = None


class ConsolidationSchemaError(RuntimeError):
    """Raised when the Consolidator LLM violates the locked 4-slot EpisodeCard schema."""


class SinglePassConsolidator:
    """Extracts a single immutable EpisodeCard from a closed list of lossless Turns.

    Hard Invariant 3:
    - Fixed 4 semantic slots (`confirmed`, `constraints`, `rejected`, `open_questions`) + `topic`.
    - Strictly rejects unknown/drifted schema fields via `EpisodeSlots` (`extra="forbid"`).
    - Produces `frozen=True` cards meant to be persisted once and NEVER recursively re-summarized.
    """

    def __init__(
        self,
        *,
        llm_client: OpenAICompatClient | None = None,
        backend: LLMBackend | None = None,
        usage_recorder=None,
        router: ConsolidationRouter,
    ) -> None:
        self.llm_client = llm_client
        self.usage_recorder = usage_recorder
        self.backend = backend or LegacyClientBackendAdapter(llm_client,
            lightweight_endpoint=router.models.gatekeeper, primary_endpoint=router.models.primary)
        self.router = router

    async def consolidate(
        self,
        *,
        session_id: str,
        episode_id: str,
        turns: list[Turn],
        decision: GateDecision,
        topic_hint: str | None = None,
    ) -> tuple[EpisodeCard, RoutingDecision]:
        outcome = await self.consolidate_episode(session_id=session_id, episode_id=episode_id,
                                                 turns=turns, decision=decision, topic_hint=topic_hint)
        return outcome.card, outcome.routing

    async def refold_episode(self, session_id: str, episode_id: str, turns: list[Turn], *,
                             previous_revision: int, user_hint: str | None = None,
                             profile_instruction: str | None = None,
                             invalidation_cue: str | None = None, draft_invalidated: bool = False,
                             invalidation_target: str = "",
                             previous_state_snapshot: str | None = None,
                             enable_state_snapshot: bool = False) -> ConsolidationOutcome:
        if any(t.session_id != session_id or t.episode_id not in (None, episode_id) for t in turns):
            raise ValueError("Archive does not match requested episode")
        decision = GateDecision(should_fold=True, is_close=True, topic_shift=False, complexity="high",
                                trigger_source="manual_cmd", reason="explicit refold",
                                draft_invalidated=draft_invalidated, invalidation_target=invalidation_target)
        outcome = await self.consolidate_episode(
            session_id=session_id, episode_id=episode_id, decision=decision,
            turns=[t.model_copy(update={"episode_id": None}) for t in turns],
            profile_instruction=profile_instruction,
            invalidation_cue=invalidation_cue, topic_hint=user_hint, previous_state_snapshot=previous_state_snapshot,
            enable_state_snapshot=enable_state_snapshot,
        )
        outcome.card.revision = previous_revision + 1
        return outcome

    async def consolidate_episode(
        self, *, session_id: str, episode_id: str, turns: list[Turn], decision: GateDecision,
        topic_hint: str | None = None, invalidation_cue: str | None = None,
        previous_state_snapshot: str | None = None, enable_state_snapshot: bool = False,
        profile_instruction: str | None = None,
        enhanced: bool = False,
        host_model: str | None = None,
    ) -> ConsolidationOutcome:
        if not turns:
            raise ValueError("Cannot consolidate an empty list of turns")

        # Hard Invariant 3 guard: refuse to re-consolidate turns already belonging to a frozen episode
        already_folded = [t.turn_id for t in turns if t.episode_id is not None]
        if already_folded:
            raise ValueError(
                f"Turns {already_folded} are already folded into frozen episodes; "
                "recursive secondary summarization is forbidden."
            )

        routing = (
            self.router.route(turns, decision, force_primary=True)
            if enhanced
            else self.router.route(turns, decision)
        )
        cfg = self.router.orchestration
        if cfg.gatekeeper_mode == "semantic_llm":
            profile_instruction = (profile_instruction or "") + (
                "\n在四槽内保留多目标取舍、执行先后、例外及不可牺牲的条件。"
                "同一次尝试同时出现的效果、残留问题和副作用须关联记录，注明轮次。"
                "区分当时观察和后续修复，保留有效的历史事实，不能用最终状态覆盖故障经过。"
                "如需输出快照，只写最新生效状态，未验证的推测不能写成事实。"
            )
        signals = extract_decision_signals(turns) if enhanced else None
        complex_primary = (
            ConsolidationRouter.count_revision_turns(turns) >= 2
            or decision.draft_invalidated
            or len(turns) >= 8
        )
        feedback = None
        report = None
        while True:
            messages = build_consolidator_messages(
                turns, episode_id=episode_id, topic_hint=topic_hint, invalidation_cue=invalidation_cue,
                previous_state_snapshot=previous_state_snapshot, enable_state_snapshot=enable_state_snapshot,
                integrity_feedback=feedback, profile_instruction=profile_instruction,
                card_language=cfg.card_language,
                decision_signals=signals,
            )
            schema = (schemas.CONSOLIDATOR_ENVELOPE_JSON_SCHEMA if enable_state_snapshot
                      else schemas.CONSOLIDATOR_CARD_JSON_SCHEMA)
            call_kwargs: dict[str, object] = {"tier": routing.tier, "json_schema": schema}
            if enhanced and routing.tier == "primary" and (complex_primary or feedback is not None):
                call_kwargs["effort_override"] = "medium"
            if routing.tier == "primary" and host_model:
                call_kwargs["model_override"] = host_model
            result = await self.backend.complete_json(messages, **call_kwargs)
            if self.usage_recorder:
                role = "refold" if decision.reason == "explicit refold" else "consolidator"
                self.usage_recorder(session_id, role, routing.tier, result)
            raw_json = result.data
            snapshot = pending = corrections = None
            try:
                if "episode" in raw_json:
                    envelope = _Envelope.model_validate(raw_json)
                    corrections = envelope.corrections
                    pending = envelope.pending_tasks
                    slots, snapshot = envelope.episode, envelope.state_snapshot
                else:
                    slots = EpisodeSlots.model_validate(raw_json)
            except ValidationError as exc:
                raise ConsolidationSchemaError(
                    f"Consolidator output violated locked 4-slot schema (model={routing.endpoint.model}): {exc}"
                ) from exc
            if cfg.enable_integrity_validator:
                report = IntegrityValidator().validate(slots, turns, decision)
            if report and report.severe and routing.tier == "lightweight" and cfg.integrity_auto_escalate_primary:
                feedback = report.issues
                routing = RoutingDecision("primary", self.router.models.primary, "integrity: " + ", ".join(feedback))
                continue
            if (
                report
                and enhanced
                and feedback is None
                and cfg.integrity_auto_escalate_primary
                and any(issue in HARD_INTEGRITY_ISSUES for issue in report.issues)
            ):
                feedback = report.issues
                continue
            break

        start_turn = turns[0].turn_id
        end_turn = turns[-1].turn_id
        token_estimate = sum(t.token_estimate for t in turns)

        card = EpisodeCard(
            episode_id=episode_id,
            session_id=session_id,
            turn_range=(start_turn, end_turn),
            **slots.model_dump(),
            prose_token_estimate=sum(t.prose_token_estimate for t in turns),
            raw_pointer=f"archive/{episode_id}_raw.jsonl",
            token_estimate=token_estimate,
            consolidator_model=result.model,
            frozen=True,
            user_verified=False,
            created_at=utc_now_iso(),
        )
        return ConsolidationOutcome(card.priced(), routing, snapshot, report, feedback is not None, pending, corrections)
