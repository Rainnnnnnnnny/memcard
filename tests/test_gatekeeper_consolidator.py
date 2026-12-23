"""Mock unit tests for Step 4: LLM client, Gatekeeper (async + piggyback + guardrails), Consolidator router/schema, and DriftAuditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from episodic_ctx.auditor import DriftAuditor
from episodic_ctx.config import ModelEndpointConfig, ModelsConfig, OrchestrationConfig
from episodic_ctx.consolidator import (
    ConsolidationRouter,
    ConsolidationSchemaError,
    SinglePassConsolidator,
)
from episodic_ctx.gatekeeper import (
    AsyncLLMGatekeeper,
    PiggybackGatekeeper,
    PiggybackStreamFilter,
    SafetyGuardrails,
    strip_piggyback_tag,
)
from episodic_ctx.llm.client import OpenAICompatClient
from episodic_ctx.models import GateDecision, Turn
from episodic_ctx.storage.sqlite_repo import SQLiteRepository


def _turns(count: int, *, user_template: str = "第{i}轮讨论内容", repeat_len: int = 1) -> list[Turn]:
    return [
        Turn(
            turn_id=i,
            session_id="sess_s4",
            user_content=user_template.format(i=i) * repeat_len,
            assistant_content=f"第{i}轮回复内容" * repeat_len,
        )
        for i in range(1, count + 1)
    ]


def _make_models() -> ModelsConfig:
    return ModelsConfig(
        primary=ModelEndpointConfig(
            base_url="http://mock.local/v1",
            model="mock-primary-pro",
            api_key_override="sk-primary",
        ),
        gatekeeper=ModelEndpointConfig(
            base_url="http://mock.local/v1",
            model="mock-gate-flash",
            api_key_override="sk-gate",
        ),
    )


async def test_async_gatekeeper_and_guardrails() -> None:
    orch = OrchestrationConfig(
        min_turns_before_fold=3,
        safety_turn_limit=5,
        safety_token_limit=10000,
    )
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "should_fold": True,
                                    "is_close": True,
                                    "topic_shift": False,
                                    "complexity": "low",
                                    "reason": "用户已明确定稿",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    }
                ]
            },
        )

    client = OpenAICompatClient(transport=httpx.MockTransport(handler))
    try:
        gate = AsyncLLMGatekeeper(
            llm_client=client,
            endpoint=_make_models().gatekeeper,
            orchestration=orch,
        )

        # Below min_turns_before_fold (2 < 3): must NOT fold and shouldn't even waste a gatekeeper LLM call
        d_short = await gate.evaluate(active_turns=_turns(2))
        assert d_short.should_fold is False
        assert len(calls) == 0

        # At 3 turns: calls lightweight model on trailing window and approves fold
        d_ok = await gate.evaluate(active_turns=_turns(3))
        assert d_ok.should_fold is True
        assert d_ok.is_close is True
        assert d_ok.trigger_source == "llm_gatekeeper"
        assert len(calls) == 1

        # At safety_turn_limit (5 >= 5): triggers safety_guardrail directly with high complexity
        d_safe = await gate.evaluate(active_turns=_turns(5))
        assert d_safe.should_fold is True
        assert d_safe.trigger_source == "safety_guardrail"
        assert d_safe.complexity == "high"
    finally:
        await client.aclose()


async def test_piggyback_stream_filter_and_gatekeeper() -> None:
    # Simulate awkward token splitting right across `<episodic_gate>` and `</episodic_gate>`
    raw_chunks = [
        "好的，这个方案",
        "就这么定稿了！\n<epi",
        "sodic_gate>{\"is_close\": true, ",
        "\"topic_shift\": true, \"complexity\": \"low\", \"reason\": \"用户确认并切新话题\"}</epi",
        "sodic_gate>",
    ]
    filt = PiggybackStreamFilter()
    emitted = "".join(filt.feed(c) for c in raw_chunks) + filt.finalize()
    assert emitted.strip() == "好的，这个方案就这么定稿了！"
    assert "<episodic_gate>" not in emitted
    assert filt.extracted_payload is not None
    assert filt.extracted_payload["is_close"] is True
    assert filt.extracted_payload["topic_shift"] is True

    # Non-streaming strip helper
    full_text = "".join(raw_chunks)
    clean, payload = strip_piggyback_tag(full_text)
    assert clean == "好的，这个方案就这么定稿了！"
    assert payload is not None and payload["topic_shift"] is True

    orch = OrchestrationConfig(min_turns_before_fold=3)
    pg = PiggybackGatekeeper(orch, SafetyGuardrails(orch))

    # Below min_turns_before_fold -> suppressed
    d_suppressed = await pg.evaluate(active_turns=_turns(2), latest_assistant_raw=full_text)
    assert d_suppressed.should_fold is False

    # At 3 turns -> folds with topic_shift=True
    d_fold = await pg.evaluate(active_turns=_turns(3), latest_assistant_raw=full_text)
    assert d_fold.should_fold is True
    assert d_fold.topic_shift is True
    assert d_fold.trigger_source == "piggyback"


async def test_tiered_router_and_strict_schema_consolidator() -> None:
    models = _make_models()
    orch = OrchestrationConfig(
        high_complexity_turn_threshold=6,
        high_complexity_char_threshold=500,
    )
    router = ConsolidationRouter(models, orch)

    low_decision = GateDecision(
        should_fold=True,
        is_close=True,
        topic_shift=False,
        complexity="low",
        trigger_source="llm_gatekeeper",
        reason="routine close",
    )

    # Routine 3-turn episode -> lightweight gatekeeper model
    r_low = router.route(_turns(3), low_decision)
    assert r_low.tier == "lightweight"
    assert r_low.endpoint.model == "mock-gate-flash"

    # High turn count (>= 6) -> primary model
    r_high_turns = router.route(_turns(6), low_decision)
    assert r_high_turns.tier == "primary"
    assert r_high_turns.endpoint.model == "mock-primary-pro"

    # High revision density (>= 2 overturn/rejection turns) -> primary model even at 3 turns
    revised_turns = [
        Turn(turn_id=1, session_id="s", user_content="方案 A 否决掉，太复杂了", assistant_content="收到"),
        Turn(turn_id=2, session_id="s", user_content="不对，B 也推翻改成 C", assistant_content="明白"),
        Turn(turn_id=3, session_id="s", user_content="就按 C 定稿", assistant_content="锁定 C"),
    ]
    r_rev = router.route(revised_turns, low_decision)
    assert r_rev.tier == "primary"

    # Consolidator test: valid 4-slot JSON succeeds; drifted extra field MUST raise ConsolidationSchemaError
    mode = {"drift": False}
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        payload = {
            "topic": "最终方案 C 定稿",
            "confirmed": ["采用方案 C"],
            "constraints": ["不可恢复方案 A 与 B"],
            "rejected": ["方案 A（过于复杂）", "方案 B（已推翻）"],
            "open_questions": [],
        }
        if mode["drift"]:
            payload["invented_dynamic_field"] = "schema drift!"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)}}]},
        )

    client = OpenAICompatClient(transport=httpx.MockTransport(handler))
    try:
        consolidator = SinglePassConsolidator(llm_client=client, router=router)
        card, routing = await consolidator.consolidate(
            session_id="sess_s4",
            episode_id="ep_001",
            turns=revised_turns,
            decision=low_decision,
        )
        assert routing.tier == "primary"
        assert seen_models[-1] == "mock-primary-pro"
        assert card.frozen is True
        assert card.consolidator_model == "mock-primary-pro"
        assert card.turn_range == (1, 3)
        assert "方案 A（过于复杂）" in card.rejected

        # Hard Invariant 3: Dynamic schema mutation must be rejected
        mode["drift"] = True
        with pytest.raises(ConsolidationSchemaError):
            await consolidator.consolidate(
                session_id="sess_s4",
                episode_id="ep_002",
                turns=revised_turns,
                decision=low_decision,
            )

        # Hard Invariant 3: Refuses to re-consolidate already folded turns
        already_folded = [revised_turns[0].model_copy(update={"episode_id": "ep_001"})]
        mode["drift"] = False
        with pytest.raises(ValueError, match="recursive secondary summarization"):
            await consolidator.consolidate(
                session_id="sess_s4",
                episode_id="ep_002",
                turns=already_folded,
                decision=low_decision,
            )
    finally:
        await client.aclose()


async def test_drift_auditor_skeleton(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "audit.db")
    repo.get_or_create_session("sess_audit")
    auditor = DriftAuditor(repo=repo)

    anchor = auditor.record_correction_anchor(
        "sess_audit",
        turn_id=14,
        violated_rule_hint="禁止复活已否决的双胞胎支线",
        domain="fiction",
    )
    assert anchor.anchor_id is not None

    checklist = auditor.get_high_risk_constraint_checklist("fiction", session_id="sess_audit")
    assert any("双胞胎支线" in item for item in checklist)
    assert any("超自然" in item for item in checklist)

    with pytest.raises(NotImplementedError):
        await auditor.binary_search_drift_origin(
            "sess_audit",
            "禁止复活已否决的双胞胎支线",
            end_turn=14,
        )
