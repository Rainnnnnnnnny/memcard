"""Unit tests for Step 3: slash command parsing, U-shaped assembly, byte-stable active prefix, and ephemeral unfold."""

from __future__ import annotations

import json

from episodic_ctx.builder.commands import parse_user_command
from episodic_ctx.builder.context_builder import ContextBuilder, compute_messages_sha256
from episodic_ctx.models import EpisodeCard, Turn


def _sample_card() -> EpisodeCard:
    return EpisodeCard(
        episode_id="ep_001",
        session_id="sess_ctx",
        turn_range=(1, 4),
        topic="接口协议与数据库选型",
        confirmed=["代理监听 127.0.0.1:8787", "使用本地 SQLite 存储索引"],
        constraints=["零 Docker 依赖", "严禁修改活跃回合历史前缀"],
        rejected=["引入 Neo4j 图数据库（过重，已否决）"],
        open_questions=["是否需要支持 Anthropic 原生协议"],
        raw_pointer="archive/ep_001_raw.jsonl",
        token_estimate=450,
        consolidator_model="mock-pro",
    )


def _sample_archived_turns() -> list[Turn]:
    return [
        Turn(
            turn_id=1,
            session_id="sess_ctx",
            episode_id="ep_001",
            user_content="我们要不要上 Neo4j 做知识图谱？",
            assistant_content="Neo4j 需要 Docker 且运维较重，本地单机建议直接 SQLite + 文件账本。",
        ),
        Turn(
            turn_id=2,
            session_id="sess_ctx",
            episode_id="ep_001",
            user_content="好，明确否决 Neo4j，锁死 SQLite + 零 Docker。",
            assistant_content="已锁定约束：零 Docker，使用本地 SQLite。",
        ),
    ]


def test_command_parser_variants() -> None:
    cmd1 = parse_user_command("/unfold ep_001")
    assert cmd1.kind == "unfold"
    assert cmd1.episode_ids == ["ep_001"]
    assert cmd1.is_standalone is True

    cmd2 = parse_user_command("/unfold ep_001 ep_003 请帮我核对当初否决 Neo4j 的理由")
    assert cmd2.kind == "unfold"
    assert cmd2.episode_ids == ["ep_001", "ep_003"]
    assert cmd2.cleaned_prompt == "请帮我核对当初否决 Neo4j 的理由"
    assert cmd2.is_standalone is False

    cmd3 = parse_user_command("/fold 阶段一架构定稿")
    assert cmd3.kind == "fold"
    assert cmd3.argument == "阶段一架构定稿"
    assert cmd3.is_standalone is True

    cmd4 = parse_user_command("/cards")
    assert cmd4.kind == "cards"
    assert cmd4.is_standalone is True

    cmd5 = parse_user_command("请结合 ep_002 的结论继续推演", auto_unfold_episode_refs=True)
    assert cmd5.kind == "none"
    assert cmd5.episode_ids == ["ep_002"]

    cmd6 = parse_user_command("请结合 ep_002 的结论继续推演", auto_unfold_episode_refs=False)
    assert cmd6.kind == "none"
    assert cmd6.episode_ids == []


def test_u_shape_order_and_active_prefix_byte_stability() -> None:
    """Hard Invariant 2: While an episode is active, previously sent prefix bytes must NEVER mutate."""
    builder = ContextBuilder(ledger_injection_mode="system")
    sys_msgs = [{"role": "system", "content": "你是一名严谨的系统架构师。"}]
    cards = [_sample_card()]

    # Turn 5 (first turn of new active episode, with boundary damping from previous topic_shift)
    ctx_t5 = builder.build(
        system_messages=sys_msgs,
        frozen_cards=cards,
        active_turns=[],
        current_user_message="现在开始设计流式转发模块。",
        boundary_damping_active=True,
    )
    # Expected order: [System, Frozen Ledger, Boundary Reset, User(t5)]
    assert len(ctx_t5.messages) == 4
    assert ctx_t5.messages[0]["content"] == "你是一名严谨的系统架构师。"
    assert "[EPISODIC MEMORY LEDGER - READ ONLY]" in ctx_t5.messages[1]["content"]
    assert "Rejected (DO NOT REVIVE)" in ctx_t5.messages[1]["content"]
    assert "[TOPIC BOUNDARY RESET]" in ctx_t5.messages[2]["content"]
    assert ctx_t5.messages[3] == {"role": "user", "content": "现在开始设计流式转发模块。"}

    # Turn 6 (active episode continues -> Turn 5 added verbatim to Active Buffer)
    active_after_t5 = [
        Turn(
            turn_id=5,
            session_id="sess_ctx",
            user_content="现在开始设计流式转发模块。",
            assistant_content="建议使用 httpx stream 逐块转发 SSE。",
        )
    ]
    ctx_t6 = builder.build(
        system_messages=sys_msgs,
        frozen_cards=cards,
        active_turns=active_after_t5,
        current_user_message="超时的时候怎么降级？",
        boundary_damping_active=True,
    )
    # Prefix of ctx_t6[:4] MUST be 100% byte-for-byte identical to ctx_t5.messages!
    assert json.dumps(ctx_t6.messages[:4], ensure_ascii=False) == json.dumps(
        ctx_t5.messages, ensure_ascii=False
    )
    assert compute_messages_sha256(ctx_t6.messages[:4]) == compute_messages_sha256(ctx_t5.messages)

    # Turn 7 (active episode continues -> Turn 6 added verbatim)
    active_after_t6 = active_after_t5 + [
        Turn(
            turn_id=6,
            session_id="sess_ctx",
            user_content="超时的时候怎么降级？",
            assistant_content="捕获异常并直接透传原始 messages 给主模型。",
        )
    ]
    ctx_t7 = builder.build(
        system_messages=sys_msgs,
        frozen_cards=cards,
        active_turns=active_after_t6,
        current_user_message="好的，流式错误也要保护。",
        boundary_damping_active=True,
    )
    # Prefix of ctx_t7[:6] MUST be 100% byte-for-byte identical to ctx_t6.messages!
    assert json.dumps(ctx_t7.messages[:6], ensure_ascii=False) == json.dumps(
        ctx_t6.messages, ensure_ascii=False
    )


def test_ephemeral_unfold_only_applies_to_current_turn() -> None:
    """Hard Invariant 6: /unfold injects raw turns for the current turn only and disappears next turn."""
    builder = ContextBuilder(ledger_injection_mode="system")
    sys_msgs = [{"role": "system", "content": "System prompt"}]
    cards = [_sample_card()]
    active = [
        Turn(
            turn_id=5,
            session_id="sess_ctx",
            user_content="当前活跃讨论",
            assistant_content="活跃回复",
        )
    ]
    archived = {"ep_001": _sample_archived_turns()}

    # Turn 6 WITH /unfold ep_001
    ctx_unfold = builder.build(
        system_messages=sys_msgs,
        frozen_cards=cards,
        active_turns=active,
        current_user_message="核对一下当初否决 Neo4j 的原文",
        unfolded_archives=archived,
    )
    assert ctx_unfold.unfolded_episode_ids == ["ep_001"]
    # Position check: [0]=System, [1]=Frozen Cards, [2]=Ephemeral Unfold, [3..4]=Active Buffer, [5]=Current User
    assert "[EPISODIC MEMORY LEDGER - READ ONLY]" in ctx_unfold.messages[1]["content"]
    assert "[EPHEMERAL ARCHIVE UNFOLD - CURRENT TURN ONLY]" in ctx_unfold.messages[2]["content"]
    assert "我们要不要上 Neo4j 做知识图谱？" in ctx_unfold.messages[2]["content"]
    assert ctx_unfold.messages[3] == {"role": "user", "content": "当前活跃讨论"}
    assert ctx_unfold.messages[5] == {"role": "user", "content": "核对一下当初否决 Neo4j 的原文"}

    # Turn 7 WITHOUT /unfold -> ephemeral block vanishes completely; active buffer stays clean
    active_next = active + [
        Turn(
            turn_id=6,
            session_id="sess_ctx",
            user_content="核对一下当初否决 Neo4j 的原文",
            assistant_content="当时因为 Neo4j 依赖 Docker 且运维重而明确否决。",
        )
    ]
    ctx_next = builder.build(
        system_messages=sys_msgs,
        frozen_cards=cards,
        active_turns=active_next,
        current_user_message="继续下一步设计",
        unfolded_archives=None,
    )
    assert ctx_next.unfolded_episode_ids == []
    full_blob = json.dumps(ctx_next.messages, ensure_ascii=False)
    assert "[EPHEMERAL ARCHIVE UNFOLD" not in full_blob
    assert "我们要不要上 Neo4j 做知识图谱？" not in full_blob


def test_user_assistant_pair_ledger_mode() -> None:
    builder = ContextBuilder(ledger_injection_mode="user_assistant_pair")
    ctx = builder.build(
        system_messages=[{"role": "system", "content": "Base"}],
        frozen_cards=[_sample_card()],
        active_turns=[],
        current_user_message="Hi",
    )
    roles = [m["role"] for m in ctx.messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert "[EPISODIC MEMORY LEDGER - READ ONLY]" in ctx.messages[1]["content"]
