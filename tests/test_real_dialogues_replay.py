"""Local mock end-to-end replay tests on synthetic 113- and 72-turn dialogues.

Exercises the real FastAPI proxy, EpisodicEngine, SQLiteRepository, FileLedger,
ContextBuilder, SafetyGuardrails, ConsolidationRouter, white-box hot-reload,
ephemeral /unfold, and DriftAuditor with zero external API calls.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from episodic_ctx.config import (
    AppConfig,
    ModelEndpointConfig,
    ModelsConfig,
    OrchestrationConfig,
    StorageConfig,
)
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.models import estimate_tokens
from episodic_ctx.proxy.server import create_app

_TURN_SPLIT_RE = re.compile(r"^## Turn (\d+)\s*$", re.MULTILINE)
_MODEL_SPLIT_RE = re.compile(r"^### Model\s*$", re.MULTILINE)
_USER_HDR_RE = re.compile(r"^### User\s*$", re.MULTILINE)
_TRANSCRIPT_TURN_RE = re.compile(
    r"--- Turn (\d+) ---\n\[User\]:\n(.*?)\n\n\[Assistant\]:\n(.*?)(?=\n\n--- Turn \d+ ---|\n\n请严格按照|\Z)",
    re.DOTALL,
)

_TOPIC_SHIFT_CUES = (
    "不过说起",
    "如果给我不计成本",
    "说回很早以前",
    "好，该到",
    "后面该到",
    "OK，然后继续说后面",
    "换个角度",
    "说起来，我刚刚算了一下",
)
_CLOSE_CUES = (
    "ok",
    "好的",
    "完全没错",
    "聊爽了",
    "定稿",
    "就叫",
    "那就先",
    "可以的",
    "是的，我很喜欢",
    "就这么",
    "好，该到",
)
_OPEN_EXPANSION_CUES = ("详细点", "细说", "怎么改", "怎么写", "有哪些", "还有没有什么", "哪个最好", "？", "?")
_CONSTRAINT_CUES = ("永不", "至少", "必须", "严禁", "严格遵守", "绝不", "目标", "不能", "不能去掉", "核心")
_REJECT_CUES = ("不行", "不对", "否决", "删掉", "不要", "不建", "不修", "不造", "没必要", "推翻", "放弃", "太理想化")
_CONFIRMED_CUES = ("定", "就叫", "采用", "决定", "想法是", "加了一个", "预期是", "倾向于", "我全都要", "改为")
_OPEN_Q_CUES = ("要不要", "是否", "还是", "哪个好", "待定", "吗？", "呢？")


@dataclass
class ReplayMetrics:
    dialogue_name: str
    total_turns: int
    session_id: str
    full_linear_peak_tokens: int
    full_linear_cumulative_tokens: int
    episodic_peak_tokens: int
    episodic_cumulative_tokens: int
    token_reduction_pct: float
    episodes_folded: int
    active_turns_remaining: int
    non_fold_transitions: int
    byte_exact_prefix_hits: int
    active_prefix_stability_pct: float
    gatekeeper_triggers: int
    safety_guardrail_triggers: int
    routed_lightweight: int
    routed_primary: int
    avg_proxy_ms: float
    p95_proxy_ms: float
    max_proxy_ms: float


def parse_dialogue_markdown(path: Path) -> list[tuple[int, str, str]]:
    """Parse `## Turn N / ### User / ### Model` markdown transcript into (turn_id, user, assistant)."""
    text = path.read_text(encoding="utf-8")
    parts = _TURN_SPLIT_RE.split(text)
    turns: list[tuple[int, str, str]] = []
    for i in range(1, len(parts), 2):
        tid = int(parts[i])
        body = parts[i + 1]
        split_m = _MODEL_SPLIT_RE.split(body, maxsplit=1)
        user_raw = _USER_HDR_RE.sub("", split_m[0], count=1).strip()
        model_raw = split_m[1].strip() if len(split_m) > 1 else ""
        turns.append((tid, user_raw, model_raw))
    return turns


def _snippet(text: str, limit: int = 90) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _extract_sentences(text: str) -> list[str]:
    raw_parts = re.split(r"[。！？；\n]+", text)
    return [re.sub(r"\s+", " ", p).strip() for p in raw_parts if len(p.strip()) >= 6]


def _heuristic_gatekeeper_reply(prompt_text: str) -> dict[str, Any]:
    parsed_turns = _TRANSCRIPT_TURN_RE.findall(prompt_text)
    if not parsed_turns:
        return {
            "should_fold": False,
            "is_close": False,
            "topic_shift": False,
            "complexity": "low",
            "reason": "no window turns parsed",
        }
    _, latest_user, _ = parsed_turns[-1]
    lower_u = latest_user.lower()

    topic_shift = any(cue.lower() in lower_u for cue in _TOPIC_SHIFT_CUES)
    has_close = any(cue.lower() in lower_u for cue in _CLOSE_CUES)
    is_short_question = len(latest_user) < 60 and any(c in latest_user for c in _OPEN_EXPANSION_CUES)
    # When a turn pivots to a brand-new topic, mark pure topic_shift (is_close=False)
    # so the new topic's opening turn stays alive in the new Active Working Buffer.
    is_close = has_close and not is_short_question and not topic_shift
    should_fold = bool(topic_shift or is_close)

    total_chars = sum(len(u) + len(a) for _, u, a in parsed_turns)
    has_reject = sum(1 for _, u, _ in parsed_turns if any(c in u for c in _REJECT_CUES))
    complexity = "high" if (total_chars >= 4000 or has_reject >= 2) else "low"

    if topic_shift:
        reason = "检测到明确的话题切换信号"
    elif is_close:
        reason = "检测到用户阶段性确认/收束信号"
    else:
        reason = "当前回合仍在展开推演，保持活跃"

    return {
        "should_fold": should_fold,
        "is_close": is_close,
        "topic_shift": topic_shift,
        "complexity": complexity,
        "reason": reason,
    }


def _heuristic_consolidator_reply(prompt_text: str) -> dict[str, Any]:
    parsed_turns = _TRANSCRIPT_TURN_RE.findall(prompt_text)
    if not parsed_turns:
        return {
            "topic": "回合摘要",
            "confirmed": [],
            "constraints": [],
            "rejected": [],
            "open_questions": [],
        }

    first_user = parsed_turns[0][1]
    topic = _snippet(first_user, 48)

    confirmed: list[str] = []
    constraints: list[str] = []
    rejected: list[str] = []
    open_questions: list[str] = []

    for tid, u_text, _ in parsed_turns:
        for sent in _extract_sentences(u_text):
            short = f"[T{tid}] {_snippet(sent, 85)}"
            if any(c in sent for c in _REJECT_CUES) and len(rejected) < 5:
                rejected.append(short)
            elif any(c in sent for c in _CONSTRAINT_CUES) and len(constraints) < 5:
                constraints.append(short)
            elif any(c in sent for c in _CONFIRMED_CUES) and len(confirmed) < 5:
                confirmed.append(short)
            elif any(c in sent for c in _OPEN_Q_CUES) and len(open_questions) < 3:
                open_questions.append(short)

    if not confirmed:
        last_tid, last_u, _ = parsed_turns[-1]
        confirmed.append(f"[T{last_tid}] {_snippet(last_u, 85)}")

    return {
        "topic": topic,
        "confirmed": confirmed,
        "constraints": constraints,
        "rejected": rejected,
        "open_questions": open_questions,
    }


def _make_sse_chunks(model: str, text: str) -> bytes:
    """Split reply into realistic SSE chunks so streaming proxy path is fully exercised."""
    step = max(64, len(text) // 6) if text else 64
    pieces = [text[i : i + step] for i in range(0, len(text), step)] or [""]
    lines: list[str] = []
    for piece in pieces:
        chunk = {
            "id": "chatcmpl-replay",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
        }
        lines.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
    done_chunk = {
        "id": "chatcmpl-replay",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    lines.append(f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


async def run_dialogue_replay(
    dialogue_path: Path,
    work_dir: Path,
    *,
    use_sse: bool = True,
) -> tuple[ReplayMetrics, EpisodicEngine, list[list[dict[str, Any]]]]:
    """Replay every turn of a synthetic Markdown dialogue through FastAPI Proxy + EpisodicEngine."""
    turns = parse_dialogue_markdown(dialogue_path)
    assert turns, f"No turns parsed from {dialogue_path}"

    cfg = AppConfig(
        models=ModelsConfig(
            primary=ModelEndpointConfig(
                base_url="http://mock-primary.local/v1",
                model="mock-primary-pro",
                api_key_override="sk-primary",
            ),
            gatekeeper=ModelEndpointConfig(
                base_url="http://mock-gate.local/v1",
                model="mock-gate-flash",
                api_key_override="sk-gate",
            ),
        ),
        orchestration=OrchestrationConfig(
            gatekeeper_mode="async_llm",
            gatekeeper_window_turns=3,
            min_turns_before_fold=3,
            safety_turn_limit=12,
            safety_token_limit=16000,
            high_complexity_turn_threshold=6,
            high_complexity_char_threshold=8000,
            fallback_passthrough_on_error=True,
        ),
        storage=StorageConfig(
            root_dir=work_dir / "sessions",
            sqlite_path=work_dir / "sessions" / "index.db",
        ),
    )

    primary_sent_messages: list[list[dict[str, Any]]] = []
    replay_cursor = {"idx": 0}

    def transport_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        sys_txt = str(msgs[0].get("content", "")) if msgs else ""

        if "Online Gatekeeper" in sys_txt:
            decision_json = _heuristic_gatekeeper_reply(str(msgs[-1].get("content", "")))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": json.dumps(decision_json, ensure_ascii=False)}}]},
            )

        if "Single-Pass Episode Consolidator" in sys_txt:
            slots_json = _heuristic_consolidator_reply(str(msgs[-1].get("content", "")))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": json.dumps(slots_json, ensure_ascii=False)}}]},
            )

        # Primary LLM replay: echo exact recorded assistant response for current turn
        primary_sent_messages.append(msgs)
        idx = replay_cursor["idx"]
        replay_cursor["idx"] += 1
        recorded_reply = turns[idx][2] if idx < len(turns) else "OK"

        if body.get("stream"):
            return httpx.Response(
                200,
                content=_make_sse_chunks(body.get("model", "mock-primary-pro"), recorded_reply),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-replay-{idx + 1}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "mock-primary-pro"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": recorded_reply}, "finish_reason": "stop"}],
            },
        )

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(transport_handler))
    app = create_app(cfg, engine=engine)

    history: list[dict[str, str]] = [
        {"role": "system", "content": f"合成长对话回放测试系统提示词（{dialogue_path.name}）。"}
    ]
    resolved_sid: str | None = None
    full_linear_tokens_per_turn: list[int] = []
    episodic_tokens_per_turn: list[int] = []
    latencies_ms: list[float] = []

    non_fold_transitions = 0
    byte_exact_prefix_hits = 0
    prev_episode_count = 0

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver", timeout=30.0
    ) as client:
        for _, user_text, assistant_text in turns:
            history.append({"role": "user", "content": user_text})
            full_linear_tokens_per_turn.append(
                sum(estimate_tokens(m["content"]) for m in history)
            )

            pre_request_ep_count = len(engine.ledger.load_cards(resolved_sid)) if resolved_sid else 0

            t0 = time.perf_counter()
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "mock-primary-pro", "messages": list(history), "stream": use_sse},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            assert resp.status_code == 200
            sid = resp.headers["X-Episodic-Session-Id"]
            if resolved_sid is None:
                resolved_sid = sid
            else:
                # Session fingerprint must remain 100% stable across all 72 / 113 turns!
                assert sid == resolved_sid

            if use_sse:
                assert "data: [DONE]" in resp.text

            sent_msgs = primary_sent_messages[-1]
            episodic_tokens_per_turn.append(
                sum(estimate_tokens(str(m.get("content", ""))) for m in sent_msgs)
            )

            # Check Hard Invariant 2 (byte-exact prefix stability on every non-fold active transition)
            if len(primary_sent_messages) >= 2:
                if pre_request_ep_count == prev_episode_count:
                    non_fold_transitions += 1
                    prev_msgs = primary_sent_messages[-2]
                    if json.dumps(sent_msgs[: len(prev_msgs)], ensure_ascii=False) == json.dumps(
                        prev_msgs, ensure_ascii=False
                    ):
                        byte_exact_prefix_hits += 1
                prev_episode_count = pre_request_ep_count

            await engine.wait_for_background_tasks()
            history.append({"role": "assistant", "content": assistant_text})

    assert resolved_sid is not None
    cards = engine.ledger.load_cards(resolved_sid)
    active_remaining = engine.repo.get_active_turns(resolved_sid)
    cons_events = engine.repo.list_audit_events(resolved_sid, event_type="consolidation", limit=200)

    gate_triggers = sum(1 for e in cons_events if e["payload"].get("trigger_source") == "llm_gatekeeper")
    safe_triggers = sum(1 for e in cons_events if e["payload"].get("trigger_source") == "safety_guardrail")
    routed_light = sum(1 for e in cons_events if e["payload"].get("tier") == "lightweight")
    routed_pro = sum(1 for e in cons_events if e["payload"].get("tier") == "primary")

    full_cum = sum(full_linear_tokens_per_turn)
    epi_cum = sum(episodic_tokens_per_turn)
    reduction_pct = (1.0 - (epi_cum / full_cum)) * 100.0 if full_cum > 0 else 0.0
    stability_pct = (
        (byte_exact_prefix_hits / non_fold_transitions) * 100.0 if non_fold_transitions > 0 else 100.0
    )

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))

    metrics = ReplayMetrics(
        dialogue_name=dialogue_path.name,
        total_turns=len(turns),
        session_id=resolved_sid,
        full_linear_peak_tokens=max(full_linear_tokens_per_turn),
        full_linear_cumulative_tokens=full_cum,
        episodic_peak_tokens=max(episodic_tokens_per_turn),
        episodic_cumulative_tokens=epi_cum,
        token_reduction_pct=reduction_pct,
        episodes_folded=len(cards),
        active_turns_remaining=len(active_remaining),
        non_fold_transitions=non_fold_transitions,
        byte_exact_prefix_hits=byte_exact_prefix_hits,
        active_prefix_stability_pct=stability_pct,
        gatekeeper_triggers=gate_triggers,
        safety_guardrail_triggers=safe_triggers,
        routed_lightweight=routed_light,
        routed_primary=routed_pro,
        avg_proxy_ms=sum(latencies_ms) / len(latencies_ms),
        p95_proxy_ms=sorted_lat[p95_idx],
        max_proxy_ms=max(latencies_ms),
    )
    return metrics, engine, primary_sent_messages


async def test_replay_dialogue_a_novel_113_turns(tmp_path: Path, replay_113: Path) -> None:
    metrics, engine, sent_history = await run_dialogue_replay(replay_113, tmp_path, use_sse=True)
    try:
        assert metrics.total_turns == 113
        assert metrics.episodes_folded >= 8
        # Hard Invariant 2: 100% byte-exact active prefix stability across all non-fold turns!
        assert metrics.active_prefix_stability_pct == 100.0
        # Significant cumulative & peak context reduction vs. 113-turn full linear baseline
        assert metrics.token_reduction_pct > 50.0
        assert metrics.episodic_peak_tokens < metrics.full_linear_peak_tokens * 0.35
        # Tiered routing must engage primary model on dense/high-revision episodes
        assert metrics.routed_primary >= 1

        # Verify 100% lossless round-trip of Turn 1 synthetic prologue from archive/ep_001_raw.jsonl
        ep1_archive = engine.ledger.load_raw_archive(metrics.session_id, "ep_001")
        assert ep1_archive[0].turn_id == 1
        assert "序章：守夜人的誓言" in ep1_archive[0].user_content
        assert "拒绝公开登台" in ep1_archive[0].user_content

        # Verify early Turn 3 constraint ("永不说谎，至少字面意义为真") persisted into ep_001 and visible at Turn 112
        t112_blob = json.dumps(sent_history[111], ensure_ascii=False)
        assert "永不说谎" in t112_blob

        # Test live white-box hot-reload + /unfold ep_001 after 113 turns!
        ep1_json = engine.ledger.card_json_path(metrics.session_id, "ep_001")
        card_data = json.loads(ep1_json.read_text(encoding="utf-8"))
        card_data["constraints"].append("角色A在礼堂明确拒绝公开登台（人工补录锚点）")
        ep1_json.write_text(json.dumps(card_data, indent=2, ensure_ascii=False), encoding="utf-8")
        st = ep1_json.stat()
        os.utime(ep1_json, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

        prepared_unfold = await engine.prepare_request(
            {
                "model": "mock-primary-pro",
                "messages": [{"role": "user", "content": "/unfold ep_001 请核对角色A在礼堂到底有没有登台"}],
            },
            explicit_session_header=metrics.session_id,
        )
        assert prepared_unfold.action == "forward"
        assert prepared_unfold.unfolded_episode_ids == ["ep_001"]
        unfold_blob = json.dumps(prepared_unfold.forwarded_payload["messages"], ensure_ascii=False)
        assert "角色A在礼堂明确拒绝公开登台（人工补录锚点）" in unfold_blob
        assert "[User Verified]" in unfold_blob
        assert "拒绝公开登台" in unfold_blob

        # Next turn without /unfold automatically retracts archive
        prepared_next = await engine.prepare_request(
            {
                "model": "mock-primary-pro",
                "messages": [{"role": "user", "content": "好的，继续写下一段对话"}],
            },
            explicit_session_header=metrics.session_id,
        )
        next_blob = json.dumps(prepared_next.forwarded_payload["messages"], ensure_ascii=False)
        assert "[EPHEMERAL ARCHIVE UNFOLD" not in next_blob
        assert "角色A在礼堂明确拒绝公开登台（人工补录锚点）" in next_blob

        # Record Turn 95 / Turn 112 drift anchors in DriftAuditor
        a1 = engine.auditor.record_correction_anchor(
            metrics.session_id, turn_id=95, violated_rule_hint="角色B永不说谎（至少字面意义为真）", domain="fiction"
        )
        a2 = engine.auditor.record_correction_anchor(
            metrics.session_id, turn_id=112, violated_rule_hint="角色A在礼堂没有登台", domain="fiction"
        )
        assert a1.anchor_id is not None and a2.anchor_id is not None
        checklist = engine.auditor.get_high_risk_constraint_checklist("fiction", session_id=metrics.session_id)
        assert any("永不说谎" in item for item in checklist)
        assert any("没有登台" in item for item in checklist)
    finally:
        await engine.aclose()


async def test_replay_dialogue_b_chat_72_turns(tmp_path: Path, replay_72: Path) -> None:
    metrics, engine, sent_history = await run_dialogue_replay(replay_72, tmp_path, use_sse=True)
    try:
        assert metrics.total_turns == 72
        assert metrics.episodes_folded >= 5
        # Hard Invariant 2: 100% byte-exact active prefix stability across all non-fold turns!
        assert metrics.active_prefix_stability_pct == 100.0
        assert metrics.token_reduction_pct > 50.0
        assert metrics.episodic_peak_tokens < metrics.full_linear_peak_tokens * 0.45

        # Verify topic-shift boundary soft-reset (`[TOPIC BOUNDARY RESET]`) fired on major topic transitions
        all_sent_blobs = [json.dumps(m, ensure_ascii=False) for m in sent_history]
        assert any("[TOPIC BOUNDARY RESET]" in blob for blob in all_sent_blobs)

        # Verify all archived turns sum cleanly with active turns to 72 lossless turns
        cards = engine.ledger.load_cards(metrics.session_id)
        archived_count = sum(len(engine.ledger.load_raw_archive(metrics.session_id, c.episode_id)) for c in cards)
        assert archived_count + metrics.active_turns_remaining == 72

        # Verify pure topic_shift kept Turn 39 (new topic opening) as the start of its own episode
        high_frontier_card = next((c for c in cards if c.turn_range[0] <= 39 <= c.turn_range[1]), None)
        assert high_frontier_card is not None
        assert high_frontier_card.turn_range[0] == 39, (
            f"Expected Turn 39 (new topic opening) to start a new episode, got {high_frontier_card.turn_range}"
        )
    finally:
        await engine.aclose()
