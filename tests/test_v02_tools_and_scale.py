import json
import re

import httpx
import pytest

from episodic_ctx.builder.context_builder import ContextBuilder, render_frozen_ledger
from episodic_ctx.builder.recall import recall_cold_cards, extract_fallback_entities
from episodic_ctx.builder.tool_compactor import split_conversation_into_turns, compact_active_turns_if_needed
from episodic_ctx.config import AppConfig, StorageConfig
from episodic_ctx.consolidator.prompts import _format_turns_transcript
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.models import EpisodeCard, Turn
from episodic_ctx.proxy.server import create_app


def call(i, name="run"):
    return {"id": str(i), "type": "function", "function": {"name": name, "arguments": '{"target_id":"ep_002"}'}}


def tool_pair(i, text):
    return [{"role": "assistant", "tool_calls": [call(i)], "content": None},
            {"role": "tool", "tool_call_id": str(i), "content": text}]


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


@pytest.fixture
async def proxy(tmp_path):
    seen, replies = [], []

    def respond(request):
        body = json.loads(request.content)
        seen.append(body)
        message = replies.pop(0)
        if body.get("stream"):
            if message.get("tool_calls"):
                c = message["tool_calls"][0]
                deltas = [{"tool_calls": [{**c, "function": {"name": c["function"]["name"], "arguments": "{"}}]},
                          {"tool_calls": [{"function": {"arguments": c["function"]["arguments"][1:]}}]}]
            else:
                deltas = [message]
            lines = [json.dumps({"choices": [{"delta": d}]}) for d in deltas]
            return httpx.Response(200, text="".join("data: " + line + "\n\n" for line in lines + ["[DONE]"]))
        return httpx.Response(200, json={"choices": [{"message": message}]})

    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path, sqlite_path=tmp_path / "db"))
    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(respond))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(cfg, engine=engine)),
                                 base_url="http://test", headers={"X-Episodic-Session-Id": "tools"}) as client:
        async def send(messages, **kwargs):
            response = await client.post("/v1/chat/completions", json={"messages": messages, **kwargs})
            await engine.wait_for_background_tasks()
            assert response.status_code == 200 and "X-Episodic-Fallback" not in response.headers
            return response
        yield engine, send, seen, replies
    await engine.aclose()


async def test_atomic_tool_call_loop_never_splits_or_folds_mid_loop(proxy):
    engine, send, seen, replies = proxy
    history = [user("debug")]
    for i in range(2):
        pair = tool_pair(i, "result")
        replies.append(pair[0])
        await send(history, stream=bool(i))
        assert not engine.repo.get_all_turns("tools") and not engine.repo.list_audit_events("tools")
        history.extend(pair)
    replies.extend([assistant("done"), assistant("next")])
    await send(history)
    turn, = engine.repo.get_all_turns("tools")
    assert turn.has_tool_calls and turn.raw_messages == history + [assistant("done")]
    assert len(engine.repo.list_audit_events("tools", event_type="gate_decision")) == 1
    await send([user("next")])
    assert seen[-1]["messages"][:-1] == turn.raw_messages


def history():
    return [user([{"type": "text", "text": "字"*800}, {"type": "image_url",
                  "image_url": {"url": "data:image/png;base64," + "YQ=="*1000}}]),
            *tool_pair(1, "X"*25000), assistant("ok"), user("u"), assistant("a"), user("ask")]


async def test_dual_layer_tokens_prose_only_guardrail_and_batch_watermark_stubbing(proxy):
    engine, _, _, _ = proxy
    turns = split_conversation_into_turns(history()).completed_turns
    engine.config.orchestration.safety_token_limit = 1000
    assert turns[0].io_token_estimate > 6000 and turns[0].prose_token_estimate < 1000
    assert engine.guardrails.check_safety_ceiling(turns) is None
    assert len(_format_turns_transcript(turns)) < 2000 and "run" in _format_turns_transcript(turns)

    def compact(limit):
        return compact_active_turns_if_needed(turns, engine.ledger, "tools", io_watermark=limit,
                                               stub_after_turns=1, min_chars=500, cjk_factor=0.75)

    assert compact(50000) is turns
    view = compact(500)
    assert view == compact(500) and len(turns[0].raw_messages[2]["content"]) == 25000
    msgs = view[0].raw_messages
    assert msgs[1]["tool_calls"][0]["id"] == msgs[2]["tool_call_id"]
    assert re.search("blob_[a-f0-9]{8}", msgs[2]["content"]) and "ARCHIVED IMAGE" in str(msgs)
    assert len(list((engine.ledger.archive_dir("tools") / "blobs").glob("*.json"))) == 2


async def test_blob_unfold_restores_lossless_tool_output_and_base64_image(proxy):
    engine, _, _, _ = proxy
    cfg = engine.config.orchestration
    cfg.tool_stub_after_turns = 1
    cfg.tool_stub_io_watermark = 500
    async def build(messages):
        result = await engine.prepare_request({"messages": messages}, explicit_session_header="tools")
        return json.dumps(result.built_context.messages)
    first = await build(history())
    ids = re.findall(r"ARCHIVED (?:TOOL OUTPUT|IMAGE): (blob_\w+)", first)
    assert len(ids) == 2
    full = await build([user("/unfold " + " ".join(ids))])
    assert "X"*25000 in full and "YQ=="*1000 in full
    later = await build([user("later")])
    assert "X"*25000 not in later and "YQ=="*1000 not in later


def card(i):
    return EpisodeCard(session_id="tools", episode_id=f"ep_{i:03}", turn_range=(i, i), topic=f"phase {i}",
                       confirmed=[f"detail-{i:03}"], entities=["CacheRouter"] if i == 2 else [],
                       raw_pointer="archive", token_estimate=100, consolidator_model="mock")


def test_two_tier_ledger_45_cards_and_ephemeral_entity_recall_preserves_static_cache():
    cards = [card(i) for i in range(1, 46)]
    text, hot, cold = render_frozen_ledger(cards)
    assert len(hot) == 15 and len(cold) == 30 and "detail-002" not in text and "detail-031" in text
    recalled = recall_cold_cards("CacheRouter", cards[:30])
    assert recalled == [cards[1]]
    turn = Turn(turn_id=1, session_id="x", user_content="CacheRouter src/main.py", assistant_content="a")
    assert "CacheRouter" in extract_fallback_entities([turn])
    args = dict(system_messages=[], frozen_cards=cards, active_turns=[], state_snapshot="current",
                two_tier_trigger_cards=20, hot_card_window=15, current_user_message="query")
    base = ContextBuilder().build(**args)
    built = ContextBuilder().build(**args, recalled_cards=recalled)
    assert built.cold_index_card_ids == cold and built.recalled_card_ids == ["ep_002"]
    assert base.static_prefix_sha256 == built.static_prefix_sha256
    assert built.cache_breakpoint_index == 0 and "detail-002" in built.messages[2]["content"]


@pytest.mark.parametrize("stream", [False, True])
async def test_autonomous_model_episodic_unfold_tool_intercept(proxy, stream):
    engine, send, seen, replies = proxy
    engine.config.orchestration.enable_model_unfold_tool = True
    engine.repo.get_or_create_session("tools")
    engine.ledger.save_episode(card(2), [Turn(session_id="tools", turn_id=2, user_content="source",
                                              assistant_content="verbatim")])
    replies.extend([{"role": "assistant", "tool_calls": [call(7, "episodic_unfold")]}, assistant("exact")])
    result = await send([user("read")], tools=[], stream=stream)
    assert len(seen) == 2 and seen[0]["tools"][-1]["function"]["name"] == "episodic_unfold"
    assert seen[1]["messages"][-1]["tool_call_id"] == "7"
    assert "verbatim" in seen[1]["messages"][-1]["content"]
    assert "exact" in result.text and "episodic_unfold" not in result.text
    assert engine.repo.get_all_turns("tools")[0].assistant_content == "exact"
