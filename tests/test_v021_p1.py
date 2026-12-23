"""Offline regressions for audit actions 9–18."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from episodic_ctx.builder.stream_filter import HiddenTagStreamFilter, preflight_spec
from episodic_ctx.builder.tool_compactor import compact_active_turns_if_needed, split_conversation_into_turns
from episodic_ctx.config import AppConfig, StorageConfig, PROFILE_SPECS
from episodic_ctx.consolidator.prompts import _format_turns_transcript
from episodic_ctx.consolidator.validator import IntegrityValidator
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.models import EpisodeSlots, GateDecision, Turn
from episodic_ctx.proxy.server import create_app

CHAT, ANT, RESP = "chat/completions", "messages", "responses"
TAG = "<episodic_preflight>private</episodic_preflight>"
TARGET = {"target_id": "ep_001"}


def user(text):
    return {"role": "user", "content": text}


def answer(text):
    return {"role": "assistant", "content": text}


def call(name="run", args="{}", key="c"):
    return {"id": key, "type": "function", "function": {"name": name, "arguments": args}}


def tool(text, key="c"):
    return {"role": "tool", "tool_call_id": key, "content": text}


def image(data):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def chat(text):
    return {"choices": [{"message": answer(text)}]}


def delta(text, index=0, **extra):
    return {"index": index, "delta": dict(content=text, **extra)}


def sse(*events):
    return httpx.Response(200, text="".join("data: " + (e if isinstance(e, str) else json.dumps(e)) + "\n\n"
                                           for e in events))


def ant_text(text):
    return {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}


@pytest.fixture
async def lab(tmp_path):
    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path / "ledger", sqlite_path=tmp_path / "db"))
    cfg.orchestration.preflight_mode = "on"
    cfg.orchestration.min_turns_before_fold = 10
    st = SimpleNamespace(seen=[], prompts=[], queued=[], gates=[], fail=False, cfg=cfg.orchestration)

    async def upstream(request):
        body = json.loads(request.content)
        msgs = body.get("messages", [])
        head = str(msgs[0]["content"]) if msgs else ""
        if "Online Gatekeeper" in head:
            st.gates.append(body)
            if st.fail:
                return httpx.Response(503, json={"error": "offline"})
            result = chat(json.dumps({"draft_invalidated": True, "invalidation_target": "old"}))
        elif "Single-Pass Episode" in head:
            st.prompts.append(str(msgs))
            result = chat(json.dumps({"episode": {"topic": "task", "rejected": ["old"]}}))
        else:
            st.seen.append(body)
            result = st.queued.pop(0) if st.queued else chat("OK")
        return result if isinstance(result, httpx.Response) else httpx.Response(200, json=result)

    e = st.e = EpisodicEngine(cfg, transport=httpx.MockTransport(upstream))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(cfg, engine=e)),
                                 base_url="http://local") as client:
        async def send(messages, path=CHAT, profile=None, **params):
            headers = {"X-Episodic-Session-Id": "s"}
            if profile:
                headers["X-Episodic-Profile"] = profile
            params["input" if path == RESP else "messages"] = messages
            result = await client.post("/v1/" + path, json=params, headers=headers)
            await e.wait_for_background_tasks()
            assert "X-Episodic-Fallback" not in result.headers
            return result
        st.send = send
        try:
            yield st
        finally:
            await e.aclose()


async def freeze(lab):
    lab.e.repo.append_turn("s", "source", "verbatim")
    await lab.e.manual_fold("s")


@pytest.mark.parametrize("length", [485, 495, 499, 500, 501])
def test_limit(length):
    stream = HiddenTagStreamFilter([preflight_spec(500)])
    text = TAG.replace("private", "x"*length) + "OK"
    out = "".join(stream.feed(c) for c in text) + stream.finalize()
    assert out == ("OK" if length <= 500 else text)


@pytest.mark.parametrize("stream", [True, False])
async def test_all_choices(lab, stream):
    lab.queued.append(sse({"choices": [delta(TAG[:15]), delta(TAG[:20], 1)]},
                          {"choices": [delta(TAG[20:]+"B", 1), delta(TAG[15:]+"A")]}, "[DONE]") if stream else
                      {"choices": [{"index": i, "message": answer(TAG+x)} for i, x in enumerate("AB")]})
    result = await lab.send([user("q")], stream=stream, n=2)
    assert "private" not in result.text and "episodic_" not in result.text
    assert lab.e.repo.get_all_turns("s")[0].assistant_content == "A"


@pytest.mark.parametrize("path", [ANT, RESP])
async def test_cross_block(lab, path):
    a, b = TAG[:24], TAG[24:]+"OK"
    events = []
    for i, part in enumerate([a, b]):
        if path == ANT:
            events.extend([dict(ant_text(part), index=i), {"type": "content_block_stop", "index": i}])
        else:
            events.extend([{"type": "response.output_text.delta", "delta": part, "content_index": i},
                           {"type": "response.output_text.done", "text": part, "content_index": i},
                           {"type": "response.content_part.done", "part": {"type": "output_text", "text": part}}])
    events.append({"type": "message_stop"} if path == ANT else
                  {"type": "response.completed", "response": {"output_text": TAG+"OK"}})
    lab.queued.append(sse(*events))
    result = await lab.send([user("q")], path, stream=True)
    assert "episodic_" not in result.text and "priv" not in result.text and "OK" in result.text
    assert lab.e.repo.get_all_turns("s")[0].assistant_content == "OK"


def trace(field="", text="old"):
    return [user([{"type": "text", "text": "q"}, image(text if field == "image" else "fixed")]),
            dict(answer("work"), tool_calls=[call(text if field == "name" else "run",
                                                 json.dumps({"x": text if field == "args" else "fixed"}))]),
            tool(text if field == "result" else "fixed"), answer("final")]


@pytest.mark.parametrize("field", ["image", "name", "args", "result"])
async def test_structured_lcp(lab, field):
    await lab.send(trace(field) + [user("then")])
    result = await lab.send(trace(field, "new") + [user("then"), answer("OK"), user("next")])
    assert result.headers.get("X-Episodic-Sync-Action") == "rollback_active"
    assert lab.e.repo.get_all_turns("s")[0].raw_messages == trace(field, "new")
    assert "new" in str(lab.seen[-1])


async def test_frozen_tool_branches(lab):
    await lab.send(trace("result") + [user("then")])
    await lab.e.manual_fold("s")
    ids = []
    for text in ("new", "other", "new"):
        result = await lab.send(trace("result", text) + [user("next")])
        ids.append(result.headers["X-Episodic-Session-Id"])
    assert "s" not in ids and ids[0] == ids[2] != ids[1]


@pytest.mark.parametrize("fail", [False, True])
async def test_detox_at_ceiling(lab, fail):
    lab.cfg.safety_token_limit = 500
    lab.fail = fail
    lab.e.repo.append_turn("s", "write", "old"*1000)
    await lab.e.schedule_post_turn(session_id="s", user_content="discard draft", assistant_content_raw="clean")
    card = lab.e.ledger.load_card("s", "ep_001")
    assert card.turn_range == (1, 1) and lab.gates
    assert lab.e.repo.get_active_turns("s")[0].assistant_content == "clean"
    assert "discard draft" in lab.prompts[0]


@pytest.mark.parametrize("path,stream", [(CHAT, True), (ANT, False), (ANT, True), (RESP, False), (RESP, True)])
async def test_private_hop(lab, path, stream):
    await freeze(lab)
    lab.cfg.enable_model_unfold_tool = True
    name = "episodic_unfold"
    if path == CHAT:
        first = sse({"choices": [delta(TAG)]},
                    {"choices": [delta(None, tool_calls=[call(name, json.dumps(TARGET))])]}, "[DONE]")
        last = sse({"choices": [delta("OK")]}, "[DONE]")
    elif path == ANT:
        block = {"type": "tool_use", "id": "c", "name": name, "input": TARGET}
        first = sse(ant_text(TAG), {"type": "content_block_start", "index": 1, "content_block": dict(block, input={})},
                    {"type": "content_block_delta", "index": 1, "delta": {
                        "type": "input_json_delta", "partial_json": json.dumps(TARGET)}},
                    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
                    {"type": "message_stop"}) if stream else {"content": [block], "stop_reason": "tool_use"}
        last = sse(ant_text("OK"), {"type": "message_stop"}) if stream else {"content": [{"type": "text", "text": "OK"}]}
    else:
        item = {"type": "function_call", "name": name, "call_id": "c", "arguments": json.dumps(TARGET)}
        def response(body):
            return sse({"type": "response.completed", "response": body}) if stream else body
        first, last = response({"output": [item]}), response({"output_text": "OK"})
    lab.queued.extend([first, last])
    result = await lab.send([user("read")], path, tools=[], stream=stream)
    assert len(lab.seen) == 2 and name in str(lab.seen[0]["tools"])
    assert "verbatim" in str(lab.seen[1]) and "private" not in str(lab.seen[1])
    assert name not in result.text and "OK" in result.text
    assert [t.assistant_content for t in lab.e.repo.get_active_turns("s")] == ["OK"]


async def test_hop_limit(lab):
    await freeze(lab)
    lab.cfg.enable_model_unfold_tool = True
    lab.cfg.max_auto_unfold_hops = 1
    lab.queued.extend([{"choices": [{"message": dict(answer(None), tool_calls=[
        call("episodic_unfold", json.dumps(TARGET))])}]}]*2)
    result = await lab.send([user("read")], tools=[])
    assert len(lab.seen) == 2 and "episodic_unfold" not in result.text
    assert not lab.e.repo.get_active_turns("s")


async def test_pair_boundary(lab):
    await freeze(lab)
    lab.e.builder.ledger_injection_mode = "user_assistant_pair"
    lab.queued.append({"content": [{"type": "text", "text": "OK"}]})
    await lab.send([user("read")], ANT)
    marked = [b for b in lab.seen[-1]["system"] if "cache_control" in b]
    assert len(marked) == 1 and "ep_001" in marked[0]["text"]


@pytest.mark.parametrize("path", [CHAT, ANT, RESP])
async def test_profile_refold(lab, path):
    lab.cfg.default_profile = "engineering"
    lab.queued.append({CHAT: chat("OK"), ANT: {"content": [{"type": "text", "text": "OK"}]},
                       RESP: {"output_text": "OK"}}[path])
    result = await lab.send([user("past"), answer("history"), user("now")], path)
    assert result.headers["X-Episodic-Profile"] == "engineering"
    await lab.e.manual_fold("s")
    await lab.e.refold_episode("s", "ep_001")
    assert all(PROFILE_SPECS["engineering"].consolidator_focus in p for p in lab.prompts)


@pytest.mark.parametrize("value,issue", [('rule [T1] "invented"', "anchor_not_found"),
                                         ('rule [T1] "abcdefghijklmnop"', "anchor_too_long"),
                                         ("rule", "missing_anchor")])
def test_anchor(value, issue):
    report = check(EpisodeSlots(topic="task", constraints=[value]))
    assert issue in report.issues and not report.severe


def check(slots):
    return IntegrityValidator().validate(slots, [Turn(session_id="s", turn_id=1,
        user_content="abcdefghijklmnop", assistant_content="no")],
        GateDecision(should_fold=True, is_close=True, topic_shift=False, complexity="low",
                     trigger_source="manual_cmd", reason="test"))


def test_anchor_contradiction():
    assert check(EpisodeSlots(topic="task", confirmed=['rule [T1] "abc"'],
                              rejected=['rule [T1] "no"'])).severe


async def test_pending_gate(lab, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    seen = []
    async def gate(*, active_turns, latest_assistant_raw):
        seen.append(latest_assistant_raw)
        started.set()
        await release.wait()
        return GateDecision(should_fold=False, is_close=False, topic_shift=False,
                            complexity="low", trigger_source="llm_gatekeeper", reason="test")
    monkeypatch.setattr(lab.e.gatekeeper, "evaluate", gate)
    first = lab.e.schedule_post_turn(session_id="s", user_content="start", assistant_content_raw="first")
    await asyncio.wait_for(started.wait(), 2)
    try:
        for text in ["second", "third"]:
            await lab.e.schedule_post_turn(session_id="s", user_content="q", assistant_content_raw=text)
    finally:
        release.set()
    await first
    await lab.e.wait_for_background_tasks()
    assert seen == ["first", "second", "third"]


def test_followup_and_intermediate():
    messages = trace()
    messages[2]["following_content"] = [{"type": "text", "text": "followup"*100}]
    turn = split_conversation_into_turns(messages).completed_turns[0]
    assert turn.prose_token_estimate > 100
    prompt = _format_turns_transcript([turn])
    assert "work" in prompt and "followup" in prompt and "base64" not in prompt


def test_total_tool_budget():
    messages = [user("q")]
    for i in range(100):
        messages.extend([dict(answer(""), tool_calls=[call(key=str(i))]), tool("x"*350, str(i))])
    turn = split_conversation_into_turns(messages+[answer("end")]).completed_turns[0]
    assert len(_format_turns_transcript([turn])) < 5000
    assert "end" in _format_turns_transcript([turn])


async def test_fragmented_tool_blob(lab):
    blocks = [{"type": "text", "text": "x"*200} for _ in range(30)]
    messages = [user("q"), dict(answer(""), tool_calls=[call()]), tool(blocks), answer("ok"), user("x"), answer("y")]
    turns = split_conversation_into_turns(messages).completed_turns
    view = compact_active_turns_if_needed(turns, lab.e.ledger, "s", io_watermark=500,
                                          stub_after_turns=1, min_chars=1000)
    assert "blob_" in str(view[0].raw_messages) and turns[0].raw_messages == messages[:4]


async def test_unfold_image(lab):
    await lab.send(trace("image", "YWJj") + [user("then")])
    await lab.e.manual_fold("s")
    await lab.send([user("/unfold ep_001")])
    messages = lab.seen[-1]["messages"]
    assert any(isinstance(m["content"], list) and image("YWJj") in m["content"] for m in messages)
    assert all("base64," not in m["content"] for m in messages if isinstance(m["content"], str))


async def test_arriving_revision_preempts_pending_close(lab, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    async def gate(*, active_turns, latest_assistant_raw):
        started.set()
        await release.wait()
        discard = len(active_turns) == 3
        return GateDecision(should_fold=True, is_close=not discard, topic_shift=False,
                            draft_invalidated=discard, complexity="high", trigger_source="llm_gatekeeper", reason="test")
    monkeypatch.setattr(lab.e.gatekeeper, "evaluate", gate)
    lab.e.repo.append_turn("s", "draft", "old"*500)
    first = lab.e.schedule_post_turn(session_id="s", user_content="draft more", assistant_content_raw="old"*400)
    await asyncio.wait_for(started.wait(), 2)
    try:
        await lab.e.schedule_post_turn(session_id="s", user_content="discard draft", assistant_content_raw="clean")
    finally:
        release.set()
    await first
    assert lab.e.repo.get_episode_source("s", "ep_001")["invalidation_cue"] == "discard draft"
    assert [t.assistant_content for t in lab.e.repo.get_active_turns("s")] == ["clean"]


async def test_transport_noise_not_edit(lab):
    await lab.send(trace() + [user("then")])
    messages = trace()
    messages[1]["tool_calls"][0]["id"] = "fresh"
    messages[1]["tool_calls"][0]["function"]["arguments"] = '{"x":"fixed"}'
    messages[2]["tool_call_id"] = "fresh"
    result = await lab.send(messages + [user("then"), answer("OK"), user("next")])
    assert "X-Episodic-Sync-Action" not in result.headers


@pytest.mark.parametrize("path", [ANT, RESP])
async def test_client_owned_tool(lab, path):
    await freeze(lab)
    lab.cfg.enable_model_unfold_tool = True
    name = "episodic_unfold"
    tool_spec = {"name": name, "input_schema": {}} if path == ANT else {"name": name, "type": "function"}
    lab.queued.append({"content": [{"type": "tool_use", "id": "c", "name": name, "input": TARGET}]}
                      if path == ANT else {"output": [{"type": "function_call", "call_id": "c",
                                                         "name": name, "arguments": json.dumps(TARGET)}]})
    result = await lab.send([user("read")], path, tools=[tool_spec])
    assert lab.seen[0]["tools"] == [tool_spec] and len(lab.seen) == 1
    assert name in result.text and not lab.e.repo.get_active_turns("s")


async def test_auto_unfold_structured_image(lab):
    await lab.send(trace("image", "YWJj") + [user("then")])
    await lab.e.manual_fold("s")
    lab.cfg.enable_model_unfold_tool = True
    lab.queued.extend([{"choices": [{"message": dict(answer(None), tool_calls=[
        call("episodic_unfold", json.dumps(TARGET))])}]}, chat("OK")])
    await lab.send([user("read")], tools=[])
    messages = lab.seen[-1]["messages"]
    assert any(isinstance(m["content"], list) and image("YWJj") in m["content"] for m in messages)
    assert all("base64," not in m["content"] for m in messages if isinstance(m["content"], str))


async def test_profile_header_survives_native_backfill(lab):
    lab.cfg.default_profile = "engineering"
    lab.queued.append({"content": [{"type": "text", "text": "OK"}]})
    result = await lab.send([user("past"), answer("history"), user("now")], ANT, profile="creative")
    assert result.headers["X-Episodic-Profile"] == "creative"
    lab.queued.append({"output_text": "OK"})
    again = await lab.send([user("next")], RESP)
    assert again.headers["X-Episodic-Profile"] == "creative"
    await lab.e.manual_fold("s")
    await lab.e.refold_episode("s", "ep_001")
    assert all(PROFILE_SPECS["creative"].consolidator_focus in p for p in lab.prompts)


def test_key_fact_unanchored():
    assert "missing_anchor" in check(EpisodeSlots(topic="task", confirmed=["关键事实：版本为 3.2"])).issues
