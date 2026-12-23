"""Native wire protocol tests using the local ASGI proxy and a mock upstream."""
import json

import httpx
import pytest

from episodic_ctx.config import AppConfig, StorageConfig
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.proxy.server import create_app


def sse(events):
    return httpx.Response(200, text="".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events))


@pytest.fixture
async def native(tmp_path):
    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path, sqlite_path=tmp_path / "index.db"))
    cfg.models.primary.api_key_override = ""
    cfg.orchestration.min_turns_before_fold = 2
    seen, replies = [], []

    def respond(request):
        payload = json.loads(request.content)
        if request.url.path.endswith("/chat/completions") and "messages" in payload:
            system = payload["messages"][0]["content"]
            data = ({"is_close": True} if "Online Gatekeeper" in system else
                    {"episode": {"topic": "old", "confirmed": ["fact"]}, "state_snapshot": "HEAD-DATA"})
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})
        seen.append((request.url.path, payload, request.headers))
        response = replies.pop(0)
        return response if isinstance(response, httpx.Response) else httpx.Response(200, json=response)

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(respond))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(cfg, engine=engine)),
                                 base_url="http://local", headers={"X-Episodic-Session-Id": "native",
                                                                  "x-api-key": "client-key"}) as client:
        async def send(path, payload):
            response = await client.post("/v1/" + path, json=payload)
            await engine.wait_for_background_tasks()
            assert response.status_code == 200
            return response
        yield engine, send, seen, replies
    await engine.aclose()


def user(text):
    return {"role": "user", "content": text}


async def test_anthropic_messages_e2e_stream_and_cache_control_breakpoint_placement(native):
    engine, send, seen, replies = native
    engine.config.orchestration.preflight_mode = "on"
    engine.repo.append_turn("native", "first", "one")
    await engine.manual_fold("native")
    engine.ledger.save_pinned_canon("native", "rule")
    replies.append(sse([{"type": "content_block_delta", "index": 0,
                         "delta": {"type": "text_delta", "text": part}}
                        for part in ("<episodic_pre", "flight>hidden", "</episodic_preflight> Hello", " world")]
                       + [{"type": "content_block_stop", "index": 0}, {"type": "message_stop"}]))
    result = await send("messages", {"model": "mock", "system": [{"type": "text", "text": "base"}],
                                     "max_tokens": 200, "messages": [user("second")], "stream": True})
    assert "hidden" not in result.text and "Hello" in result.text and "event: message_stop" in result.text
    assert engine.repo.get_active_turns("native")[0].assistant_content == "Hello world"
    assert engine.repo.list_audit_events("native", event_type="preflight_audit")
    engine.config.models.primary.api_key_override = "config-key"
    replies.append({"content": [{"type": "text", "text": "third answer"}]})
    await send("messages", {"system": "base", "messages": [user("third")], "max_tokens": 200})
    assert seen[0][2]["x-api-key"] == "client-key" and seen[1][2]["x-api-key"] == "config-key"
    for path, body, headers in seen:
        assert path == "/v1/messages" and headers["anthropic-version"] == "2023-06-01"
        assert body["system"][-1]["cache_control"] == {"type": "ephemeral"}
        assert "ep_001" in body["system"][-1]["text"]
        assert "HEAD-DATA" not in str(body["system"]) and "HEAD-DATA" in str(body["messages"][0])
        assert str(body).count("cache_control") == 1
        assert all(m["role"] == ("assistant" if i % 2 else "user") for i, m in enumerate(body["messages"]))
    assert len(seen[-1][1]["messages"]) == 3
    synthetic = await send("messages", {"messages": [user("/status")], "stream": True})
    assert "message_start" in synthetic.text and "message_stop" in synthetic.text


async def test_anthropic_tool_use_and_tool_result_roundtrip(native):
    engine, send, seen, replies = native
    tool = {"type": "tool_use", "id": "id1", "name": "lookup", "input": {"query": "a"}}
    result = {"type": "tool_result", "tool_use_id": "id1", "content": "found"}
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "YQ=="}}
    history = [user([{"type": "text", "text": "question"}, image])]
    replies.extend([{"content": [tool], "stop_reason": "tool_use"}, {"content": [{"type": "text", "text": "done"}]}])
    await send("messages", {"messages": history, "max_tokens": 100})
    assert not engine.repo.get_all_turns("native")
    history.extend([{"role": "assistant", "content": [tool]}, user([result])])
    await send("messages", {"messages": history, "max_tokens": 100})
    assert seen[-1][1]["messages"] == history
    turn, = engine.repo.get_all_turns("native")
    assert turn.has_tool_calls and turn.assistant_content == "done"


async def test_openai_responses_e2e_and_auto_fold(native):
    engine, send, seen, replies = native
    replies.extend([{"output_text": "one"}, {"output": [{"type": "message", "content": [
        {"type": "output_text", "text": "two"}]}]}])
    for text in ("first", "second"):
        await send("responses", {"input": text, "instructions": "base"})
    assert len(engine.ledger.load_cards("native")) == 1
    assert seen[1][1]["input"][1]["content"] == "one"
    replies.append(sse([{"type": "response.output_text.delta", "delta": "three"},
                        {"type": "response.completed", "response": {"output_text": "three"}}]))
    response = await send("responses", {"input": [user("third")], "instructions": "base", "stream": True})
    assert "response.output_text.delta" in response.text
    assert "ep_001" in seen[-1][1]["instructions"] and "HEAD-DATA" in str(seen[-1][1]["input"])
    assert engine.repo.get_active_turns("native")[0].assistant_content == "three"
    assert (await send("responses", {"input": "/cards"})).json()["object"] == "response"


async def test_responses_function_call_roundtrip(native):
    engine, send, seen, replies = native
    call = {"type": "function_call", "name": "run", "call_id": "test", "arguments": "{}"}
    output = {"type": "function_call_output", "call_id": "test", "output": "result"}
    replies.extend([{"output": [call]}, {"output_text": "done"}])
    await send("responses", {"input": "do"})
    assert not engine.repo.get_all_turns("native")
    await send("responses", {"input": [user("do"), call, output]})
    assert seen[-1][1]["input"][1:] == [call, output]
    assert engine.repo.get_all_turns("native")[0].has_tool_calls


@pytest.mark.parametrize("path,payload", [
    ("responses", {"input": [{"type": "unknown"}], "extra": True}),
    ("messages", {"messages": [user([{"type": "unknown"}])]}),
    ("chat/completions", {"invalid": True}),
])
async def test_adapter_error_falls_back_to_passthrough(native, path, payload):
    engine, send, seen, replies = native
    replies.append({"original": True})
    result = await send(path, payload)
    assert result.headers["X-Episodic-Fallback"] == "passthrough"
    assert seen[0][1] == payload and result.json() == {"original": True}
    assert not engine.repo.get_all_turns("native")
