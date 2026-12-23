"""P0 regression reproductions. Only temporary storage and local HTTP transports."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from episodic_ctx.config import AppConfig, StorageConfig
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.proxy.server import create_app


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def reply(text):
    return httpx.Response(200, json={"choices": [{"message": assistant(text), "finish_reason": "stop"}]})


def sse(*items):
    return httpx.Response(200, text="".join(
        "data: " + (item if isinstance(item, str) else json.dumps(item)) + "\n\n" for item in items))


@pytest.fixture
async def local(tmp_path):
    state = SimpleNamespace(seen=[], prompts=[], response=None, head="early", delay=False,
                            started=asyncio.Event(), release=asyncio.Event(), gate="detox")

    async def upstream(req):
        payload = json.loads(req.content)
        messages = payload.get("messages", [])
        system = messages[0].get("content", "") if messages else ""
        if "Online Gatekeeper" in system:
            return reply(json.dumps({"draft_invalidated": state.gate == "detox", "invalidation_target": "draft",
                                     "topic_shift": state.gate == "shift", "is_close": False}))
        if "Single-Pass Episode" in system:
            prompt = messages[-1]["content"]
            state.prompts.append(prompt)
            if state.delay:
                state.started.set()
                await state.release.wait()
            slots = {"topic": "draft", "rejected": ["old"]} if "discard draft" in prompt else {
                "topic": "draft", "confirmed": ["old"]}
            return reply(json.dumps({"episode": slots, "state_snapshot": state.head}))
        state.seen.append(payload)
        if messages and messages[-1]["content"] == "slow":
            state.started.set()
            await state.release.wait()
        if isinstance(state.response, list):
            return state.response.pop(0)
        return state.response if state.response is not None else reply("ok")

    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path / "sessions", sqlite_path=tmp_path / "db"))
    cfg.orchestration.min_turns_before_fold = 10
    transport = httpx.MockTransport(upstream)
    engine = EpisodicEngine(cfg, transport=transport)
    state.engine, state.repo, state.ledger = engine, engine.repo, engine.ledger
    state.reopen = lambda: EpisodicEngine(cfg, transport=transport)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(cfg, engine=engine)),
                                 base_url="http://local") as client:
        async def send(messages, sid="s", path="chat/completions", stream=False, **options):
            body = {"input" if path == "responses" else "messages": messages, "stream": stream, **options}
            return await client.post("/v1/" + path, json=body, headers={"X-Episodic-Session-Id": sid})
        state.send = send
        try:
            yield state
        finally:
            state.release.set()
            await engine.aclose()


@pytest.mark.parametrize("first,second", [("TeamA", "teama"), ("a:b", "a/b"), ("x"*96+"a", "x"*96+"b")])
async def test_f01_distinct_header_and_disk_identity(local, first, second):
    header = "X-Episodic-Session-Id"
    a = (await local.send([user("/pin add private-rule")], first)).headers[header]
    b = (await local.send([user("hello")], second)).headers[header]
    assert a != b and "private-rule" not in str(local.seen[-1])
    assert local.ledger.session_dir(a) != local.ledger.session_dir(b)
    assert local.ledger.load_pinned_canon(a) == "- private-rule"
    assert (await local.send([user("/pin")], a)).headers[header] == a


@pytest.mark.parametrize("failure", ["ledger", "503", "cancel", "error_stream", "append"])
async def test_f02_rollback_is_conditional_on_success(local, monkeypatch, failure):
    for text in ("one", "two"):
        local.repo.append_turn("s", text, "ok")
    before = local.repo.get_all_turns("s")
    if failure == "ledger":
        monkeypatch.setattr(local.ledger, "load_cards", lambda sid: (_ for _ in ()).throw(OSError("disk")))
    elif failure == "503":
        local.response = httpx.Response(503, json={"error": "retry"})
    elif failure == "error_stream":
        local.response = sse({"error": {"message": "abort"}})
    elif failure == "append":
        monkeypatch.setattr(local.repo, "append_turn", lambda *a, **kw: (_ for _ in ()).throw(OSError("db")))
    messages = [user("one"), assistant("ok"), user("slow" if failure == "cancel" else "edit")]
    if failure == "cancel":
        task = asyncio.create_task(local.send(messages))
        await asyncio.wait_for(local.started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        response = await local.send(messages, stream=failure == "error_stream")
        if failure == "ledger":
            assert response.headers["X-Episodic-Fallback"] == "passthrough"
        if failure == "503":
            assert response.status_code == 503
    await local.engine.wait_for_background_tasks()
    assert local.repo.get_all_turns("s") == before


@pytest.mark.parametrize("action", ["backfill", "fork"])
async def test_f02_failed_request_leaves_no_new_history(local, action):
    local.repo.append_turn("s", "a", "ok")
    if action == "fork":
        local.repo.append_turn("s", "b", "ok")
        await local.engine.manual_fold("s")
    before = local.repo.get_all_turns("s")
    local.response = httpx.Response(503, json={})
    await local.send([user("a"), assistant("ok"), user("c"), assistant("ok"), user("next")])
    assert local.repo.get_all_turns("s") == before
    assert len(local.repo.list_sessions()) == 1


@pytest.mark.parametrize("gate", ["detox", "shift"])
async def test_f03_split_must_validate_decision_turn(local, gate):
    local.delay, local.gate = True, gate
    local.engine.config.orchestration.min_turns_before_fold = 2
    local.repo.append_turn("s", "first", "x"*900)
    task = local.engine.schedule_post_turn(session_id="s", user_content="discard draft", assistant_content_raw="clean")
    await asyncio.wait_for(local.started.wait(), 2)
    await local.send([user("first"), assistant("x"*900), user("keep draft")])
    for _ in range(50):
        if local.repo.get_all_turns("s")[-1].user_content == "keep draft":
            break
        await asyncio.sleep(0.005)
    local.release.set()
    await task
    assert not local.ledger.load_cards("s")
    assert [t.user_content for t in local.repo.get_active_turns("s")] == ["first", "keep draft"]
    assert local.repo.list_audit_events("s", event_type="cas_discarded")


async def test_f04_refold_replays_original_cue_after_restart(local):
    local.repo.append_turn("s", "write", "old"*300)
    await local.engine.schedule_post_turn(session_id="s", user_content="discard draft", assistant_content_raw="clean")
    assert local.ledger.load_card("s", "ep_001").rejected == ["old"]
    archive = local.ledger.archive_path("s", "ep_001")
    raw = archive.read_bytes()
    other = local.reopen()
    try:
        for revision in (2, 3):
            card = await other.refold_episode("s", "ep_001")
            assert card.revision == revision and card.rejected == ["old"] and not card.confirmed
            assert "discard draft" in local.prompts[-1] and "clean" not in local.prompts[-1]
            assert archive.read_bytes() == raw and card.turn_range == (1, 1)
    finally:
        await other.aclose()


@pytest.mark.parametrize("stage", ["register_episode", "cas_mark_turns_folded", "save_state_snapshot"])
async def test_f05_failed_publish_can_retry(local, monkeypatch, stage):
    local.repo.append_turn("s", "first", "ok")
    def fail(*args, **kwargs):
        raise OSError("simulated write failure")
    with monkeypatch.context() as patch:
        patch.setattr(local.ledger if stage == "save_state_snapshot" else local.repo, stage, fail)
        with pytest.raises(OSError):
            await local.engine.manual_fold("s")
    assert not local.ledger.load_cards("s") and not local.repo.get_episode_index("s")
    assert not local.ledger.archive_path("s", "ep_001").exists()
    assert len(local.repo.get_active_turns("s")) == 1
    assert (await local.engine.manual_fold("s")).episode_id == "ep_001"


async def test_f05_failed_refold_has_no_phantom_revision(local, monkeypatch):
    local.repo.append_turn("s", "first", "ok")
    old = await local.engine.manual_fold("s")
    with monkeypatch.context() as patch:
        patch.setattr(local.repo, "update_episode_from_refold",
                      lambda *a, **kw: (_ for _ in ()).throw(OSError("refold")))
        with pytest.raises(OSError):
            await local.engine.refold_episode("s", old.episode_id)
    assert not (local.ledger.cards_dir("s") / "history/ep_001.v1.json").exists()
    assert local.ledger.load_card("s", old.episode_id) == old
    assert (await local.engine.refold_episode("s", old.episode_id)).revision == 2


@pytest.mark.parametrize("keep", [0, 1])
async def test_f06_fork_snapshot_cannot_see_future(local, keep):
    for text, head in (("a", "early"), ("b", "future")):
        local.head = head
        local.repo.append_turn("s", text, "ok")
        await local.engine.manual_fold("s")
    history = [user("a"), assistant("ok")] if keep else []
    result = await local.send(history + [user("edit" if keep else "a")])
    await local.engine.wait_for_background_tasks()
    child = result.headers["X-Episodic-Session-Id"]
    assert child != "s" and "future" not in str(local.seen[-1])
    assert local.ledger.load_state_snapshot(child) == ("early" if keep else "")
    assert local.ledger.load_state_snapshot("s") == "future"


async def test_f07_parallel_responses_commit_in_request_order(local):
    first = asyncio.create_task(local.send([user("slow")]))
    await asyncio.wait_for(local.started.wait(), 2)
    try:
        await asyncio.wait_for(local.send([user("fast")]), 2)
        await asyncio.sleep(0)
    finally:
        local.release.set()
    await first
    await local.engine.wait_for_background_tasks()
    assert [t.user_content for t in local.repo.get_all_turns("s")] == ["slow", "fast"]


@pytest.mark.parametrize("path,events", [
    ("chat/completions", [{"choices": [{"delta": {"content": "partial"}}]}]),
    ("chat/completions", [{"choices": [{"delta": {"content": "partial"}}]}, {"error": {}}, "[DONE]"]),
    ("chat/completions", [{"choices": [{"delta": {"content": "partial"}, "finish_reason": "length"}]}, "[DONE]"]),
    ("messages", [{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial"}}]),
    ("messages", [{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial"}},
                  {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}, {"type": "message_stop"}]),
    ("responses", [{"type": "response.output_text.delta", "delta": "partial"}]),
    ("responses", [{"type": "response.output_text.delta", "delta": "partial"},
                   {"type": "response.completed", "response": {"status": "incomplete"}}]),
])
async def test_f08_incomplete_stream_never_commits(local, path, events):
    local.response = sse(*events)
    await local.send([user("q")], path=path, stream=True)
    await local.engine.wait_for_background_tasks()
    assert not local.repo.get_all_turns("s")
    assert not local.repo.list_audit_events("s", event_type="gate_decision")
    assert local.repo.list_audit_events("s", event_type="generation_aborted")


@pytest.mark.parametrize("committed", [False, True])
async def test_f05_reopen_after_interrupted_publication(local, monkeypatch, committed):
    # Simulate exit after SQLite decides the outcome but before journal cleanup.
    class Interrupted(BaseException):
        pass

    def interrupt():
        raise Interrupted()

    local.repo.append_turn("s", "first", "ok")
    local.ledger.save_state_snapshot("s", "previous")
    with monkeypatch.context() as patch:
        with pytest.raises(Interrupted):
            with local.ledger.transaction():
                local.ledger.save_state_snapshot("s", "next")
                local.repo.append_turn("s", "second", "ok")
                patch.setattr(local.ledger, "_recover_if_needed", interrupt)
                if not committed:
                    raise OSError("rollback")
    other = local.reopen()
    try:
        assert other.ledger.load_state_snapshot("s") == ("next" if committed else "previous")
        assert len(other.repo.get_all_turns("s")) == 1 + committed
        assert not other.ledger._journal.exists()
    finally:
        await other.aclose()


async def test_f07_cancel_releases_later_completed_request(local):
    first = asyncio.create_task(local.send([user("slow")]))
    await asyncio.wait_for(local.started.wait(), 2)
    await asyncio.wait_for(local.send([user("fast")]), 2)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await local.engine.wait_for_background_tasks()
    assert [t.user_content for t in local.repo.get_all_turns("s")] == ["fast"]


async def test_f02_inspection_with_short_history_is_read_only(local):
    for text in ("one", "two"):
        local.repo.append_turn("s", text, "ok")
    await local.engine.manual_fold("s")
    result = await local.send([user("one"), assistant("ok"), user("/cards")])
    assert result.headers["X-Episodic-Session-Id"] == "s"
    assert "ep_001" in result.text
    assert len(local.repo.list_sessions()) == 1


async def test_f08_invalid_native_delta_never_commits(local):
    local.response = sse({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial"}},
                         {"type": "message_delta", "delta": None}, {"type": "message_stop"})
    await local.send([user("q")], path="messages", stream=True)
    await local.engine.wait_for_background_tasks()
    assert not local.repo.get_all_turns("s")
    assert local.repo.list_audit_events("s", event_type="generation_aborted")


async def test_f08_interrupted_internal_tool_stream_cannot_start_next_hop(local):
    local.engine.config.orchestration.enable_model_unfold_tool = True
    local.repo.append_turn("s", "first", "ok")
    await local.engine.manual_fold("s")
    call = {"id": "7", "type": "function", "function": {
        "name": "episodic_unfold", "arguments": json.dumps({"target_id": "ep_001"})}}
    local.response = [sse({"choices": [{"delta": {"tool_calls": [call]}}]}),
                      sse({"choices": [{"delta": {"content": "wrong"}}]}, "[DONE]")]
    await local.send([user("read")], stream=True, tools=[])
    await local.engine.wait_for_background_tasks()
    assert len(local.seen) == 1
    assert not local.repo.get_active_turns("s")
    assert local.repo.list_audit_events("s", event_type="generation_aborted")
