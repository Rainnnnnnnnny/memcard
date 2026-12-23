"""Deterministic overlap between background extraction and foreground requests."""

import asyncio
import json
import time

import httpx
import pytest

from episodic_ctx.config import AppConfig, StorageConfig
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.proxy.server import create_app


@pytest.fixture
async def pending(tmp_path):
    started = asyncio.Event()
    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path, sqlite_path=tmp_path / "db"))
    cfg.orchestration.min_turns_before_fold = 1

    async def respond(request):
        messages = json.loads(request.content)["messages"]
        system = messages[0]["content"]
        if "Online Gatekeeper" in system:
            content = json.dumps({"is_close": True, "should_fold": True})
        elif "Single-Pass Episode Consolidator" in system:
            manual = "manual-hint" in messages[-1]["content"]
            if not manual:
                started.set()
                await asyncio.sleep(0.35)
            topic = "manual" if manual else "background"
            content = json.dumps({"episode": {"topic": topic, "confirmed": ["ok"]}, "state_snapshot": topic})
        else:
            content = "next reply"
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": content}}]})

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(respond))
    app = create_app(cfg, engine=engine)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            task = engine.schedule_post_turn(session_id="race", user_content="first", assistant_content_raw="reply")
            await asyncio.wait_for(started.wait(), timeout=3)
            yield engine, task, client
    finally:
        await engine.aclose()


async def test_lock_free_background_fold_does_not_block_next_turn(pending):
    engine, task, client = pending
    start = time.perf_counter()
    result = await client.post("/v1/chat/completions", headers={"X-Episodic-Session-Id": "race"},
                               json={"messages": [{"role": "user", "content": "next"}]})
    elapsed = time.perf_counter() - start
    assert elapsed < 0.1 and not task.done()
    assert result.status_code == 200 and "next reply" in result.text
    await engine.wait_for_background_tasks()
    assert [t.turn_id for t in engine.repo.get_active_turns("race")] == [2]
    assert engine.repo.get_session("race").active_start_turn == 2
    assert engine.ledger.load_card("race", "ep_001").turn_range == (1, 1)
    assert engine.repo.list_audit_events("race", event_type="fold_skipped")
    assert not engine._in_flight_folds


async def test_cas_discards_stale_background_fold_after_manual_fold(pending):
    engine, task, _ = pending
    card = await engine.manual_fold("race", topic_hint="manual-hint")
    assert not task.done() and card.topic == "manual"
    await task
    assert engine.ledger.load_cards("race") == [card]
    assert engine.ledger.load_state_snapshot("race") == "manual"
    assert len(list(engine.ledger.archive_dir("race").glob("*.jsonl"))) == 1
    assert len(engine.repo.get_episode_index("race")) == 1
    assert engine.repo.list_audit_events("race", event_type="cas_discarded")
    assert not engine._in_flight_folds
