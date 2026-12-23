"""P2 audit regressions. All processes use temporary ledgers and offline transports."""
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from episodic_ctx import builder
from episodic_ctx.builder import recall
from episodic_ctx.config import AppConfig, OrchestrationConfig, StorageConfig
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.models import EpisodeCard, Turn
from episodic_ctx.proxy.server import create_app
from episodic_ctx.replay import run_offline_replay
from episodic_ctx.storage.file_ledger import FileLedger
from episodic_ctx.storage.sqlite_repo import SQLiteRepository


def card(i=1):
    return EpisodeCard(session_id="s", episode_id=f"ep_{i:03}", topic="archive", turn_range=(i, i),
                       confirmed=["dense details "*64], entities=[f"Entity{i}"],
                       raw_pointer="archive", token_estimate=200, consolidator_model="mock")


@pytest.fixture
async def local(tmp_path):
    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path/"files", sqlite_path=tmp_path/"db"))
    cfg.orchestration.min_turns_before_fold = 10
    started = asyncio.Event()
    replies = []

    async def upstream(request):
        payload = json.loads(request.content)
        if "Single-Pass Episode" in str(payload.get("messages", [])[:1]):
            started.set()
            if "slow" in str(payload):
                await asyncio.sleep(0.5)
            text = json.dumps({"topic": "task", "confirmed": ['fact [T1] "ok"']})
        elif replies:
            return replies.pop(0)
        else:
            text = "ok"
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}]})

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(upstream))
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(cfg, engine=engine)),
                                     base_url="http://mock") as client:
            async def send(text, path="chat/completions", **extra):
                key = "input" if path == "responses" else "messages"
                result = await client.post("/v1/"+path, headers={"X-Episodic-Session-Id": "s"},
                                           json={key: [{"role": "user", "content": text}], **extra})
                assert result.status_code == 200 and "X-Episodic-Fallback" not in result.headers
                return result
            yield engine, send, started, replies
    finally:
        await engine.aclose()


def test_connection_reuse_and_close(tmp_path, monkeypatch):
    opened = []
    connect = sqlite3.connect
    def count(*args, **kw):
        opened.append(connect(*args, **kw))
        return opened[-1]
    monkeypatch.setattr(sqlite3, "connect", count)
    repo = SQLiteRepository(tmp_path/"db")
    for _ in range(10):
        repo.get_session("s")
    assert len(opened) == 1
    repo.close()
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")


async def test_overlap_three_requests(local):
    engine, send, started, _ = local
    engine.repo.append_turn("s", "slow", "ok")
    task = asyncio.create_task(engine.manual_fold("s"))
    await asyncio.wait_for(started.wait(), 3)
    samples = []
    for i in range(3):
        start = time.perf_counter()
        await send(f"q{i}")
        samples.append((time.perf_counter()-start)*1000)
    assert not task.done()
    await task
    await engine.wait_for_background_tasks()
    assert [t.turn_id for t in engine.repo.get_active_turns("s")] == [2, 3, 4]
    assert max(samples) < 20, samples


async def test_card_cache_and_same_stamp_edit(local, monkeypatch):
    engine, *_ = local
    engine.repo.append_turn("s", "a", "ok")
    await engine.manual_fold("s")
    ledger = engine.ledger
    ledger.load_cards("s")
    path = ledger.card_json_path("s", "ep_001")
    old = path.read_bytes()
    stamp = path.stat().st_mtime_ns
    reads = []
    read = Path.read_bytes
    def counted(p):
        reads.append(p)
        return read(p)
    monkeypatch.setattr(Path, "read_bytes", counted)
    ledger.load_cards("s")
    assert path not in reads
    path.write_bytes(old.replace(b"task", b"edit"))
    os.utime(path, ns=(stamp, stamp))
    assert ledger.load_cards("s")[0].topic == "edit"


def test_bm25_hot_reload_revision_and_query(monkeypatch):
    cards = [card(i) for i in range(1, 31)]
    original = recall._terms
    seen = []
    def trace(text):
        seen.append(text)
        return original(text)
    monkeypatch.setattr(recall, "_terms", trace)
    assert recall.recall_cold_cards("Entity2", cards) == [cards[1]]
    seen.clear()
    assert recall.recall_cold_cards("Entity9", cards) == [cards[8]]
    assert seen == ["Entity9"]
    cards[1].entities[:] = ["Replacement"]
    assert recall.recall_cold_cards("Replacement", cards) == [cards[1]]
    assert not recall.recall_cold_cards("Entity2", cards)
    cards[1] = cards[1].model_copy(update={"revision": 2, "confirmed": ["fresh"]})
    assert recall.recall_cold_cards("fresh", cards) == [cards[1]]


async def test_empty_prefix_not_a_cache_hit(local):
    engine, send, *_ = local
    await send("q1")
    await engine.wait_for_background_tasks()
    result = await send("q2")
    assert result.headers["X-Episodic-Cache-Prefix-Hit"] == "false"
    assert result.headers["X-Episodic-Static-Prefix"] == "none"
    assert result.headers["X-Episodic-Provider-Cache"] == "unknown"


@pytest.mark.parametrize("path,body,expected", [
    ("chat/completions", {"choices": [{"message": {"content": "ok"}}],
                          "usage": {"prompt_tokens_details": {"cached_tokens": 0}}}, "miss"),
    ("messages", {"content": [{"type": "text", "text": "ok"}], "usage": {"cache_read_input_tokens": 8}}, "hit"),
    ("responses", {"output_text": "ok", "usage": {"input_tokens_details": {"cached_tokens": 9}}}, "hit"),
])
async def test_provider_independent_of_local(local, path, body, expected):
    engine, send, _, replies = local
    engine.ledger.save_pinned_canon("s", "rule")
    replies.extend([httpx.Response(200, json=body) for _ in range(2)])
    first = await send("first", path)
    await engine.wait_for_background_tasks()
    second = await send("next", path)
    assert first.headers["X-Episodic-Static-Prefix"] == "changed"
    assert second.headers["X-Episodic-Static-Prefix"] == "same"
    assert second.headers["X-Episodic-Provider-Cache"] == expected


async def test_stream_cache_usage_in_status(local):
    engine, send, _, replies = local
    replies.append(httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                                 'data: {"choices":[],"usage":{"prompt_cache_hit_tokens":32}}\n\ndata: [DONE]\n\n'))
    await send("first", stream=True)
    await engine.wait_for_background_tasks()
    assert "hit" in (await send("/status")).json()["choices"][0]["message"]["content"]


async def test_status_fold_and_errors(local):
    engine, send, *_ = local
    engine.repo.append_turn("s", "a", "ok")
    await engine.manual_fold("s")
    engine.repo.record_audit_event("s", "fallback_error", {"error": "private-value"})
    for _ in range(30):
        engine.repo.record_audit_event("s", "gate_decision", {})
    body = (await send("/status")).json()["choices"][0]["message"]["content"]
    info = engine.get_session_status("s")
    assert "ep_001" in body and "ms" in body and "fallback_error" in body
    assert "private-value" not in body and info["last_fold"]["tier"] in body
    assert info["last_fold"]["duration_ms"] > 0


async def test_replay_unavailable_and_integrity(tmp_path):
    path = tmp_path/"sample.jsonl"
    path.write_text('{"user":"repeat","assistant":"ok"}\n'*12, encoding="utf8")
    result = await run_offline_replay(path)
    assert result.prefix_stability_pct is None
    assert result.history_checks == 12 and result.history_mismatches == 0
    assert result.archive_turns == 12 and result.archive_matches == 12
    assert result.memory_probes == 12 and result.memory_matches == 12
    assert result.errors == 0


async def test_replay_corrupted_prompt_and_archive(tmp_path, monkeypatch):
    path = tmp_path/"sample.jsonl"
    path.write_text('{"user":"repeat","assistant":"ok"}\n'*12, encoding="utf8")
    original = builder.ContextBuilder.build
    def broken(self, **kwargs):
        built = original(self, **kwargs)
        if built.active_turn_ids:
            built.messages[-2] = {"role": "assistant", "content": "corrupt"}
        return built
    monkeypatch.setattr(builder.ContextBuilder, "build", broken)
    monkeypatch.setattr(FileLedger, "load_raw_archive", lambda *a: [])
    result = await run_offline_replay(path)
    assert result.history_mismatches == 11 and result.archive_matches == 0
    assert result.archive_turns == 12 and result.errors > 0


def test_public_renderer_and_tier_api():
    assert builder.render_frozen_ledger([]) == ""
    cards = [card(i) for i in range(1, 24)]
    assert isinstance(builder.render_frozen_ledger(cards), str)
    assert "### ep_001" in builder.render_frozen_ledger(cards)
    text, hot, cold = builder.render_frozen_ledger_tiers(cards)
    assert len(hot) == 15 and len(cold) == 8 and "ep_001" in text


@pytest.mark.parametrize("config", [{"fingerprint_denoise_patterns": ["["]},
                                    {"two_tier_trigger_cards": 10, "hot_card_window": 11}])
def test_bad_config_rejected_at_load(config):
    with pytest.raises(ValidationError):
        OrchestrationConfig(**config)


def test_disabled_tiers():
    cfg = OrchestrationConfig(two_tier_trigger_cards=0)
    assert cfg.two_tier_trigger_cards == 0


def test_original_schema_migration(tmp_path):
    db = tmp_path/"legacy.db"
    with sqlite3.connect(db) as con:
        con.executescript("""
            CREATE TABLE sessions(session_id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE, turn_count INTEGER,
                episode_count INTEGER, active_start_turn INTEGER, boundary_damping_active INTEGER,
                created_at TEXT, updated_at TEXT);
            CREATE TABLE turns(session_id TEXT, turn_id INTEGER, user_content TEXT, assistant_content TEXT,
                episode_id TEXT, char_count INTEGER, token_estimate INTEGER, created_at TEXT,
                PRIMARY KEY(session_id,turn_id));
            INSERT INTO sessions VALUES('s',NULL,1,0,1,0,'a','a');
            INSERT INTO turns VALUES('s',1,'user','answer',NULL,10,123,'a');
        """)
    con.close()
    repo = SQLiteRepository(db)
    repo.init_db()
    turn, = repo.get_active_turns("s")
    assert turn.prose_token_estimate == turn.token_estimate == 123
    assert repo.get_session("s").profile == "general"
    with repo._connect() as con:
        assert con.execute("SELECT prose_token_estimate FROM turns").fetchone()[0] == 123
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def worker(root, mode):
    repo = SQLiteRepository(root/"db")
    ledger = FileLedger(root/"files", repo)
    if mode.startswith("writer"):
        (root/mode).touch()
        deadline = time.monotonic()+15
        while not (root/"start").exists():
            if time.monotonic() > deadline:
                raise TimeoutError()
            time.sleep(0.01)
        for i in range(30):
            repo.append_turn("s", f"{mode}-{i}", "ok")
        return
    turn = repo.append_turn("s", "raw", "ok")
    with ledger.transaction():
        ledger.save_episode(card(), [turn])
        repo.mark_turns_folded("s", [1], "ep_001")
        ledger.save_state_snapshot("s", "HEAD")
        if mode == "before":
            os._exit(31)
        ledger._recover_if_needed = lambda: os._exit(32)


def spawn(root, mode):
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(root), mode],
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


@pytest.mark.parametrize("mode,exitcode", [("before", 31), ("after", 32)])
def test_process_exit_recovery(tmp_path, mode, exitcode):
    assert spawn(tmp_path, mode).wait(30) == exitcode
    repo = SQLiteRepository(tmp_path/"db")
    ledger = FileLedger(tmp_path/"files", repo)
    committed = mode == "after"
    assert bool(ledger.load_cards("s")) == bool(repo.get_episode_index("s")) == committed
    assert ledger.load_state_snapshot("s") == ("HEAD" if committed else "")
    assert bool(repo.get_active_turns("s")) != committed
    assert ledger.archive_path("s", "ep_001").exists() == committed
    assert not ledger._journal.exists()


def test_process_writers(tmp_path):
    repo = SQLiteRepository(tmp_path/"db")
    repo.get_or_create_session("s")
    writers = [spawn(tmp_path, f"writer{i}") for i in range(3)]
    deadline = time.monotonic()+15
    while len(list(tmp_path.glob("writer*"))) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    (tmp_path/"start").touch()
    assert [p.wait(30) for p in writers] == [0]*3
    turns = repo.get_all_turns("s")
    assert [t.turn_id for t in turns] == list(range(1, 91))
    assert len({t.user_content for t in turns}) == 90


async def test_cold_read_does_not_reverse_requests(local, monkeypatch):
    engine, send, *_ = local
    engine.repo.append_turn("s", "a", "ok")
    await engine.manual_fold("s")
    original = engine.ledger.prefetch_cards
    entered, release = asyncio.Event(), asyncio.Event()
    async def delayed(sid):
        if not entered.is_set():
            entered.set()
            await release.wait()
        await original(sid)
    monkeypatch.setattr(engine.ledger, "prefetch_cards", delayed)
    first = asyncio.create_task(send("first"))
    await asyncio.wait_for(entered.wait(), 2)
    second = asyncio.create_task(send("second"))
    try:
        await asyncio.sleep(0.05)
        assert not engine._get_session_lock("s").locked()
    finally:
        release.set()
    await asyncio.gather(first, second)
    await engine.wait_for_background_tasks()
    assert [t.user_content for t in engine.repo.get_active_turns("s")] == ["first", "second"]


async def test_replay_reports_changed_archive_and_warning_kind(tmp_path, monkeypatch):
    path = tmp_path/"sample.jsonl"
    path.write_text('{"user":"repeat","assistant":"ok"}\n'*12, encoding="utf8")
    read = FileLedger.load_raw_archive
    def corrupt(self, sid, eid):
        turns = read(self, sid, eid)
        turns[0].assistant_content = "altered"
        return turns
    monkeypatch.setattr(FileLedger, "load_raw_archive", corrupt)
    result = await run_offline_replay(path)
    assert result.archive_matches == 11 and result.errors > 0
    assert result.warning_reasons == {"missing_anchor": 1, "over_compressed": 1}


async def test_bm25_invalidation_after_real_refold_and_edit(local):
    engine, *_ = local
    engine.repo.get_or_create_session("s")
    for i in range(1, 6):
        turn = engine.repo.append_turn("s", f"question{i}", "ok")
        engine.ledger.save_episode(card(i), [turn])
        engine.repo.mark_turns_folded("s", [i], card(i).episode_id)
    def lookup(term):
        return [c.episode_id for c in recall.recall_cold_cards(term, engine.ledger.load_cards("s"))]
    assert lookup("Entity1") == ["ep_001"]
    path = engine.ledger.card_json_path("s", "ep_001")
    path.write_bytes(path.read_bytes().replace(b"Entity1", b"Changed"))
    assert lookup("Changed") == ["ep_001"] and not lookup("Entity1")
    await engine.refold_episode("s", "ep_001")
    assert not lookup("Changed") and lookup("task") == ["ep_001"]


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
