"""M1 memory contracts, with all model traffic confined to MockTransport."""

import json
import os

import httpx
import pytest

from episodic_ctx.builder.commands import parse_user_command
from episodic_ctx.builder.context_builder import compute_messages_sha256
from episodic_ctx.config import AppConfig, StorageConfig
from episodic_ctx.consolidator import ConsolidationSchemaError, IntegrityValidator
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.models import EpisodeSlots, GateDecision, estimate_tokens
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.file_ledger import ImmutableEpisodeError
from episodic_ctx.storage.sqlite_repo import SQLiteRepository


SLOTS = {"topic": "工作流", "confirmed": ["初稿"], "entities": [" A ", "A", ""]}
SID = "memory"


@pytest.fixture
async def memory(tmp_path):
    replies, calls = [], []

    def respond(request):
        calls.append(json.loads(request.content))
        content = json.dumps(replies.pop(0))
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path, sqlite_path=tmp_path / "index.db"))
    cfg.models.primary.model = "primary"
    cfg.models.gatekeeper.model = "light"
    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(respond))
    try:
        yield engine, replies, calls
    finally:
        await engine.aclose()


async def ask(engine, text):
    return await engine.prepare_request({"messages": [{"role": "system", "content": "system"},
                                                      {"role": "user", "content": text}]},
                                        explicit_session_header=SID)


async def test_pinned_canon_command_and_disk_hot_reload(memory):
    engine, replies, calls = memory
    assert (await ask(engine, "/pin add 规则一")).action == "synthetic_reply"
    await ask(engine, "/pin add 规则二")
    assert "规则一" in (await ask(engine, "/pin show")).synthetic_text
    assert "规则一" not in (await ask(engine, "/pin remove 1")).synthetic_text
    assert "规则二" in (await ask(engine, "/pin")).synthetic_text
    assert not calls
    engine.repo.append_turn(SID, "u", "a")
    replies.append(SLOTS)
    await engine.manual_fold(SID)
    path = engine.ledger.session_dir(SID) / "pinned_canon.md"
    stamp = path.stat().st_mtime_ns
    path.write_text("- 规则三", encoding="utf-8")
    os.utime(path, ns=(stamp, stamp))
    built = (await ask(engine, "继续")).built_context
    assert built.pinned_canon_used and "规则三" in built.messages[1]["content"]
    assert "ep_001" in built.messages[2]["content"]
    await ask(engine, "/pin clear")
    assert not engine.ledger.load_pinned_canon(SID)
    assert parse_user_command("/status").is_standalone


async def test_state_snapshot_update_preserves_static_prefix_sha(memory):
    engine, replies, calls = memory
    engine.repo.append_turn(SID, "u", "a")
    replies.append({"episode": SLOTS, "state_snapshot": "门开"})
    card = await engine.manual_fold(SID)
    assert "门开" in (await ask(engine, "/snapshot")).synthetic_text
    first = (await ask(engine, "继续")).built_context
    assert first.cache_breakpoint_index == 1 and first.snapshot_used
    assert "ep_001" in first.messages[1]["content"] and "门开" in first.messages[2]["content"]
    (engine.ledger.session_dir(SID) / "state_snapshot.md").write_text("门关", encoding="utf-8")
    second = (await ask(engine, "/unfold ep_001")).built_context
    assert second.static_prefix_sha256 == first.static_prefix_sha256 == compute_messages_sha256(first.messages[:2])
    assert "门关" in second.messages[2]["content"] and second.prefix_sha256 != first.prefix_sha256
    assert engine.repo.get_session(SID).last_static_prefix_sha == first.static_prefix_sha256
    recalled = engine.builder.build(system_messages=first.messages[:1], frozen_cards=[card], active_turns=[],
                                    current_user_message="u", state_snapshot="新", recalled_cards=[card])
    assert recalled.static_prefix_sha256 == first.static_prefix_sha256
    assert "RECALL" in recalled.messages[3]["content"]
    await ask(engine, "/snapshot clear")
    assert not engine.ledger.load_state_snapshot(SID)


async def test_detox_early_fold_precision_split_and_invalidation_cue(memory):
    engine, replies, calls = memory
    for sid, draft, latest in [("short", "ok", "继续"), ("small", "ok", "推翻"), ("long", "稿"*800, "继续")]:
        engine.repo.append_turn(sid, "u", draft)
        await engine.schedule_post_turn(session_id=sid, user_content=latest, assistant_content_raw="a")
    assert not calls
    engine.repo.append_turn(SID, "写初稿", "稿"*800)
    replies.extend([{"draft_invalidated": True, "invalidation_target": "初稿", "is_close": False},
                    {"topic": "重写", "rejected": ["初稿"]}])
    await engine.schedule_post_turn(session_id=SID, user_content="推翻整稿", assistant_content_raw="干净重写")
    assert [c["model"] for c in calls] == ["light", "primary"]
    prompt = calls[-1]["messages"][-1]["content"]
    assert "推翻整稿" in prompt and "invalidation_cue" in prompt and "干净重写" not in prompt
    assert engine.ledger.load_card(SID, "ep_001").turn_range == (1, 1)
    assert [t.assistant_content for t in engine.repo.get_active_turns(SID)] == ["干净重写"]


async def test_integrity_validator_auto_escalates_lightweight_to_primary(memory):
    engine, replies, calls = memory
    turn = engine.repo.append_turn(SID, "提案", "草稿")
    decision = GateDecision(is_close=True, should_fold=True, topic_shift=False,
                            complexity="low", trigger_source="manual_cmd", reason="test")
    validator = IntegrityValidator()
    decision.draft_invalidated = True
    assert validator.validate(EpisodeSlots(**SLOTS), [turn], decision).issues == ["missing_rejected"]
    assert engine.router.route([turn], decision).tier == "primary"
    decision.draft_invalidated = False
    # In production invalidations already route directly to primary. Force a light
    # first pass here to exercise the independent missing_rejected recovery path.
    light = engine.router.route([turn], decision)
    decision.draft_invalidated = True
    engine.router.route = lambda *args: light
    replies.extend([{"topic": "提案", "confirmed": ["事实"], "rejected": []},
                    {"episode": {"topic": "提案", "rejected": ["废稿"]}}])
    outcome = await engine.consolidator.consolidate_episode(session_id=SID, episode_id="ep_001",
                                                           turns=[turn], decision=decision)
    assert outcome.escalated and outcome.integrity_report.passed
    assert [c["model"] for c in calls] == ["light", "primary"]
    assert "missing_rejected" in calls[-1]["messages"][-1]["content"]


async def test_refold_rebuilds_from_raw_archive_with_version_history(memory):
    engine, replies, calls = memory
    engine.repo.append_turn(SID, "原始记录", "原始回复")
    replies.extend([SLOTS, {"topic": "更新", "confirmed": ["已更正"]}])
    old = await engine.manual_fold(SID)
    assert old.entities == ["A"]
    path = engine.ledger.card_json_path(SID, "ep_001")
    original = path.read_bytes()
    raw = engine.ledger.archive_path(SID, "ep_001")
    before = raw.read_bytes()
    result = await ask(engine, "/refold ep_001 修正细节")
    assert result.action == "synthetic_reply" and "revision=2" in result.synthetic_text
    prompt = calls[-1]["messages"][-1]["content"]
    assert "原始记录" in prompt and "修正细节" in prompt and "工作流" not in prompt
    assert calls[-1]["model"] == "primary"
    assert (path.parent / "history/ep_001.v1.json").read_bytes() == original
    assert raw.read_bytes() == before
    assert engine.ledger.load_card(SID, "ep_001").revision == 2
    assert engine.repo.get_episode_index(SID)["ep_001"]["revision"] == 2
    assert engine.repo.list_audit_events(SID, event_type="refold")
    with pytest.raises(ImmutableEpisodeError):
        engine.ledger.save_episode(old, [])


async def test_configurable_cjk_token_factor(memory):
    engine, _, _ = memory
    assert estimate_tokens("") == 0 and estimate_tokens("中文测试abcd") == 4
    assert estimate_tokens("中文测试", cjk_factor=1.0) == 4
    engine.config.orchestration.cjk_tokens_per_char = 1.0
    await engine.schedule_post_turn(session_id=SID, user_content="中文测试", assistant_content_raw="")
    assert engine.repo.get_active_turns(SID)[0].prose_token_estimate == 4


async def test_integrity_real_routing_and_envelope_drift(memory):
    engine, replies, calls = memory
    engine.repo.append_turn(SID, "u", "a")
    replies.extend([{"episode": SLOTS, "unexpected": True}, {"episode": {**SLOTS, "unknown": 1}},
                    {"topic": "empty"}, {"topic": "warning", "confirmed": ["[T8]"]}])
    for _ in range(2):
        with pytest.raises(ConsolidationSchemaError):
            await engine.manual_fold(SID)
    await engine.manual_fold(SID)
    assert [c["model"] for c in calls[-2:]] == ["light", "primary"]
    assert "all_empty" in calls[-1]["messages"][-1]["content"]
    assert engine.repo.list_audit_events(SID, event_type="integrity_warning")[0]["payload"]["issues"] == ["invalid_turn_anchor"]


async def test_memory_admin_endpoints(memory):
    engine, replies, _ = memory
    engine.repo.append_turn(SID, "u", "a")
    replies.extend([{"episode": SLOTS, "state_snapshot": "x"*500}, SLOTS])
    await engine.manual_fold(SID)
    app = create_app(engine.config, engine=engine)
    url = "/admin/sessions/memory"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.put(url+"/pinned", json={"text": "rule"})).status_code == 200
        assert (await client.get(url+"/pinned")).json()["text"] == "rule"
        assert (await client.get(url+"/snapshot")).json()["chars"] == 400
        assert (await client.post(url+"/refold/ep_001", json={"hint": "fix"})).json()["card"]["revision"] == 2


def test_migration_and_atomic_cas(tmp_path):
    db = tmp_path / "index.db"
    repo = SQLiteRepository(db)
    repo.append_turn(SID, "u", "a")
    with repo._connect() as conn:
        conn.execute("ALTER TABLE turns DROP COLUMN rolled_back")
        conn.execute("PRAGMA user_version=0")
    repo.init_db()
    repo.init_db()
    repo.append_turn(SID, "u2", "a2", raw_messages=[{"tool_calls": [{}]}], io_token_estimate=10)
    assert repo.get_all_turns(SID)[1].has_tool_calls
    with repo._connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        conn.execute("UPDATE turns SET rolled_back=1 WHERE turn_id=2")
    assert not repo.are_turns_active(SID, [1, 2])
    assert not repo.cas_mark_turns_folded(SID, [1, 2], "ep_001")
    assert repo.get_all_turns(SID) == repo.get_active_turns(SID)
    assert repo.are_turns_active(SID, [1])

def test_pin_and_refold_cli_refresh_running_proxy(tmp_path, monkeypatch):
    import asyncio
    from typer.testing import CliRunner
    from episodic_ctx import cli

    config = tmp_path / "config.yaml"
    config.write_text("storage: {root_dir: sessions, sqlite_path: index.db}", encoding="utf-8")
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(cli.app, [*args, "--config", str(config)])
        assert result.exit_code == 0, result.exception
        return result.output

    assert "rule" in invoke("pin", SID, "--add", "rule")
    assert "rule" in invoke("pin", SID)
    invoke("pin", SID, "--clear")
    assert "rule" not in invoke("pin", SID)

    def respond(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        topic = "corrected" if "cli-hint" in prompt else "first"
        content = json.dumps({"topic": topic, "confirmed": ["ok"]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    def offline(cfg):
        return EpisodicEngine(cfg, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(cli, "EpisodicEngine", offline)
    proxy = offline(cli._load_app_config(config))
    try:
        proxy.repo.append_turn(SID, "u", "a")
        asyncio.run(proxy.manual_fold(SID))
        assert "revision=2" in invoke("refold", SID, "ep_001", "--hint", "cli-hint")
        card = proxy.ledger.load_card(SID, "ep_001")
        assert card.topic == "corrected" and not card.user_verified and card.revision == 2
        assert not proxy.repo.list_audit_events(SID, event_type="hot_reload")
    finally:
        asyncio.run(proxy.aclose())
