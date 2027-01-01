"""Offline M2 integration tests, with isolated host, repository and daemon state."""
from datetime import datetime, timedelta, timezone
import asyncio
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from unittest.mock import Mock

import pytest

from episodic_ctx import __version__, hook_entry
from episodic_ctx.builder.handoff_renderer import render_handoff_context
from episodic_ctx.mcp_server.app_bridge import commit_card_direct, dispatch_app_api
from episodic_ctx.mcp_server.server import call_tool, create_mcp_server
from episodic_ctx.models import EpisodeCard, PendingTask, Turn
from episodic_ctx.storage import rollover
from episodic_ctx.storage.sqlite_repo import SQLiteRepository
from test_v03_daemon_mcp_ui import env
import test_v04_m1_prefix_core as m1


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MEMCARD_TASK_TRACK", raising=False)


class Case:
    def __init__(self, env):
        self.e, self.m, self.c, p = env
        self.repo = self.e.repo
        self.cwd = p["cwd"]
        self.s = self.m.init_project(self.cwd)
        self.base = "/api/v1/projects/" + self.s.project_id
        self.url = self.base + "/rollover"

    def session(self, name, host="codex"):
        return self.repo.find_or_create_harness_session(
            self.s.project_id, self.s.git_branch, host, name).session_id

    async def prepare(self, mother, **kw):
        r = await self.c.post(self.url + "/prepare", json=dict(
            branch=self.s.git_branch, mother_sid=mother, **kw))
        return r.raise_for_status().json()

    async def start(self, name, host="claude_code", **kw):
        r = await self.c.post("/internal/hook/session-start", json=dict(
            cwd=self.cwd, external_session_id=name, harness=host, **kw))
        return r.raise_for_status().json()

    async def commit(self, sid, **kw):
        return await commit_card_direct(self.e, self.m, dict(
            cwd=self.cwd, source_harness="codex", session_id=sid, topic="checkpoint", **kw))

    def status(self):
        with self.repo._connect() as db:
            return db.execute("SELECT status FROM rollover_tickets").fetchone()[0]


async def test_r11_r25_r26_scoped_retry_and_real_delivery(env):
    x = Case(env)
    a, b = x.session("A"), x.session("B")
    x.repo.append_turn(a, "select alpha.py", "Error: retry build()")
    x.repo.append_turn(b, "private beta", "wrong")
    dst = x.session("dst", "claude_code")
    key = (await x.prepare(a, target_harness="claude_code", target_sid=dst))["ticket"]["ticket_id"]
    worker = x.session("worker", "claude_code")
    x.repo.mark_session_internal_worker(worker)
    assert (await x.start("worker"))["internal_worker"]
    for args in [("dst", "codex"), ("other", "claude_code"), ("A", "codex")]:
        text = (await x.start(*args))["inject_text"]
        assert "alpha.py" not in text and "Hot Working Set" not in text
    assert x.status() == "READY"
    first = await x.start("dst")
    assert first["rollover_ticket_id"] == key and "Hot Working Set" in first["inject_text"]
    assert "select alpha.py" in first["inject_text"] and "private beta" not in first["inject_text"]
    assert (await x.start("dst"))["inject_text"] == first["inject_text"]
    assert "alpha.py" not in (await x.start("other"))["inject_text"]
    assert x.status() == "CLAIMED"
    await x.c.post("/internal/hook/stop", json=dict(cwd=x.cwd, harness="claude_code", external_session_id="dst"))
    await x.e.wait_for_background_tasks()
    assert x.status() == "DELIVERED"
    assert not (await x.start("dst"))["rollover_ticket_id"]


async def test_r25_worker_harness_track_and_concurrent_claim(env):
    x = Case(env)
    a = x.session("mother")
    x.repo.append_turn(a, "exclusive", "ok")
    await x.prepare(a, target_harness="claude_code")
    x.repo.mark_session_internal_worker(x.session("worker", "claude_code"))
    assert (await x.start("worker"))["internal_worker"]
    for p in [await x.start("wrong", "codex"), await x.start("wrong", task_track="other")]:
        assert "exclusive" not in p["inject_text"]
    assert x.status() == "READY"
    packets = await asyncio.gather(x.start("first"), x.start("second"))
    assert sum("exclusive" in p["inject_text"] for p in packets) == 1


async def test_r12_r19_timeout_user_first_and_directed_wait(env, monkeypatch):
    x = Case(env)
    a, b = x.session("A"), x.session("B")
    for msg in ["first", "second", "latest decision"]:
        x.repo.append_turn(a, msg, "z" * 9000)
    await x.prepare(a)
    x.e.config.orchestration.handoff_max_tokens = 400
    tasks = x.e._rescue_tasks
    tasks[a] = asyncio.create_task(asyncio.sleep(30))
    tasks[b] = asyncio.create_task(asyncio.sleep(30))
    seen = []

    real_wait = asyncio.wait

    async def wait(group, *args, timeout=None, **kwargs):
        if tasks[a] in group or tasks[b] in group:
            assert group == {tasks[a]}
            seen.append(timeout)
            return set(), set(group)
        return await real_wait(group, *args, timeout=timeout, **kwargs)

    monkeypatch.setattr(asyncio, "wait", wait)
    try:
        tokens = set()
        for budget in (2.9, 5.0, 12.0):
            packet = await x.start("dst", request_budget_seconds=budget)
            assert packet["tail_truncated"] and packet["estimated_tokens"] <= 400
            assert "latest decision" in packet["inject_text"]
            token = packet["recovery_token"]
            tokens.add(token)
            assert f'memcard_unfold(episode_id="active", recovery_token="{token}")' in packet["inject_text"]
            assert len(rollover.recover(x.repo, x.s, token, a)["turns"]) == 3
        assert len(tokens) == 1
        assert len(seen) == 2 and 0 < seen[0] <= 2 and seen[1] == 4.5
        assert not any(t.done() for t in tasks.values())
    finally:
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        tasks.clear()


async def test_r12_reread_after_prefix_rescue_and_stale_head(env):
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "initial", "ok")
    await x.commit(a, confirmed=["initial"], state_snapshot="HEAD v1")
    x.repo.append_turn(a, "covered", "ok")
    x.repo.append_turn(a, "uncovered decision", "ok")
    assert not rollover.tickets(x.repo, x.s)
    await x.prepare(a)

    async def rescue():
        await asyncio.sleep(.05)
        return await x.commit(a, up_to_turn_id=2, allow_head_publish=False,
                              confirmed=["landed"], constraints=["keep"], rejected=["discard"])

    task = x.e._rescue_tasks[a] = asyncio.create_task(rescue())
    packet = await x.start("dst")
    assert (await task)["status"] == "committed"
    text = packet["inject_text"]
    assert packet["stale_head_augmented"] and "Stale-HEAD" in text
    assert all(text.count(s) == 1 for s in ("landed", "keep", "discard", "uncovered decision"))
    assert "Raw T2" not in text and "Raw T3" in text and "HEAD v1" in text
    assert x.m.load_handoff_meta(x.s).head_synced_up_to_episode == "ep_001"


@pytest.mark.parametrize("tickets", [False, True])
async def test_r20_no_blind_selection(env, tickets):
    x = Case(env)
    a, b = x.session("A"), x.session("B")
    x.m.add_pinned_rule(x.s, "shared canon")
    x.repo.append_turn(a, "private", "ok")
    await x.commit(a, confirmed=["private"], state_snapshot="private head", pending_tasks=["shared task"])
    x.repo.append_turn(a, "private alpha", "ok")
    if tickets:
        await x.prepare(a)
        await x.prepare(b)
    else:
        x.repo.append_turn(b, "private beta", "ok")
    p = await x.start("dst")
    assert p["ambiguous_candidates"] and not p["rollover_ticket_id"]
    assert all(v in p["inject_text"] for v in ("task_track", "shared canon", "shared task", a + "/ep_001"))
    assert "private" not in p["inject_text"]
    assert all(t["status"] == "READY" for t in rollover.tickets(x.repo, x.s))


async def test_r27_read_capability_online_offline_scope_max_and_expiry(env, monkeypatch, tmp_path):
    x = Case(env)
    a = x.session("mother")
    x.repo.append_turn(a, "allowed", "yes")
    token = (await x.prepare(a))["recovery_token"]
    x.repo.append_turn(a, "later", "no")
    args = dict(cwd=x.cwd, episode_id="active", recovery_token=token)
    url = "/api/v1/tools/memcard_unfold"
    monkeypatch.setattr(type(x.e), "record_unfold", Mock(side_effect=AssertionError))
    result = (await x.c.post(url, json=args)).raise_for_status().json()
    assert result == await call_tool("memcard_unfold", args, memcard_home=x.m.memcard_home)
    assert result["read_only"] and result["recovery_mode"] == "active_tail"
    assert result["turns"] == [dict(turn_id=1, user_content="allowed", assistant_content="yes", source_kind="normal")]
    for extra in (dict(recovery_token=None), dict(recovery_token="rtok_unknown"), dict(recovery_token="lease"),
                  dict(session_id="other"), dict(task_track="side"), dict(cwd=str(tmp_path))):
        assert (await x.c.post(url, json=args | extra)).status_code == 422
    server = create_mcp_server(enable_mcp_app=True, memcard_home=str(x.m.memcard_home))
    with pytest.raises(ValueError, match="cannot authorize writes"):
        await server.call_tool("memcard_commit_card", dict(cwd=x.cwd, topic="bad", recovery_token=token))
    for bad in (dict(recovery_token=token), dict(lease=token), dict(lease="expired"), dict(session_id=token)):
        r = await x.c.post("/api/v1/tools/memcard_commit_card", json=dict(cwd=x.cwd, topic="bad") | bad)
        assert r.status_code == 422
    assert (await x.c.post("/api/v1/tools/memcard_pin", json=args | dict(action="add", text="bad"))).status_code == 422
    await x.commit(a, up_to_turn_id=1)
    assert not (await x.c.post(url, json=args)).json()["turns"]
    with x.repo._connect() as db:
        db.execute("UPDATE recovery_tokens SET expires_at='2000'")
    assert (await x.c.post(url, json=args)).status_code == 422
    with pytest.raises(ValueError):
        await call_tool("memcard_unfold", args, memcard_home=x.m.memcard_home)


async def test_r27_rollback_cannot_reuse_capability_for_replacement_turn(env):
    x = Case(env)
    a = x.session("mother")
    x.repo.append_turn(a, "original", "ok")
    token = (await x.prepare(a))["recovery_token"]
    x.repo.rollback_active_turns(a, 0)
    x.repo.append_turn(a, "replacement", "ok")
    with pytest.raises(ValueError):
        rollover.recover(x.repo, x.s, token, a)


async def test_compact_only_recovers_current_session(env):
    x = Case(env)
    a, b = x.session("A"), x.session("B")
    x.repo.append_turn(a, "other-window", "ok")
    for i in range(3):
        x.repo.append_turn(b, f"local-{i}", "ok")
    await x.prepare(a)
    p = await x.start("B", "codex", source="compact")
    assert x.status() == "READY" and "other-window" not in p["inject_text"]
    assert "local-2" in p["inject_text"] and p["tail_truncated"]
    assert rollover.recover(x.repo, x.s, p["recovery_token"], b)["session_id"] == b


async def test_cancel_during_rendezvous_blocks_private_tail(env):
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "must not be sent", "ok")
    key = (await x.prepare(a))["ticket"]["ticket_id"]

    async def cancel():
        while x.status() == "READY":
            await asyncio.sleep(.01)
        assert rollover.cancel(x.repo, x.s, key)

    task = x.e._rescue_tasks[a] = asyncio.create_task(asyncio.wait_for(cancel(), 2))
    packet = await x.start("dst")
    await task
    assert x.status() == "CANCELLED" and not packet["rollover_ticket_id"]
    assert "must not be sent" not in packet["inject_text"]


async def test_ui_wire_versions_expiry_and_cascade(env):
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "active", "ok")

    async def overview():
        return (await x.c.get(x.base + "/overview")).raise_for_status().json()

    before = await overview()
    assert before["rollover_tickets"] == []
    assert (await x.c.post(x.url + "/prepare", json={"mother_sid": a},
                           headers={"X-MemCard-Token": "bad"})).status_code == 403
    assert (await x.c.post(x.url + "/prepare", json={"mother_sid": "absent"})).status_code == 422
    prepared = await x.prepare(a)
    after = await overview()
    assert after["state_version"] != before["state_version"]
    assert after["rollover_tickets"] == prepared["tickets"]
    listing = await dispatch_app_api("GET", x.url + "/tickets", memcard_home=x.m.memcard_home)
    assert listing["tickets"] == prepared["tickets"]
    assert (await x.c.get(x.url + "/tickets?branch=default", headers={"X-MemCard-Task-Track":"side"})).status_code == 404
    await x.start("dst")
    assert (await overview())["state_version"] != after["state_version"]
    r = await x.c.delete(x.url + "/tickets/" + prepared["ticket"]["ticket_id"])
    assert r.json()["cancelled"] and not r.json()["tickets"] and x.status() == "CANCELLED"
    await x.prepare(a)
    with x.repo._connect() as db:
        db.execute("UPDATE rollover_tickets SET expires_at='2000'")
    assert not (await overview())["rollover_tickets"]
    with x.repo._connect() as db:
        assert db.execute("SELECT count(*) FROM rollover_tickets WHERE status='EXPIRED'").fetchone()[0] == 1
    assert (await x.c.delete(x.base)).raise_for_status().json()["deleted"]
    with x.repo._connect() as db:
        for table in ("rollover_tickets", "recovery_tokens"):
            assert not db.execute(f"SELECT * FROM {table}").fetchall()


async def test_hot_working_set_real_git_and_redaction(env):
    root = Path(env[-1]["cwd"])

    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    git("init")
    (root / "tracked.py").write_text("0")
    git("add", "tracked.py")
    git("-c", "user.email=test@example.org", "-c", "user.name=Test", "commit", "-m", "init")
    (root / "tracked.py").write_text("1")
    (root / "staged.py").touch()
    git("add", "staged.py")
    (root / "untracked.py").touch()
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "open app.py", "Error: parse()\nError: API_KEY=never-print")
    hot = (await x.prepare(a))["ticket"]["hot_working_set"]
    assert set(hot["changed_files"]) == {"tracked.py", "staged.py", "untracked.py"}
    assert hot["head_commit_sha"] and "app.py" in hot["recent_files"]
    assert hot["recent_errors"] == ["Error: parse()"] and "never-print" not in str(hot)


async def test_d2_existing_antigravity_only_bound_ticket(env):
    x = Case(env)
    x.m.add_pinned_rule(x.s, "test")
    old = (await x.start("old", "antigravity"))["session_id"]
    a = x.session("A")
    x.repo.append_turn(a, "handover", "ok")
    await x.prepare(a, target_harness="antigravity", target_sid=old)
    assert "handover" in (await x.start("old", "antigravity"))["inject_text"]
    assert "handover" in (await x.start("old", "antigravity"))["inject_text"]


def test_compact_canon_overflow_keeps_recovery():
    packet = render_handoff_context(project_slug="p", git_branch="b", current_harness="codex",
        source="compact", pinned_canon="x" * 10000, recovery_token="rtok_123", max_tokens=400,
        raw_tail_fallback_turns=[Turn(session_id="a", turn_id=1, user_content="tail", assistant_content="ok")])
    assert packet.estimated_tokens <= 400 and packet.tail_truncated
    assert "truncated" in packet.inject_text and "rtok_123" in packet.inject_text


def test_r19_hook_discovery_budget(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / "daemon.json").write_text(json.dumps(dict(port=1234, pid=123, token="fake")))
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"conversationId":"test"}'))
    request = Mock()
    request.open.side_effect = [io.BytesIO(b'{"pid":123}'), io.BytesIO(b'{}')]
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: request)
    monkeypatch.setattr(time, "monotonic", Mock(side_effect=[1., 5.]))
    hook_entry.run_hook_cli(["antigravity", "pre-invocation"])
    call = request.open.call_args
    assert call.kwargs["timeout"] == json.loads(call.args[0].data)["request_budget_seconds"] == 5.


def test_legacy_upgrade_twice(tmp_path):
    path = tmp_path / "legacy.db"
    repo = SQLiteRepository(path)
    with repo._connect() as db:
        db.execute("DROP TABLE rollover_tickets")
        db.execute("DROP TABLE recovery_tokens")
    repo.close()
    for _ in range(2):
        repo = SQLiteRepository(path)
        with repo._connect() as db:
            assert db.execute("PRAGMA index_list(rollover_tickets)").fetchall()
            assert db.execute("PRAGMA table_info(recovery_tokens)").fetchall()
        repo.close()


async def test_m2_six_gates_and_schema(tmp_path, monkeypatch):
    await m1.test_m1_locked_compatibility_gates_and_build_id(tmp_path, monkeypatch)
    tools = await create_mcp_server(enable_mcp_app=False).list_tools()
    schema = next(t.inputSchema for t in tools if t.name == "memcard_unfold")
    assert "recovery_token" in schema["properties"] and schema["required"] == ["episode_id"]
    assert "lease" in schema["properties"] and "lease" not in schema["required"] and __version__ == "0.4.1"
    src = Path(__file__).parents[1] / "src" / "episodic_ctx"
    assert "storage/rollover.py" in (src / "daemon/lifecycle.py").read_text("utf8")
    assert (src / "ui/panel.html").read_text("utf8").count("window.setInterval(pollOverview,5000)") == 1


async def test_hot_working_set_preserves_real_paths_and_identifiers_while_redacting_secrets(env):
    root = Path(env[-1]["cwd"])

    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    git("init")
    nested = root / "src" / "episodic_ctx" / "storage" / "rollover.py"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text("v1")
    git("add", "src/episodic_ctx/storage/rollover.py")
    git("-c", "user.email=test@example.org", "-c", "user.name=Test", "commit", "-m", "init")
    nested.write_text("v2")
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_v03_stage25_bootstrap_handoff_and_undo.py").write_text("# test")
    (root / ".env.local").write_text("SECRET=1")
    (root / "server.key").write_text("private")

    x = Case(env)
    x.m.save_branch_state(
        x.s,
        head_text="Completed v0.4.0 M2 recovery_token and handoff_auto_inject_existing_window",
        tasks=["Verify src/episodic_ctx/storage/rollover.py for mc_dcf33d31869512ac5a77a0d20e4c1f11"],
    )
    a = x.session("A")
    x.repo.append_turn(
        a,
        "Check src/episodic_ctx/daemon/routes_hooks.py and D:/SampleRepo/src/episodic_ctx/v04",
        "\n".join([
            "Error: in src/episodic_ctx/builder/handoff_renderer.py parse()",
            "Error: Authorization: Bearer superSecretBearer123456",
            "Error: rtok_0123456789abcdef0123456789abcdef leaked",
            "Error: rawhex " + ("ab" * 32),
            "Error: b64 AbCdEfGhIjKlMnOpQrStUvWxYz0123456789+/==",
        ]),
    )
    hot = (await x.prepare(a))["ticket"]["hot_working_set"]
    assert "src/episodic_ctx/storage/rollover.py" in hot["changed_files"]
    assert "tests/test_v03_stage25_bootstrap_handoff_and_undo.py" in hot["changed_files"]
    assert ".env.local" not in hot["changed_files"] and "server.key" not in hot["changed_files"]
    assert "recovery_token" in hot["goal"] and "handoff_auto_inject_existing_window" in hot["goal"]
    assert "src/episodic_ctx/storage/rollover.py" in hot["next_step"]
    assert "src/episodic_ctx/daemon/routes_hooks.py" in hot["recent_files"]
    assert hot["recent_errors"] == ["Error: in src/episodic_ctx/builder/handoff_renderer.py parse()"]
    text = str(hot)
    for secret in ("superSecretBearer", "rtok_0123456789", "ab" * 32, "AbCdEfGhIjKl"):
        assert secret not in text


async def test_stale_abandoned_one_turn_chats_do_not_trigger_ambiguous_mode(env):
    x = Case(env)
    x.m.add_pinned_rule(x.s, "shared canon")
    done_sid = x.session("done")
    x.repo.append_turn(done_sid, "milestone", "ok")
    await x.commit(done_sid, confirmed=["real milestone"], rejected=["bad idea"],
                   state_snapshot="CURRENT_HEAD_STATE", pending_tasks=["real task"])
    old1, old2 = x.session("old1", "antigravity"), x.session("old2", "codex")
    x.repo.append_turn(old1, "quick question 3 days ago", "short answer")
    x.repo.append_turn(old2, "another quick question", "short answer")
    three_days_ago = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
    with x.repo._connect() as db:
        db.execute("UPDATE turns SET created_at=? WHERE session_id IN (?,?)", (three_days_ago, old1, old2))
    packet = await x.start("fresh_today", "antigravity")
    assert not packet["ambiguous_candidates"]
    assert all(marker in packet["inject_text"] for marker in ("CURRENT_HEAD_STATE", "real milestone", "bad idea", "real task"))


def test_long_cjk_tail_never_starves_head_tasks_or_hot_working_set():
    zh_reply = "这是很长的中文工程分析与代码改动总结。" * 100
    t1 = Turn(session_id="mc_a", turn_id=1, user_content="第一轮决定：保持严格8工具", assistant_content=zh_reply)
    t2 = Turn(session_id="mc_a", turn_id=2, user_content="最新改口：按方案B修复正则", assistant_content=zh_reply)
    pkt = render_handoff_context(
        project_slug="demo", git_branch="main", current_harness="antigravity",
        previous_harness="codex", pinned_canon="- Rule 1: keep 8 MCP tools",
        branch_head_state="HEAD_MARKER: M2 fixes in progress",
        open_tasks=[PendingTask(id="t1", text="TASK_MARKER: Verify M2", priority="P0")],
        rollover_ticket={"ticket_id": "rtk_1", "mother_sid": "mc_a"},
        hot_working_set={"goal": "GOAL_MARKER", "changed_files": ["src/episodic_ctx/storage/rollover.py"]},
        raw_tail_fallback_turns=[t1, t2],
        recovery_token="rtok_abc123",
        max_tokens=2200,
    )
    assert pkt.estimated_tokens <= 2200 and pkt.tail_truncated
    assert all(m in pkt.inject_text for m in (
        "最新改口：按方案B修复正则", "第一轮决定：保持严格8工具",
        "HEAD_MARKER", "TASK_MARKER", "Hot Working Set", "rtok_abc123",
    ))


async def test_legacy_v03_empty_head_cursor_and_bounded_stale_head(env):
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "old work", "ok")
    await x.commit(a, confirmed=["old fact"], state_snapshot="v0.3 HEAD")
    # Simulate a migrated v0.3 branch_handoffs row lacking head_synced_* cursors.
    with x.repo._connect() as db:
        db.execute("UPDATE branch_handoffs SET head_synced_up_to_episode='', head_synced_session_id=''")
    pkt_legacy = await x.start("new_after_upgrade", "antigravity")
    assert not pkt_legacy["stale_head_augmented"] and "v0.3 HEAD" in pkt_legacy["inject_text"]

    # Many huge stale cards must never starve Previous HEAD or Open Tasks.
    huge_cards = [
        EpisodeCard(
            episode_id=f"ep_{i:03d}", session_id="mc_async", turn_range=(i, i),
            topic=f"Async card {i}", confirmed=["中文详细结论说明" * 60],
            raw_pointer=f"archive/ep_{i:03d}_raw.jsonl",
            token_estimate=400, consolidator_model="antigravity-native",
        )
        for i in range(1, 10)
    ]
    pkt_bounded = render_handoff_context(
        project_slug="demo", git_branch="main", current_harness="antigravity",
        branch_head_state="PREV_HEAD_SURVIVES",
        open_tasks=[PendingTask(id="t1", text="P0_TASK_SURVIVES", priority="P0")],
        hot_cards=huge_cards[-5:], stale_head_cards=huge_cards, max_tokens=2200,
    )
    assert pkt_bounded.stale_head_augmented and pkt_bounded.estimated_tokens <= 2200
    assert "PREV_HEAD_SURVIVES" in pkt_bounded.inject_text and "P0_TASK_SURVIVES" in pkt_bounded.inject_text


async def test_bound_existing_antigravity_ticket_not_blocked_by_unbound_ticket(env):
    x = Case(env)
    x.m.add_pinned_rule(x.s, "rule")
    old_ag = (await x.start("old_ag", "antigravity"))["session_id"]
    m1, m2 = x.session("m1"), x.session("m2")
    x.repo.append_turn(m1, "for-new-window", "ok")
    x.repo.append_turn(m2, "for-old-ag-specifically", "ok")
    await x.prepare(m1, target_harness="any")
    await x.prepare(m2, target_harness="antigravity", target_sid=old_ag)
    res = await x.start("old_ag", "antigravity")
    assert "for-old-ag-specifically" in res["inject_text"]
    assert "for-new-window" not in res["inject_text"] and not res["ambiguous_candidates"]
