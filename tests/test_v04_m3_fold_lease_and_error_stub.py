"""Isolated M3 acceptance tests, sharing the real ASGI and offline fixtures."""
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from episodic_ctx.consolidator.error_stub import (
    REJECTION_RULE,
    detect_tool_error_signal,
    error_summary,
    tool_events,
)
from episodic_ctx.consolidator.prompts import CONSOLIDATOR_SYSTEM_PROMPT, _format_turns_transcript
from episodic_ctx.consolidator.validator import anchor_sample
from episodic_ctx.mcp_server.app_bridge import commit_native_card
from episodic_ctx.mcp_server.server import call_tool, create_mcp_server
from episodic_ctx.models import Turn
from episodic_ctx.storage.fold_lease import active_id, claim_lease, fail_lease, issue_lease, retry_state
from episodic_ctx.storage.sqlite_repo import SQLiteRepository
from test_v04_m2_rollover import Case, env, isolated
import test_v04_m2_rollover as m2

UNFOLD = "/api/v1/tools/memcard_unfold"
COMMIT = "/api/v1/tools/memcard_commit_card"


def seed(x, name="mother", host="codex"):
    sid = x.session(name, host)
    for i in range(3):
        x.repo.append_turn(sid, f"raw-{i}", "ok")
    return sid


def status(x, key):
    with x.repo._connect() as db:
        return db.execute("SELECT status FROM fold_leases WHERE lease_id=?", (key,)).fetchone()[0]


async def test_r06_r07_restart_archive_only_and_replay(env, isolated):
    x = Case(env)
    sid = seed(x)
    await x.commit(seed(x, "owner"), state_snapshot="keep", pending_tasks=["keep task"])
    before = x.m.load_branch_state(x.s), x.m.load_handoff_meta(x.s)
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    args = dict(cwd=x.cwd, lease=key, episode_id="active")
    view = (await x.c.post(UNFOLD, json=args)).raise_for_status().json()
    x.repo.append_turn(sid, "later", "ok")
    x.repo.close()
    home = x.m.memcard_home
    assert view == await call_tool("memcard_unfold", args, memcard_home=home)
    payload = dict(cwd=x.cwd, topic="saved", confirmed=["one"], lease=key,
                   state_snapshot="bad", pending_tasks=["bad"], replace_tasks=True)
    first = await commit_native_card(payload, memcard_home=home)
    assert first["card"]["episode_id"] == "ep_001" and not first["head_published"]
    assert before == (x.m.load_branch_state(x.s), x.m.load_handoff_meta(x.s))
    assert [t.user_content for t in x.repo.get_active_turns(sid)] == ["later"]
    expected = first | dict(idempotent_replay=True)
    assert (await x.c.post(COMMIT, json=payload)).json() == expected
    assert await commit_native_card(payload, memcard_home=home) == expected
    changed = payload | dict(entities=["changed"])
    assert (await x.c.post(COMMIT, json=changed)).status_code == 422
    with pytest.raises(ValueError, match="different content"):
        await commit_native_card(changed, memcard_home=home)
    assert x.repo.get_session(sid).episode_count == 1
    assert len(x.repo.list_audit_events(sid, event_type="lease_committed")) == 1
    assert status(x, key) == "COMMITTED"
    assert (await x.c.post(UNFOLD, json=args)).status_code == 422


async def test_r07_capacity_expiry_and_delete(env, isolated):
    x = Case(env)
    a, b, c = [seed(x, name) for name in "abc"]
    key = issue_lease(x.m, x.s, a)["lease_id"]
    assert issue_lease(x.m, x.s, a)["reason"] == "mother_busy"
    claim_lease(x.repo, x.s, key, worker_sid="worker")
    with pytest.raises(ValueError):
        claim_lease(x.repo, x.s, key, worker_sid="intruder")
    second = issue_lease(x.m, x.s, b)["lease_id"]
    assert issue_lease(x.m, x.s, c)["reason"] == "global_limit"
    with x.repo._connect() as db:
        db.execute("UPDATE fold_leases SET expires_at=? WHERE lease_id=?",
                   (datetime.now(timezone.utc).isoformat(), key))
    x.repo.close()
    restarted = SQLiteRepository(x.repo.db_path)
    restarted.close()
    assert status(x, key) == "EXPIRED"
    assert status(x, second) == "ISSUED"
    assert issue_lease(x.m, x.s, c)["status"] == "ISSUED"
    assert (await x.c.post(COMMIT, json=dict(cwd=x.cwd, topic="bad", lease=key))).status_code == 422
    x.repo.delete_project(x.s.project_id)
    with x.repo._connect() as db:
        assert not db.execute("SELECT * FROM fold_leases").fetchall()


@pytest.mark.parametrize("route", ["manual", "fold", "pre-compact"])
async def test_r04_preempt(env, isolated, route):
    x = Case(env)
    sid = seed(x)
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    if route == "manual":
        claim_lease(x.repo, x.s, key)
        await x.commit(sid)
    elif route == "fold":
        (await x.c.post("/api/v1/tools/memcard_fold", json=dict(cwd=x.cwd, session_id=sid))).raise_for_status()
    else:
        r = await x.c.post("/internal/hook/pre-compact", json=dict(
            cwd=x.cwd, harness="codex", external_session_id="mother"))
        assert r.raise_for_status().json()["rescued"]
    assert status(x, key) == "SUPERSEDED"
    with pytest.raises(ValueError, match="SUPERSEDED"):
        await x.commit(sid, lease=key)
    assert x.repo.get_session(sid).episode_count == 1


async def test_r17_credentials_and_safe_prefix(env, isolated, tmp_path):
    x = Case(env)
    sid = x.session("mother")
    x.repo.append_turn(sid, "first", "closed")
    x.repo.append_turn(sid, "unsafe", "pending", raw_messages=[
        dict(role="assistant", tool_calls=[dict(id="1", function=dict(name="run"))])])
    x.repo.append_turn(sid, "later", "ok")
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    args = dict(cwd=x.cwd, lease=key)
    token = (await x.prepare(sid))["recovery_token"]
    for bad in (dict(session_id="wrong"), dict(task_track="other"), dict(cwd=str(tmp_path)),
                dict(lease=token), dict(recovery_token=token), dict(lease="fls_missing")):
        for url, fields in [(COMMIT, dict(topic="bad")), (UNFOLD, dict(episode_id="active"))]:
            assert (await x.c.post(url, json=args | fields | bad)).status_code == 422
    assert (await x.c.post(COMMIT, json=args | dict(topic="bad", scope="global"))).status_code == 422
    assert (await x.c.post(UNFOLD, json=args | dict(episode_id="ep_001"))).status_code == 422
    for name in ("fold", "refold", "pin", "tasks"):
        r = await x.c.post("/api/v1/tools/memcard_" + name, json=args | dict(action="add"))
        assert r.status_code == 422
    assert status(x, key) == "ISSUED"
    assert claim_lease(x.repo, x.s, key)["archive_turn_ids"] == [1]
    assert (await x.commit(sid, lease=key, confirmed=["first closed"]))["card"]["turn_range"] == [1, 1]
    assert issue_lease(x.m, x.s, sid)["reason"] == "no_safe_prefix"
    assert len(x.repo.list_sessions()) == 1


@pytest.mark.parametrize("change", ["read", "write", "rollback"])
async def test_stale_snapshot(env, isolated, change):
    x = Case(env)
    sid = seed(x)
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    if change == "rollback":
        x.repo.rollback_active_turns(sid, 0)
        with pytest.raises(ValueError, match="history"):
            await x.commit(sid, lease=key)
    else:
        with x.repo._connect() as db:
            db.execute("UPDATE turns SET assistant_content='changed' WHERE session_id=?", (sid,))
        if change == "read":
            with pytest.raises(ValueError, match="stale_snapshot"):
                claim_lease(x.repo, x.s, key)
        else:
            assert (await x.commit(sid, lease=key))["status"] == "stale_snapshot"
    assert status(x, key) == "SUPERSEDED"
    assert x.repo.get_session(sid).episode_count == 0


async def test_r29_error_blob_and_prompt(env, isolated, monkeypatch):
    x = Case(env)
    sid = x.session("mother")
    monkeypatch.setattr(type(x.e), "record_unfold", Mock(side_effect=AssertionError))
    ok = "file\n" * 900
    bad = ok + "Traceback (most recent call last):\nValueError: plan A 不支持\nHTTP 500\n" + ok
    msgs = [dict(role="tool", content=ok, tool_call_id=str(i)) for i in range(14)]
    msgs.append(dict(role="tool", content=bad, tool_call_id="error", original=dict(exit_code=2)))
    x.repo.append_turn(sid, "try A", "choose B", raw_messages=msgs)
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    args = dict(cwd=x.cwd, lease=key, episode_id="active")
    view = (await x.c.post(UNFOLD, json=args)).raise_for_status().json()
    assert view == await call_tool("memcard_unfold", args, memcard_home=x.m.memcard_home)
    events = view["turns"][0]["tool_events"]
    assert len(events[0]["content"]) < 250 and not events[0]["is_error"]
    assert "plan A 不支持" in events[-1]["content"] and events[-1]["is_error"]
    for event, original in [(events[0], ok), (events[-1], bad)]:
        blob = (await x.c.post(UNFOLD, json=dict(cwd=x.cwd, episode_id=event["blob_id"]))).json()
        assert blob["blob"]["content"] == original
    turns = x.repo.get_active_turns(sid)
    assert view["anchor_samples"] == [anchor_sample(turns[0])]
    assert "plan A 不支持" in _format_turns_transcript(turns, max_turn_io_chars=200)
    assert REJECTION_RULE in view["instructions"] and REJECTION_RULE in CONSOLIDATOR_SYSTEM_PROMPT


@pytest.mark.parametrize("signal", [dict(exit_code=2), dict(status_code=503), dict(returncode=-1),
    dict(error="bad"), dict(is_error=True), "Command exited with code 12", "exit code: 2",
    "PermissionError", "FAILED", "Access is denied", "status 404", "异常"])
def test_r29_signals(signal, isolated):
    assert detect_tool_error_signal(dict(original=dict(content=[signal])))
    assert not detect_tool_error_signal(dict(exit_code=0, status_code=200, content="success"))


@pytest.mark.parametrize("timeout", [True, False])
async def test_ticket_wait(env, isolated, timeout):
    x = Case(env)
    sid = seed(x)
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    claim_lease(x.repo, x.s, key)
    x.repo.append_turn(sid, "latest", "ok")
    assert (await x.prepare(sid))["ticket"]["active_lease_id"] == key
    if timeout:
        packet = await x.start("target", request_budget_seconds=2.9)
        assert "Raw T3" in packet["inject_text"] and "Raw T4" in packet["inject_text"]
        response = await x.c.post(UNFOLD, json=dict(
            cwd=x.cwd, episode_id="active", recovery_token=packet["recovery_token"]))
        assert [t["turn_id"] for t in response.raise_for_status().json()["turns"]] == [1, 2, 3, 4]
    else:
        async def finish():
            await asyncio.sleep(.08)
            await x.commit(sid, lease=key, confirmed=["folded cleanly"])
        task = asyncio.create_task(finish())
        packet = await x.start("target")
        await task
        assert all(f"Raw T{i}" not in packet["inject_text"] for i in (1, 2, 3))
        assert "Raw T4" in packet["inject_text"]


async def test_r08_retry_nudge(env, isolated, monkeypatch):
    x = Case(env)
    x.m.add_pinned_rule(x.s, "canon")
    x.e.config.orchestration.rhythm_enabled = True
    x.e._auto_backend = True
    x.e._custom_backend = False
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend", Mock(side_effect=ValueError("offline")))

    async def pre():
        r = await x.c.post("/internal/hook/pre-invocation", json=dict(
            cwd=x.cwd, harness="antigravity", external_session_id="ag"))
        return r.raise_for_status().json()["inject_text"]

    await pre()
    sid = seed(x, "ag", "antigravity")
    x.repo.append_turn(sid, "four", "yes")
    x.e.rhythm_estimator.lock("engineering", t_hat=4., k_hat=4000.)
    assert "FOLD REQUIRED" in await pre()
    for i in range(3):
        key = issue_lease(x.m, x.s, sid, ttl_seconds=0 if i == 0 else 300)["lease_id"]
        if i:
            fail_lease(x.repo, x.s, key, "crash")
        assert await pre() == ""
        assert issue_lease(x.m, x.s, sid)["reason"] == ("backoff" if i < 2 else "retry_limit")
        with x.repo._connect() as db:
            db.execute("UPDATE fold_leases SET completed_at=? WHERE lease_id=?",
                       ((datetime.now(timezone.utc) - timedelta(seconds=61 * 2**i)).isoformat(), key))
        if i < 2:
            assert "FOLD REQUIRED" in await pre()
        assert await pre() == ""
    assert issue_lease(x.m, x.s, sid)["reason"] == "retry_limit"
    await commit_native_card(dict(cwd=x.cwd, topic="progress", session_id=sid), memcard_home=x.m.memcard_home)
    x.repo.append_turn(sid, "next", "yes")
    assert issue_lease(x.m, x.s, sid)["status"] == "ISSUED"


async def test_m3_gates_and_upgrade(tmp_path, monkeypatch, isolated):
    path = tmp_path / "legacy.db"
    repo = SQLiteRepository(path)
    with repo._connect() as db:
        db.execute("DROP TABLE fold_leases")
    repo.close()
    for _ in range(2):
        repo = SQLiteRepository(path)
        with repo._connect() as db:
            assert len(db.execute("PRAGMA index_list(fold_leases)").fetchall()) >= 3
        repo.close()
    await m2.test_m2_six_gates_and_schema(tmp_path, monkeypatch)
    tools = await create_mcp_server(enable_mcp_app=True).list_tools()
    schema = next(t.inputSchema for t in tools if t.name == "memcard_commit_card")
    assert "lease" in schema["properties"] and "lease" not in schema.get("required", [])
    lifecycle = Path(__file__).parents[1] / "src/episodic_ctx/daemon/lifecycle.py"
    for name in ("storage/fold_lease.py", "consolidator/error_stub.py"):
        assert name in lifecycle.read_text("utf8")


async def test_r06_atomic_failure_and_racing_replays(env, isolated, monkeypatch):
    x = Case(env)
    sid = seed(x)
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    record = x.repo.record_audit_event

    def interrupt(session, event, payload):
        if event == "lease_committed":
            raise RuntimeError("injected failure")
        record(session, event, payload)

    with monkeypatch.context() as patch:
        patch.setattr(x.repo, "record_audit_event", interrupt)
        with pytest.raises(RuntimeError, match="injected failure"):
            await x.commit(sid, lease=key, confirmed=["atomic check"])
    assert status(x, key) == "ISSUED"
    assert len(x.repo.get_active_turns(sid)) == 3
    assert x.m.get_session_ledger(x.s).load_card(sid, "ep_001") is None

    def submit():
        return asyncio.run(commit_native_card(
            dict(cwd=x.cwd, topic="race", confirmed=["race ok"], lease=key), memcard_home=x.m.memcard_home))

    results = await asyncio.gather(asyncio.to_thread(submit), asyncio.to_thread(submit))
    assert sum(bool(r.get("idempotent_replay")) for r in results) == 1
    assert all(r["card"]["episode_id"] == "ep_001" for r in results)
    assert x.repo.get_session(sid).episode_count == 1


async def test_audit_lease_commit_no_rhythm_pollution_and_no_tail_hijack(env, isolated, monkeypatch):
    x = Case(env)
    x.e.config.orchestration.rhythm_enabled = True
    sid = seed(x, "mother", "codex")
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    before = x.e.rhythm_estimator.get_baseline("engineering").sample_count
    await x.commit(sid, lease=key, confirmed=["lease ok"])
    assert x.e.rhythm_estimator.get_baseline("engineering").sample_count == before
    assert not x.repo.list_audit_events(sid, event_type="native_commit")
    t4 = x.repo.append_turn(
        sid,
        "mother turn 4",
        "manual commit rejected",
        raw_messages=[
            dict(role="assistant", tool_calls=[dict(id="tc4", function=dict(name="memcard_commit_card", arguments="{}"))])
        ],
    )
    assert not x.m.get_session_ledger(x.s).attach_native_tail(t4)
    assert [t.turn_id for t in x.repo.get_active_turns(sid)] == [4]

    # Retry nudge fallback must use non-natural trigger_kind (not manual_fold) so R16 stays intact.
    x.m.add_pinned_rule(x.s, "canon")
    x.e._auto_backend = True
    x.e._custom_backend = False
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend", Mock(side_effect=ValueError("offline")))
    ag_sid = seed(x, "ag-retry", "antigravity")
    x.e.rhythm_estimator.lock("engineering", t_hat=10.0, k_hat=20000.0)
    await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness="antigravity", external_session_id="ag-retry"))
    lk = issue_lease(x.m, x.s, ag_sid, ttl_seconds=0)["lease_id"]
    with x.repo._connect() as db:
        db.execute(
            "UPDATE fold_leases SET status='EXPIRED', completed_at=? WHERE lease_id=?",
            ((datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat(), lk),
        )
    r = await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness="antigravity", external_session_id="ag-retry"))
    assert "FOLD REQUIRED" in r.raise_for_status().json()["inject_text"]
    nudges = x.repo.list_audit_events(ag_sid, event_type="native_nudge", limit=1)
    assert nudges and nudges[0]["payload"]["trigger_kind"] == "lease_retry"


async def test_audit_rollback_supersedes_zombie_lease_immediately(env, isolated):
    x = Case(env)
    sid = seed(x)
    key = issue_lease(x.m, x.s, sid)["lease_id"]
    assert active_id(x.repo, sid) == key
    x.repo.rollback_active_turns(sid, 0)
    assert status(x, key) == "SUPERSEDED"
    assert active_id(x.repo, sid) == ""
    x.repo.append_turn(sid, "replacement", "ok")
    assert (await x.prepare(sid))["ticket"]["active_lease_id"] == ""
    reissued = issue_lease(x.m, x.s, sid)
    assert reissued["status"] == "ISSUED" and reissued["lease_id"] != key
    with pytest.raises(ValueError, match="SUPERSEDED.*history"):
        await x.commit(sid, lease=key)


async def test_audit_retry_state_normalizes_non_utc_and_naive_datetimes(env, isolated):
    x = Case(env)
    sid = seed(x)
    now_utc = datetime.now(timezone.utc)
    key = issue_lease(x.m, x.s, sid, ttl_seconds=300, now=now_utc)["lease_id"]
    now_plus8 = now_utc.astimezone(timezone(timedelta(hours=8)))
    now_naive = now_utc.replace(tzinfo=None)
    meta = x.repo.get_session(sid)
    with x.repo.fold_transaction(), x.repo._connect() as db:
        assert retry_state(db, meta, now_plus8) == ("mother_busy", "")
        assert retry_state(db, meta, now_naive) == ("mother_busy", "")
    assert status(x, key) == "ISSUED"


async def test_audit_r29_zero_fail_tail_preservation_blob_and_chronology(env, isolated):
    x = Case(env)
    sid = x.session("mother")
    assert not detect_tool_error_signal(dict(exit_code=0, content="649 passed, 0 failed in 12s"))
    assert not detect_tool_error_signal(dict(exit_code=0, content="649/649 通过，0 失败，0 跳过"))
    assert detect_tool_error_signal(dict(exit_code=0, content="639 passed, 10 失败"))
    assert detect_tool_error_signal(dict(exit_code=0, content="2 failed, 0 skipped"))

    fatal_msg = dict(role="tool", original=dict(exit_code=1), content="step 1\nstep 2\nfatal: cannot lock ref HEAD\n\n")
    assert "fatal: cannot lock ref HEAD" in error_summary(fatal_msg)

    long_err_only = dict(
        role="tool",
        tool_call_id="e1",
        content="",
        original=dict(name="run_cmd", exit_code=1, error="E" * 900),
    )
    turn_err = Turn(session_id=sid, turn_id=1, user_content="u", assistant_content="a", raw_messages=[long_err_only])
    evs = tool_events(turn_err, x.m.get_session_ledger(x.s))
    assert len(evs) == 1 and evs[0]["tool"] == "run_cmd" and evs[0]["is_error"] and evs[0]["blob_id"].startswith("blob_")

    t_ord = Turn(
        session_id=sid,
        turn_id=2,
        user_content="try A then B",
        assistant_content="picked B",
        raw_messages=[
            dict(role="assistant", tool_calls=[dict(id="c1", function=dict(name="plan_a", arguments='{"x":1}'))]),
            dict(role="tool", tool_call_id="c1", content="ValueError: plan A broken"),
            dict(role="assistant", tool_calls=[dict(id="c2", function=dict(name="plan_b", arguments='{"x":2}'))]),
            dict(role="tool", tool_call_id="c2", content="ok"),
        ],
    )
    tr = _format_turns_transcript([t_ord])
    assert tr.find("[Tool plan_a]") < tr.find("[Result c1]") < tr.find("[Tool plan_b]") < tr.find("[Result c2]")
    tight = _format_turns_transcript([t_ord], max_turn_io_chars=80)
    assert "ValueError: plan A broken" in tight
