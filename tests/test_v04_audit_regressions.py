"""Regression coverage for the seven release-audit findings."""
import asyncio

import pytest

from episodic_ctx.daemon import routes_hooks
from episodic_ctx.daemon.lifecycle import MCP_BUILD_HEADER, PROCESS_BUILD_ID
from episodic_ctx.mcp_server.server import observed_build
from episodic_ctx.storage import rollover
from test_v04_m2_rollover import Case, env, isolated


@pytest.mark.parametrize("action", ["dismiss", "duplicate", "edited", "other_scope"])
async def test_undo_proposal_preserves_manual_content(env, isolated, action):
    x = Case(env)
    hub = x.m.global_hub
    event, = hub.observe_turn_for_global_promotion(
        project_id=x.s.project_id, project_profile="engineering",
        user_content="以后所有项目都先给三行结论再展开细节。")
    manual = "## creative\n- " + event.rule_text
    if action == "duplicate":
        manual = "## all\n- " + event.rule_text
        x.m.save_global_canon(manual)
    if action != "dismiss":
        hub.acknowledge_auto_event(event.id)
        hub.acknowledge_auto_event(event.id)
    if action == "other_scope":
        x.m.save_global_canon(x.m.load_global_canon() + "\n" + manual)
    elif action != "duplicate":
        manual = "## all\n- " + event.rule_text + " (manual)"
        x.m.save_global_canon(manual)
    hub.undo_auto_event(event.id)
    assert manual in x.m.load_global_canon()
    assert x.m.load_global_canon().count(event.rule_text) == 1
    x.m.save_global_canon("## all\n- " + event.rule_text)
    hub.undo_auto_event(event.id)
    assert event.rule_text in x.m.load_global_canon()


@pytest.mark.parametrize("host,source", [("codex","resume"), ("claude_code","resume"),
                                         ("codex","fork"), ("claude_code","startup")])
async def test_only_clean_destination_can_claim_unbound_ticket(env, isolated, host, source):
    x = Case(env)
    a = x.session("a", "antigravity")
    x.repo.append_turn(a, "target only", "yes")
    x.repo.append_turn(x.session("old", host), "other work", "ok")
    await x.prepare(a, target_harness=host)
    assert "target only" not in (await x.start("old", host, source=source))["inject_text"]
    assert x.status() == "READY"
    assert "target only" in (await x.start("target", host))["inject_text"]


@pytest.mark.parametrize("during_wait", [True, False])
async def test_replaced_ticket_is_cancelled(env, isolated, during_wait):
    x = Case(env)
    a = x.session("source")
    x.repo.append_turn(a, "original.py", "yes")
    await x.prepare(a)

    async def replace():
        if during_wait:
            while x.status() == "READY":
                await asyncio.sleep(.01)
        x.repo.rollback_active_turns(a, 0)
        x.repo.append_turn(a, "replacement.py", "yes")

    if during_wait:
        task = x.e._rescue_tasks[a] = asyncio.create_task(asyncio.wait_for(replace(), 2))
    else:
        await replace()
    p = await x.start("target")
    if during_wait:
        await task
    assert x.status() == "CANCELLED"
    assert not p["rollover_ticket_id"] and not p["recovery_token"]
    assert "original.py" not in p["inject_text"] and "replacement.py" not in p["inject_text"]
    assert "prepare rollover" in p["inject_text"]


async def test_probe_race_checks_capacity_again(env, isolated, monkeypatch):
    x = Case(env)
    a = x.session("a")
    x.repo.append_turn(a, "ready", "ok")
    x.e.config.modes.enhanced.max_concurrent_workers = 1
    x.e.backend.delay = .15
    barrier = asyncio.Barrier(2)

    async def probe(view):
        await asyncio.wait_for(barrier.wait(), 3)
        return True

    monkeypatch.setattr(routes_hooks, "backend_ready", probe)
    await asyncio.gather(x.start("one"), x.start("two"))
    await x.e.wait_for_background_tasks()
    assert len(x.repo.list_audit_events(a, event_type="auto_relay_autofold")) == 1
    assert x.repo.get_session(a).episode_count == 1
    assert a not in x.e._rescue_tasks


async def test_both_ticket_tokens_reference_only_transferred_archive(env, isolated):
    x = Case(env)
    a = x.session("a")
    x.repo.append_turn(a, "before", "ok")
    await x.commit(a, confirmed=["before"])
    x.repo.append_turn(a, "decision" * 300, "ok")
    prepared = await x.prepare(a)
    p = await x.start("target")
    retry = await x.start("target", source="resume")
    assert retry["recovery_token"] == p["recovery_token"]
    await x.commit(a, confirmed=["decision"])
    x.repo.append_turn(a, "later", "ok")
    for token in (prepared["recovery_token"], p["recovery_token"]):
        read = rollover.recover(x.repo, x.s, token, a)
        assert read["turns"] == []
        assert read["archived_ranges"] == [dict(session_id=a, episode_id="ep_002", first_turn=2, last_turn=2)]


async def test_opt_out_uses_signing_profile_and_still_allows_same_mode(env, isolated):
    x = Case(env)
    x.e.config.handoff.accept_cross_mode_tickets = False
    x.e.config.modes.per_harness["antigravity"] = "enhanced"
    a = x.session("source", "antigravity")
    x.repo.append_turn(a, "keep this", "ok")
    await x.prepare(a)
    x.e.config.modes.per_harness["antigravity"] = "standard"
    assert "keep this" not in (await x.start("wrong", "codex"))["inject_text"]
    assert x.status() == "READY"
    x.e.config.modes.per_harness["codex"] = "enhanced"
    assert "keep this" in (await x.start("right", "codex"))["inject_text"]


async def test_prompt_sync_no_head_augmentation(env, isolated):
    x = Case(env)
    x.e.config.handoff.stale_head_policy = "prompt_sync"
    a = x.session("a")
    x.repo.append_turn(a, "before", "ok")
    await x.commit(a, state_snapshot="prior HEAD")
    x.repo.append_turn(a, "after", "ok")
    await x.commit(a, allow_head_publish=False, confirmed=["after"])
    p = await x.start("target")
    assert "sync HEAD" in p["inject_text"]
    assert not p["stale_head_augmented"]


async def test_mcp_reports_isolated_and_expire(env, isolated, tmp_path):
    x = Case(env)
    other = tmp_path / "other"
    other.mkdir()
    x.m.init_project(str(other))

    async def report(cwd, host, build):
        r = await x.c.post("/api/v1/tools/memcard_status", json=dict(cwd=cwd),
                           headers={MCP_BUILD_HEADER: build, "X-MemCard-Harness": host})
        assert r.raise_for_status().json()["mcp_build_id"] == build

    await report(x.cwd, "codex", "old")
    await report(str(other), "codex", PROCESS_BUILD_ID)
    await report(x.cwd, "antigravity", PROCESS_BUILD_ID)
    assert (await x.c.get(x.base + "/overview")).raise_for_status().json()["mcp_build_drift"]
    await report(x.cwd, "codex", PROCESS_BUILD_ID)
    assert not (await x.c.get(x.base + "/overview")).raise_for_status().json()["mcp_build_drift"]
    for key, (value, ts) in list(x.e._mcp_build_reports.items()):
        x.e._mcp_build_reports[key] = value, ts - 901
    assert not observed_build(x.e, x.s.project_id)


async def test_cold_antigravity_subagent_survives_mother_stop_grace_window(env, isolated):
    from datetime import datetime, timedelta, timezone
    from episodic_ctx.storage import fold_lease
    from test_v04_m4_pro_mode_and_canon_sync import AG, pre, pressured, switch

    x = Case(env)
    await switch(x)
    sid = await pressured(x)
    prompt_text = await pre(x)
    assert "FOLD REQUIRED" in prompt_text and "send_message" in prompt_text
    key = fold_lease.active_id(x.repo, sid)
    assert key

    # Default Stop grace window (60s) lets a cold subagent claim after 35s of schema loading.
    now = datetime.now(timezone.utc)
    fold_lease.mark_mother_stopped(x.repo, sid, now=now - timedelta(seconds=35))
    assert fold_lease.active_id(x.repo, sid) == key
    view = fold_lease.claim_lease(x.repo, x.s, key)
    assert view["lease_id"] == key

    # After claiming, a subsequent lease that stays unclaimed >60s still fast-skips cleanly.
    sid2 = x.session("ag_skip", AG)
    x.repo.append_turn(sid2, "u1", "a1")
    key2 = fold_lease.issue_lease(x.m, x.s, sid2, ttl_seconds=300, now=now - timedelta(seconds=70))["lease_id"]
    fold_lease.mark_mother_stopped(x.repo, sid2, now=now - timedelta(seconds=65))
    assert fold_lease.active_id(x.repo, sid2) == ""
    reissued = fold_lease.issue_lease(x.m, x.s, sid2, ttl_seconds=300, now=now)
    assert reissued["status"] == "ISSUED" and reissued["lease_id"] != key2


async def test_r29_readonly_file_views_skip_false_errors_and_preserve_ag_names(env, isolated):
    from episodic_ctx.consolidator.error_stub import detect_tool_error_signal, error_summary, tool_events
    from episodic_ctx.models import Turn

    x = Case(env)
    sid = x.session("ag_r29", "antigravity")
    benign_read = (
        "Created At: 2026-12-26T13:44:07-08:00\nCompleted At: 2026-12-26T13:44:07-08:00\n"
        "Showing lines 1-50 of 200\n12: except (OSError, ValueError):\n"
        "13:     log.exception('Stop ingestion failed')\n14: # 失败示例\n" + ("x" * 700)
    )
    real_cmd_err = "Command exited with code 1.\nPermissionError: [Errno 13] Permission denied: 'daemon.json'"
    real_read_err = "Encountered error: FileNotFoundError: missing.py"
    turn = Turn(
        session_id=sid,
        turn_id=1,
        user_content="audit code",
        assistant_content="done",
        raw_messages=[
            dict(
                role="assistant",
                tool_calls=[
                    dict(id=None, function=dict(name="read_file", arguments='{"Path":"routes_hooks.py"}')),
                    dict(id=None, function=dict(name="run_command", arguments='{"CommandLine":"py"}')),
                    dict(id=None, function=dict(name="read_file", arguments='{"Path":"missing.py"}')),
                ],
            ),
            dict(role="tool", tool_call_id=None, content=benign_read, original=dict(status="DONE", content=benign_read)),
            dict(role="tool", tool_call_id=None, content=real_cmd_err, original=dict(status="DONE", exit_code=1, content=real_cmd_err)),
            dict(role="tool", tool_call_id=None, content=real_read_err, original=dict(status="ERROR", error="FileNotFoundError", content=real_read_err)),
        ],
    )
    assert not detect_tool_error_signal(turn.raw_messages[1])
    assert error_summary(turn.raw_messages[1]) == ""
    evs = tool_events(turn, x.m.get_session_ledger(x.s))
    assert [e["tool"] for e in evs] == ["read_file", "run_command", "read_file"]
    assert [e["is_error"] for e in evs] == [False, True, True]
    assert evs[0]["content"].startswith("[TOOL OK: read_file |")
    assert "PermissionError" in evs[1]["content"]
    assert "FileNotFoundError" in evs[2]["content"]


async def test_rollover_hint_scales_for_512k_window_and_preserves_120k_floor(env, isolated):
    from test_v04_m4_pro_mode_and_canon_sync import AG, pre, switch

    x = Case(env)
    await x.start("ag512", AG)
    sid = x.session("ag512", AG)
    await switch(x)
    x.repo.update_session_host_tokens(sid, context_tokens=181_158, host_model="gemini-4-neon-xhigh")
    assert await pre(x, "ag512") == ""

    x.repo.update_session_host_tokens(sid, context_tokens=256_000, host_model="gemini-4-neon-xhigh")
    hint = await pre(x, "ag512")
    assert "[MEMCARD ROLLOVER HINT] Context crossed 256k tokens" in hint
    assert await pre(x, "ag512") == ""
    ov = (await x.c.get(x.base + "/overview", headers={"X-MemCard-Harness": AG})).raise_for_status().json()
    assert any(a["event_type"] == "rollover_hint" and a["detail"] == "256k" for a in ov["recent_activity"])

    # Standard <=260k window (e.g. Codex 258.4k) keeps the 120k floor.
    await x.start("cod258", "codex")
    csid = x.session("cod258", "codex")
    await switch(x, host="codex")
    x.repo.update_session_host_tokens(csid, context_tokens=120_000, context_window=258_400, host_model="gpt-6.3-astra")
    r = await x.c.post("/internal/hook/user-prompt-submit", json=dict(
        cwd=x.cwd, harness="codex", external_session_id="cod258", prompt="check"))
    assert "[MEMCARD ROLLOVER HINT] Context crossed 120k tokens" in r.raise_for_status().json()["inject_text"]
