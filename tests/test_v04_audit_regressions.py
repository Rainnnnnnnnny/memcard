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


async def test_gatekeeper_prompt_includes_prior_turns_context_pressure_and_route_pivots(env, isolated, monkeypatch):
    from episodic_ctx.consolidator.prompts import GATEKEEPER_SYSTEM_PROMPT
    from episodic_ctx.llm.backends import BackendJSONResult
    from episodic_ctx.models import Turn

    assert "Online Gatekeeper" in GATEKEEPER_SYSTEM_PROMPT
    assert "同一大目标下淘汰/结束" in GATEKEEPER_SYSTEM_PROMPT
    assert "整条试验/试拍路线" in GATEKEEPER_SYSTEM_PROMPT

    x = Case(env)
    sid = x.session("creative_pivot", "codex")
    x.e.rhythm_estimator.lock("engineering", t_hat=7.7, k_hat=13267.0)
    turns = [
        Turn(session_id=sid, turn_id=i, user_content=f"route step {i} switch trial", assistant_content=f"done {i}",
             prose_token_estimate=350)
        for i in range(1, 13)
    ]
    seen_messages = []
    seen_schemas = []

    async def capture(messages, *, tier, json_schema=None, **kwargs):
        seen_messages.append(messages)
        seen_schemas.append(json_schema)
        return BackendJSONResult(
            dict(should_fold=True, is_close=False, topic_shift=False, draft_invalidated=False,
                 invalidation_target="", milestone_prefix=True, complexity="low", reason="stage done"),
            "mock", "stub",
        )

    monkeypatch.setattr(x.e.backend, "complete_json", capture)
    decision = await x.e.gatekeeper.evaluate(
        active_turns=turns,
        context_tokens=173_072,
        context_window_tokens=258_400,
        allow_milestone_prefix=True,
        harness="codex",
    )
    assert decision.should_fold and decision.milestone_prefix
    assert "milestone_prefix" in seen_schemas[-1]["properties"]
    sys_msg = seen_messages[-1][0]["content"]
    usr_msg = seen_messages[-1][1]["content"]
    assert "173072/258400 Token（67%）" in sys_msg
    assert "关键帧或样片产出" in sys_msg
    # 12 turns with window=3 -> 9 earlier turns capped to first 2 + last 4 = 6 lines (T1, T2, T6, T7, T8, T9).
    assert "此前未折叠的前序轮次概要" in usr_msg
    for tid in (1, 2, 6, 7, 8, 9):
        assert f"- [T{tid}] route step {tid}" in usr_msg
    assert "- [T4] " not in usr_msg


async def test_standard_mode_codex_unlocks_milestone_prefix_and_audits_gate_and_errors(env, isolated, monkeypatch):
    from episodic_ctx.harnesses.base import IncrementalParseResult
    from episodic_ctx.llm.backends import BackendJSONResult
    from episodic_ctx.models import Turn

    x = Case(env)
    assert x.e.config.modes.active == "standard"
    x.e.rhythm_estimator.lock("engineering", t_hat=4.0, k_hat=4000.0)
    x.m.save_branch_state(x.s, head_text="KEEP_STD_HEAD", tasks=["KEEP_STD_TASK"])

    def parse_pressure(self, path, session_id, start_offset=0, **kwargs):
        if start_offset:
            return IncrementalParseResult([], start_offset)
        turns = [
            Turn(session_id=session_id, turn_id=1, user_content="try 2D warp", assistant_content="2D rendered"),
            Turn(session_id=session_id, turn_id=2, user_content="try Blender cloth", assistant_content="v1 done"),
            Turn(session_id=session_id, turn_id=3, user_content="verify GPU render", assistant_content="1080p ready"),
            Turn(session_id=session_id, turn_id=4, user_content="start shot 7", assistant_content="working on shot 7"),
        ]
        return IncrementalParseResult(
            turns, 200, host_context_tokens=173_072, host_context_window=258_400, host_model="gpt-6.3-astra",
        )

    monkeypatch.setattr("episodic_ctx.harnesses.codex.CodexAdapter.parse_incremental_turns", parse_pressure)
    seen_schemas = []

    async def gate_ok(messages, *, tier, json_schema=None, **kwargs):
        seen_schemas.append(json_schema)
        props = (json_schema or {}).get("properties") or {}
        if "should_fold" in props:
            return BackendJSONResult(
                dict(should_fold=True, is_close=False, topic_shift=False, draft_invalidated=False,
                     invalidation_target="", milestone_prefix=True, complexity="low", reason="stage done"),
                "mock", "stub",
            )
        return BackendJSONResult(
            dict(
                episode=dict(topic="Shot 6 Blender route", confirmed=['[T2] "Blender" done']),
                state_snapshot="DO_NOT_OVERWRITE",
                pending_tasks=["DO_NOT_REPLACE"],
            ),
            "mock", "stub",
        )

    monkeypatch.setattr(x.e.backend, "complete_json", gate_ok)
    before_samples = x.e.rhythm_estimator.get_baseline("engineering").sample_count
    (await x.c.post("/internal/hook/stop", json=env[3] | dict(harness="codex", external_session_id="std_ms"))).raise_for_status()
    await x.e.wait_for_background_tasks()

    sid = x.session("std_ms", "codex")
    assert any("milestone_prefix" in ((s or {}).get("properties") or {}) for s in seen_schemas)
    assert [t.turn_id for t in x.repo.get_active_turns(sid)] == [4]
    assert x.repo.get_session(sid).episode_count == 1
    head, tasks = x.m.load_branch_state(x.s)
    assert head == "KEEP_STD_HEAD" and [t.text for t in tasks] == ["KEEP_STD_TASK"]
    assert x.e.rhythm_estimator.get_baseline("engineering").sample_count == before_samples
    gate_events = x.repo.list_audit_events(sid, event_type="silent_fold_gate")
    assert gate_events and gate_events[0]["payload"]["milestone_prefix"] is True

    # Standard mode records genuine Gatekeeper errors in audit_events/recent_activity,
    # while still skipping unauthenticated native zero-key no-ops.
    async def gate_timeout(messages, *, tier, **kwargs):
        raise TimeoutError("codex_cli timeout after 35s")

    monkeypatch.setattr(x.e.backend, "complete_json", gate_timeout)
    (await x.c.post("/internal/hook/stop", json=env[3] | dict(harness="codex", external_session_id="std_err"))).raise_for_status()
    await x.e.wait_for_background_tasks()
    err_sid = x.session("std_err", "codex")
    err_events = x.repo.list_audit_events(err_sid, event_type="silent_fold_error")
    assert err_events and err_events[0]["payload"] == {"stage": "gate", "type": "TimeoutError"}
    ov = (await x.c.get(x.base + "/overview")).raise_for_status().json()
    assert any(a["event_type"] == "silent_fold_error" and a["detail"] == "TimeoutError" for a in ov["recent_activity"])

    async def gate_unauth(messages, *, tier, **kwargs):
        raise RuntimeError("refusing unauthenticated remote call")

    monkeypatch.setattr(x.e.backend, "complete_json", gate_unauth)
    (await x.c.post("/internal/hook/stop", json=env[3] | dict(harness="codex", external_session_id="std_unauth"))).raise_for_status()
    await x.e.wait_for_background_tasks()
    unauth_sid = x.session("std_unauth", "codex")
    assert not x.repo.list_audit_events(unauth_sid, event_type="silent_fold_error")


async def test_deleted_host_transcript_excluded_from_fold_candidates_and_preserves_cards(env, isolated, tmp_path, monkeypatch):
    import json
    from episodic_ctx.llm.backends import BackendProbeResult
    from episodic_ctx.storage import rollover

    x = Case(env)

    async def _probe_ok():
        return BackendProbeResult("codex_cli", True, "ok")

    monkeypatch.setattr(x.e.backend, "probe", _probe_ok, raising=False)

    def write_codex_log(path, prompt: str, reply: str, ctx_tokens: int) -> None:
        lines = [
            json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": prompt}}),
            json.dumps({"type": "event_msg", "payload": {"type": "agent_message", "message": reply}}),
            json.dumps({"type": "event_msg", "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {"total_tokens": ctx_tokens},
                    "total_token_usage": {"total_tokens": ctx_tokens * 2},
                    "model_context_window": 258400,
                },
            }}),
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    live_log = tmp_path / "codex-live.jsonl"
    del_zero_log = tmp_path / "codex-deleted-zero.jsonl"
    del_card_log = tmp_path / "codex-deleted-with-card.jsonl"
    write_codex_log(live_log, "keep working on shot 6", "rendered shot 6", 173072)
    write_codex_log(del_zero_log, "can you read this link", "link failed", 31564)
    write_codex_log(del_card_log, "earlier frozen work", "saved card work", 42000)

    # Ingest all three real transcripts via Stop hook (below min_turns=3 -> stay active, cursor_hash populated).
    for ext, log_path in [("live", live_log), ("del_zero", del_zero_log), ("del_card", del_card_log)]:
        (await x.c.post("/internal/hook/stop", json=dict(
            cwd=x.cwd, harness="codex", external_session_id=ext, transcript_path=str(log_path),
        ))).raise_for_status()
    await x.e.wait_for_background_tasks()

    live_sid = x.session("live", "codex")
    del_zero_sid = x.session("del_zero", "codex")
    del_card_sid = x.session("del_card", "codex")

    # Freeze one card on del_card_sid, then append an extra unfolded tail turn before deleting its transcript.
    await x.commit(del_card_sid, confirmed=['[T1] "earlier" survive host deletion'])
    with del_card_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "trailing thanks"}}) + "\n")
        fh.write(json.dumps({"type": "event_msg", "payload": {"type": "agent_message", "message": "welcome"}}) + "\n")
    (await x.c.post("/internal/hook/stop", json=dict(
        cwd=x.cwd, harness="codex", external_session_id="del_card", transcript_path=str(del_card_log),
    ))).raise_for_status()
    await x.e.wait_for_background_tasks()

    # Before deletion: all three appear in fold_candidates (manual fold dropdown).
    before = (await x.c.get(x.base + "/overview")).raise_for_status().json()
    assert set(before["fold_candidates"]) == {live_sid, del_zero_sid, del_card_sid}
    assert before["fold_session_id"] is None

    # Simulate deleting both conversations in Codex (transcript files removed from disk).
    del_zero_log.unlink()
    del_card_log.unlink()

    after = (await x.c.get(x.base + "/overview")).raise_for_status().json()
    assert after["state_version"] != before["state_version"]
    # Only the live session remains foldable, restoring one-click fold_session_id!
    assert after["fold_candidates"] == [live_sid]
    assert after["fold_session_id"] == live_sid
    # 0-card deleted session disappears completely from active_sessions; total_active_turns counts live only.
    active_ids = {r["session_id"] for r in after["branch_context"]["active_sessions"]}
    assert del_zero_sid not in active_ids and live_sid in active_ids
    assert after["branch_context"]["total_active_turns"] == 1
    assert after["branch_context"]["current_session_id"] == live_sid
    assert after["branch_context"]["total_main_tokens"] >= (173072 + 31564 + 42000) * 2
    # Frozen card from del_card_sid is fully preserved in overview, preview, and /search!
    assert any(c["session_id"] == del_card_sid and any("survive host deletion" in item for item in c["confirmed"]) for c in after["cards"])
    preview = (await x.c.get(x.base + "/active-preview")).raise_for_status().json()
    assert [t["session_id"] for t in preview["active_turns"]] == [live_sid]
    assert "survive host deletion" in preview["handoff_preview"]["inject_text"]
    search = (await x.c.get(x.base + "/search", params={"q": "survive host deletion"})).raise_for_status().json()
    assert any(h["kind"] == "card" and h["session_id"] == del_card_sid for h in search["hits"])
    # Deleted sessions are excluded from rollover recent_active_sources and cross_host_delta tails.
    assert rollover.recent_active_sources(x.repo, x.s, "other_sid") == [live_sid]
    status = (await x.c.post("/api/v1/tools/memcard_status", json=dict(cwd=x.cwd, session_id="other_sid"))).raise_for_status().json()
    delta_tails = {s["session_id"]: s["active_tail_preview"] for s in status["cross_host_delta"]["source_sessions"]}
    assert del_zero_sid not in delta_tails
    assert not delta_tails.get(del_card_sid)
    # Parameterless memcard_fold succeeds cleanly without Ambiguous fold error.
    folded = (await x.c.post("/api/v1/tools/memcard_fold", json=dict(cwd=x.cwd))).raise_for_status().json()
    assert folded["card"]["session_id"] == live_sid

    # Synthetic session with non-existent path and empty cursor_hash is never treated as deleted.
    synth_sid = x.repo.find_or_create_harness_session(
        x.s.project_id, x.s.git_branch, "codex", "synth_no_hash", str(tmp_path / "never_existed.jsonl"),
    ).session_id
    x.repo.append_turn(synth_sid, "synthetic turn", "synthetic reply")
    synth_ov = (await x.c.get(x.base + "/overview")).raise_for_status().json()
    assert synth_sid in synth_ov["fold_candidates"]


