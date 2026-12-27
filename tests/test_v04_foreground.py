"""Foreground selection across concurrent hosts on the same branch."""
from test_v04_m2_rollover import Case, env, isolated
from test_v03_stage23_ux_and_windows_polish import run_panel

AG = "antigravity"


async def test_status_and_app_select_calling_host_despite_newer_codex_archive(env, isolated):
    x = Case(env)
    ag = x.session("ag", AG)
    x.repo.append_turn(ag, "a", "done")
    x.repo.update_session_host_tokens(ag, context_tokens=201, host_model="ag-model")
    cod = x.session("cod")
    x.repo.append_turn(cod, "c", "done")
    x.repo.update_session_host_tokens(cod, context_tokens=140242, host_model="codex-model")
    await x.commit(cod, confirmed=["done"])
    headers = {"X-MemCard-Harness": AG}
    for res in (await x.c.post("/api/v1/tools/memcard_status", headers=headers, json=dict(cwd=x.cwd)),
                await x.c.get(x.base + "/overview", headers=headers)):
        data = res.raise_for_status().json()
        ctx = data["branch_context"]
        assert data["mode_state"]["current_harness"] == data["backend_info"]["scoped_harness"] == AG
        assert ctx["current_session_id"] == ag and ctx["current_context_tokens"] == 201
        assert ctx["host_model"] == "ag-model" and not ctx["rollover_recommended"]
        assert {r["session_id"] for r in ctx["active_sessions"]} == {ag, cod}


async def test_resume_and_foreground_survive_background_commit_and_stop(env, isolated):
    x = Case(env)
    one, two, other = x.session("one", AG), x.session("two", AG), x.session("cod")
    for sid in (one, two, other):
        x.repo.append_turn(sid, "equal", "yes")
    async def read():
        return (await x.c.get(x.base + "/overview")).raise_for_status().json()
    await x.start("one", AG, source="resume")
    await x.commit(other, confirmed=["done"])
    await x.c.post("/internal/hook/stop", json=dict(cwd=x.cwd,harness="codex",external_session_id="cod"))
    await x.e.wait_for_background_tasks()
    first = await read()
    assert first["branch_context"]["current_session_id"] == one
    await x.start("two", AG, source="resume")
    second = await read()
    assert second["branch_context"]["current_session_id"] == two
    assert first["state_version"] != second["state_version"]
    r = await x.c.post("/api/v1/tools/memcard_status", json=dict(cwd=x.cwd,session_id=one))
    assert r.raise_for_status().json()["branch_context"]["current_session_id"] == one


async def test_new_window_never_borrows_old_meter_or_foreign_session(env, isolated):
    x = Case(env)
    old = x.session("old")
    x.repo.append_turn(old, "old", "done")
    x.repo.update_session_host_tokens(old, context_tokens=140242, host_model="old")
    await x.start("empty", AG, source="resume")
    res = await x.c.post("/api/v1/tools/memcard_status", headers={"X-MemCard-Harness":AG},
                         json=dict(cwd=x.cwd,session_id=old))
    ctx = res.raise_for_status().json()["branch_context"]
    assert ctx["pending_session"] and ctx["current_harness"] == AG
    assert ctx["current_session_id"] is None and ctx["current_context_tokens"] == 0
    assert not ctx["rollover_recommended"] and ctx["total_active_turns"] == 1


def test_rollover_auto_follows_until_manual_selection():
    run_panel("""
    snapshot.rollover_tickets=[];
    const ctx=snapshot.branch_context;
    ctx.active_sessions.push({session_id:'s1',source_harness:'antigravity',active_turns:1});
    const sel=$('rollover-mother-select');
    ctx.current_session_id='s0';renderOverview(snapshot);assert.equal(sel.value,'s0');
    ctx.current_session_id='s1';renderOverview(snapshot);assert.equal(sel.value,'s1');
    ctx.current_session_id=null;ctx.pending_session=true;renderOverview(snapshot);
    assert.equal(sel.value,'');assert.ok($('rollover-prepare-btn').disabled);
    sel.value='s0';sel.onchange();
    ctx.current_session_id='s1';ctx.pending_session=false;renderOverview(snapshot);
    assert.equal(sel.value,'s0');assert.ok(!$('rollover-prepare-btn').disabled);
    """)


async def test_legacy_turn_order_and_foreign_only_fold_target(env, isolated):
    x = Case(env)
    cod = x.session("cod")
    ag = x.session("ag", AG)
    x.repo.append_turn(cod, "older", "yes")
    x.repo.append_turn(ag, "latest", "yes")
    await x.commit(cod, confirmed=["late archive"])
    data = (await x.c.get(x.base + "/overview")).raise_for_status().json()
    assert data["branch_context"]["current_session_id"] == ag
    codex = (await x.c.get(x.base + "/overview", headers={"X-MemCard-Harness":"codex"})).raise_for_status().json()
    assert codex["branch_context"]["current_session_id"] == cod
    assert codex["fold_session_id"] is None


async def test_codex_shell_prompt_cannot_steal_meter_until_data_arrives(env, isolated):
    x = Case(env)
    sid = x.session("current")
    x.repo.append_turn(sid, "work", "ok")
    x.repo.update_session_host_tokens(sid, context_tokens=190158, context_window=258400,
                                      host_model="gpt-6.3-astra")
    await x.start("current", "codex", source="resume")
    x.e.backend.offline = True
    await x.start("empty", "codex")
    async def read():
        return (await x.c.get(x.base + "/overview")).raise_for_status().json()["branch_context"]
    ctx = await read()
    assert ctx["current_session_id"] == sid and ctx["current_context_tokens"] == 190158
    assert ctx["context_usage_pct"] == 73.6 and ctx["current_active_turns"] == 1
    assert ctx["rollover_recommended"] and not ctx["pending_session"]
    (await x.c.post("/internal/hook/user-prompt-submit", json=dict(
        cwd=x.cwd, harness="codex", external_session_id="empty", prompt="new work"))).raise_for_status()
    assert (await read())["current_session_id"] == sid
    empty = x.session("empty")
    explicit = (await x.c.post("/api/v1/tools/memcard_status", json=dict(
        cwd=x.cwd, session_id=empty))).raise_for_status().json()["branch_context"]
    assert explicit["pending_session"] and not explicit["current_session_id"]
    assert explicit["current_context_tokens"] == 0
    x.repo.append_turn(empty, "new work", "ok")
    assert (await read())["current_session_id"] == empty


async def test_codex_repeated_prompt_only_sessions_do_not_hide_two_real_turns(env, isolated):
    x = Case(env)
    sid = x.session("real")
    await x.start("real", "codex")
    for n in range(2):
        x.repo.append_turn(sid, f"question {n}", "ok")
    x.repo.update_session_host_tokens(sid, context_tokens=211907, context_window=258400)
    x.e.backend.offline = True
    for name, path in [("shell1", None), ("shell2", "empty.jsonl")]:
        await x.start(name, "codex", transcript_path=path)
        (await x.c.post("/internal/hook/user-prompt-submit", json=dict(
            cwd=x.cwd, harness="codex", external_session_id=name, transcript_path=path))).raise_for_status()
        for headers in ({}, {"X-MemCard-Harness": "codex"}):
            ctx = (await x.c.get(x.base + "/overview", headers=headers)).raise_for_status().json()["branch_context"]
            assert ctx["current_session_id"] == sid and not ctx["pending_session"]
            assert ctx["current_context_tokens"] == 211907 and ctx["current_active_turns"] == 2


async def test_codex_first_empty_window_waits_then_reports_usage(env, isolated):
    x = Case(env)
    p = await x.start("first", "codex")
    async def read():
        return (await x.c.get(x.base + "/overview")).raise_for_status().json()["branch_context"]
    assert (await read())["pending_session"]
    x.repo.update_session_host_tokens(p["session_id"], context_tokens=920, context_window=258400)
    assert (await read())["current_context_tokens"] == 920


async def test_one_turn_stop_below_emergency_explains_hold(env, isolated, monkeypatch):
    from episodic_ctx.harnesses.base import IncrementalParseResult
    from episodic_ctx.models import Turn
    from test_v04_m4_pro_mode_and_canon_sync import switch

    x = Case(env)
    await switch(x, host="codex")
    def parse(self, path, session_id, **kwargs):
        turn = Turn(session_id=session_id, turn_id=1, user_content="check", assistant_content="ok",
                    prose_token_estimate=621, io_token_estimate=14844)
        return IncrementalParseResult([turn], 100, host_context_tokens=190158, host_context_window=258400,
                                      host_model="gpt-6.3-astra")
    monkeypatch.setattr("episodic_ctx.harnesses.codex.CodexAdapter.parse_incremental_turns", parse)
    (await x.c.post("/internal/hook/stop", json=env[3] | dict(harness="codex"))).raise_for_status()
    await x.e.wait_for_background_tasks()
    d = (await x.c.get(x.base + "/overview")).raise_for_status().json()
    assert d["recent_activity"][0]["detail"] == "below_min_turns 1/3"
    assert d["branch_context"]["current_active_turns"] == 1


def test_panel_distinguishes_waiting_from_zero_and_explains_gate():
    run_panel("""
    snapshot.recent_activity=[{event_type:'silent_fold_gate',status:'skip',detail:'below_min_turns 1/3'}];
    Object.assign(snapshot.branch_context,{pending_session:true,current_context_tokens:0,context_window_tokens:128000});
    renderOverview(snapshot);
    assert.ok(!content($('branch-context-status')).includes('0 / 128k'));
    assert.ok(content($('bg-activity-list')).includes('1/3'));
    assert.ok(!content($('bg-activity-list')).includes('below_min_turns'));
    """)
