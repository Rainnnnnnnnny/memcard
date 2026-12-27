"""Isolated M2 rollover receipts and native closure regression."""
import json

import pytest

from episodic_ctx.daemon.routes_hooks import _calls_native_commit
from episodic_ctx.harnesses.antigravity import AntigravityAdapter
from episodic_ctx.mcp_server.app_bridge import commit_card_direct
from episodic_ctx.mcp_server.server import overview
from episodic_ctx.storage import rollover
from episodic_ctx.storage.sqlite_repo import clean_preview
from test_v03_daemon_mcp_ui import env
from test_v04_m2_rollover import Case, isolated
from test_v04_project_autodetect_delete_and_m2_ui import UI_PANEL_PATH, _run_panel_node


def test_panel_history():
    html = UI_PANEL_PATH.read_text("utf8")
    assert html.index('id="rollover-section"') < html.index('id="branch-head-panel"') < html.index('id="open-tasks-list"')
    _run_panel_node("""
    const rows=Array.from({length:26},(_,i)=>({...snapshot.branch_context.active_sessions[0],session_id:'sid'+i}));
    lastOverview.branch_context.active_sessions=rows;
    lastOverview.rollover_tickets=[];
    lastOverview.rollover_deliveries=[{ticket_id:'receipt42',source_harness:'antigravity',
        target_harness:'codex',mother_sid:'source',target_sid:'dest',delivered_at:'2026-12-26T11:30:00Z'}];
    showStatus(lastOverview);
    for(const zh of [false,true]){
      const status=$('branch-context-status'), list=$('rollover-tickets-list');
      assert.equal($('rollover-section').hidden,false);
      assert.equal($('rollover-badge').hidden,true);
      assert.deepEqual(status.children.filter(n=>n.title?.startsWith('sid')).map(n=>n.title),['sid0','sid1','sid2']);
      const rest=status.children.find(n=>n.tag==='details' && content(n).includes('sid25'));
      assert.equal(rest.open,false);
      assert.equal(rest.children.length,24);
      assert.equal(rest.children[0].textContent,zh?'展开其余 23 个历史会话':'Show 23 older sessions');
      assert.equal(list.children[0].tag,'details');
      assert.ok(content(list).includes(zh?'最近送达':'Recent deliveries'));
      assert.match(content(list),/source.*dest.*receipt42/);
      assert.ok(!walk(list).some(n=>n.tag==='button'));
      if(!zh)$('lang-toggle').onclick();
    }
    """)


async def test_delivery_is_scoped_persistent_and_read_only(env):
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "working set", "private")
    key = (await x.prepare(a, target_harness="claude_code"))["ticket"]["ticket_id"]
    await x.start("dst")
    await x.c.post("/internal/hook/stop", json=dict(cwd=x.cwd, harness="claude_code", external_session_id="dst"))
    await x.e.wait_for_background_tasks()
    for _ in range(2):
        data = overview(x.e, x.m, x.s)
        assert data["rollover_tickets"] == []
        receipt, = data["rollover_deliveries"]
        assert receipt["ticket_id"] == key and receipt["delivered_at"]
        assert "private" not in str(receipt)
    assert not (await x.start("dst"))["rollover_ticket_id"]
    with x.repo._connect() as db:
        db.execute("UPDATE rollover_tickets SET task_track='elsewhere'")
    assert not rollover.recent_deliveries(x.repo, x.s)


@pytest.mark.parametrize("lang", ["en", "zh", "bilingual"])
def test_install(tmp_path, lang):
    plugin = AntigravityAdapter(workspace_dir=tmp_path)
    plugin.install(lang=lang)
    for path in [plugin.rules_path, plugin.skill_path]:
        text = path.read_text("utf8")
        assert ("single-turn" in text) == (lang != "zh")
        assert ("单轮独立任务" in text) == (lang != "en")
        assert "memcard_commit_card" in text and "memcard_tasks" in text
    assert not plugin.rules_path.read_text("utf8").lstrip().startswith("---")


def test_structured_calls_only():
    name = "memcard_commit_card"
    assert _calls_native_commit([dict(role="assistant", tool_calls=[dict(name=name)])])
    assert _calls_native_commit([dict(role="assistant", content=[dict(type="tool_use", name="mcp__memcard__"+name)])])
    assert _calls_native_commit([dict(type="function_call", name=name)])
    assert not _calls_native_commit([dict(role="user", content=[dict(type="tool_use", name=name)]),
        dict(role="assistant", content=name), dict(role="tool", name=name),
        dict(type="function_call", name=name+"_preview", arguments=name)])


async def stop(x, log, user, *, call=True):
    events = [dict(type="response_item", payload=dict(type="message", role="user", content=user))]
    if call:
        events.append(dict(type="response_item", payload=dict(type="function_call",
            name="mcp__memcard__memcard_commit_card", call_id=user, arguments="{}")))
    events.append(dict(type="response_item", payload=dict(type="message", role="assistant", content="done")))
    with log.open("ab") as stream:
        for event in events:
            stream.write((json.dumps(event)+"\n").encode())
    for _ in range(2):
        (await x.c.post("/internal/hook/stop", json=dict(cwd=x.cwd, harness="codex",
            external_session_id="A", transcript_path=str(log)))).raise_for_status()
        await x.e.wait_for_background_tasks()


@pytest.mark.parametrize("count,kind", [(0,"synthetic"), (1,"single_turn_milestone"), (2,"manual_fold")])
async def test_tail_and_rhythm(env, tmp_path, count, kind):
    x = Case(env)
    sid = x.session("A")
    log = tmp_path / "tail.jsonl"
    for i in range(count):
        x.repo.append_turn(sid, str(i), "ok")
    baseline = x.e.rhythm_estimator.get_baseline("engineering")
    await x.commit(sid, confirmed=["milestone"])
    audit = x.repo.list_audit_events(sid, event_type="native_commit")[0]["payload"]
    assert audit["trigger_kind"] == kind and audit["synthetic"] == (count == 0)
    assert audit["archived_turn_ids"] == list(range(1, max(1, count)+1))
    ledger = x.m.get_session_ledger(x.s)
    files = [fn(sid, "ep_001") for fn in (ledger.card_json_path, ledger.card_md_path)]
    before = [p.read_bytes() for p in files]
    await stop(x, log, "real tail")
    assert x.repo.get_active_turns(sid) == []
    assert len(x.repo.list_audit_events(sid, event_type="post_commit_attached")) == 1
    with x.repo._connect() as db:
        assert db.execute("SELECT count(*) FROM rhythm_observations").fetchone()[0] == int(count >= 2)
    if count < 2:
        assert x.e.rhythm_estimator.get_baseline("engineering") == baseline
    res = await x.c.post("/api/v1/tools/memcard_unfold", json=dict(cwd=x.cwd, session_id=sid, episode_id="ep_001"))
    turns = res.raise_for_status().json()["turns"]
    assert [t["user_content"] for t in turns] == [str(i) for i in range(count)] + ["real tail"]
    assert "[native_commit]" not in str(turns) and turns[-1]["raw_messages"]
    assert before == [p.read_bytes() for p in files]
    await stop(x, log, "next", call=count == 1)
    assert [t.user_content for t in x.repo.get_active_turns(sid)] == ["next"]


async def test_intervening_turn_and_rollback(env, tmp_path):
    x = Case(env)
    sid = x.session("A")
    await x.commit(sid)
    log = tmp_path / "other.jsonl"
    await stop(x, log, "memcard_commit_card", call=False)
    await stop(x, log, "different call")
    assert len(x.repo.get_active_turns(sid)) == 2
    x.repo.rollback_active_turns(sid, 1)
    await stop(x, log, "after rollback")
    assert len(x.repo.get_active_turns(sid)) == 1
    assert not x.repo.list_audit_events(sid, event_type="post_commit_attached")


async def test_publication_rollback_and_retry(env):
    x = Case(env)
    sid = x.session("A")
    await x.commit(sid)
    ledger = x.m.get_session_ledger(x.s)
    path = ledger.archive_path(sid, "ep_001")
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match="abort ingest"):
        with x.repo.fold_transaction():
            turn = x.repo.append_turn(sid, "task", "done")
            assert ledger.attach_native_tail(turn)
            raise RuntimeError("abort ingest")
    assert path.read_bytes() == original
    assert not x.repo.list_audit_events(sid, event_type="post_commit_attached")
    with x.repo.fold_transaction():
        turn = x.repo.append_turn(sid, "task", "done")
        assert ledger.attach_native_tail(turn)
    assert not x.repo.get_active_turns(sid)
    assert ledger.load_raw_archive(sid, "ep_001")[0].user_content == "task"
    assert [t.user_content for t in x.repo.get_all_turns(sid)] == ["task"]
    assert x.repo.history_epoch(sid) == 0


def test_structured_calls_antigravity_mcp_wrapper_and_global_scope():
    ag_project_call = [
        dict(
            role="assistant",
            tool_calls=[
                dict(
                    id=None,
                    function=dict(
                        name="call_mcp_tool",
                        arguments=dict(
                            ServerName='"memcard_memcard"',
                            ToolName='"memcard_commit_card"',
                            Arguments='{"topic":"audit","confirmed":["ok"]}',
                        ),
                    ),
                )
            ],
        )
    ]
    assert _calls_native_commit(ag_project_call)
    ag_global_call = [
        dict(
            role="assistant",
            tool_calls=[
                dict(
                    id=None,
                    function=dict(
                        name="call_mcp_tool",
                        arguments=dict(
                            ServerName='"memcard_memcard"',
                            ToolName='"memcard_commit_card"',
                            Arguments='{"scope":"global","topic":"pref"}',
                        ),
                    ),
                )
            ],
        )
    ]
    assert not _calls_native_commit(ag_global_call)
    assert not _calls_native_commit([
        dict(
            role="assistant",
            tool_calls=[dict(function=dict(name="memcard_commit_card", arguments=dict(scope="global", topic="pref")))],
        )
    ])
    assert not _calls_native_commit([
        dict(
            role="assistant",
            tool_calls=[
                dict(
                    function=dict(
                        name="call_mcp_tool",
                        arguments=dict(ServerName='"other_server"', ToolName='"memcard_commit_card"', Arguments="{}"),
                    )
                )
            ],
        )
    ])
    assert not _calls_native_commit([
        dict(
            role="assistant",
            tool_calls=[
                dict(
                    function=dict(
                        name="run_command",
                        arguments=dict(CommandLine='"echo memcard_commit_card"'),
                    )
                )
            ],
        )
    ])


async def test_antigravity_call_mcp_tool_single_turn_and_pre_invocation_race(env, tmp_path):
    x = Case(env)
    sid = x.session("ag-1", host="antigravity")
    log = tmp_path / "ag_transcript.jsonl"
    await commit_card_direct(
        x.e, x.m,
        dict(cwd=x.cwd, source_harness="antigravity", session_id=sid, topic="checkpoint", confirmed=["audit done"]),
    )
    events = [
        dict(
            type="USER_INPUT",
            content="<USER_REQUEST>\nRun audit and commit\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nModel switched\n</USER_SETTINGS_CHANGE>",
        ),
        dict(
            type="PLANNER_RESPONSE",
            content="",
            tool_calls=[
                dict(
                    name="call_mcp_tool",
                    args=dict(
                        ServerName='"memcard_memcard"',
                        ToolName='"memcard_commit_card"',
                        Arguments='{"topic":"checkpoint","confirmed":["audit done"]}',
                    ),
                )
            ],
        ),
        dict(type="GENERIC", content="{\"status\":\"committed\"}"),
        dict(type="PLANNER_RESPONSE", content="Audit complete and card committed."),
        # Next user turn arrives before async Stop finishes; PreInvocation must attach T1 cleanly and leave T2 pending.
        dict(type="USER_INPUT", content="<USER_REQUEST>\nNext follow-up question\n</USER_REQUEST>"),
    ]
    log.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf8")
    x.repo.find_or_create_harness_session(x.s.project_id, x.s.git_branch, "antigravity", "ag-1", str(log))
    resp = (await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness="antigravity", external_session_id="ag-1", transcript_path=str(log), invocation_num=0,
    ))).raise_for_status().json()
    assert resp["session_id"] == sid
    assert x.repo.get_active_turns(sid) == []
    assert len(x.repo.list_audit_events(sid, event_type="post_commit_attached")) == 1
    ledger = x.m.get_session_ledger(x.s)
    archived = ledger.load_raw_archive(sid, "ep_001")
    assert len(archived) == 1 and "Run audit and commit" in archived[0].user_content
    assert "[native_commit]" not in str(archived)
    # Synthetic SQLite placeholder row must also be removed without bumping history_epoch.
    sql_turns = x.repo.get_all_turns(sid)
    assert len(sql_turns) == 1 and "Run audit and commit" in sql_turns[0].user_content
    assert x.repo.history_epoch(sid) == 0
    assert clean_preview(sql_turns[0].user_content) == "Run audit and commit"


async def test_antigravity_session_start_then_pre_invocation_no_double_rollover_inject(env):
    x = Case(env)
    mother = x.session("mother", host="codex")
    x.repo.append_turn(mother, "critical handoff detail", "done")
    ticket = (await x.prepare(mother, target_harness="antigravity"))["ticket"]
    start_res = (await x.c.post("/internal/hook/session-start", json=dict(
        cwd=x.cwd, harness="antigravity", external_session_id="ag-new",
    ))).raise_for_status().json()
    assert start_res["rollover_ticket_id"] == ticket["ticket_id"]
    assert "critical handoff detail" in start_res["inject_text"]
    # Immediately following PreInvocation(invocation_num=0) on Turn 1 must NOT re-inject the same CLAIMED ticket.
    pre_res = (await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness="antigravity", external_session_id="ag-new", invocation_num=0,
    ))).raise_for_status().json()
    assert pre_res["inject_text"] == ""
    # R26: Direct SessionStart retry (e.g. lost HTTP response) remains idempotent.
    retry_res = (await x.c.post("/internal/hook/session-start", json=dict(
        cwd=x.cwd, harness="antigravity", external_session_id="ag-new",
    ))).raise_for_status().json()
    assert retry_res["rollover_ticket_id"] == ticket["ticket_id"]
    # Existing Antigravity window targeted by a brand-new READY bound ticket still receives it once via PreInvocation.
    ag_sid = start_res["session_id"]
    await x.c.post("/internal/hook/stop", json=dict(cwd=x.cwd, harness="antigravity", external_session_id="ag-new"))
    await x.e.wait_for_background_tasks()
    x.repo.append_turn(mother, "second targeted handoff", "ok")
    t2 = (await x.prepare(mother, target_harness="antigravity", target_sid=ag_sid))["ticket"]
    bound_pre = (await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness="antigravity", external_session_id="ag-new", invocation_num=0,
    ))).raise_for_status().json()
    assert bound_pre["rollover_ticket_id"] == t2["ticket_id"]
    assert "second targeted handoff" in bound_pre["inject_text"]
    second_pre = (await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness="antigravity", external_session_id="ag-new", invocation_num=0,
    ))).raise_for_status().json()
    assert second_pre["inject_text"] == ""


def test_panel_unknown_target_harness_receipt():
    _run_panel_node("""
    lastOverview.rollover_tickets=[];
    lastOverview.rollover_deliveries=[{ticket_id:'rcpt99',source_harness:'codex',
        target_harness:'proxy',mother_sid:'m1',target_sid:'t1',delivered_at:'2026-12-26T12:00:00Z'}];
    showStatus(lastOverview);
    const txt=content($('rollover-tickets-list'));
    assert.ok(txt.includes('proxy t1'));
    assert.ok(!txt.includes('Any host'));
    """)
