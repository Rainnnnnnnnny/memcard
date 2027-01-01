"""Tests for project auto-detection root-cause fixes, safe project slot deletion, and M2 Rollover pure-DOM UI."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from episodic_ctx import __version__
from episodic_ctx.cli_memcard import app as cli_app
from episodic_ctx.config import build_memcard_default_config
from episodic_ctx.daemon.lifecycle import compute_code_build_id
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS
from episodic_ctx.mcp_server.app_bridge import (
    MCP_APP_TOOL_NAMES,
    _resolve_mcp_root_paths,
    commit_card_direct,
    dispatch_app_api,
)
from episodic_ctx.mcp_server.server import MCP_TOOL_NAMES, create_mcp_server, dispatch
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.scope import ScopeManager, is_non_project_dir
from test_v03_stage23_ux_and_windows_polish import NODE


def _run_panel_node(check_js: str) -> None:
    script = UI_PANEL_PATH.read_text("utf-8").split("<script>")[1].split("</script>")[0]
    fixture = NODE + r"""
let keydown;
document.addEventListener = (type, cb) => { if (type === 'keydown') keydown = cb; };
const walk = n => [n, ...(n.children || []).flatMap(walk)];
const findBtn = (node, label) => walk(node).find(n => n.tag === 'button' && n.textContent === label);
"""
    program = fixture + script + "\nsetImmediate(async () => {\n" + check_js + "\n});"
    subprocess.run(
        ["node", "--unhandled-rejections=strict", "-"],
        input=program,
        encoding="utf-8",
        timeout=12,
        check=True,
    )


@pytest.fixture
async def live_env(tmp_path: Path):
    home = tmp_path / "home"
    work_code = tmp_path / "SampleCodeRepo"
    work_novel = tmp_path / "SampleNovel"
    work_empty = tmp_path / "EmptyDemoSlot"
    for d in (work_code, work_novel, work_empty):
        d.mkdir()
    (work_code / "app.py").write_text("print('keep code')\n", encoding="utf-8")
    (work_novel / "ch1.md").write_text("# Chapter 1\n", encoding="utf-8")
    (work_empty / "readme.txt").write_text("keep my workspace file!\n", encoding="utf-8")

    cfg = build_memcard_default_config(memcard_home=home)
    engine = EpisodicEngine(cfg)
    manager = ScopeManager(engine.repo, memcard_home=home)
    app = create_app(engine=engine, scope_manager=manager, local_token="tok-sec")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://127.0.0.1",
        headers={"X-MemCard-Token": "tok-sec"},
    ) as client:
        yield engine, manager, client, work_code, work_novel, work_empty, home
    await engine.aclose()


@pytest.mark.asyncio
async def test_workspace_focus_hook_switches_latest_active_immediately_for_new_and_resumed_project(
    live_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    engine, manager, client, work_code, work_novel, _, home = live_env
    s_code = manager.init_project(work_code)
    s_novel = manager.init_project(work_novel)

    # 1. Code project has recent active turn & frozen card
    code_sess = engine.repo.find_or_create_harness_session(
        s_code.project_id, s_code.git_branch, "antigravity", "chat-code-1"
    )
    engine.repo.append_turn(code_sess.session_id, "work on m2", "done")
    await commit_card_direct(
        engine, manager, dict(cwd=str(work_code), source_harness="antigravity", session_id=code_sess.session_id, topic="M1")
    )
    before = (await client.get("/api/v1/projects")).raise_for_status().json()
    assert before["latest_active"]["project_id"] == s_code.project_id
    assert before["projects"][0]["project_id"] == s_code.project_id

    # 2. User opens SampleNovel (brand-new 0-turn chat): SessionStart hook MUST immediately switch latest_active!
    await asyncio.sleep(0.02)
    resp = await client.post(
        "/internal/hook/session-start",
        json={"harness": "antigravity", "external_session_id": "novel-new-chat", "cwd": str(work_novel)},
    )
    resp.raise_for_status()
    after_novel = (await client.get("/api/v1/projects")).raise_for_status().json()
    assert after_novel["latest_active"]["project_id"] == s_novel.project_id
    assert after_novel["projects"][0]["project_id"] == s_novel.project_id

    # 3. User switches back to existing chat-code-1 in SampleCodeRepo (resumed session, no transcript change)
    await asyncio.sleep(0.02)
    await client.post(
        "/internal/hook/session-start",
        json={"harness": "antigravity", "external_session_id": "chat-code-1", "cwd": str(work_code)},
    )
    after_resume = (await client.get("/api/v1/projects")).raise_for_status().json()
    assert after_resume["latest_active"]["project_id"] == s_code.project_id
    assert after_resume["projects"][0]["project_id"] == s_code.project_id

    # 4. Internal worker hook in SampleNovel MUST NOT hijack workspace focus
    worker_sid = engine.repo.harness_session_id(s_novel.project_id, s_novel.git_branch, "antigravity", "worker-1")
    engine.repo.mark_session_internal_worker(worker_sid)
    await asyncio.sleep(0.02)
    await client.post(
        "/internal/hook/session-start",
        json={"harness": "antigravity", "external_session_id": "worker-1", "cwd": str(work_novel)},
    )
    after_worker = (await client.get("/api/v1/projects")).raise_for_status().json()
    assert after_worker["latest_active"]["project_id"] == s_code.project_id

    # 5. MemCard plugin directory & WindowsApps install dir MUST be ignored by hooks and never registered
    fake_home = tmp_path / "fake_user_home"
    plugin_dir = fake_home / ".gemini" / "config" / "plugins" / "memcard"
    plugin_dir.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    assert is_non_project_dir(plugin_dir, memcard_home=home) is True
    assert is_non_project_dir(home, memcard_home=home) is True
    assert is_non_project_dir(work_novel, memcard_home=home) is False

    r_plugin = await client.post(
        "/internal/hook/session-start",
        json={"harness": "antigravity", "external_session_id": "ghost-plugin", "cwd": str(plugin_dir)},
    )
    assert r_plugin.raise_for_status().json()["inject_text"] == ""
    pids = [p["project_id"] for p in engine.repo.list_projects()]
    assert set(pids) == {s_code.project_id, s_novel.project_id}


@pytest.mark.asyncio
async def test_memcard_panel_cwd_none_uses_mcp_roots_and_latest_active_over_stale_process_cwd(
    live_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    engine, manager, client, work_code, work_novel, _, home = live_env
    s_code = manager.init_project(work_code)
    s_novel = manager.init_project(work_novel)

    # Simulate SampleNovel becoming active via real SessionStart hook
    await client.post(
        "/internal/hook/session-start",
        json={"harness": "antigravity", "external_session_id": "novel-1", "cwd": str(work_novel)},
    )

    # Simulate long-lived `memcard mcp --app` process whose startup os.getcwd() is STILL stale SampleCodeRepo!
    monkeypatch.chdir(work_code)
    srv = create_mcp_server(enable_mcp_app=True, memcard_home=str(home))

    # Schema check: adding optional Context MUST NOT leak `ctx` into memcard_panel inputSchema
    tools = {t.name: t for t in await srv.list_tools()}
    assert set(tools["memcard_panel"].inputSchema.get("properties", {}).keys()) == {"cwd", "branch"}

    # Sidebar launch (`cwd=None`): MUST select latest_active (SampleNovel), NOT stale process cwd (SampleCodeRepo)!
    panel_default = (await srv.call_tool("memcard_panel", {})).structuredContent
    assert panel_default["active_project_id"] == s_novel.project_id
    assert panel_default["active_branch"] == s_novel.git_branch

    # Explicit `cwd` argument MUST still match that explicit project
    panel_explicit = (await srv.call_tool("memcard_panel", {"cwd": str(work_code)})).structuredContent
    assert panel_explicit["active_project_id"] == s_code.project_id

    # MCP Roots (`roots/list`) takes #1 priority when host exposes open workspace (even before any hook fires!)
    await asyncio.sleep(0.02)
    await client.post(
        "/internal/hook/session-start",
        json={"harness": "antigravity", "external_session_id": "code-1", "cwd": str(work_code)},
    )
    fake_ctx = SimpleNamespace(
        session=SimpleNamespace(
            list_roots=lambda: asyncio.sleep(
                0, result=SimpleNamespace(roots=[SimpleNamespace(uri=work_novel.as_uri())])
            )
        )
    )
    resolved_roots = await _resolve_mcp_root_paths(fake_ctx)
    assert resolved_roots == [work_novel.resolve()]

    # Patch `_resolve_mcp_root_paths` to verify end-to-end root selection in memcard_panel({})
    async def _fake_roots(_ctx):
        return [work_novel.resolve()]

    monkeypatch.setattr("episodic_ctx.mcp_server.app_bridge._resolve_mcp_root_paths", _fake_roots)
    panel_from_roots = (await srv.call_tool("memcard_panel", {})).structuredContent
    assert panel_from_roots["active_project_id"] == s_novel.project_id

    # Calling memcard_status without cwd from plugin directory falls back to latest_active (NEVER creates `memcard` slot!)
    fake_home = tmp_path / "home_for_plugin"
    plugin_dir = fake_home / ".gemini" / "config" / "plugins" / "memcard"
    plugin_dir.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.chdir(plugin_dir)
    status_out = await dispatch(engine, manager, "memcard_status", {})
    assert status_out["project_id"] == s_code.project_id
    assert all("memcard" != p["repo_slug"] for p in engine.repo.list_projects())


@pytest.mark.asyncio
async def test_delete_project_api_cascade_csrf_409_and_strict_filesystem_safety(live_env, tmp_path: Path):
    engine, manager, client, work_code, work_novel, work_empty, home = live_env
    s_code = manager.init_project(work_code)
    s_empty = manager.init_project(work_empty)
    s_local = manager.init_project(work_novel, local=True)

    # Seed data across SQLite tables & Global Hub to verify full project cascade + Global Hub survival
    manager.save_global_canon("## all\n- Keep global canon safe")
    empty_sess = engine.repo.find_or_create_harness_session(
        s_empty.project_id, s_empty.git_branch, "antigravity", "empty-chat"
    )
    engine.repo.append_turn(empty_sess.session_id, "test", "reply")
    engine.repo.save_antigravity_hook_state(empty_sess.session_id, compact_epoch=1, compact_offset=42)
    engine.repo.record_audit_event(empty_sess.session_id, "test_ev", {"ok": True})
    engine.repo.record_workspace_focus(s_empty.project_id, s_empty.git_branch, "antigravity")
    manager.add_pinned_rule(s_empty, "temp rule")
    assert s_empty.ledger_dir.is_dir()

    # 1. CSRF check (403 on wrong token) & 404 on unknown project
    bad_tok = await client.delete(f"/api/v1/projects/{s_empty.project_id}", headers={"X-MemCard-Token": "wrong"})
    assert bad_tok.status_code == 403
    assert (await client.delete("/api/v1/projects/nonexistent_00000000")).status_code == 404

    # 2. Task track header blocks whole-project deletion (403)
    tracked = await client.delete(
        f"/api/v1/projects/{s_empty.project_id}",
        headers={"X-MemCard-Token": "tok-sec", "X-MemCard-Task-Track": "lane-a"},
    )
    assert tracked.status_code == 403

    # 3. In-flight fold blocks deletion (409)
    engine._in_flight_folds.add(empty_sess.session_id)
    try:
        busy = await client.delete(f"/api/v1/projects/{s_empty.project_id}")
        assert busy.status_code == 409
    finally:
        engine._in_flight_folds.discard(empty_sess.session_id)

    # 4. Successful delete of global-mode project: SQLite + ledger dir wiped, workspace & Global Hub untouched!
    res = (await client.delete(f"/api/v1/projects/{s_empty.project_id}")).raise_for_status().json()
    assert res["deleted"] is True
    assert res["project_id"] == s_empty.project_id
    assert res["removed_ledger_dir"] is True
    assert not s_empty.ledger_dir.exists()
    assert (work_empty / "readme.txt").read_text(encoding="utf-8") == "keep my workspace file!\n"
    assert "Keep global canon safe" in manager.load_global_canon()

    with engine.repo._connect() as conn:
        for table in ("projects", "sessions", "pin_proposals", "branch_handoffs", "branch_claims", "workspace_focus"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table} WHERE project_id=?", (s_empty.project_id,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM turns WHERE session_id=?", (empty_sess.session_id,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM audit_events WHERE session_id=?", (empty_sess.session_id,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM antigravity_hook_state WHERE session_id=?", (empty_sess.session_id,)).fetchone()[0] == 0

    # 5. Local-mode project delete via MCP App bridge (`dispatch_app_api`): removes `.memcard/` ONLY, keeps `ch1.md`!
    assert (work_novel / ".memcard" / "project.json").is_file()
    bridged = await dispatch_app_api("DELETE", f"/api/v1/projects/{s_local.project_id}", memcard_home=str(home))
    assert bridged["deleted"] is True
    assert bridged["removed_ledger_dir"] is True
    assert not (work_novel / ".memcard").exists()
    assert (work_novel / "ch1.md").read_text(encoding="utf-8") == "# Chapter 1\n"

    # Remaining project list only has s_code
    remaining = (await client.get("/api/v1/projects")).raise_for_status().json()["projects"]
    assert [p["project_id"] for p in remaining] == [s_code.project_id]


@pytest.mark.asyncio
async def test_panel_html_delete_project_modal_and_m2_rollover_pure_dom_framework(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _run_panel_node(r"""
    // 1. Pre-M2 backend (no rollover_tickets field): M2 rollover section stays hidden gracefully
    assert.equal($('rollover-section').hidden, true);

    // 2. Delete Project modal on NON-EMPTY project requires ack checkbox before enabling confirm
    snapshot.cards = [{episode_id:'ep_001', session_id:'s1', topic:'t', confirmed:['a'], constraints:[], rejected:[], open_questions:[], entities:[], source_harness:'antigravity'}];
    snapshot.tasks = [{id:'t1', text:'open task', priority:'P1', status:'open'}];
    snapshot.pinned_canon = '- invariant';
    renderOverview(snapshot);
    follow.checked = true;

    $('delete-project').onclick();
    assert.equal($('delete-project-modal').hidden, false);
    assert.equal(canFollow(), false);
    assert.equal($('delete-project-ack-row').hidden, false);
    assert.equal($('delete-project-confirm').disabled, true);
    assert.match($('delete-project-safe-note').textContent, /NEVER touched/);

    // Escape closes modal cleanly
    keydown({key:'Escape', preventDefault(){}});
    assert.equal($('delete-project-modal').hidden, true);

    // Reopen, check ack, verify confirm enables
    $('delete-project').onclick();
    $('delete-project-ack').checked = true;
    $('delete-project-ack').onchange();
    assert.equal($('delete-project-confirm').disabled, false);
    $('delete-project-cancel').onclick();
    assert.equal($('delete-project-modal').hidden, true);

    // 3. Delete Project modal on EMPTY project: ack hidden, confirm enabled immediately, deletes & switches to next project
    const calls = [];
    const origReq = window.MEMCARD_BRIDGE.request;
    let projectList = [
      {project_id:'empty_slot', display_name:'EmptyDemoSlot', canonical_root:'D:\\EmptyDemoSlot', branches:['default']},
      {project_id:'real_slot', display_name:'SampleNovel', canonical_root:'D:\\SampleNovel', branches:['default']},
    ];
    window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
      calls.push({path, method: opt.method || 'GET', body: opt.body ? JSON.parse(opt.body) : null});
      if (path === '/api/v1/projects/empty_slot' && opt.method === 'DELETE') {
        projectList = projectList.filter(p => p.project_id !== 'empty_slot');
        return {deleted: true, project_id: 'empty_slot', removed_ledger_dir: true};
      }
      if (path === '/api/v1/projects') {
        return {projects: projectList, latest_active: projectList[0] ? {project_id: projectList[0].project_id, git_branch: 'default', updated_at: '2026-12-25'} : null};
      }
      if (path.includes('/projects/empty_slot/overview')) {
        return {...structuredClone(snapshot), project_id:'empty_slot', display_name:'EmptyDemoSlot', git_branch:'default',
                pinned_canon:'', head_text:'', tasks:[], cards:[],
                branch_context:{...snapshot.branch_context, total_active_turns:0, current_active_turns:0, active_sessions:[]}};
      }
      if (path.includes('/projects/real_slot/overview')) {
        return {...structuredClone(snapshot), project_id:'real_slot', display_name:'SampleNovel', git_branch:'default',
                rollover_tickets: [],
                branch_context:{...snapshot.branch_context, current_session_id:'mc_novel_1', active_sessions:[
                  {session_id:'mc_novel_1', source_harness:'antigravity', display_label:'Chapter 12', active_turns:3, folded_cards:1, current_context_tokens:120000}
                ]}};
      }
      if (path === '/api/v1/projects/real_slot/rollover/prepare' && opt.method === 'POST') {
        const b = JSON.parse(opt.body);
        const tk = {
          ticket_id:'rtk_001', project_id:'real_slot', git_branch:b.branch,
          source_harness:'antigravity', target_harness:b.target_harness,
          mother_sid:b.mother_sid, target_turn_id:3, last_archived_episode_id:'ep_001',
          status:'READY', expires_at:'2026-12-25T12:30:00Z',
          hot_working_set:{goal:'Finish chapter 12 dialogue', changed_files:['ch12.md'], recent_errors:['Continuity warning']},
        };
        return {ticket: tk, tickets: [tk]};
      }
      if (path.startsWith('/api/v1/projects/real_slot/rollover/tickets/rtk_001') && opt.method === 'DELETE') {
        return {cancelled: true, ticket_id: 'rtk_001', tickets: []};
      }
      return origReq(path, opt);
    };

    await loadProjects({projects: projectList, active_project_id: 'empty_slot', active_branch: 'default'});
    assert.equal(project.value, 'empty_slot');
    $('delete-project').onclick();
    assert.equal($('delete-project-ack-row').hidden, true);
    assert.equal($('delete-project-confirm').disabled, false);
    await $('delete-project-confirm').onclick();
    assert.equal($('delete-project-modal').hidden, true);
    assert.ok(calls.some(c => c.path === '/api/v1/projects/empty_slot' && c.method === 'DELETE'));
    assert.equal(project.value, 'real_slot');
    assert.match($('notice').textContent, /EmptyDemoSlot/);

    // 4. M2 Rollover Pure-DOM UI Framework: visible when rollover_tickets is an array, prepares & cancels tickets cleanly
    assert.equal($('rollover-section').hidden, false);
    assert.equal($('rollover-mother-select').value, 'mc_novel_1');
    $('rollover-target-select').value = 'codex';
    await $('rollover-prepare-btn').onclick();
    const prepCall = calls.find(c => c.path === '/api/v1/projects/real_slot/rollover/prepare');
    assert.ok(prepCall);
    assert.deepEqual(prepCall.body, {branch: 'default', mother_sid: 'mc_novel_1', target_harness: 'codex'});
    assert.equal($('rollover-badge').hidden, false);
    assert.match(content($('rollover-tickets-list')), /rtk_001/);
    assert.match(content($('rollover-tickets-list')), /Finish chapter 12 dialogue/);
    assert.match(content($('rollover-tickets-list')), /ch12\.md/);

    // Bilingual switch updates rollover & delete labels cleanly
    $('lang-toggle').onclick();
    assert.equal($('delete-project').textContent, '删除');
    assert.equal($('rollover-title').textContent, '定向无损换舱');
    assert.equal($('rollover-prepare-btn').textContent, '准备换舱');
    assert.match(content($('rollover-tickets-list')), /待认领/);

    // Cancel active rollover ticket
    const cancelBtn = findBtn($('rollover-tickets-list'), '取消票据');
    assert.ok(cancelBtn);
    await cancelBtn.onclick();
    assert.ok(calls.some(c => c.path.startsWith('/api/v1/projects/real_slot/rollover/tickets/rtk_001') && c.method === 'DELETE'));
    assert.equal($('rollover-badge').hidden, true);
    assert.equal($('rollover-tickets-list').children.length, 0);

    // 5. Refresh syncs live /projects and purges any project deleted elsewhere
    projectList = [{project_id:'real_slot', display_name:'SampleNovel', canonical_root:'D:\\SampleNovel', branches:['default']}];
    await $('refresh-btn').onclick();
    assert.deepEqual(projects.map(p => p.project_id), ['real_slot']);
    """)

    # 6. Stale replayed `ui/notifications/tool-result` MUST NEVER resurrect a deleted project in MCP App mode
    script = UI_PANEL_PATH.read_text("utf-8").split("<script>")[1].split("</script>")[0]
    stale_replay_js = r"""
const assert = require('node:assert/strict');
let listener;
const nodes = new Map();
function makeNode(id){
  return {
    id, style:{}, children:[], options:[], hidden:false, value:'', textContent:'', disabled:false, checked:false,
    append(...xs){this.children.push(...xs)},
    replaceChildren(...xs){this.children=[...xs]; this.options=[]},
    add(o){this.options.push(o); if(!this.value)this.value=o.value;}
  };
}
const document = {
  documentElement:{dataset:{memcardMode:'mcp-app'}, style:{setProperty(){}}},
  getElementById(id){if(!nodes.has(id))nodes.set(id,makeNode(id)); return nodes.get(id);},
  querySelectorAll:()=>[],
  createElement(tag){return makeNode(tag);},
};
function Option(label,value){return {textContent:label,value};}
const liveProjects = [
  {project_id:'p_live', display_name:'SampleNovel', canonical_root:'D:\\SampleNovel', branches:['default']},
];
const staleReplay = {
  projects:[
    {project_id:'p_deleted', display_name:'memcard', canonical_root:'C:\\plugins\\memcard', branches:['default']},
    ...liveProjects,
  ],
  active_project_id:'p_deleted',
  active_branch:'default',
};
let resolveProjectsCall;
const window = {
  addEventListener(k,l){if(k==='message')listener=l;},
  parent:{
    postMessage(msg){
      if(msg.id===undefined)return;
      if(msg.method==='ui/initialize'){
        queueMicrotask(()=>listener({source:window.parent, data:{jsonrpc:'2.0', id:msg.id, result:{hostCapabilities:{}}}}));
      } else if(msg.method==='tools/call' && msg.params?.name==='memcard_app_api'){
        const p = msg.params.arguments.path;
        if(p==='/api/v1/projects'){
          const reply = ()=>listener({source:window.parent, data:{jsonrpc:'2.0', id:msg.id, result:{structuredContent:{projects:liveProjects, latest_active:{project_id:'p_live', git_branch:'default', updated_at:'2026-12-26'}}}}});
          if(!resolveProjectsCall){ resolveProjectsCall = reply; }
          else queueMicrotask(reply);
        } else {
          queueMicrotask(()=>listener({source:window.parent, data:{jsonrpc:'2.0', id:msg.id, result:{structuredContent:{
            project_id:'p_live', git_branch:'default', branch_dir:'d', head_text:'', pinned_canon:'',
            pinned_sha256:'A', head_sha256:'B', state_version:'1', card_language:'auto',
            in_flight_folds:[], tasks:[], cards:[], proposals:[], rhythm:[], quota:{main_session_tokens:0},
            branch_context:{active_sessions:[], total_active_turns:0, context_window_tokens:1000}
          }}}}));
        }
      }
    }
  }
};
""" + script + r"""
setImmediate(async()=>{
  // Case A: stale tool-result arrives BEFORE initial live /projects finishes
  listener({source:window.parent, data:{jsonrpc:'2.0', method:'ui/notifications/tool-result', params:{structuredContent:staleReplay}}});
  await new Promise(r=>setTimeout(r, 10));
  assert.deepEqual(projects.map(p=>p.project_id), ['p_deleted', 'p_live']);
  resolveProjectsCall();
  await new Promise(r=>setTimeout(r, 25));
  assert.deepEqual(projects.map(p=>p.project_id), ['p_live']);
  assert.equal(project.value, 'p_live');

  // Case B: stale tool-result replays AFTER live /projects already loaded -> MUST NOT resurrect p_deleted!
  listener({source:window.parent, data:{jsonrpc:'2.0', method:'ui/notifications/tool-result', params:{structuredContent:staleReplay}}});
  await new Promise(r=>setTimeout(r, 25));
  assert.deepEqual(projects.map(p=>p.project_id), ['p_live']);
  assert.equal(project.value, 'p_live');
});
"""
    subprocess.run(["node", "--unhandled-rejections=strict", "-"], input=stale_replay_js, encoding="utf-8", timeout=12, check=True)

    # Verify all 6 locked compatibility gates + version sync
    assert __version__ == "0.4.1"
    s8 = create_mcp_server(enable_mcp_app=False)
    s11 = create_mcp_server(enable_mcp_app=True)
    assert tuple(t.name for t in await s8.list_tools()) == MCP_TOOL_NAMES
    assert set(t.name for t in await s11.list_tools()) == set(MCP_TOOL_NAMES) | set(MCP_APP_TOOL_NAMES)

    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path / "doc_home"))
    doc_res = await asyncio.to_thread(CliRunner().invoke, cli_app, ["doctor", "--json", "--cwd", str(tmp_path)])
    assert doc_res.exit_code == 0, doc_res.output
    assert set(json.loads(doc_res.stdout)["checks"]) == {
        "daemon", "clis", "hooks", "recursion_breaker", "backend", "ledger"
    }

    html = UI_PANEL_PATH.read_text(encoding="utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html
    assert html.count("setInterval(") == html.count("window.setInterval(pollOverview,5000)") == 1
    assert 'class="header-inner"' in html
    assert 'class="header-top-row"' in html
    assert 'class="header-project-bar"' in html
    assert 'id="delete-project" type="button" class="btn-sm btn-danger-outline"' in html

    src_root = Path(__file__).resolve().parents[1] / "src" / "episodic_ctx"
    hook_tree = ast.parse((src_root / "hook_entry.py").read_text(encoding="utf-8"))
    top_imports = set()
    for node in hook_tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module)
    assert top_imports <= {"__future__", "os", "sys"}

    violations = []
    for py in src_root.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                has_tx = any(
                    isinstance(item.context_expr, ast.Call)
                    and ast.unparse(item.context_expr.func).split(".")[-1] in ("fold_transaction", "transaction")
                    for item in node.items
                )
                if has_tx:
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Await):
                            violations.append(f"{py.name}:{sub.lineno}")
    assert violations == []

    assert CODEX_HOOK_COMMANDS == {
        "SessionStart": "memcard hook codex session-start",
        "UserPromptSubmit": "memcard hook codex user-prompt-submit",
        "PreCompact": "memcard hook codex pre-compact",
        "Stop": "memcard hook codex stop",
    }
    assert len(compute_code_build_id()) == 12
