"""Offline Stage 2.4 acceptance. All transcripts, ledgers and host profiles are synthetic."""
import ast
import json
import re
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from episodic_ctx.cli_memcard import app
from episodic_ctx.daemon import lifecycle
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.harnesses import AntigravityAdapter, ClaudeCodeAdapter, CodexAdapter
from episodic_ctx.harnesses.base import parse_log
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS
from episodic_ctx.mcp_server.app_bridge import commit_card_direct, render_mcp_app_html
from episodic_ctx.mcp_server.server import MCP_TOOL_NAMES, call_tool, create_mcp_server
from episodic_ctx.storage.sqlite_repo import resolve_project_display_names
from test_v03_daemon_mcp_ui import env
from test_v03_stage23_ux_and_windows_polish import NODE, run_panel


def test_restore_edit_save_and_unrelated_force():
    run_panel(r"""
    pin.value='draft';pin.oninput();await saveCanonBtn.onclick();
    await click('restore');pin.value='merged';pin.oninput();await saveCanonBtn.onclick();
    assert.equal(writes.at(-1).text,'merged');assert.equal(bar.children.length,0);
    conflict=true;pin.value='old';pin.oninput();await saveCanonBtn.onclick();
    pin.value='new typing';pin.oninput();await click('force');
    assert.equal(pin.value,'new typing');assert.ok(dirty);
    """)


def test_reset_rhythm_clears_draft():
    run_panel(r"""
    conflict=false;
    const key='/rhythm/general/lock', ti=editors.get(key).t_hat;
    ti.value='50';ti.oninput();
    const controls=$('rhythm-status').children[0].children[1];
    await controls.children.find(n=>n.textContent==='Reset').onclick();
    assert.equal(edits.has(key),false);assert.equal(dirty,false);
    assert.equal(editors.get(key).t_hat.value,'4.0');
    """)


def test_language_precedence_and_storage():
    script = UI_PANEL_PATH.read_text("utf8").split("<script>")[1].split("</script>")[0]
    program = NODE + """
    const navigator={language:'zh-CN'};
    let saved=null;
    const localStorage={getItem:k=>saved,setItem:(k,v)=>{assert.equal(k,'memcard_lang');saved=v}};
    """ + script + """
    setImmediate(()=>{
      assert.equal(lang,'en');assert.equal($('lang-toggle').textContent,'中文');
      $('lang-toggle').onclick();assert.equal(saved,'zh');assert.equal(detectInitialLang(),'zh');
      window.location={search:'?lang=en'};assert.equal(detectInitialLang(),'en');
      $('lang-toggle').onclick();assert.equal(saved,'en');
    });
    """
    subprocess.run(["node", "--unhandled-rejections=strict", "-"], input=program,
                   encoding="utf8", check=True, timeout=8)


def test_install_language_options(monkeypatch, tmp_path):
    seen = []
    install = AntigravityAdapter.install

    def capture(self, **kwargs):
        seen.append(kwargs["lang"])
        return install(self, **kwargs)

    monkeypatch.setattr(AntigravityAdapter, "install", capture)
    for opt in ([], ["--lang", "zh"], ["--lang", "bilingual"]):
        result = CliRunner().invoke(app, ["install", "--target", "antigravity", "--dry-run",
                                          "--workspace", str(tmp_path), *opt])
        assert result.exit_code == 0, result.output
    assert seen == ["en", "zh", "bilingual"]


def test_directory_disambiguation_and_alias(tmp_path):
    rows = []
    for parent in ("one/work", "two/work", "demo"):
        root = tmp_path / parent / "MyApp"
        root.mkdir(parents=True)
        rows.append(dict(project_id=f"p_{len(rows):04}", canonical_root=str(root), repo_slug="myapp"))
    names = resolve_project_display_names(rows)
    assert [r["display_name"] for r in names] == ["MyApp (work) · 0000", "MyApp (work) · 0001", "MyApp (demo)"]
    rows[0]["display_name"] = "Custom"
    assert resolve_project_display_names(rows)[0]["display_name"] == "Custom"


async def test_alias_auth_validation_and_reset(env):
    _, m, c, p = env
    s = m.init_project(p["cwd"])
    base = f"/api/v1/projects/{s.project_id}"
    path = base + "/display-name"
    req = c.build_request("PUT", path, json={"display_name": "forbidden"})
    del req.headers["X-MemCard-Token"]
    assert (await c.send(req)).status_code == 403
    assert (await c.put(path, json={"display_name": "x"*81})).status_code == 422
    for alias, expected in [("  New\n   Name  ", "New Name"), ("", "work")]:
        assert (await c.put(path, json={"display_name": alias})).json()["display_name"] == expected
        m.init_project(p["cwd"])
        assert (await c.get(base+"/overview")).json()["display_name"] == expected
        assert (await c.get("/api/v1/projects")).json()["projects"][0]["display_name"] == expected


async def test_session_label_priority(env):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "abcdefghijklmnop").session_id

    def label():
        return m.repo.branch_session_stats(s.project_id, s.git_branch)[0]["display_label"]

    assert label() == "abcdefghijkl"
    m.repo.append_turn(sid, "<USER_REQUEST>Foo\n Bar</USER_REQUEST><ADDITIONAL_METADATA>omit</ADDITIONAL_METADATA>", "ok")
    assert label() == "Foo Bar"
    for topic in ("First", "Latest"):
        await commit_card_direct(e, m, dict(cwd=p["cwd"], session_id=sid, source_harness="codex", topic=topic))
        assert label() == topic


def test_readable_dropdowns_and_rename():
    run_panel(r"""
    snapshot.branch_context.active_sessions[0].display_label='Readable';
    const data={projects:[{project_id:'p',display_name:'Alias',canonical_root:'root',branches:['main']}]};
    await loadProjects(data);
    assert.equal(project.children[0].textContent,'Alias');assert.equal(project.value,'p');
    assert.match(project.children[0].title,/root.*p/);
    const opt=$('session-filter').children.find(o=>o.value==='s0');
    assert.match(opt.textContent,/Readable/);assert.equal(opt.title,'s0');
    $('rename-project').onclick();$('rename-input').value='Later';conflict=false;
    await $('rename-save').onclick();assert.deepEqual(writes.at(-1),{display_name:'Later'});
    """)


def parse(tmp_path, events):
    path = tmp_path/"synthetic.jsonl"
    path.write_bytes(b"".join(json.dumps(event).encode()+b"\n" for event in events))
    return parse_log(path, "s", 0, 1, 1.0)


def test_planner_latest_step_and_reset(tmp_path):
    steps = [dict(type="planner_response", input_tokens=i, output_tokens=5, cache_read_tokens=100000)
             for i in range(1, 74)]
    result = parse(tmp_path, steps)
    assert result.host_delta_tokens == 73*100005 + sum(range(1, 74))
    assert result.host_context_tokens == 100078
    steps.append(dict(type="planner_response", input_tokens=100, tool_calls=[dict(name="update_running_summary")]))
    compact = parse(tmp_path, steps)
    assert compact.host_context_tokens == 0 and compact.host_delta_tokens == result.host_delta_tokens + 100
    assert parse(tmp_path, steps+[steps[0]]).host_context_tokens == 100006


def test_claude_and_codex_steps_compaction_and_tail(tmp_path):
    steps = [dict(message=dict(role="assistant", usage=dict(input_tokens=i, cache_read_input_tokens=4,
                                                           cache_creation_input_tokens=2, output_tokens=1)))
             for i in (10, 20)]
    result = parse(tmp_path, steps)
    assert (result.host_context_tokens, result.host_delta_tokens) == (27, 44)
    assert parse(tmp_path, steps+[dict(isCompactSummary=True)]).host_context_tokens == 0

    def count(n):
        return dict(type="event_msg", payload=dict(type="token_count", info=dict(
            last_token_usage=dict(total_tokens=n), total_token_usage=dict(total_tokens=9000))))

    result = parse(tmp_path, [count(15), count(20), dict(type="user", content="unfinished"), count(80)])
    assert (result.host_context_tokens, result.host_total_tokens) == (20, 9000)
    assert parse(tmp_path, [count(15), dict(type="context_compacted")]).host_context_tokens == 0


async def test_current_context_and_cumulative_quota(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "abc").session_id
    m.repo.append_turn(sid, "a", "b", prose_token_estimate=30, io_token_estimate=4)
    m.repo.update_session_host_tokens(sid, total_tokens=18000000, context_tokens=142000)
    data = (await c.get(f"/api/v1/projects/{s.project_id}/overview")).json()
    ctx = data["branch_context"]
    assert ctx["current_context_tokens"] == 142000
    assert ctx["context_usage_pct"] == round(14200000/e.config.orchestration.context_window_tokens, 1)
    assert ctx["total_main_tokens"] == data["quota"]["main_session_tokens"] == 18000000
    m.repo.update_session_host_tokens(sid, reset_context=True)
    assert m.repo.branch_session_stats(s.project_id, s.git_branch)[0]["current_context_tokens"] == 34
    run_panel(r"""
    const x=snapshot.branch_context;
    Object.assign(x,{current_context_tokens:142000,context_window_tokens:200000,context_usage_pct:71,total_main_tokens:18000000});
    snapshot.quota.main_session_tokens=18000000;renderOverview(snapshot);
    const status=$('branch-context-status');
    assert.match(content(status),/Current Context: 142k \/ 200k \(71%\)/);
    assert.equal(status.children.find(n=>n.tag==='progress').value,71);
    assert.doesNotMatch(content(status),/18000000/);
    assert.match(content($('quota-status')), /Cumulative Session Tokens 18000000/);
    """)


async def test_preview_is_read_only_and_scoped(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"], task_track="red")
    other = m.init_project(p["cwd"], task_track="blue")
    m.save_branch_state(s, head_text="red head")
    for scope in (s, other):
        sid = m.repo.find_or_create_harness_session(scope.project_id, scope.git_branch, "antigravity", "session").session_id
        for i in range(7):
            m.repo.append_turn(sid, f"<USER_REQUEST>{scope.task_track} {i}</USER_REQUEST>", "x"*200,
                               prose_token_estimate=30, io_token_estimate=4)
    url = f"/api/v1/projects/{s.project_id}/active-preview"
    headers = {"X-MemCard-Task-Track": "red"}
    assert (await c.get(url, params={"branch": other.git_branch}, headers=headers)).status_code == 404

    def stamps():
        return {f: f.stat().st_mtime_ns for f in s.ledger_dir.rglob("*")}

    before = stamps()
    data = (await c.get(url, params={"branch": s.git_branch}, headers=headers)).json()
    assert before == stamps()
    assert [t["user_preview"] for t in data["active_turns"]] == [f"red {i}" for i in range(6, 1, -1)]
    assert len(data["active_turns"][0]["assistant_preview"]) == 160
    assert "red head" in data["handoff_preview"]["inject_text"]
    assert data["handoff_preview"]["estimated_tokens"] > 0
    progress = data["rhythm_progress"]
    assert progress["turns_ratio"] == 7/progress["t_hat"]
    assert progress["prose_ratio"] == 210/progress["k_hat"]
    assert not data["can_auto_fold"] and "memcard_commit_card" in data["fold_hint"]


def test_preview_lazy_dom_and_fold():
    run_panel(r"""
    let reads=0,folded=false;
    const normal=window.MEMCARD_BRIDGE.request;
    window.MEMCARD_BRIDGE.request=async(path,opt)=>{
      if(path.includes('/active-preview')){
        reads++;return {active_turns:[{turn_id:9,display_label:'Title',user_preview:'question',assistant_preview:'answer'}],
          handoff_preview:{inject_text:'packet body',estimated_tokens:120}};
      }
      if(path.endsWith('/tools/memcard_fold')){
        assert.equal(JSON.parse(opt.body).session_id,'s0');folded=true;return {};
      }
      return normal(path,opt);
    };
    Object.assign(snapshot,{can_auto_fold:true,fold_session_id:'s0'});renderOverview(snapshot);
    const children=$('branch-context-status').children;
    const details=children.filter(n=>n.tag==='details');assert.equal(reads,0);
    for(const item of details){item.open=true;await item.ontoggle()}
    assert.match(content(details[0]),/User: question\n\nAssistant: answer/);
    assert.match(content(details[1]),/120 tok.*packet body/);assert.equal(reads,1);
    await children.find(n=>n.textContent==='Fold Now').onclick();assert.ok(folded);
    """)


def test_conflict_diff_latest_and_draft():
    run_panel(r"""
    pin.value='local';pin.oninput();await saveCanonBtn.onclick();
    assert.match(content(bar),/Latest Saved[\s\S]*- incoming[\s\S]*Your Draft[\s\S]*\+ local/);
    await click('close');conflict=true;
    head.value='local head';head.oninput();await saveHeadBtn.onclick();
    assert.match(content(bar),/- head[\s\S]*\+ local head/);
    """)


async def test_build_fingerprint_surfaces_and_warning(env):
    _, m, c, p = env
    s = m.init_project(p["cwd"])
    build = lifecycle.compute_code_build_id()
    assert re.fullmatch("[a-f0-9]{12}", build)
    assert (await c.get("/health")).json()["build_id"] == build
    assert (await c.get(f"/api/v1/projects/{s.project_id}/overview")).json()["daemon_build_id"] == build
    assert build in (await c.get("/ui")).text
    assert "__MEMCARD_DISK_BUILD_ID__" not in render_mcp_app_html()
    state = lifecycle.DaemonState(123, "127.0.0.1", 8787, "a"*64)
    lifecycle.write_daemon_state(state, memcard_home=m.memcard_home)
    assert lifecycle.read_daemon_state(memcard_home=m.memcard_home).build_id == build
    run_panel(r"""
    window.MEMCARD_DISK_BUILD_ID='new';snapshot.daemon_build_id='old';renderOverview(snapshot);
    const warning=$('build-warning');assert.equal(warning.hidden,false);
    assert.match(content(warning),/memcard daemon restart/);
    snapshot.daemon_build_id='new';renderOverview(snapshot);assert.equal(warning.hidden,true);
    """)


async def test_status_online_and_offline(tmp_path, monkeypatch):
    home = tmp_path/"home"
    for state in (None, SimpleNamespace(base_url="http://127.0.0.1:8787")):
        monkeypatch.setattr(lifecycle, "live_state", lambda home, state=state: state)
        status = await call_tool("memcard_status", {"cwd": str(tmp_path)}, memcard_home=str(home))
        assert status["ui_url"] == (state.base_url+"/ui" if state else None)
    tools = await create_mcp_server().list_tools()
    assert len(tools) == 8 and {t.name for t in tools} == set(MCP_TOOL_NAMES)


async def test_codex_native_app_commit(tmp_path):
    server = create_mcp_server(enable_mcp_app=True, default_harness="codex", memcard_home=str(tmp_path/"home"))
    assert len(await server.list_tools()) == 11
    result = await server.call_tool("memcard_commit_card", {"topic": "Native", "cwd": str(tmp_path)})
    assert result[1]["card"]["source_harness"] == "codex"


@pytest.mark.parametrize("adapter,host", [(CodexAdapter, "codex"), (ClaudeCodeAdapter, "claude_code")])
def test_install_switches_and_removes_managed_entries(tmp_path, adapter, host):
    instance = adapter(home_dir=tmp_path)
    commands = CODEX_HOOK_COMMANDS.copy()
    hooks = None
    for enabled in (False, True, True, False, False, True):
        instance.install(enable_app=enabled)
        if host == "codex":
            data = tomllib.loads(instance.config_toml_path.read_text("utf8"))
            entry = data["mcp_servers"]["memcard"]
            assert entry["env_vars"] == ["MEMCARD_HOME"]
            hooks = hooks or instance.hooks_path.read_bytes()
            assert hooks == instance.hooks_path.read_bytes() and commands == CODEX_HOOK_COMMANDS
        else:
            entry = json.loads((tmp_path/".claude.json").read_text("utf8"))["mcpServers"]["memcard"]
        assert entry["args"] == (["mcp", "--app", "--harness", host] if enabled else ["mcp"])
    instance.uninstall()
    path = instance.config_toml_path if host == "codex" else tmp_path/".claude.json"
    assert "memcard" not in path.read_text("utf8")


def test_static_panel_and_transaction_guards():
    html = UI_PANEL_PATH.read_text("utf8")
    for word in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert word not in html
    assert html.count("window.setInterval(") == 1
    for path in UI_PANEL_PATH.parents[1].rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8-sig"))):
            if isinstance(node, (ast.With, ast.AsyncWith)) and any(
                    "fold_transaction(" in ast.unparse(item.context_expr) for item in node.items):
                assert not any(isinstance(n, ast.Await) for n in ast.walk(node)), path


def test_existing_database_upgrades_twice(tmp_path):
    import sqlite3
    from episodic_ctx.storage.sqlite_repo import SQLiteRepository

    path = tmp_path/"old.db"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE projects (project_id TEXT PRIMARY KEY, repo_slug TEXT, canonical_root TEXT,
                      storage_mode TEXT, ledger_dir TEXT, created_at TEXT, updated_at TEXT)""")
        db.execute("INSERT INTO projects VALUES('p','work',?,'global',?,'a','b')", (str(tmp_path), str(tmp_path)))
    first = SQLiteRepository(path)
    assert first.list_projects()[0]["display_name"] == ""
    first.set_project_display_name("p", "Retained")
    second = SQLiteRepository(path)
    assert second.list_projects()[0]["display_name"] == "Retained"
    with second._connect() as db:
        cols = [r[1] for r in db.execute("PRAGMA table_info(sessions)")]
        assert cols.count("host_context_tokens") == 1


async def test_preview_card_and_manual_fold_on_selected_track(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"], task_track="lane")
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "abc").session_id
    m.repo.append_turn(sid, "hello", "ok")

    async def probe():
        return SimpleNamespace(available=True)

    e.backend.probe = probe
    headers = {"X-MemCard-Task-Track": "lane"}
    path = f"/api/v1/projects/{s.project_id}/active-preview"
    preview = (await c.get(path, headers=headers)).json()
    assert preview["can_auto_fold"] and preview["fold_session_id"] == sid
    response = await c.post("/api/v1/tools/memcard_fold", headers=headers, json={
        "project_id": s.project_id, "branch": s.git_branch, "session_id": sid})
    assert response.json()["card"]["session_id"] == sid
    result = (await c.get(path, headers=headers, params={"harness": "claude_code"})).json()
    assert not result["active_turns"]
    assert "auth.py" in result["handoff_preview"]["inject_text"]


def test_git_status_read_only_child_environment(monkeypatch, tmp_path):
    from episodic_ctx.harnesses.git_context import get_git_dirty_files

    monkeypatch.setenv("MEMCARD_TASK_TRACK", "synthetic")
    monkeypatch.setenv("ANTIGRAVITY_TEST_SENTINEL", "synthetic")

    def check(args, **kwargs):
        assert args[:2] == ["git", "status"]
        child = kwargs["env"]
        assert child["GIT_OPTIONAL_LOCKS"] == "0"
        assert "MEMCARD_TASK_TRACK" not in child and "ANTIGRAVITY_TEST_SENTINEL" not in child
        return SimpleNamespace(stdout=" M test.py\0")

    monkeypatch.setattr(subprocess, "run", check)
    assert get_git_dirty_files(tmp_path) == ["test.py"]


def test_audit_restore_protects_newer_merge_and_partial_card():
    run_panel(r"""
    pin.value='first';pin.oninput();await saveCanonBtn.onclick();
    pin.value='second';pin.oninput();await click('restore');
    assert.equal(pin.value,'first');assert.match(content(bar),/second/);
    pin.value='merged';pin.oninput();await saveCanonBtn.onclick();
    assert.match(content(bar),/second/);assert.doesNotMatch(content(bar),/first/);
    await click('restore');assert.equal(pin.value,'second');
    await click('close');
    const path=base+'/cards/s0/ep_001';
    conflict=true;await save(path,{confirmed:['draft'],expected_revision:1});
    editors.get(path).topic.value='different topic';editors.get(path).topic.oninput();
    await click('restore');assert.match(content(bar),/different topic/);
    """)


def test_audit_success_before_failed_refresh_drops_resolved_conflict():
    run_panel(r"""
    pin.value='mine';pin.oninput();await saveCanonBtn.onclick();await click('restore');
    const bridge=window.MEMCARD_BRIDGE, original=bridge.request;
    bridge.request=(path,opt)=>opt.method==='GET'?Promise.reject(Error('offline')):original(path,opt);
    pin.value='merged';pin.oninput();await saveCanonBtn.onclick();
    assert.equal(bar.children.length,0);assert.equal(dirty,false);
    """)


def test_audit_new_typing_uses_acknowledged_version_only():
    run_panel(r"""
    conflict=false;
    const bridge=window.MEMCARD_BRIDGE, original=bridge.request;
    let release;
    bridge.request=(path,opt)=>opt.method==='GET'?original(path,opt):new Promise(resolve=>{release=resolve});
    pin.value='sending';pin.oninput();const submit=saveCanonBtn.onclick();
    pin.value='continued';pin.oninput();
    snapshot.pinned_sha256='someone else';release({sha256:'our write'});await submit;
    assert.equal(pin.value,'continued');bridge.request=original;
    await saveCanonBtn.onclick();assert.equal(writes.at(-1).expected_sha256,'our write');
    """)


def test_audit_reset_failure_and_edit_during_unlock():
    run_panel(r"""
    const bridge=window.MEMCARD_BRIDGE, original=bridge.request;
    const input=()=>editors.get('/rhythm/general/'+(snapshot.rhythm[0].locked?'unlock':'lock')).t_hat;
    const reset=()=>$('rhythm-status').children[0].children[1].children.at(-1).onclick();
    input().value='20';input().oninput();
    bridge.request=async()=>{throw Error('offline')};await reset();
    assert.ok(dirty);renderOverview(snapshot);assert.equal(input().value,'20');
    snapshot.rhythm[0].locked=true;renderOverview(snapshot);
    assert.equal(input().value,'20');
    let release;
    bridge.request=(path,opt)=>opt.method==='GET'?original(path,opt):new Promise(resolve=>{release=resolve});
    const pending=reset();input().value='25';input().oninput();
    snapshot.rhythm[0].locked=false;release({});await pending;
    assert.equal(input().value,'25');assert.ok(dirty);assert.equal(edits.size,1);
    """)


def test_audit_collision_and_windows_case(tmp_path):
    import os
    rows = []
    for prefix in ("aaaa", "bbbb"):
        root = tmp_path / prefix / "Shared" / "CaseTest"
        root.mkdir(parents=True)
        rows.append(dict(project_id="test_"+prefix+"1234", canonical_root=os.path.normcase(str(root)),
                         repo_slug="casetest"))
    result = resolve_project_display_names(rows)
    assert all(r["display_name"].startswith("CaseTest (Shared)") for r in result)
    assert len({r["display_name"].casefold() for r in result}) == 2
    assert all("display_name" not in r for r in rows)


def test_audit_pending_compaction_rollback_and_null_boundary(tmp_path):
    pending = dict(type="user", content="pending")
    result = parse(tmp_path, [pending, dict(type="system", subtype="compact_boundary")])
    assert result.new_offset == 0 and not result.compaction_detected and result.compact_offset == 0
    result = parse(tmp_path, [dict(type="assistant", message=dict(usage=dict(input_tokens=18))),
                              dict(type="system", subtype="compact_boundary", message=None)])
    assert result.compaction_detected and result.host_context_tokens == 0
    result = parse(tmp_path, [dict(type="SYSTEM_MESSAGE", content="compacted"), pending,
                              dict(type="SYSTEM_MESSAGE", content="running_summary")])
    assert result.compaction_detected and result.compact_offset == result.new_offset


def test_audit_managed_codex_block_at_file_boundaries(tmp_path):
    adapter = CodexAdapter(home_dir=tmp_path)
    adapter.install()
    path = adapter.config_toml_path
    original = path.read_text("utf8")
    managed = original[original.index("# memcard-begin"):].strip()
    path.write_text(managed+"\n[features]\ncodex_hooks = true\n[other]\nvalue = 3\n", "utf8")
    adapter.install(enable_app=True)
    assert tomllib.loads(path.read_text("utf8"))["mcp_servers"]["memcard"]["args"][-1] == "codex"
    adapter.uninstall()
    assert tomllib.loads(path.read_text("utf8")) == {"features": {"codex_hooks": True}, "other": {"value": 3}}
    assert not adapter.uninstall().changed_files


async def test_audit_mixed_host_usage_and_empty_start(env):
    _, m, c, p = env
    s = m.init_project(p["cwd"])
    repo = m.repo

    def session(host):
        return repo.find_or_create_harness_session(s.project_id, s.git_branch, host, "shared").session_id

    ag = session("antigravity")
    repo.append_turn(ag, "a", "b", prose_token_estimate=4, io_token_estimate=1)
    repo.update_session_host_tokens(ag, context_tokens=41, delta_tokens=300)
    codex = session("codex")
    repo.update_session_host_tokens(codex, context_tokens=29, total_tokens=500)
    session("claude_code")
    url = f"/api/v1/projects/{s.project_id}/overview"
    ctx = (await c.get(url)).json()["branch_context"]
    assert (ctx["current_context_tokens"], ctx["total_main_tokens"]) == (41, 800)
    repo.update_session_host_tokens(ag, context_tokens=18, delta_tokens=18, reset_context=True)
    assert (await c.get(url)).json()["branch_context"]["current_context_tokens"] == 18
    repo.update_session_host_tokens(ag, reset_context=True)
    ctx = (await c.get(url)).json()["branch_context"]
    assert (ctx["current_context_tokens"], ctx["total_main_tokens"]) == (5, 818)


async def test_audit_truncated_transcript_drops_stale_context_only(env, tmp_path):
    _, m, c, p = env
    log = tmp_path/"synthetic.jsonl"
    events = [dict(type="USER_INPUT", content="question"*50),
              dict(type="PLANNER_RESPONSE", response="done", input_tokens=500)]
    log.write_text("".join(json.dumps(e)+"\n" for e in events), "utf8")
    p.update(harness="antigravity", transcript_path=str(log))
    await c.post("/internal/hook/pre-invocation", json=p)
    s = m.resolve_scope(p["cwd"])

    def row():
        return m.repo.branch_session_stats(s.project_id, s.git_branch)[0]

    assert row()["host_context_tokens"] == 500
    log.write_text('{"type":"USER_INPUT","content":"pending"}\n', "utf8")
    await c.post("/internal/hook/pre-invocation", json=p)
    assert row()["host_context_tokens"] == 0 and row()["host_total_tokens"] == 500


async def test_audit_preview_scoped_cold_and_cached_reads(env, monkeypatch):
    import threading
    from episodic_ctx.storage.file_ledger import FileLedger

    e, m, c, p = env
    for lane in ("red", "blue"):
        await commit_card_direct(e, m, dict(cwd=p["cwd"], task_track=lane, topic=lane+" topic",
                                            confirmed=[lane+" evidence"], state_snapshot=lane+" head",
                                            rejected=["shared rejection "+lane]))
    scope = m.resolve_scope(p["cwd"], task_track="red")
    path = f"/api/v1/projects/{scope.project_id}/active-preview"
    headers = {"X-MemCard-Task-Track": "red"}
    assert (await c.get(path, params={"branch": "unknown"})).status_code == 404
    assert (await c.get(path, headers={"X-MemCard-Task-Track": ""})).status_code == 404
    old = FileLedger._read_directory
    loop_thread = threading.get_ident()
    scans = []

    def scan(directory):
        assert threading.get_ident() != loop_thread and m.repo._transaction is None
        scans.append(directory)
        return old(directory)

    monkeypatch.setattr(FileLedger, "_read_directory", staticmethod(scan))
    monkeypatch.setattr(m.repo, "list_sessions", lambda: pytest.fail("global session scan"))
    for _ in range(2):
        resp = await c.get(path, headers=headers)
        text = resp.raise_for_status().json()["handoff_preview"]["inject_text"]
        assert "red topic" in text and "red head" in text
        assert "blue topic" not in text and "blue head" not in text and "blue evidence" not in text
        assert "shared rejection blue" in text
    assert len(scans) == 2
    journal = scope.ledger_dir/"sessions"/".ledger-pending.json"
    journal.write_text("{}", "utf8")
    try:
        assert (await c.get(path, headers=headers)).status_code == 409
        assert journal.read_text("utf8") == "{}"
    finally:
        journal.unlink()


async def test_audit_preview_retries_on_interleaved_write(env, monkeypatch):
    _, m, c, p = env
    scope = m.init_project(p["cwd"])
    repo = m.repo
    sid = repo.find_or_create_harness_session(scope.project_id, scope.git_branch, "codex", "sid").session_id
    original = repo.recent_active_turns
    reads = []

    def race(*args):
        reads.append(True)
        if len(reads) == 1:
            repo.append_turn(sid, "new", "reply")
        return original(*args)

    monkeypatch.setattr(repo, "recent_active_turns", race)
    data = (await c.get(f"/api/v1/projects/{scope.project_id}/active-preview")).raise_for_status().json()
    assert len(reads) == 2
    assert data["rhythm_progress"]["active_turns"] == len(data["active_turns"]) == 1
    assert data["active_turns"][0]["display_label"] == "new"


async def test_audit_disk_drift_while_page_remains_open(env, monkeypatch):
    _, m, c, p = env
    s = m.init_project(p["cwd"])
    original = (await c.get("/health")).json()["build_id"]
    monkeypatch.setattr(lifecycle, "compute_code_build_id", lambda: "disk-changed")
    data = (await c.get(f"/api/v1/projects/{s.project_id}/overview")).json()
    assert data["daemon_build_id"] == original and data["disk_build_id"] == "disk-changed"
    assert "disk-changed" in (await c.get("/ui")).text
    run_panel(r"""
    window.MEMCARD_DISK_BUILD_ID='initial';
    snapshot.daemon_build_id=snapshot.disk_build_id='initial';
    await pollOverview();const warning=$('build-warning');assert.ok(warning.hidden);
    snapshot.disk_build_id='changed';await pollOverview();
    assert.match(warning.textContent,/daemon restart/);
    snapshot.daemon_build_id='changed';await pollOverview();
    assert.match(warning.textContent,/Reload this page/);
    window.MEMCARD_DISK_BUILD_ID='changed';await pollOverview();assert.ok(warning.hidden);
    """)


@pytest.mark.parametrize("embedded", [False, True])
def test_audit_node_exits_without_poll_or_host_reply(embedded):
    script = UI_PANEL_PATH.read_text("utf8").split("<script>")[1].split("</script>")[0]
    stub = NODE + """
    window.document=document;document.addEventListener=()=>{};
    window.addEventListener=()=>{};
    window.setInterval=()=>{throw Error('unexpected interval')};
    """
    if embedded:
        stub += "window.parent={postMessage(){}};document.documentElement.dataset.memcardMode='mcp-app';"
    subprocess.run(["node", "--unhandled-rejections=strict", "-"], input=stub+script,
                   encoding="utf8", timeout=5, check=True)


@pytest.mark.parametrize("host", ["claude", "codex"])
def test_audit_cli_app_dry_run_toggle_and_repeat_uninstall(tmp_path, host, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    runner = CliRunner()
    path = tmp_path/".claude.json" if host == "claude" else tmp_path/".codex/config.toml"
    path.parent.mkdir(exist_ok=True)
    original = '{"custom":42,"mcpServers":{"other":{"command":"other"}}}' if host == "claude" else (
        '[features]\ncodex_hooks = false # keep\n[other]\nvalue = 42')
    path.write_text(original, "utf8")
    for flags in (["--app", "--dry-run"], ["--app"], [], ["--app"], ["--uninstall"], ["--uninstall"]):
        result = runner.invoke(app, ["install", "--target", host, *flags])
        assert result.exit_code == 0, result.output
        text = path.read_text("utf8")
        if "--dry-run" in flags:
            assert text == original
        elif "--uninstall" in flags:
            if host == "codex":
                assert text == original
            else:
                assert json.loads(text) == json.loads(original)
        else:
            assert ('"--app"' in text) == ("--app" in flags)
            assert "42" in text


@pytest.mark.parametrize("tz,expected_full,expected_short", [
    ("America/Los_Angeles", "2026-12-22 07:17:34", "07:17"),
    ("Asia/Shanghai", "2026-12-22 23:17:34", "23:17"),
])
def test_panel_formats_utc_timestamps_in_local_timezone(tz, expected_full, expected_short):
    import os
    script = UI_PANEL_PATH.read_text("utf8").split("<script>")[1].split("</script>")[0]
    program = NODE + script + f"""
    setImmediate(()=>{{
      assert.equal(formatLocalTime('2026-12-22T15:17:34.545254+00:00'), {expected_full!r});
      assert.equal(formatLocalTime('2026-12-22T15:17:34Z'), {expected_full!r});
      assert.equal(formatLocalTime('2026-12-22 15:17:34'), {expected_full!r});
      assert.equal(formatLocalTime('2026-12-22T15:17:34+00:00', true), {expected_short!r});
      assert.equal(formatLocalTime(''), '');
      assert.equal(formatLocalTime('not-a-date'), 'not-a-date');
      drawCard({{episode_id:'ep_009',session_id:'mc_1234567890abcdef',source_harness:'antigravity',
        created_at:'2026-12-22T15:17:34.545254+00:00',topic:'tz',confirmed:[],constraints:[],rejected:[],open_questions:[]}});
      const meta=$('cards-list').children.at(-1).children[0].children[1];
      assert.ok(meta.textContent.startsWith({expected_full!r} + ' · mc_1234567890a'));
      assert.equal(meta.title, '2026-12-22T15:17:34.545254+00:00');
    }});
    """
    env_vars = {**os.environ, "TZ": tz}
    subprocess.run(["node", "--unhandled-rejections=strict", "-"], input=program,
                   env=env_vars, encoding="utf8", check=True, timeout=8)


async def test_architect_preview_retries_when_new_session_appears_mid_scan(env, monkeypatch):
    _, m, c, p = env
    scope = m.init_project(p["cwd"])
    repo = m.repo
    original = repo.recent_active_turns
    reads = []

    def race(*args):
        reads.append(True)
        if len(reads) == 1:
            sid = repo.find_or_create_harness_session(scope.project_id, scope.git_branch, "codex", "brand-new").session_id
            repo.append_turn(sid, "concurrent question", "concurrent reply")
        return original(*args)

    monkeypatch.setattr(repo, "recent_active_turns", race)
    data = (await c.get(f"/api/v1/projects/{scope.project_id}/active-preview")).raise_for_status().json()
    assert len(reads) == 2
    assert len(data["active_turns"]) == 1
    assert data["active_turns"][0]["display_label"] == "concurrent question"


def test_architect_head_owner_tooltip_clears_when_branch_has_no_handoff():
    run_panel(r"""
    assert.equal($('head-owner-meta').title, '2026-01-01T10:00:00Z');
    snapshot.handoff = null;
    renderOverview(snapshot);
    assert.equal($('head-owner-meta').title, '');
    """)


