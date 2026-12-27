"""Stage 2.3 offline acceptance. All homes and repositories are temporary."""
import ast
import asyncio
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from typer.testing import CliRunner

from episodic_ctx import hook_entry
from episodic_ctx.cli_memcard import app
from episodic_ctx.config import BackendConfig, ModelsConfig
from episodic_ctx.daemon import lifecycle
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.llm.backends import AntigravityBackend, ByokHttpBackend, ClaudeCliBackend, CodexCliBackend
from episodic_ctx.llm.client import OpenAICompatClient
from episodic_ctx.mcp_server.app_bridge import commit_card_direct
from episodic_ctx.mcp_server.server import create_mcp_server, dispatch, MCP_TOOL_NAMES
from episodic_ctx.storage.scope import resolve_task_track
from test_v03_daemon_mcp_ui import env
from test_v03_scopes_and_handoff import init


def check_hook():
    for node in ast.parse(inspect.getsource(hook_entry)).body:
        if isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in sys.stdlib_module_names
        if isinstance(node, ast.Import):
            assert all(item.name.split(".")[0] in sys.stdlib_module_names for item in node.names)


def test_windows_daemon_spawn_tries_breakaway_from_job_and_falls_back_on_permission_error(tmp_path, monkeypatch):
    check_hook()
    monkeypatch.setenv("ANTIGRAVITY_TEST_VALUE", "synthetic")
    monkeypatch.setenv("MEMCARD_TASK_TRACK", "private-lane")
    monkeypatch.setattr(hook_entry, "os", SimpleNamespace(name="nt", environ=os.environ))
    for spawn in (lifecycle.spawn_detached_daemon, hook_entry.spawn_detached_daemon):
        proc = object()
        popen = Mock(side_effect=[PermissionError(13, "Access denied"), proc])
        assert spawn(tmp_path, popen=popen) is proc
        assert [c.kwargs["creationflags"] for c in popen.call_args_list] == [0x09000200, 0x08000200]
        for call in popen.call_args_list:
            kw = call.kwargs
            assert kw["close_fds"] is True
            assert kw["stdin"] == kw["stdout"] == kw["stderr"] == subprocess.DEVNULL
            assert kw["env"]["MEMCARD_HOME"] == str(tmp_path)
            assert "MEMCARD_TASK_TRACK" not in kw["env"]
            assert not any(k.startswith("ANTIGRAVITY_") for k in kw["env"])


def test_stale_daemon_json_after_hard_kill_is_ignored_and_cleanly_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMCARD_PORT", "0")
    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path))
    # Avoid killing only the Windows venv launcher while its interpreter survives.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, sys.path)))
    monkeypatch.setattr(sys, "executable", getattr(sys, "_base_executable", sys.executable))
    stale = lifecycle.DaemonState(2147483647, "127.0.0.1", 0, "expired")
    path = lifecycle.write_daemon_state(stale, memcard_home=tmp_path)
    assert lifecycle.live_state(tmp_path) is None
    for _ in range(2):
        proc = lifecycle.spawn_detached_daemon(tmp_path)
        try:
            deadline = time.monotonic() + 12
            while not (state := lifecycle.live_state(tmp_path)):
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(.05)
            assert proc.pid == state.pid == json.loads(path.read_bytes())["pid"]
            assert state.token != stale.token
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
        assert path.exists() and lifecycle.live_state(tmp_path) is None


async def test_task_track_env_isolates_branch_head_tasks_and_cards_while_sharing_pinned_canon(env, monkeypatch):
    e, m, client, p = env
    cwd = p["cwd"]
    assert resolve_task_track("../ A @ B! ..") == "a-b"
    assert resolve_task_track("X" * 40) == "x" * 32
    assert m.resolve_scope(cwd, task_track="A").git_branch == "default@a"
    init(cwd)
    scopes = []
    for track in ("billing", "auth", ""):
        if track:
            monkeypatch.setenv("MEMCARD_TASK_TRACK", track)
        else:
            monkeypatch.delenv("MEMCARD_TASK_TRACK")
        scope = m.init_project(cwd)
        scopes.append(scope)
        assert scope.git_branch == ("main@" + track if track else "main")
        assert not m.load_pending_tasks(scope)
        assert not m.list_project_cards(scope, branch=scope.git_branch)
        await commit_card_direct(e, m, dict(cwd=cwd, topic=scope.git_branch,
                                           pending_tasks=[scope.git_branch], rejected=["drop " + scope.git_branch]))
    assert len({s.project_id for s in scopes}) == 1
    assert len({s.branch_dir_name for s in scopes}) == 3
    m.add_pinned_rule(scopes[0], "shared")
    for s in scopes:
        head, tasks = m.load_branch_state(s)
        assert head == s.git_branch and [t.text for t in tasks] == [head]
        card, = m.list_project_cards(s, branch=s.git_branch)
        assert card.topic == head and m.load_handoff_meta(s).last_session_id == card.session_id
        assert "shared" in m.load_project_pinned_canon(s)
        assert set(m.collect_project_rejected_tombstones(s)) == {"drop " + x.git_branch for x in scopes}
    plain = await dispatch(e, m, "memcard_list_cards", dict(cwd=cwd))
    assert [c.topic for c in plain["cards"]] == ["main"]
    await dispatch(e, m, "memcard_tasks", dict(cwd=cwd, task_track="docs", action="add", text="draft"))
    projects = (await client.get("/api/v1/projects")).json()["projects"]
    assert "main@docs" in projects[0]["branches"]
    monkeypatch.setenv("MEMCARD_TASK_TRACK", "billing")
    assert m.resolve_scope(cwd) == scopes[0]
    assert [c.topic for c in (await dispatch(e, m, "memcard_list_cards", dict(cwd=cwd)))["cards"]] == ["main@billing"]
    result = await client.post("/api/v1/tools/memcard_status", json=dict(cwd=cwd, task_track="auth"))
    assert result.json()["head_text"] == "main@auth"


async def doctor(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("backend:\n  provider: byok_http\n", encoding="utf8")
    result = await asyncio.to_thread(CliRunner().invoke, app, ["doctor", "--json", "--cwd", str(tmp_path)])
    assert result.exit_code == 0, result.exception
    checks = json.loads(result.stdout)["checks"]
    assert set(checks) == {"daemon", "clis", "hooks", "recursion_breaker", "backend", "ledger"}
    return checks["backend"]["extra"]


async def test_codex_and_claude_primary_effort_override_while_keeping_low_defaults(tmp_path, monkeypatch):
    keys = {"primary_model", "lightweight_model", "primary_effort", "lightweight_effort"}
    assert keys <= (await doctor(tmp_path, monkeypatch)).keys()
    calls = []

    def reply(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]})

    client = OpenAICompatClient(transport=httpx.MockTransport(reply))
    models = ModelsConfig()
    for endpoint in (models.primary, models.gatekeeper):
        endpoint.protocol = "openai"
        endpoint.api_key_env = "MEMCARD_FAKE_TEST_KEY"
    try:
        for custom in (False, True):
            cfg = BackendConfig(codex_primary_reasoning_effort="medium", claude_primary_effort="high",
                                byok_primary_reasoning_effort="medium") if custom else BackendConfig()
            codex, claude = CodexCliBackend(cfg), ClaudeCliBackend(cfg)
            byok = ByokHttpBackend(client, models, cfg)
            for driver in (codex, claude, byok, AntigravityBackend(cfg)):
                extra = (await driver.probe()).extra
                assert keys <= extra.keys()
                assert extra["primary_model"] == driver.model_for("primary")
                assert extra["primary_effort"] == driver.effort_for("primary")
            for tier in ("lightweight", "primary"):
                override = custom and tier == "primary"
                args = codex.build_args(tier=tier, schema_path=None, output_path=tmp_path/"out")
                assert "model_reasoning_effort=" + ("medium" if override else "low") in args
                args = claude.build_args(tier=tier)
                assert args[args.index("--effort")+1] == ("high" if override else "low")
                expected = {"MEMCARD_INTERNAL": "1"}
                if not override:
                    expected["MAX_THINKING_TOKENS"] = "0"
                assert claude.env_overrides_for(tier) == expected
                await byok.complete_json([], tier=tier)
                if override:
                    assert calls[-1]["reasoning_effort"] == "medium"
                else:
                    assert "reasoning_effort" not in calls[-1]
    finally:
        await client.aclose()


async def test_overview_reports_live_branch_context_active_tokens_native_commits_backend_info_and_state_version(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    path = f"/api/v1/projects/{s.project_id}/overview"
    e.backend = CodexCliBackend(BackendConfig(codex_primary_reasoning_effort="medium"))
    first = (await c.get(path)).json()
    result = await c.post("/api/v1/tools/memcard_commit_card", json=dict(cwd=p["cwd"], topic="native"))
    native = result.json()["card"]["session_id"]
    fallback = sum(t.token_estimate for t in m.repo.get_all_turns(native))
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "test").session_id
    m.repo.append_turn(sid, "a", "b", prose_token_estimate=17, io_token_estimate=23)
    m.repo.update_session_host_tokens(sid, total_tokens=301)
    e._in_flight_folds.add(sid)
    d = (await c.get(path)).json()
    x = d["branch_context"]
    assert (x["total_active_turns"], x["total_active_prose_tokens"], x["total_active_io_tokens"]) == (1, 17, 23)
    assert x["context_window_tokens"] == e.config.orchestration.context_window_tokens
    assert x["total_main_tokens"] == 301 + fallback
    rows = {r["session_id"]: r for r in x["active_sessions"]}
    assert rows[native]["folded_cards"] == 1 and rows[native]["active_turns"] == 0
    assert rows[sid]["host_total_tokens"] == 301 and rows[sid]["external_session_id"] == "test"
    assert rows[sid]["in_flight"] and d["in_flight_folds"] == [sid]
    assert d["native_commit_count"] == 1 and d["card_language"] == "auto"
    assert d["backend_info"]["active_backend"] == "codex_cli"
    assert d["backend_info"]["primary_effort"] == "medium"
    version = d["state_version"]
    assert len(version) == 16 and version != first["state_version"]
    assert (await c.get(path)).json()["state_version"] == version
    m.add_pinned_rule(s, "new")
    assert (await c.get(path)).json()["state_version"] != version
    e._in_flight_folds.clear()


async def test_card_language_runtime_setting_endpoint_requires_token_validates_and_updates_router(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    path = "/api/v1/settings/card-language"
    req = c.build_request("PUT", path, json={"card_language": "en"})
    del req.headers["X-MemCard-Token"]
    assert (await c.send(req)).status_code == 403
    assert (await c.put(path, json={"card_language": "de"})).status_code == 422
    config = m.memcard_home / "config.yaml"
    config.write_bytes(b"# preserved\n")
    for lang in ("en", "zh", "auto"):
        body = {"card_language": lang}
        assert (await c.put(path, json=body)).json() == body
        assert e.router.orchestration.card_language == e.config.orchestration.card_language == lang
        assert (await c.get(f"/api/v1/projects/{s.project_id}/overview")).json()["card_language"] == lang
    assert config.read_bytes() == b"# preserved\n"


async def test_existing_8_and_11_mcp_tools_and_doctor_6_checks_remain_locked(tmp_path, monkeypatch):
    check_hook()
    await doctor(tmp_path, monkeypatch)
    default = create_mcp_server(memcard_home=str(tmp_path))
    assert tuple(t.name for t in await default.list_tools()) == MCP_TOOL_NAMES
    assert len(MCP_TOOL_NAMES) == 8 and not await default.list_resources()
    server = create_mcp_server(enable_mcp_app=True, memcard_home=str(tmp_path))
    assert len(await server.list_tools()) == 11
    resource, = await server.list_resources()
    assert str(resource.uri) == "ui://memcard/panel.html"


NODE = r"""
const assert=require('node:assert/strict');
function element(tag){
  return {tag,style:{},children:[],value:'',textContent:'',
    append(n){this.children.push(n)},
    add(n){if(!this.children.length)this.value=n.value;this.append(n)},
    replaceChildren(){this.children=[];this.value='';this.textContent=''}};
}
const nodes=new Map();
const document={documentElement:{dataset:{},style:{}},createElement:element,querySelectorAll:()=>[],
  getElementById(id){if(!nodes.has(id))nodes.set(id,element(id));return nodes.get(id)}};
function Option(label,value){return {textContent:label,value}}
const content=n=>[n.textContent,...n.children.map(content)].join(' ');
const writes=[];
let polls=0, conflict=true, timers=0;
const snapshot={project_id:'p',git_branch:'main',branch_dir:'m',head_text:'head',pinned_canon:'first',
  pinned_sha256:'A',head_sha256:'B',state_version:'1',card_language:'auto',in_flight_folds:['s0'],
  handoff:{last_harness:'codex',updated_at:'2026-01-01T10:00:00Z'},
  branch_context:{total_active_turns:3,total_active_prose_tokens:42,total_active_io_tokens:7,
    total_main_tokens:123,context_window_tokens:4096,
    active_sessions:[{source_harness:'codex',session_id:'s0',active_turns:3,total_tokens:123,in_flight:true}]},
  cards:['codex','antigravity'].map((source_harness,i)=>({source_harness,session_id:'s'+i,episode_id:'ep_001',
    revision:1,topic:'test',confirmed:[],constraints:[],rejected:[],open_questions:[]})),
  tasks:[],proposals:[],rhythm:[{task_type:'general',t_hat:4,k_hat:800}],
  quota:{main_session_tokens:321,flash_calls:2,pro_calls:1,refold_calls:0,estimated_overhead_pct:4},
  native_commit_count:2,backend_info:{active_backend:'codex_cli',primary_model:'pro-model',primary_effort:'medium',
  lightweight_model:'flash-model',lightweight_effort:'low'}};
const window={setInterval(){timers++},MEMCARD_BRIDGE:{async request(path,opt){
  if(path==='/api/v1/projects')return {projects:[{project_id:'p',branches:['main']}]};
  if(opt.method==='GET'){polls++;return structuredClone(snapshot)}
  const body=JSON.parse(opt.body);writes.push(body);
  if(conflict){conflict=false;snapshot.pinned_sha256='new';snapshot.head_sha256='latest';
    snapshot.cards[0].revision++;snapshot.pinned_canon='incoming';throw Error('HTTP 409')}
  return body;
}}};
window.parent=window;
"""


def run_panel(check):
    script = UI_PANEL_PATH.read_text(encoding="utf8").split("<script>")[1].split("</script>")[0]
    program = NODE + script + """
setImmediate(async()=>{
  assert.equal(timers,0);
  assert.equal(polls,1);
  const bar=$('conflict-bar'), pin=$('pinned-canon-editor'), head=$('head-state-editor');
  const click=async key=>{
    const b=bar.children.find(n=>n.tag==='button' && n.textContent===t(key));
    assert.ok(b);await b.onclick();
  };
""" + check + """
});
"""
    subprocess.run(["node", "--unhandled-rejections=strict", "-"], input=program,
                   encoding="utf8", check=True, timeout=8)


def test_panel_html_preserves_409_draft_with_restore_and_force_save_via_node():
    run_panel(r"""
  pin.value='mine';pin.oninput();
  head.value='other draft';head.oninput();
  await saveCanonBtn.onclick();
  assert.equal(polls,2);assert.equal($('notice').textContent,t('conflictNotice'));
  assert.equal(pin.value,'incoming');assert.match(content(bar),/mine/);
  assert.equal(head.value,'other draft');
  await click('restore');assert.equal(pin.value,'mine');assert.ok(dirty);
  await click('force');assert.equal(writes[1].expected_sha256,'new');
  assert.equal(writes[1].text,'mine');assert.equal(bar.children.length,0);
  conflict=true;
  await saveHeadBtn.onclick();assert.equal(writes[2].expected_sha256,'B');
  await click('restore');assert.equal(head.value,'other draft');
  await click('force');assert.equal(writes[3].expected_sha256,'latest');
  const path=base+'/cards/s0/ep_001';
  conflict=true;
  const field=editors.get(path).confirmed;
  field.value='alpha\nbeta';field.oninput();
  await save(path,{confirmed:['alpha','beta'],expected_revision:lastOverview.cards[0].revision});
  assert.match(content(bar),/alpha/);await click('restore');
  assert.equal(editors.get(path).confirmed.value,'alpha\nbeta');
  await click('force');assert.equal(writes.at(-1).expected_revision,snapshot.cards[0].revision);
  assert.deepEqual(writes.at(-1).confirmed,['alpha','beta']);
  assert.equal(bar.children.length,0);
""")


def test_panel_html_dirty_editor_blocks_silent_poll_overwrite_and_shows_update_banner():
    run_panel(r"""
  document.visibilityState='hidden';await pollOverview();assert.equal(polls,1);
  document.visibilityState='visible';
  pin.value='unfinished';pin.oninput();assert.ok(dirty);
  snapshot.state_version='2';snapshot.pinned_canon='updated';
  await pollOverview();assert.equal(pin.value,'unfinished');
  const banner=$('update-banner');assert.match(content(banner),/New memory updates detected/);
  await banner.children.at(-1).onclick();
  assert.equal(pin.value,'updated');assert.equal(dirty,false);
  snapshot.state_version='3';snapshot.pinned_canon='silent';
  await pollOverview();assert.equal(pin.value,'silent');
  assert.equal(banner.children.length,0);
  const field=editors.get(base+'/cards/s0/ep_001').topic;
  field.value='draft';field.oninput();snapshot.state_version='4';await pollOverview();
  assert.equal(lastOverview.state_version,'3');assert.equal(field.value,'draft');
  await $('refresh-btn').onclick();assert.equal(lastOverview.state_version,'4');
  assert.equal(banner.children.length,0);
""")
    html = UI_PANEL_PATH.read_text(encoding="utf8")
    assert "!embedded && typeof window.setInterval === 'function' && typeof document.addEventListener === 'function'" in html
    assert html.count("window.setInterval(") == 1 and "window.setInterval(pollOverview,5000)" in html


def test_panel_html_renders_active_context_rhythm_labels_backend_info_and_harness_filter():
    html = UI_PANEL_PATH.read_text(encoding="utf8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html
    run_panel(r"""
  assert.equal(lang,'en');assert.equal($('sync-pill').hidden,false);
  assert.match(content($('branch-context-status')), /Current Context.*4096.*3 active turns · Prose 42 \/ IO 7 tok.*Codex.*123/);
  assert.match(content($('rhythm-status')), /Target turns.*Prose cap/);
  assert.match(content($('quota-status')), /321.*Flash 2.*Pro 1.*Refold 0.*4%.*Key-free native commits: 2.*codex_cli.*pro-model.*medium.*flash-model.*low/);
  assert.match(content($('head-owner-meta')), /Last writer.*Codex/);
  const select=$('harness-filter');select.value='codex';select.onchange();
  assert.deepEqual(cardRows.filter(r=>!r.box.hidden).map(r=>r.card.source_harness),['codex']);
  assert.equal(polls,1);
  $('lang-toggle').onclick();assert.match(content($('rhythm-status')), /目标轮数.*正文阈值/);
  assert.equal($('refresh-btn').textContent,'刷新');assert.equal($('card-lang-select').value,'auto');
  conflict=false;$('card-lang-select').value='zh';await $('card-lang-select').onchange();
  assert.deepEqual(writes.at(-1),{card_language:'zh'});assert.equal(lang,'zh');
""")


# Independent review: force real job closure and deliberately interleave clients.
def test_review_windows_job_close_allows_breakaway_but_denied_child_remains_contained(tmp_path):
    if os.name != "nt":
        return
    import ctypes
    from episodic_ctx.llm.backends import _win_job as jobs

    # A finite-lived heartbeat child uses exactly the daemon's Popen flags.
    launcher = r"""
import os, subprocess, sys
from pathlib import Path
from episodic_ctx.hook_entry import spawn_detached_daemon
home = Path(sys.argv[1])
def launch(argv, **kwargs):
    with (home/'attempts').open('a') as f:
        print(kwargs['creationflags'],file=f)
    return subprocess.Popen([sys.executable,'-c',sys.argv[2],str(home)],**kwargs)
proc=spawn_detached_daemon(home,popen=launch)
import time
for i in range(150):
    if (home/'ready').exists():
        break
    if proc.poll() is not None:
        raise RuntimeError(proc.returncode)
    time.sleep(.02)
"""
    child = r"""
import time,sys
from pathlib import Path
home=Path(sys.argv[1])
(home/'ready').touch()
for _ in range(250):
    if (home/'continue').exists():
        (home/'survived').touch()
        break
    time.sleep(.02)
"""
    for index in range(4):
        allow = bool(index % 2)
        exe = sys._base_executable if index < 2 else sys.executable
        home = tmp_path / str(index)
        home.mkdir()
        job = jobs.CliJob()
        try:
            if allow:
                limits = jobs._ExtendedLimits()
                limits.BasicLimitInformation.LimitFlags = 0x2000 | 0x800
                jobs._checked(jobs._set(job.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
            env = {k:v for k,v in os.environ.items() if not k.startswith("ANTIGRAVITY_")}
            env["PYTHONPATH"] = os.pathsep.join(map(str, sys.path))
            subprocess.run(job.wrap([exe, "-c", launcher, str(home), child]),
                           cwd=home, env=env, check=True, timeout=12)
            deadline = time.monotonic()+5
            while not (home/"ready").exists():
                assert time.monotonic()<deadline, (allow,(home/"attempts").read_text())
                time.sleep(.02)
        finally:
            job.close()
        time.sleep(.15)
        (home/"continue").touch()
        time.sleep(.4)
        flags = list(map(int,(home/"attempts").read_text().split()))
        # A venv launcher may add an inner Job which permits partial breakaway.
        if index < 2 or allow:
            assert flags == ([0x09000200] if allow else [0x09000200, 0x08000200])
        else:
            assert flags[0] == 0x09000200
        assert (home/"survived").exists() == allow, (allow,flags)


def test_review_malformed_daemon_discovery_does_not_suppress_hook_restart(tmp_path, monkeypatch):
    import io
    from unittest.mock import patch
    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path))
    monkeypatch.delenv("MEMCARD_INTERNAL", raising=False)
    for invalid in ([], {"port":None}, {"pid":4,"port":65536,"token":"stale"}):
        (tmp_path/"daemon.json").write_text(json.dumps(invalid))
        monkeypatch.setattr(sys, "stdin", io.StringIO('{"session_id":"review"}'))
        with patch("subprocess.Popen") as start, patch("time.monotonic", side_effect=[0., 99.]):
            assert hook_entry.run_hook_cli(["codex","stop"]) == 0
            assert start.call_count == 1
        assert lifecycle.read_daemon_state(memcard_home=tmp_path) is None


async def test_review_scoped_reads_cannot_explicitly_select_a_sibling_track(env):
    e,m,_,p = env
    for lane in ("alpha","beta"):
        await commit_card_direct(e,m,dict(cwd=p["cwd"], topic=lane, task_track=lane))
    for tool in ("memcard_list_cards","memcard_recall"):
        for lane in ("alpha",""):
            args = dict(cwd=p["cwd"], task_track=lane, branch="default@beta", query="beta", include_git_diff=False)
            assert (await dispatch(e,m,tool,args))["cards"] == []


async def test_review_app_never_defaults_to_other_track_or_other_git_branch(env, monkeypatch):
    e,m,_,p = env
    for lane in ("beta", "alpha"):
        await commit_card_direct(e,m,dict(cwd=p["cwd"], confirmed=["checkpoint"], topic=lane, task_track=lane))
    server = create_mcp_server(enable_mcp_app=True, memcard_home=str(m.memcard_home))
    for lane in ("missing", "alpha"):
        monkeypatch.setenv("MEMCARD_TASK_TRACK", lane)
        result = (await server.call_tool("memcard_panel", {"cwd":p["cwd"]})).structuredContent
        assert result["active_branch"] in (None, "default@"+lane)
        assert "beta" not in json.dumps(result)
        if lane == "alpha":
            assert result["overview"]["head_text"] == "alpha"
        data = await server.call_tool("memcard_app_api", {"method":"GET","path":"/api/v1/projects"})
        assert "beta" not in str(data)


async def test_review_real_git_branch_and_synthetic_branch_never_share_storage(env):
    import pytest
    from test_v03_scopes_and_handoff import git
    e,m,_,p = env
    cwd = p["cwd"]
    init(cwd)
    await commit_card_direct(e,m,dict(cwd=cwd, topic="private", task_track="alpha"))
    git(cwd, "checkout", "-b", "main@alpha")
    with pytest.raises(ValueError, match="collision"):
        await dispatch(e,m,"memcard_status",dict(cwd=cwd,task_track=""))
    git(cwd, "checkout", "-b", "main@beta")
    await commit_card_direct(e,m,dict(cwd=cwd, topic="ordinary", task_track=""))
    git(cwd, "checkout", "main")
    with pytest.raises(ValueError, match="collision"):
        await dispatch(e,m,"memcard_status",dict(cwd=cwd,task_track="beta"))


async def test_review_same_transcript_switching_lanes_never_replays_consumed_turns(env, tmp_path):
    _,m,c,p = env
    log = tmp_path/"events.jsonl"
    sids = {}
    for track,text in (("a","alpha"),("b","beta"),("a","gamma")):
        with log.open("a", encoding="utf8") as out:
            for kind, msg in (("USER_INPUT",text),("PLANNER_RESPONSE","ok")):
                print(json.dumps(dict(type=kind,content=msg)),file=out)
        data = dict(p,harness="antigravity",task_track=track,transcript_path=str(log))
        r = await c.post("/internal/hook/pre-invocation",json=data)
        sids[track] = r.raise_for_status().json()["session_id"]
    assert [t.user_content for t in m.repo.get_all_turns(sids["b"])] == ["beta"]
    assert [t.user_content for t in m.repo.get_all_turns(sids["a"])] == ["alpha","gamma"]


def test_review_two_conflicts_keep_both_drafts_and_dismiss_independently():
    run_panel(r"""
  pin.value='mine-pin';pin.oninput();await saveCanonBtn.onclick();
  conflict=true;head.value='mine-head';head.oninput();await saveHeadBtn.onclick();
  assert.match(content(bar),/mine-pin/);assert.match(content(bar),/mine-head/);
  await click('close');assert.match(content(bar),/mine-pin|mine-head/);
  await click('close');assert.equal(bar.children.length,0);
""")


def test_review_force_of_old_conflict_preserves_more_recent_typing():
    run_panel(r"""
  pin.value='submitted';pin.oninput();await saveCanonBtn.onclick();
  pin.value='typed later';pin.oninput();await click('force');
  assert.equal(writes.at(-1).text,'submitted');
  assert.equal(pin.value,'typed later');assert.ok(dirty);
""")


def test_review_conflict_and_unsaved_text_survive_round_trip_between_lanes():
    run_panel(r"""
  pin.value='old lane';pin.oninput();await saveCanonBtn.onclick();
  head.value='main work';head.oninput();
  const go=async name=>{
    snapshot.git_branch=branch.value=name;snapshot.branch_dir=name==='main'?'m':'other';
    await branch.onchange();
  };
  await go('other');
  assert.doesNotMatch(content(bar),/old lane/);assert.notEqual(head.value,'main work');
  head.value='other work';head.oninput();
  await go('main');assert.match(content(bar),/old lane/);assert.equal(head.value,'main work');
  await go('other');assert.equal(head.value,'other work');
""")


def test_review_update_banner_cannot_apply_stale_data_over_later_typing():
    run_panel(r"""
  pin.value='one';pin.oninput();snapshot.state_version='2';await pollOverview();
  const stale=$('update-banner').children.at(-1);
  pin.value='two';pin.oninput();snapshot.state_version='3';await pollOverview();
  await stale.onclick();assert.equal(pin.value,'two');assert.ok(dirty);
  const newest=$('update-banner').children.at(-1);
  head.value='after banner';head.oninput();await newest.onclick();
  assert.equal(head.value,'after banner');
""")


def test_review_poll_detects_quota_only_update_and_does_not_leave_stale_sync_light():
    run_panel(r"""
  snapshot.quota.main_session_tokens=999;
  await pollOverview();assert.match(content($('quota-status')),/999/);
  snapshot.in_flight_folds=[];snapshot.state_version='changed';await pollOverview();
  assert.equal($('sync-pill').hidden,true);
""")


def test_review_language_put_cannot_be_undone_by_an_old_poll():
    run_panel(r"""
  snapshot.state_version='2';
  const bridge=window.MEMCARD_BRIDGE,orig=bridge.request;
  let release;
  bridge.request=async(path,opt)=>opt.method==='GET'?new Promise(r=>{release=r}):orig(path,opt);
  const pending=pollOverview();
  conflict=false;$('card-lang-select').value='en';await $('card-lang-select').onchange();
  release(structuredClone(snapshot));await pending;
  assert.equal($('card-lang-select').value,'en');assert.equal(lastOverview.card_language,'en');
""")


async def test_review_app_api_scopes_archives_head_writes_and_unqualified_recall(env, monkeypatch):
    import pytest
    from episodic_ctx.mcp_server.app_bridge import dispatch_app_api
    e,m,_,p=env
    for lane in ("alpha","beta"):
        r=await commit_card_direct(e,m,dict(cwd=p["cwd"],topic=lane,confirmed=[lane+" "+lane],task_track=lane))
    beta=m.resolve_scope(p["cwd"],task_track="beta")
    monkeypatch.setenv("MEMCARD_TASK_TRACK","alpha")
    async def api(path,method="GET",body=None):
        return await dispatch_app_api(method,f"/api/v1/projects/{beta.project_id}/"+path,
                                      body,memcard_home=str(m.memcard_home))
    assert (await api("overview"))["head_text"]=="alpha"
    assert [card["topic"] for card in (await api("recall?q=alpha"))["cards"]]==["alpha"]
    for path in ("overview?branch=default%40beta",f'cards/{r["card"].session_id}/ep_001/archive'):
        with pytest.raises(httpx.HTTPStatusError) as caught:
            await api(path)
        assert caught.value.response.status_code==404
    with pytest.raises(httpx.HTTPStatusError):
        await api(f"branches/{beta.branch_dir_name}/snapshot","PUT",{"text":"oops"})
    assert m.load_branch_state(beta)[0]=="beta"


def test_review_old_save_response_cannot_clear_another_lane_or_its_edits():
    run_panel(r"""
  pin.value='old';pin.oninput();
  const bridge=window.MEMCARD_BRIDGE,orig=bridge.request;
  let reject;
  bridge.request=(path,opt)=>opt.method==='GET'?orig(path,opt):new Promise((_,r)=>{reject=r});
  const pending=saveCanonBtn.onclick();
  snapshot.git_branch=branch.value='other';await branch.onchange();
  pin.value='new';pin.oninput();
  reject(Error('HTTP 409'));await pending;
  assert.equal(pin.value,'new');assert.equal(bar.children.length,0);
  snapshot.git_branch=branch.value='main';await branch.onchange();
  assert.equal(pin.value,'old');
""")


def test_review_poll_must_not_resurrect_old_overview_during_branch_change():
    run_panel(r"""
  snapshot.state_version='late';
  const bridge=window.MEMCARD_BRIDGE,orig=bridge.request;
  let release;
  bridge.request=()=>new Promise(r=>{release=r});
  const old=pollOverview();
  bridge.request=orig;
  snapshot.git_branch=branch.value='other';snapshot.head_text='fresh';await branch.onchange();
  release({...snapshot,git_branch:'main',head_text:'stale'});await old;
  assert.equal(head.value,'fresh');assert.equal(lastOverview.git_branch,'other');
""")


def test_review_task_and_recall_inputs_do_not_follow_the_user_to_another_lane():
    run_panel(r"""
  $('new-task').value='private task';$('recall-query-input').value='private query';
  snapshot.git_branch=branch.value='other';await branch.onchange();
  assert.equal($('new-task').value,'');assert.equal($('recall-query-input').value,'');
  snapshot.git_branch=branch.value='main';await branch.onchange();
  assert.equal($('new-task').value,'private task');
""")


def test_review_save_during_conflict_refresh_cannot_lose_new_typing():
    run_panel(r"""
  const bridge=window.MEMCARD_BRIDGE,orig=bridge.request;
  let release;
  bridge.request=(path,opt)=>opt.method==='GET'?new Promise(r=>{release=r}):orig(path,opt);
  pin.value='submit';pin.oninput();
  const pending=saveCanonBtn.onclick();await new Promise(r=>setImmediate(r));
  pin.value='still typing';pin.oninput();
  release(structuredClone(snapshot));await pending;
  assert.equal(pin.value,'still typing');assert.match(content(bar),/submit/);assert.ok(dirty);
""")


def test_review_failed_refresh_on_conflict_must_keep_a_recoverable_draft():
    run_panel(r"""
  const bridge=window.MEMCARD_BRIDGE,orig=bridge.request;
  bridge.request=async(path,opt)=>opt.method==='GET'?Promise.reject(Error('offline')):orig(path,opt);
  pin.value='keep me';pin.oninput();await saveCanonBtn.onclick();
  assert.match(content(bar),/keep me/);
  bridge.request=orig;await click('force');
  assert.equal(writes.at(-1).expected_sha256,'new');
""")


def test_review_switch_between_409_and_refresh_keeps_draft_on_original_lane():
    run_panel(r"""
  const bridge=window.MEMCARD_BRIDGE,orig=bridge.request;
  let release;
  bridge.request=(path,opt)=>opt.method==='GET'?new Promise(r=>{release=r}):orig(path,opt);
  head.value='lost between requests';head.oninput();
  const submit=saveHeadBtn.onclick();await new Promise(r=>setImmediate(r));
  bridge.request=orig;
  snapshot.git_branch=branch.value='elsewhere';snapshot.branch_dir='other';await branch.onchange();
  release({...snapshot,git_branch:'main',branch_dir:'m'});await submit;
  assert.doesNotMatch(content(bar),/lost between/);
  snapshot.git_branch=branch.value='main';snapshot.branch_dir='m';await branch.onchange();
  assert.match(content(bar),/lost between requests/);
""")


async def test_review_truncated_shared_transcript_is_not_replayed_into_previous_lane(env,tmp_path):
    _,m,c,p=env
    log=tmp_path/"shared.jsonl"
    async def ingest(lane):
        data=dict(p,harness="antigravity",task_track=lane,transcript_path=str(log))
        return (await c.post("/internal/hook/pre-invocation",json=data)).raise_for_status().json()["session_id"]
    def truncate(text):
        log.write_text(json.dumps(dict(type="USER_INPUT",content=text))+'\n'+
                       json.dumps(dict(type="PLANNER_RESPONSE",content="ok"))+'\n',encoding="utf8")
    truncate("long first turn"*20)
    a=await ingest("a")
    truncate("short beta")
    b=await ingest("b")
    await ingest("b")
    await ingest("a")
    assert [t.user_content for t in m.repo.get_all_turns(b)]==["short beta"]
    assert [t.user_content for t in m.repo.get_all_turns(a)]==["long first turn"*20]


def test_review_force_preserves_cas_against_an_unseen_third_writer():
    run_panel(r"""
  pin.value='mine';pin.oninput();await saveCanonBtn.onclick();
  assert.equal(lastOverview.pinned_sha256,'new');
  snapshot.pinned_sha256='third writer';
  await click('force');
  assert.equal(writes.at(-1).expected_sha256,'new');
""")


async def test_review_storage_default_isolates_cards_but_preserves_project_tombstones(env):
    e,m,_,p=env
    for lane in ("a","b",""):
        await commit_card_direct(e,m,dict(cwd=p["cwd"],task_track=lane,topic=lane or "plain",rejected=["drop "+lane]))
    for lane in ("a","b",""):
        scope=m.resolve_scope(p["cwd"],task_track=lane)
        assert [c.topic for c in m.list_project_cards(scope)]==[lane or "plain"]
        assert not m.list_project_cards(scope,branch="default@"+("a" if lane!="a" else "b"))
        assert len(m.collect_project_rejected_tombstones(scope))==3


async def test_review_task_only_plain_branch_visible_alongside_named_tracks(env, monkeypatch):
    from episodic_ctx.mcp_server.app_bridge import dispatch_app_api
    e,m,_,p=env
    for lane in ("","b"):
        await dispatch(e,m,"memcard_tasks",dict(cwd=p["cwd"],task_track=lane,action="add",text=lane or "plain"))
    monkeypatch.delenv("MEMCARD_TASK_TRACK",raising=False)
    projects=await dispatch_app_api("GET","/api/v1/projects",memcard_home=str(m.memcard_home))
    assert [pr["branches"] for pr in projects["projects"]]==[["default"]]


async def test_review_worktree_app_uses_its_exact_branch_and_track(env, tmp_path, monkeypatch):
    from test_v03_scopes_and_handoff import git
    e,m,_,p=env
    init(p["cwd"])
    tree=tmp_path/"feature"
    git(p["cwd"],"worktree","add","-b","feature",str(tree))
    for cwd,topic in ((p["cwd"],"main note"),(str(tree),"feature note")):
        await commit_card_direct(e,m,dict(cwd=cwd,confirmed=["checkpoint"], topic=topic,task_track="docs"))
    monkeypatch.setenv("MEMCARD_TASK_TRACK","docs")
    server=create_mcp_server(enable_mcp_app=True, memcard_home=str(m.memcard_home))
    data=(await server.call_tool("memcard_panel",{"cwd":str(tree)})).structuredContent
    assert data["active_branch"]=="feature@docs"
    assert data["overview"]["head_text"]=="feature note"
