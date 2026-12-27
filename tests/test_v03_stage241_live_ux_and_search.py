"""Offline Stage 2.4.1 acceptance using synthetic logs and temporary ledgers."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import httpx
import pytest
from typer.testing import CliRunner

from episodic_ctx.builder.handoff_renderer import render_handoff_context
from episodic_ctx.builder.recall import recall_cold_cards
from episodic_ctx.cli_memcard import app
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.harnesses.antigravity import AntigravityAdapter
from episodic_ctx.harnesses.claude_code import ClaudeCodeAdapter
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS, CodexAdapter
from episodic_ctx.harnesses.git_context import detect_git_context
from episodic_ctx.mcp_server.app_bridge import commit_card_direct
from episodic_ctx.mcp_server.server import change_tasks, create_mcp_server, infer_model_context_window, overview
from episodic_ctx.models import PendingTask
from episodic_ctx.storage.file_ledger import parse_structured_snapshot
from test_v03_daemon_mcp_ui import env
from test_v03_stage23_ux_and_windows_polish import run_panel


def log(path, *events):
    path.write_bytes(b"".join(json.dumps(event).encode() + b"\n" for event in events))
    return path


def api(s):
    return f"/api/v1/projects/{s.project_id}"


async def test_single_card_explicit_recall(env, monkeypatch):
    e, m, c, p = env
    await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="decision", rejected=["Flash 废案"]))
    s = m.resolve_scope(p["cwd"])
    cards = m.list_project_cards(s)
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=c._transport, headers=c.headers))
    server = create_mcp_server(daemon_url="http://test", memcard_home=str(m.memcard_home))
    for query in ("Flash", "废案"):
        assert not recall_cold_cards(query, cards)
        assert recall_cold_cards(query, cards, explicit_query=True) == cards
        assert (await c.get(api(s)+"/recall", params={"q": query})).json()["cards"]
        result = await server.call_tool("memcard_recall", dict(cwd=p["cwd"], query=query, include_git_diff=False))
        assert json.loads(result[0].text)["cards"][0]["topic"] == "decision"


async def test_readonly_universal_search(env):
    e, m, c, p = env
    slots = ("confirmed", "constraints", "rejected", "open_questions", "entities")
    await commit_card_direct(e, m, dict(cwd=p["cwd"], task_track="red", topic="Flash",
                                        **{key: ["Flash "+key] for key in slots}))
    s = m.resolve_scope(p["cwd"], task_track="red")
    m.save_project_pinned_canon(s, "🔒 Flash")
    m.save_branch_state(s, head_text="Flash HEAD", tasks=["Flash open", dict(text="Flash done", status="done")])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "a").session_id
    m.repo.append_turn(sid, "<USER_REQUEST>"+"x"*200+" Flash</USER_REQUEST><ADDITIONAL_METADATA>hidden</ADDITIONAL_METADATA>", "Flash")
    for i in range(6):
        m.repo.append_turn(sid, str(i), "other")
    def state():
        return m.repo.preview_version(), {f: f.stat().st_mtime_ns for f in s.ledger_dir.rglob("*") if f.is_file()}
    before = state()
    url = api(s)+"/search"
    async def search(q, limit=30):
        return (await c.get(url, params=dict(q=q, limit=limit), headers={"X-MemCard-Task-Track":"red"})).raise_for_status().json()
    data = await search(" flaSH ")
    hits = data["hits"]
    assert hits[0]["kind"] == "pinned_canon" and len(hits) == data["total"] == 12
    assert {h["slot"] for h in hits if h["kind"]=="card"} == {"topic", *slots}
    assert {h["status"] for h in hits if h["kind"]=="task"} == {"open","done"}
    assert {h["field"] for h in hits if h["kind"]=="active_turn"} == {"user","assistant"}
    for h in hits:
        assert h["snippet"][h["match_start"]:h["match_end"]] == "Flash"
    assert not (await search("hidden"))["hits"]
    assert (await search("HEAD flash"))["hits"][0]["kind"] == "head"
    assert (await search(" ")) == dict(query="", hits=[], total=0)
    assert len((await search("F", 0))["hits"]) == 1
    assert (await c.get(url, params=dict(q="Flash", branch=s.git_branch),
                        headers={"X-MemCard-Task-Track":"blue"})).status_code == 404
    assert state() == before


def test_search_dom_and_jumps():
    run_panel(r"""
    snapshot.tasks=[{id:'task',status:'open',text:'Flash'}];
    snapshot.cards[0].rejected=['use Flash'];renderOverview(snapshot);
    const input=$('recall-query-input'),out=$('recall-results');
    const hits=[{kind:'card',slot:'rejected',episode_id:'ep_001'}, {kind:'active_turn',turn_id:1},
      {kind:'task',task_id:'task'},{kind:'head'},{kind:'pinned_canon'}].map(h=>({
        ...h,session_id:'s0',title:'Title',snippet:'🔒 Flash',match_text:'Flash',match_start:2,match_end:7}));
    window.MEMCARD_BRIDGE.request=async path=>path.includes('/active-preview')?
      {active_turns:[{session_id:'s0',turn_id:1,user_preview:'Flash'}]}:
      path.includes('none')?{total:0,hits:[]}:{total:hits.length,hits};
    input.value='none';await input.oninput();assert.match(content(out),/No matching content/);
    input.value='Flash';await input.oninput();
    assert.equal(out.children[1].children.find(x=>x.tag==='mark').textContent,'Flash');
    $('harness-filter').value='antigravity';filterCards();
    const card=cardNodes.get('s0/ep_001'),field=card.fields.rejected;
    assert.ok(card.box.hidden);
    for(const n of [field,head,pin,taskNodes.get('task')]){
      n.scrollIntoView=o=>n.scroll=o.behavior;n.focus=()=>n.focused=true;
      n.setSelectionRange=(a,b)=>n.selection=[a,b];
    }
    pin.value=head.value='Flash';
    for(const b of out.children.slice(1))await b.onclick();
    assert.ok(!card.box.hidden && field.focused);assert.deepEqual(field.selection,[4,9]);
    assert.deepEqual(head.selection,[0,5]);assert.ok(pin.focused);
    assert.equal(taskNodes.get('task').scroll,'smooth');
    const details=$('branch-context-status').children.find(n=>n.tag==='details');
    assert.ok(details.open);assert.match(content(details),/#1/);
    input.value='';await input.oninput();assert.equal(out.children.length,0);
    """)


def test_codex_window_and_rewind(tmp_path):
    path = tmp_path/"log"
    def parse(*events):
        return CodexAdapter().parse_incremental_turns(log(path,*events),session_id="s")
    meta = dict(type="session_meta",payload=dict(context_window=128000))
    model = dict(type="turn_context",payload=dict(model="gpt-6", model_context_window=272000))
    count = dict(type="event_msg",payload=dict(type="token_count",info=dict(model_context_window=258400)))
    assert parse(meta).host_context_window == 128000
    assert parse(meta,model).host_context_window == 272000
    result = parse(meta,model,count,*(dict(type="turn_context",payload=dict(context_window=n))
                                     for n in [0,-1,10000001,True,"4096",8192.1]))
    assert (result.host_context_window,result.host_model) == (258400,"gpt-6")
    change = dict(type="turn_context",payload=dict(model="codex"))
    assert parse(model,change).host_model == "codex"
    result = parse(meta,dict(type="event_msg",payload=dict(type="user_message",message="wait")),model,count)
    assert (result.host_context_window,result.host_model) == (128000,"")


@pytest.mark.parametrize("name,size", [("gemini-4-neon-xhigh",1000000),("claude-sonnet-4-6",200000),
                                       ("claude-opus-4-6[1m]",1000000)])
def test_model_capture(tmp_path,name,size):
    ag = name.startswith("gemini")
    adapter = AntigravityAdapter() if ag else ClaudeCodeAdapter()
    event = dict(type="planner_response",model=name,content="ok") if ag else dict(
        type="assistant",message=dict(role="assistant",model=name,content="ok"))
    result = adapter.parse_incremental_turns(log(tmp_path/"log",event),session_id="s")
    assert result.host_model == name and infer_model_context_window(name) == size


async def test_window_priority_reset_and_rhythm(env):
    e,m,_,p = env
    s = m.init_project(p["cwd"])
    args = s.project_id,s.git_branch,"codex","a"
    sid = m.repo.find_or_create_harness_session(*args,"first").session_id
    m.repo.append_turn(sid,"hello","world")
    def context():
        return overview(e,m,s)["branch_context"]
    assert context()["context_window_tokens"] == e.config.orchestration.context_window_tokens
    m.repo.update_session_host_tokens(sid,host_model="gemini-x",context_tokens=120000)
    x = context()
    assert x["context_window_source"] == "model_inferred" and x["context_usage_pct"] == 12
    assert not x["rhythm_fold_recommended"]  # Turn-1 aligns with Hook's 2-turn floor
    m.repo.append_turn(sid,"next","ok")
    assert context()["rhythm_fold_recommended"]
    m.repo.update_session_host_tokens(sid,context_window=258400,host_model="gpt-6")
    m.repo.update_session_host_tokens(sid,context_window=-1)
    x = context()
    assert (x["context_window_source"],x["context_window_tokens"],x["host_model"]) == ("captured",258400,"gpt-6")
    m.repo.find_or_create_harness_session(*args,"second")
    assert context()["context_window_source"] == "config" and not context()["host_model"]


def test_estimated_window_hint():
    run_panel("""
    Object.assign(snapshot.branch_context,{host_model:'gemini-x',context_window_source:'model_inferred',
      context_window_tokens:1000000,rhythm_fold_recommended:true});
    snapshot.can_auto_fold=false;renderOverview(snapshot);
    const status=$('branch-context-status');
    assert.match(content(status),/1.0M est.*gemini-x.*Folding recommended.*memcard_commit_card/);
    snapshot.can_auto_fold=true;renderOverview(snapshot);assert.doesNotMatch(content(status),/Folding recommended/);
    """)


async def test_task_limit_and_legacy_snapshot(env):
    _,m,c,p = env
    s = m.init_project(p["cwd"])
    url = api(s)+"/branches/"+s.branch_dir_name+"/tasks"
    for i in range(300):
        response = await c.post(url,json=dict(text=f"task {i}"))
        assert response.status_code == 200
    with pytest.raises(ValueError,match="300"):
        change_tasks(m,s,dict(action="add",text="overflow"))
    path = m.branch_dir(s)/"state_snapshot.md"
    text = path.read_text("utf8")
    assert "## Open Tasks\n" in text
    legacy = text.replace("## Open Tasks","## Open Tasks (Max 5)")
    assert len(parse_structured_snapshot(legacy)[1]) == 300
    path.write_text(legacy.replace("[ ]","[x]",1),"utf8")
    assert sum(t.status=="open" for t in m.load_pending_tasks(s)) == 299


def test_priority_handoff():
    tasks = [PendingTask(id=str(i),text=f"item-{i}",priority="P0" if i>=20 else "P2") for i in range(25)]
    packet = render_handoff_context(project_slug="p",git_branch="main",current_harness="codex",open_tasks=tasks)
    assert packet.open_tasks_count == packet.inject_text.count("[ ]") == 5
    assert packet.inject_text.count("[P0]") == 5
    assert "(+20 more open tasks; call memcard_tasks to list all)" in packet.inject_text


def test_preview_roles():
    run_panel(r"""
    window.MEMCARD_BRIDGE.request=async()=>({active_turns:[
      {user_preview:'',assistant_preview:'ok'}, {user_preview:' Q ',assistant_preview:'A'},{}]});
    const details=$('branch-context-status').children.find(n=>n.tag==='details');
    details.open=true;await details.ontoggle();
    assert.deepEqual(details.children[1].children.map(n=>n.children[1].textContent),
      ['Assistant: ok','User: Q\n\nAssistant: A',t('empty')]);
    """)


def test_filters():
    assert "text-overflow: ellipsis" in UI_PANEL_PATH.read_text("utf8")
    run_panel("""
    snapshot.cards=[];snapshot.branch_context.active_sessions[0].display_label='x'.repeat(90);
    renderOverview(snapshot);
    const opt=$('session-filter').children[1];
    assert.ok(opt.textContent.endsWith('…') && opt.title.endsWith('x'.repeat(90)));
    assert.equal($('harness-filter').children[1].value,'codex');
    """)


def fake_git(root):
    git = root/".git"
    (git/"refs/heads/feat").mkdir(parents=True)
    (git/"HEAD").write_text("ref: refs/heads/feat/live-handoff\n")
    (git/"refs/heads/feat/live-handoff").write_text("a"*40)
    return git


def missing_git(*args, **kwargs):
    raise FileNotFoundError("git")


def test_git_without_binary(tmp_path,monkeypatch):
    monkeypatch.setattr(subprocess,"run",missing_git)
    main = tmp_path/"main"
    git = fake_git(main)
    child = main/"src"
    child.mkdir()
    ctx = detect_git_context(child)
    assert ctx.is_git_repo and ctx.git_branch=="feat/live-handoff" and ctx.head_commit_sha=="aaaaaaa"
    assert Path(ctx.canonical_root)==main
    (git/"HEAD").write_text("b"*40)
    assert detect_git_context(main).git_branch=="detached_bbbbbbb"
    (git/"packed-refs").write_text("c"*40+" refs/heads/packed\n")
    tree = tmp_path/"tree"
    tree.mkdir()
    (tree/".git").write_text("gitdir: ../main/.git/worktrees/tree")
    wd = git/"worktrees/tree"
    wd.mkdir(parents=True)
    (wd/"commondir").write_text("../..")
    (wd/"HEAD").write_text("ref: refs/heads/packed")
    ctx = detect_git_context(tree)
    assert ctx.is_git_repo and ctx.git_branch=="packed" and ctx.head_commit_sha=="ccccccc"
    assert Path(ctx.canonical_root)==main and Path(ctx.worktree_root)==tree
    (wd/"HEAD").write_text("broken")
    assert not detect_git_context(tree).is_git_repo


@pytest.mark.parametrize("flag",["","codex_hooks","hooks"])
def test_install_roundtrip(tmp_path,flag):
    adapter = CodexAdapter(home_dir=tmp_path)
    path = adapter.config_toml_path
    path.parent.mkdir()
    original = f"[features]\n{flag} = false # preserve\n" if flag else ""
    path.write_text(original)
    assert "/hooks" not in adapter.install(dry_run=True).message
    assert "/hooks" in adapter.install().message
    text = path.read_text()
    assert tomllib.loads(text)["features"] == {flag or "hooks":True}
    assert ("# memcard-was-false" if flag else "hooks = true # memcard-added") in text
    assert not adapter.install().changed_files
    adapter.uninstall()
    assert path.read_text() == original
    assert CODEX_HOOK_COMMANDS == {"SessionStart":"memcard hook codex session-start",
                                  "UserPromptSubmit":"memcard hook codex user-prompt-submit",
                                  "PreCompact":"memcard hook codex pre-compact","Stop":"memcard hook codex stop"}


async def test_latest_activity_lanes(env):
    _,m,c,p = env
    url = "/api/v1/projects"
    assert (await c.get(url)).json()["latest_active"] is None
    red,blue = [m.init_project(p["cwd"],task_track=x) for x in ("red","blue")]
    m.repo.find_or_create_harness_session(red.project_id,red.git_branch,"codex","a")
    m.update_handoff_meta(blue,last_harness="codex",last_session_id=None)
    for lane,scope in [("red",red),("blue",blue),("",None)]:
        data = (await c.get(url,headers={"X-MemCard-Task-Track":lane})).json()
        assert (data["latest_active"] or {}).get("git_branch") == (scope.git_branch if scope else None)


def test_auto_follow_guards():
    run_panel("""
    const toggle=$('auto-follow-toggle');assert.ok(!toggle.checked);
    toggle.checked=true;toggle.onchange();
    const normal=window.MEMCARD_BRIDGE.request;
    let race=false;
    window.MEMCARD_BRIDGE.request=async(path,opt)=>{
      if(path.endsWith('/projects'))return {projects:[{project_id:'q',branches:['dev']}],
        latest_active:{project_id:'q',git_branch:'dev',updated_at:'2026'}};
      if(path.includes('/q/overview')){
        if(race)dirty=true;
        return {...snapshot,project_id:'q',git_branch:'dev'};
      }
      return normal(path,opt);
    };
    dirty=true;await pollOverview();assert.equal(project.value,'p');dirty=false;
    saving=1;await pollOverview();assert.equal(project.value,'p');saving=0;
    conflicts.add({});await pollOverview();assert.equal(project.value,'p');conflicts.clear();
    race=true;await pollOverview();assert.equal(project.value,'p');dirty=false;race=false;
    await pollOverview();assert.equal(project.value,'q');assert.equal(branch.value,'dev');
    assert.match($('notice').textContent,/dev/);
    """)


def test_static_guards():
    html = UI_PANEL_PATH.read_text("utf8")
    assert not any(word in html for word in ("innerHTML","http://","https://","prompt(",".classList",".setAttribute("))
    assert html.count("window.setInterval(")==1
    root = UI_PANEL_PATH.parents[1]
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text("utf-8-sig"))
        if path.name=="hook_entry.py":
            for node in tree.body:
                if isinstance(node,(ast.Import,ast.ImportFrom)):
                    names = [node.module] if isinstance(node,ast.ImportFrom) else [x.name for x in node.names]
                    assert all(n.split(".")[0] in sys.stdlib_module_names for n in names)
        for block in ast.walk(tree):
            if isinstance(block,(ast.With,ast.AsyncWith)) and any(
                    isinstance(n,ast.Call) and getattr(n.func,"attr",getattr(n.func,"id","")) in
                    ("transaction","fold_transaction") for item in block.items for n in ast.walk(item.context_expr)):
                assert not any(isinstance(n,ast.Await) for n in ast.walk(block)), (path,block.lineno)


async def test_mcp_count():
    assert len(await create_mcp_server().list_tools())==8
    assert len(await create_mcp_server(enable_mcp_app=True).list_tools())==11


def test_doctor(tmp_path,monkeypatch):
    monkeypatch.setenv("MEMCARD_HOME",str(tmp_path/"home"))
    result = CliRunner().invoke(app,["doctor","--json","--cwd",str(tmp_path)])
    assert result.exit_code==0
    assert set(json.loads(result.stdout)["checks"])=={"daemon","clis","hooks","recursion_breaker","backend","ledger"}


async def test_codex_stop_to_search_without_git(env,monkeypatch):
    e,m,c,p = env
    fake_git(Path(p["cwd"]))
    monkeypatch.setattr(subprocess,"run",missing_git)
    s = m.init_project(p["cwd"])
    assert s.git_branch=="feat/live-handoff"
    await commit_card_direct(e,m,dict(cwd=p["cwd"],source_harness="codex",topic="Flash frozen"))
    log(Path(p["transcript_path"]),
        dict(type="turn_context",payload=dict(model="gpt-6")),
        dict(type="event_msg",payload=dict(type="user_message",message="Flash active")),
        dict(type="event_msg",payload=dict(type="agent_message",message="reply")),
        dict(type="event_msg",payload=dict(type="token_count",info=dict(model_context_window=258400,
                                                                       last_token_usage=dict(total_tokens=10000)))))
    async def keep_active(**kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(should_fold=False)
    monkeypatch.setattr(type(e.gatekeeper),"evaluate",staticmethod(keep_active))
    assert (await c.post("/internal/hook/stop",json={**p,"harness":"codex"})).status_code==202
    await e.wait_for_background_tasks()
    x = (await c.get(api(s)+"/overview")).json()["branch_context"]
    assert x["context_window_tokens"]==258400 and x["host_model"]=="gpt-6"
    hits = (await c.get(api(s)+"/search?q=Flash")).json()["hits"]
    assert {"active_turn","card"} <= {h["kind"] for h in hits}


@pytest.mark.parametrize("count", [25, 300])
async def test_audit_fold_retains_unseen_tasks_and_ids(env, monkeypatch, count):
    from episodic_ctx.mcp_server.server import dispatch
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "audit").session_id
    m.repo.append_turn(sid, "new issue", "ok")
    before = m.save_branch_state(s, head_text="state", tasks=[
        *[dict(id=f"id{i}", text=f"todo-{i:03d}", priority="P2") for i in range(count)],
        dict(id="closed", text="completed", status="done")])[1]
    complete = e.backend.complete_json
    prompts = []

    async def capture(messages, **kwargs):
        prompts.append(str(messages))
        return await complete(messages, **kwargs)

    monkeypatch.setattr(e.backend, "complete_json", capture)
    result = await dispatch(e, m, "memcard_fold", dict(cwd=p["cwd"], session_id=sid))
    assert result["card"]
    assert "todo-004" in prompts[0] and "todo-005" not in prompts[0]
    after = m.load_pending_tasks(s)
    assert all(task in after for task in before)
    assert sum(t.status == "open" for t in after) == min(count + 1, 300)
    assert any(t.text == "verify" for t in after) == (count < 300)


async def test_audit_native_overflow_rolls_back(env):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    before = m.save_branch_state(s, head_text="before", tasks=[f"[P2] item {i}" for i in range(300)])
    with pytest.raises(ValueError, match="300"):
        await commit_card_direct(e, m, dict(cwd=p["cwd"], confirmed=["checkpoint"], topic="new", pending_tasks=["[P0] overflow"]))
    assert m.load_branch_state(s) == before
    assert not m.list_project_cards(s) and not m.load_handoff_meta(s)


def test_audit_heading_is_line_scoped():
    from episodic_ctx.storage.file_ledger import render_structured_snapshot, model_snapshot
    head = "Document ## Open Tasks in README\n## Open Tasks appendix"
    assert parse_structured_snapshot(head) == (head, [])
    text = render_structured_snapshot(head, [f"task {i}" for i in range(25)])
    assert parse_structured_snapshot(text)[0] == head
    assert len(parse_structured_snapshot(model_snapshot(text))[1]) == 5


async def test_audit_model_change_invalidates_old_window(env, tmp_path):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "a").session_id
    first = dict(type="turn_context", payload=dict(model="gpt-6", model_context_window=258400))
    second = dict(type="turn_context", payload=dict(model="gpt-5"))
    result = CodexAdapter().parse_incremental_turns(log(tmp_path/"models", first, second),session_id=sid)
    assert result.host_model == "gpt-5" and result.host_context_window == 0
    m.repo.update_session_host_tokens(sid, host_model="gpt-6", context_window=258400)
    m.repo.update_session_host_tokens(sid, host_model="gpt-6", context_window=0)
    assert overview(e,m,s)["branch_context"]["context_window_source"] == "captured"
    m.repo.update_session_host_tokens(sid, host_model="gpt-5")
    assert overview(e,m,s)["branch_context"]["context_window_source"] == "model_inferred"


def test_audit_toml_table_ownership(tmp_path):
    adapter = CodexAdapter(home_dir=tmp_path)
    path = adapter.config_toml_path
    path.parent.mkdir()
    original = ("[ features ]\nhooks = false # preserve\n[other]\n"
                "hooks = true # memcard-added\n[unrelated]\nhooks = true # memcard-was-false\n")
    path.write_text(original)
    adapter.install()
    assert tomllib.loads(path.read_text())["features"]["hooks"]
    adapter.uninstall()
    assert path.read_text() == original


@pytest.mark.parametrize("ref", ["broken//name", ".private", "foo.lock", "bad@{branch", "bad/"])
def test_audit_invalid_head_fails_open(tmp_path, monkeypatch, ref):
    monkeypatch.setattr(subprocess, "run", missing_git)
    git = fake_git(tmp_path)
    (git/"HEAD").write_text("ref: refs/heads/"+ref)
    assert detect_git_context(tmp_path).git_branch == "default"


async def test_audit_search_limit_prefers_late_exact_match(env):
    _, m, c, p = env
    s = m.init_project(p["cwd"])
    m.save_branch_state(s, tasks=[f"alpha {i} beta" for i in range(145)] + ["alpha beta"])
    url = api(s)+"/search"
    data = (await c.get(url, params=dict(q="alpha beta",limit=1000))).json()
    assert data["total"] == 146 and len(data["hits"]) == 100
    assert data["hits"][0]["match_text"] == "alpha beta"
    assert data["hits"][1]["score"] < data["hits"][0]["score"]


def test_audit_search_out_of_order_and_repeated_preview():
    run_panel("""
    let resolve;
    const hit={kind:'active_turn',session_id:'s0',turn_id:7,field:'assistant',title:'old turn',
      match_text:'Flash',snippet:'Flash',match_start:0,match_end:5};
    window.MEMCARD_BRIDGE.request=async path=>{
      if(path.includes('/active-preview'))return {active_turns:[]};
      if(path.includes('slow'))return new Promise(r=>resolve=r);
      return {hits:[hit],total:1};
    };
    const input=$('recall-query-input'),out=$('recall-results');
    input.value='slow';const pending=input.oninput();
    input.value='Flash';await input.oninput();resolve({total:0,hits:[]});await pending;
    assert.equal(out.children[1].tag,'button');
    await out.children[1].onclick();await out.children[1].onclick();
    const details=$('branch-context-status').children.find(n=>n.tag==='details');
    const block=details.children[1].children.at(-1);
    assert.equal(block.children.filter(n=>n.tag==='pre').length,1);
    assert.match(content(block),/Assistant:.*Flash/);
    """)


def test_audit_follow_stops_during_rename_and_hidden_page():
    run_panel("""
    const toggle=$('auto-follow-toggle');toggle.checked=true;toggle.onchange();
    const normal=window.MEMCARD_BRIDGE.request;
    let attempts=0;
    window.MEMCARD_BRIDGE.request=async(path,opt)=>{
      if(path.endsWith('/projects'))attempts++;
      return normal(path,opt);
    };
    $('rename-project').onclick();await pollOverview();$('rename-cancel').onclick();
    $('new-task').value='draft';await pollOverview();$('new-task').value='';
    document.visibilityState='hidden';await pollOverview();
    assert.equal(attempts,0);
    """)


def test_audit_config_window_avoids_false_red_alert():
    run_panel("""
    Object.assign(snapshot.branch_context,{current_context_tokens:247680,context_window_tokens:128000,
      context_window_source:'config',context_usage_pct:193.5});
    renderOverview(snapshot);
    const status=$('branch-context-status');
    assert.doesNotMatch(content(status),/193.5%/);
    assert.ok(status.children.find(n=>n.tag==='progress').hidden);
    """)


def test_audit_window_migration_idempotent(tmp_path):
    from episodic_ctx.storage.sqlite_repo import SQLiteRepository
    db = tmp_path/"old.db"
    repo = SQLiteRepository(db)
    sid = repo.find_or_create_harness_session("p","main","codex","old").session_id
    repo.update_session_host_tokens(sid, total_tokens=1500000, context_tokens=1111)
    with repo._connect() as conn:
        conn.execute("ALTER TABLE sessions DROP COLUMN host_model")
        conn.execute("ALTER TABLE sessions DROP COLUMN host_context_window")
    repo.close()
    for expected in (0, 258400):
        repo = SQLiteRepository(db)
        try:
            stats, = repo.branch_session_stats("p","main")
            assert stats["host_context_window"] == expected
            assert stats["host_model"] == ("gpt-6" if expected else "")
            assert stats["host_total_tokens"] == 1500000 and stats["host_context_tokens"] == 1111
            repo.update_session_host_tokens(sid, context_window=258400, host_model="gpt-6")
        finally:
            repo.close()


async def test_audit_search_existing_tracks_and_rolled_back_turns(env):
    e,m,c,p = env
    for track in ("red","blue",""):
        s = m.init_project(p["cwd"], task_track=track)
        label = track or "untracked"
        await commit_card_direct(e,m,dict(cwd=p["cwd"],task_track=track,confirmed=["checkpoint"], topic="needle "+label))
        sid = m.repo.find_or_create_harness_session(s.project_id,s.git_branch,"codex",label).session_id
        m.repo.append_turn(sid,"needle "+label,"reply")
        m.repo.append_turn(sid,"needle rolled-back","reply")
        m.repo.rollback_active_turns(sid,1)
    for track in ("red","blue",""):
        headers = {"X-MemCard-Task-Track":track}
        hits = (await c.get(api(s)+"/search?q=needle", headers=headers)).raise_for_status().json()["hits"]
        assert len(hits)==3 and {h["kind"] for h in hits}=={"head","card","active_turn"}
        assert {h["snippet"] for h in hits} == {"needle "+(track or "untracked")}
        assert (await c.get(api(s)+"/search?q=needle&branch=default@red",headers=headers)).status_code == (
            200 if track=="red" else 404)


async def test_audit_explicit_recall_beats_git_only(env):
    e,m,_,p = env
    await commit_card_direct(e,m,dict(cwd=p["cwd"],topic="unrelated.py"))
    await commit_card_direct(e,m,dict(cwd=p["cwd"],topic="design",rejected=["Flash"]))
    cards = m.list_project_cards(m.resolve_scope(p["cwd"]))
    hit, = recall_cold_cards("Flash",cards,max_results=1,dirty_files=["unrelated.py"],explicit_query=True)
    assert hit.topic=="design"


async def test_audit_daemon_client_does_not_import_fallback_engine(env,monkeypatch):
    from episodic_ctx.mcp_server.server import call_tool
    _,m,c,p = env
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx,"AsyncClient",lambda **kw: client(transport=c._transport,headers=c.headers))
    monkeypatch.setitem(sys.modules,"episodic_ctx.engine",None)
    result = await call_tool("memcard_tasks",dict(cwd=p["cwd"],action="list"),
                             daemon_url="http://test",memcard_home=str(m.memcard_home))
    assert result == {"tasks":[]}
