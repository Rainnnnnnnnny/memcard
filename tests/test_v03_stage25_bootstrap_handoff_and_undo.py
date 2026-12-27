"""All history, schema and UI inputs here are synthetic."""
import ast
import asyncio
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from typer.testing import CliRunner

from episodic_ctx import hook_entry
from episodic_ctx.builder.handoff_renderer import render_handoff_context
from episodic_ctx.cli_memcard import app
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS
from episodic_ctx.llm.backends.base import run_cli
from episodic_ctx.mcp_server.app_bridge import commit_card_direct
from episodic_ctx.models import PendingTask
from episodic_ctx.onboarding.bootstrap import (
    discover_project_transcripts, calibrate_rhythm_from_transcripts, apply_bootstrap,
    _belongs_to_project, extract_bootstrap_episodes,
)
from episodic_ctx.storage.sqlite_repo import clean_preview
from test_v03_daemon_mcp_ui import env
from test_v03_stage23_ux_and_windows_polish import NODE, check_hook
import test_v03_stage23_ux_and_windows_polish as previous


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path/"home"))


def log(tmp, cwd, name="one", n=4, host="codex"):
    if host == "codex":
        path = tmp/".codex"/"sessions"/("rollout-"+name+".jsonl")
        data = [dict(type="session_meta", payload=dict(cwd=str(cwd), id=name, model="test", model_context_window=8192))]
    else:
        path = tmp/".claude"/"projects"/(name+".jsonl") if host == "claude_code" else tmp/(name+".jsonl")
        data = []
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        for role in ("user", "assistant"):
            data.append(dict(type=role, cwd=str(cwd), sessionId=name, message=dict(role=role, content=role+str(i))))
    data.append(dict(type="event_msg", payload=dict(type="token_count", info=dict(
        last_token_usage=dict(total_tokens=123), total_token_usage=dict(total_tokens=456)))))
    path.write_bytes(b"".join(json.dumps(x).encode()+b"\n" for x in data))
    return path


def setup(env, tmp, n=4):
    e,m,c,p = env
    s = m.init_project(p["cwd"])
    path = log(tmp,p["cwd"],n=n)
    return e,m,c,s,path,discover_project_transcripts(e.repo,s)


async def test_header_and_boundary(env,tmp_path,monkeypatch):
    e,m,c,s,path,_ = setup(env,tmp_path)
    log(tmp_path,s.canonical_root+"2","outside")
    log(tmp_path,s.canonical_root,"empty",0)
    log(tmp_path,Path(s.canonical_root)/"sub","two",host="claude_code")
    secret = path.parent/"auth.json"
    secret.touch()
    orig = Path.open
    def checked(path,*args,**kwargs):
        assert path != secret
        return orig(path,*args,**kwargs)
    monkeypatch.setattr(Path,"open",checked)
    rows = discover_project_transcripts(e.repo,s)
    assert {i.source_harness for i in rows} == {"codex","claude_code"}
    assert len(rows)==2 and all(i.turn_count==4 and i.preview_title=="user0" for i in rows)
    assert not _belongs_to_project(s.canonical_root+"2",s.canonical_root)


async def test_missing_cwd_and_unbound_ag(env,tmp_path):
    e,m,c,s,path,_ = setup(env,tmp_path)
    path.write_bytes(b"\n".join(path.read_bytes().splitlines()[1:])+b"\n")
    ag = log(tmp_path,s.canonical_root,"ag",host="antigravity")
    assert not discover_project_transcripts(e.repo,s)
    assert discover_project_transcripts(e.repo,s,extra_paths=[ag])[0].source_harness=="antigravity"


async def test_concurrent_calibration(env,tmp_path):
    e,m,c,s,path,rows = setup(env,tmp_path,25)
    results = await asyncio.gather(*(asyncio.to_thread(calibrate_rhythm_from_transcripts,e.repo,s,rows) for _ in range(3)))
    assert sum(r["observations_added"] for r in results)==2
    assert calibrate_rhythm_from_transcripts(e.repo,s,rows)["sample_count"]==2
    assert discover_project_transcripts(e.repo,s)[0].rhythm_calibrated
    with e.repo._connect() as conn:
        assert conn.execute("SELECT sum(weight) FROM rhythm_observations WHERE trigger_kind='bootstrap'").fetchone()[0]==1.2


def test_episode_cues():
    turns=[SimpleNamespace(user_content=x,prose_token_estimate=3) for x in ("a","b","重写","done","a")]
    assert extract_bootstrap_episodes(turns)==[(2,6),(2,6)]


async def test_active_tail_and_cursor(env,tmp_path):
    e,m,c,s,path,rows = setup(env,tmp_path,24)
    result = await apply_bootstrap(e,m,s,rows)
    sid = result["imported_session_id"]
    turns = e.repo.get_active_turns(sid)
    assert len(turns)==20 and turns[0].user_content=="user4"
    assert e.repo.get_session(sid).transcript_offset==path.stat().st_size
    row = e.repo.branch_session_stats(s.project_id,s.git_branch)[0]
    assert (row["host_context_window"],row["host_model"],row["host_context_tokens"],row["host_total_tokens"])==(8192,"test",123,456)
    assert not (await apply_bootstrap(e,m,s,rows))["imported_session_id"]


async def test_unavailable_no_fallback(env,tmp_path,monkeypatch):
    e,m,c,s,path,rows = setup(env,tmp_path)
    ag = log(tmp_path,s.canonical_root,"ag",host="antigravity")
    rows = [r for r in discover_project_transcripts(e.repo,s,extra_paths=[ag]) if r.source_harness=="antigravity"]
    e._auto_backend=True
    e._custom_backend=False
    factory=Mock(side_effect=ValueError("blocked"))
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend",factory)
    result=await apply_bootstrap(e,m,s,rows,fold_cards=True)
    assert factory.call_args.kwargs["preferred_harness"]=="antigravity"
    assert "memcard_commit_card" in result["skipped_folds"][0]


async def test_explicit_fold(env,tmp_path,monkeypatch):
    e,m,c,s,path,rows = setup(env,tmp_path)
    monkeypatch.setattr(e.backend,"probe",AsyncMock(return_value=SimpleNamespace(available=True)),raising=False)
    result=await apply_bootstrap(e,m,s,rows,fold_cards=True)
    assert result["folded_sessions"]==[result["imported_session_id"]]
    assert m.list_project_cards(s)[0].source_harness=="codex"


async def test_http_revalidates_and_rejects_mixed_batch(env,tmp_path):
    e,m,c,s,path,rows = setup(env,tmp_path)
    base=f"/api/v1/projects/{s.project_id}/bootstrap/"
    assert len((await c.get(base+"discover")).json()["items"])==1
    body=dict(transcript_paths=[str(path),str(path.parent/".."/"secret.jsonl")])
    assert (await c.post(base+"apply",json=body)).status_code==403
    assert not e.repo.list_sessions()
    body["transcript_paths"].pop()
    log(tmp_path,s.canonical_root+"2")
    assert (await c.post(base+"apply",json=body)).status_code==403
    log(tmp_path,s.canonical_root)
    assert (await c.post(base+"apply",json=body)).json()["observations_added"]==1


async def test_token_track_and_strict_opt_in(env,tmp_path):
    e,m,c,s,path,rows = setup(env,tmp_path)
    url=f"/api/v1/projects/{s.project_id}/bootstrap/"
    body=dict(transcript_paths=[str(path)])
    headers={"X-MemCard-Task-Track":"unrelated"}
    assert (await c.get(url+"discover",headers=headers)).status_code==404
    assert (await c.post(url+"apply",json=body,headers=headers)).status_code==404
    assert (await c.post(url+"apply",json=dict(body,fold_cards="true"))).status_code==422
    del c.headers["X-MemCard-Token"]
    assert (await c.post(url+"apply",json=body)).status_code==403


def test_cli_preview_then_apply(tmp_path):
    cwd=tmp_path/"App"
    cwd.mkdir()
    log(tmp_path,cwd)
    args=["bootstrap","--cwd",str(cwd),"--json"]
    runner=CliRunner()
    def invoke(*extra):
        r=runner.invoke(app,args+list(extra))
        assert r.exit_code==0,(r.output,r.exception)
        return json.loads(r.output)
    assert invoke()["items"][0]["turn_count"]==4
    assert not (tmp_path/"home"/"index.db").exists()
    assert invoke("--apply")["observations_added"]==1
    assert invoke()["items"][0]["already_imported"]


@pytest.mark.parametrize("new_window",[False,True])
async def test_old_and_new_antigravity_windows(env,new_window):
    e,m,c,p=env
    s=m.init_project(p["cwd"])
    m.add_pinned_rule(s,"important")
    p.update(harness="antigravity")
    async def pre():
        return (await c.post("/internal/hook/pre-invocation",json=p)).raise_for_status().json()["inject_text"]
    assert "important" in await pre()
    assert not await pre()
    await commit_card_direct(e,m,dict(cwd=p["cwd"],source_harness="codex",topic="update",
                             confirmed=["yes"],state_snapshot="head",pending_tasks=["verify"]))
    before=m.load_handoff_meta(s)
    assert not await pre()  # D2=B: existing window only sees the panel update.
    if not new_window:
        e.config.orchestration.handoff_auto_inject_existing_window = True
        assert "HANDOFF from codex → antigravity" in await pre()
        assert not await pre()
    if new_window:
        p["external_session_id"]="new"
        assert "HANDOFF from codex → antigravity" in await pre()
    assert m.load_handoff_meta(s)==before


def test_lazy_confirmation_budget():
    def packet(host="codex",tasks=True,budget=2200):
        return render_handoff_context(project_slug="p",git_branch="b",branch_head_state="h",
            current_harness="antigravity",previous_harness=host,max_tokens=budget,
            open_tasks=[PendingTask(id="1",text="go")] if tasks else []).inject_text
    assert "Yes / No" in packet()
    assert all("Handoff protocol" not in p for p in [packet("antigravity"),packet(tasks=False),packet(budget=40)])


def panel(check):
    script=UI_PANEL_PATH.read_text("utf8").split("<script>")[1].split("</script>")[0]
    fixture=NODE+r"""
let keydown;
document.addEventListener=(type,cb)=>{if(type==='keydown')keydown=cb};
const requests=[], original=window.MEMCARD_BRIDGE.request;
conflict=false;
snapshot.tasks=[{id:'a',priority:'P1',text:'task',status:'open'},{id:'b',priority:'P2',text:'prior',status:'done'}];
snapshot.branch_context.active_sessions.push({session_id:'ghost',source_harness:'codex',display_label:'ghost'});
window.MEMCARD_BRIDGE.request=async(path,opt)=>{
  requests.push([path,opt.method]);
  if(path.includes('/bootstrap/discover'))return {items:[{transcript_path:'file',source_harness:'codex',preview_title:'title',turn_count:5,prose_tokens:99}]};
  if(path.endsWith('/archive'))return {turns:[{turn_id:1,user_content:'original',assistant_content:'answer'}]};
  return original(path,opt);
};
const walk=n=>[n,...n.children.flatMap(walk)];
const findBtn=(node,label)=>walk(node).find(n=>n.tag==='button' && n.textContent===label);
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const undoKey=async()=>{
  let handled=false;
  keydown({ctrlKey:true,key:'z',preventDefault:()=>handled=true});
  await tick();return handled;
};
"""
    program=fixture+script+"\nsetImmediate(async()=>{\n"+check+"\n});"
    subprocess.run(["node","--unhandled-rejections=strict","-"],input=program,encoding="utf8",timeout=10,check=True)


def test_history_consent():
    panel("""
    assert.ok(!requests.some(([p])=>p.includes('bootstrap')));
    await $('bootstrap-btn').onclick();
    const box=$('bootstrap-panel'),inputs=walk(box).filter(n=>n.type==='checkbox');
    assert.match(content(box),/title/);
    assert.deepEqual(inputs.map(n=>n.checked),[false,true,true,false]);
    inputs[0].checked=true;
    await findBtn(box,'Apply Selected').onclick();
    assert.ok(requests.some(([path,m])=>path.endsWith('/bootstrap/apply') && m==='POST'));
    assert.deepEqual(writes[0].transcript_paths,['file']);assert.equal(writes[0].fold_cards,false);
    """)


def test_arrival_poll_language_and_dismiss():
    panel("""
    const box=$('handoff-banner');
    assert.equal(box.hidden,true);
    snapshot.handoff={last_harness:'antigravity',updated_at:'2026-01-02T10:00:00Z'};
    await pollOverview();assert.match(content(box),/Handoff completed by Antigravity/);
    $('lang-toggle').onclick();assert.match(content(box),/已完成来自 Antigravity 的交接/);
    await findBtn(box,'关闭').onclick();await refresh();assert.ok(box.hidden);
    """)


def test_hint_and_tags():
    assert re.search(r"\.fold-hint\s*\{[^}]*display:\s*block",UI_PANEL_PATH.read_text("utf8")) and "#build-warning, strong.fold-hint" in UI_PANEL_PATH.read_text("utf8")
    assert clean_preview("<send_user_message_question_reply>private\nreply</send_user_message_question_reply>real<SYSTEM_MESSAGE>hidden")=="real"


def test_keyboard_task_completion_and_deletion():
    panel("""
    const list=$('open-tasks-list');
    await walk(list).find(n=>n.type==='checkbox').onchange();
    assert.ok(findBtn($('notice'),'Undo (Ctrl+Z)'));
    assert.ok(await undoKey());assert.equal(writes.at(-1).status,'open');
    await walk(list).find(n=>n.tag==='button').onclick();
    assert.ok(await undoKey());
    assert.deepEqual(writes.at(-1),{priority:'P1',text:'task'});
    assert.ok(requests.some(([p,m])=>p.endsWith('/tasks') && m==='POST'));
    """)


def test_native_text_undo():
    panel("""
    await saveCanonBtn.onclick();
    for(const focus of [{tagName:'INPUT'},{tagName:'TEXTAREA'},{tagName:'SELECT'},{isContentEditable:true}]){
      document.activeElement=focus;assert.equal(await undoKey(),false);
    }
    assert.equal(writes.length,1);
    """)


@pytest.mark.parametrize("kind",["pin","head","card","rename"])
def test_restore_edit(kind):
    panel("const kind='"+kind+"';"+"""
    const path=base+'/cards/s0/ep_001';
    if(kind==='pin')await save(base+'/pinned',{text:'new'});
    if(kind==='head')await save(br+'/snapshot',{head_text:'new'});
    if(kind==='card')await save(path,{topic:'new',expected_revision:1});
    if(kind==='rename'){$('rename-input').value='new';await $('rename-save').onclick()}
    await findBtn($('notice'),'Undo (Ctrl+Z)').onclick();
    const last=writes.at(-1);
    if(kind==='pin')assert.deepEqual(last,{text:'first',expected_sha256:'A'});
    if(kind==='head')assert.deepEqual(last,{head_text:'head',expected_sha256:'B'});
    if(kind==='card'){assert.equal(last.expected_revision,1);assert.equal(last.topic,'test')}
    if(kind==='rename')assert.equal(last.display_name,'');
    assert.equal(workspace.undoStack.length,0);
    """)


def test_completed_reopen():
    panel(r"""
    const box=$('completed-tasks-details');
    assert.ok(!box.open);assert.match(content(box),/Completed \(1\)/);
    await findBtn(box,'Reopen').onclick();assert.equal(writes[0].status,'open');
    assert.ok(await undoKey());assert.equal(writes[1].status,'done');
    """)


def test_ghost_and_quota():
    panel("""
    const filter=$('session-filter');
    assert.ok(filter.children.some(n=>n.value==='s0'));
    assert.ok(!filter.children.some(n=>n.value==='ghost'));
    assert.doesNotMatch(content($('branch-context-status')),/ghost/);
    assert.match(content($('branch-context-status')),/idle sessions/);
    snapshot.backend_info.active_backend='native_mcp';
    snapshot.backend_info.primary_model='gpt-5-codex';
    await refresh();
    assert.match(content($('quota-status')),/Host-native zero-key/);
    assert.doesNotMatch(content($('quota-status')),/codex_cli|gpt-5-codex/);
    """)


def test_archive_toggle_cache():
    panel("""
    const cards=$('cards-list'), raw=walk(cards).find(n=>n.tag==='pre');
    const toggle=findBtn(cards,'View Archive');
    assert.ok(raw.hidden);
    await toggle.onclick();assert.ok(!raw.hidden);assert.equal(toggle.textContent,'Hide Archive');
    await toggle.onclick();assert.ok(raw.hidden);assert.equal(toggle.textContent,'View Archive');
    await toggle.onclick();assert.match(raw.textContent,/original/);
    assert.equal(requests.filter(([p])=>p.endsWith('/archive')).length,1);
    """)


def test_windowless_spawn(tmp_path,monkeypatch):
    pythonw=tmp_path/"pythonw.exe"
    pythonw.touch()
    monkeypatch.setattr(sys,"executable",str(tmp_path/"python.exe"))
    monkeypatch.setattr(hook_entry,"os",SimpleNamespace(name="nt",environ={}))
    monkeypatch.setattr(subprocess,"STARTUPINFO",lambda:SimpleNamespace(dwFlags=0),raising=False)
    monkeypatch.setattr(subprocess,"STARTF_USESHOWWINDOW",1,raising=False)
    monkeypatch.setattr(subprocess,"SW_HIDE",0,raising=False)
    spawn=Mock(side_effect=[PermissionError(),object()])
    hook_entry.spawn_detached_daemon(tmp_path,popen=spawn)
    for call in spawn.call_args_list:
        assert call.args[0][0]==str(pythonw)
        flags=call.kwargs["creationflags"]
        assert flags & 0x08000208 == 0x08000200
        startup=call.kwargs["startupinfo"]
        assert startup.dwFlags & 1 and startup.wShowWindow==0
    assert 'getattr(subprocess, "CREATE_NO_WINDOW", 0)' in inspect.getsource(run_cli)


async def test_auto_native_overview(env,monkeypatch):
    e,m,c,p=env
    s=m.init_project(p["cwd"])
    ag=e.repo.find_or_create_harness_session(s.project_id,s.git_branch,"antigravity","ag")
    e.repo.append_turn(ag.session_id,"input","reply")
    e.repo.find_or_create_harness_session(s.project_id,s.git_branch,"codex","idle")
    e._auto_backend=True
    e._custom_backend=False
    monkeypatch.setattr(e.backend,"name","codex_cli",raising=False)
    monkeypatch.setattr(e.backend,"tier_summary",lambda:dict(primary_model="gpt-5-codex"),raising=False)
    factory=Mock(side_effect=ValueError("blocked"))
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend",factory)
    info=(await c.get(f"/api/v1/projects/{s.project_id}/overview")).json()["backend_info"]
    assert info["active_backend"]=="native_mcp" and info["scoped_harness"]=="antigravity"
    assert "codex_cli" not in str(info) and "gpt-5-codex" not in str(info)


async def test_all_locked_contracts(tmp_path,monkeypatch):
    check_hook()
    await previous.test_existing_8_and_11_mcp_tools_and_doctor_6_checks_remain_locked(tmp_path,monkeypatch)
    assert CODEX_HOOK_COMMANDS=={"SessionStart":"memcard hook codex session-start",
                                "UserPromptSubmit":"memcard hook codex user-prompt-submit",
                                "PreCompact":"memcard hook codex pre-compact","Stop":"memcard hook codex stop"}
    html=UI_PANEL_PATH.read_text("utf8")
    assert html.count("window.setInterval(")==1
    assert not any(bad in html for bad in ("innerHTML","http://","https://","prompt(",".classList",".setAttribute("))
    count=0
    for path in UI_PANEL_PATH.parents[1].rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8-sig"))):
            if isinstance(node,(ast.With,ast.AsyncWith)) and any(
                re.search(r"(?:fold_transaction|\.transaction)\(",ast.unparse(i.context_expr)) for i in node.items):
                count+=1
                assert not any(isinstance(n,ast.Await) for n in ast.walk(node)),path
    assert count>=36


async def test_explicit_path_does_not_override_host(env,tmp_path):
    e,m,c,s,path,_=setup(env,tmp_path)
    rows=discover_project_transcripts(e.repo,s,extra_paths=[path])
    assert [i.source_harness for i in rows]==["codex"]
    log(tmp_path,s.canonical_root+"2")
    assert not discover_project_transcripts(e.repo,s,extra_paths=[path])


async def test_bound_track_log_not_available_in_other_track(env,tmp_path):
    e,m,c,p=env
    first=m.init_project(p["cwd"],task_track="alpha")
    second=m.init_project(p["cwd"],task_track="beta")
    path=log(tmp_path,p["cwd"])
    e.repo.find_or_create_harness_session(first.project_id,first.git_branch,"codex","one",path)
    url=f"/api/v1/projects/{first.project_id}/bootstrap/"
    headers={"X-MemCard-Task-Track":"beta"}
    assert (await c.get(url+"discover",headers=headers)).json()["items"]==[]
    body=dict(branch=second.git_branch,transcript_paths=[str(path)])
    assert (await c.post(url+"apply",headers=headers,json=body)).status_code==403


def test_workspace_stack_and_stale_undo():
    panel("""
    for(let i=0;i<22;i++)await save(base+'/pinned',{text:String(i)});
    assert.equal(workspace.undoStack.length,20);
    workspace.undoStack.at(-1).version='old';
    await undoLastAction();assert.equal(writes.length,22);
    const before=workspace;
    selectWorkspace({...snapshot,git_branch:'other'});
    assert.equal(workspace.undoStack.length,0);
    selectWorkspace(snapshot);assert.equal(workspace,before);
    """)


# Stage 2.5 architecture review
@pytest.mark.parametrize("host", ["codex", "claude_code", "antigravity"])
async def test_review_late_project_switch_rejects_whole_file(env, tmp_path, host):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    path = log(tmp_path, s.canonical_root, "mixed", 12, host)
    with path.open("ab") as stream:
        stream.write(json.dumps(dict(type="turn_context", payload=dict(cwd=s.canonical_root+"2"))).encode()+b"\n")
    assert not discover_project_transcripts(e.repo, s, extra_paths=[path])
    assert not e.repo.list_sessions()


async def test_review_preview_binding_and_replay(env, tmp_path):
    e, m, c, s, path, rows = setup(env, tmp_path)
    url = f"/api/v1/projects/{s.project_id}/bootstrap/apply"
    body = dict(transcript_paths=[str(path)], fingerprints={str(path): rows[0].content_sha256},
                preview_imported={str(path): False})
    log(tmp_path, s.canonical_root, n=5)
    assert (await c.post(url, json=body)).status_code == 409
    assert not e.repo.list_sessions()
    body["fingerprints"][str(path)] = discover_project_transcripts(e.repo, s)[0].content_sha256
    assert (await c.post(url, json=body)).status_code == 200
    assert (await c.post(url, json=body)).status_code == 409


async def test_review_hardlink_not_discovered(env, tmp_path, monkeypatch):
    import os
    e, m, c, s, path, rows = setup(env, tmp_path)
    try:
        (tmp_path/"other.jsonl").hardlink_to(path)
    except PermissionError:
        # Restricted Windows sandboxes may deny CreateHardLink. Exercise the
        # same file identity check with the OS-reported link count simulated.
        fstat = os.fstat
        def linked(fd):
            stat = fstat(fd)
            values = list(stat)
            values[3] = 2
            return os.stat_result(values)
        monkeypatch.setattr(os, "fstat", linked)
    assert not discover_project_transcripts(e.repo, s)


def test_review_network_paths_rejected_before_resolution(monkeypatch):
    def fail(*args, **kw):
        raise AssertionError("network resolution")
    monkeypatch.setattr(Path, "resolve", fail)
    assert not _belongs_to_project("//remote/share/chat", "D:/App")


async def test_review_batch_no_partial_writes(env, tmp_path):
    from episodic_ctx.onboarding.bootstrap import HistoryChanged
    e, m, c, s, path, rows = setup(env, tmp_path)
    log(tmp_path, s.canonical_root, "another")
    items = discover_project_transcripts(e.repo, s)
    assert len(items) == 2
    Path(items[1].transcript_path).write_bytes(b"{}\n")
    with pytest.raises(HistoryChanged):
        await apply_bootstrap(e, m, s, items)
    assert not e.repo.list_sessions()


async def test_review_concurrent_import_two_connections(env, tmp_path):
    from episodic_ctx.storage.scope import ScopeManager
    from episodic_ctx.storage.sqlite_repo import SQLiteRepository
    e, m, c, s, path, rows = setup(env, tmp_path)
    log(tmp_path, s.canonical_root, "two")
    items = discover_project_transcripts(e.repo, s)
    other = SQLiteRepository(e.repo.db_path)
    try:
        results = await asyncio.gather(apply_bootstrap(e, m, s, items),
                                       apply_bootstrap(None, ScopeManager(other, memcard_home=m.memcard_home), s, items))
        assert sum(r["observations_added"] for r in results) == 2
        assert sum(bool(r["imported_session_id"]) for r in results) == 1
        assert sum(r.turn_count for r in e.repo.list_sessions()) == 4
    finally:
        other.close()


async def test_review_history_fold_single_call_preserves_live_state(env, tmp_path, monkeypatch):
    e, m, c, s, path, rows = setup(env, tmp_path)
    state = m.save_branch_state(s, head_text="current", tasks=["live"])
    owner = m.update_handoff_meta(s, last_harness="antigravity", last_session_id="current")
    monkeypatch.setattr(e.backend, "probe", AsyncMock(return_value=SimpleNamespace(available=True)), raising=False)
    complete = AsyncMock(wraps=e.backend.complete_json)
    monkeypatch.setattr(e.backend, "complete_json", complete)
    results = await asyncio.gather(*(apply_bootstrap(e, m, s, rows, fold_cards=True) for _ in range(3)))
    assert sum(len(r["folded_sessions"]) for r in results) == 1
    assert complete.await_count == 1
    assert m.load_branch_state(s) == state and m.load_handoff_meta(s) == owner
    assert calibrate_rhythm_from_transcripts(e.repo, s, rows)["sample_count"] == 1


async def test_review_cross_host_custom_backend_blocked(env, tmp_path, monkeypatch):
    e, m, c, s, path, rows = setup(env, tmp_path)
    monkeypatch.setattr(e.backend, "name", "claude_cli", raising=False)
    probe = AsyncMock(return_value=SimpleNamespace(available=True))
    monkeypatch.setattr(e.backend, "probe", probe, raising=False)
    result = await apply_bootstrap(e, m, s, rows, fold_cards=True)
    assert result["skipped_folds"] and not result["folded_sessions"]
    probe.assert_not_awaited()


async def test_review_track_claim_after_discovery(env, tmp_path):
    from episodic_ctx.onboarding.bootstrap import HistoryChanged
    e, m, c, s, path, rows = setup(env, tmp_path)
    lane = m.init_project(s.canonical_root, task_track="new-track")
    e.repo.find_or_create_harness_session(s.project_id, lane.git_branch, "codex", "one", path)
    with pytest.raises(HistoryChanged):
        await apply_bootstrap(e, m, s, rows)
    assert len(e.repo.list_sessions()) == 1


async def test_review_actual_rendered_handoff_dedup(env, monkeypatch):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    e.config.orchestration.handoff_auto_inject_existing_window = True
    m.save_branch_state(s, head_text="old")
    m.update_handoff_meta(s, last_harness="codex", last_session_id="one")
    def during_git(*args):
        m.save_branch_state(s, head_text="changed")
        m.update_handoff_meta(s, last_harness="claude_code", last_session_id="two")
        return []
    monkeypatch.setattr("episodic_ctx.daemon.routes_hooks.get_git_dirty_files", during_git)
    p.update(harness="antigravity")
    async def pre():
        return (await c.post("/internal/hook/pre-invocation",json=p)).raise_for_status().json()["inject_text"]
    first = await pre()
    assert "HANDOFF from claude_code" in first and "changed" in first
    assert not await pre()
    m.update_handoff_meta(s, last_harness="antigravity", last_session_id="this")
    assert not await pre()


async def test_review_optimistic_task_and_rename_checks(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    task = m.save_branch_state(s, tasks=["original"])[1][0].model_dump()
    base = f"/api/v1/projects/{s.project_id}"
    path = base+"/branches/"+s.branch_dir_name+"/tasks/"+task["id"]
    assert (await c.put(path, json=dict(expected_task=task, status="done"))).is_success
    assert (await c.put(path, json=dict(expected_task=task, status="open"))).status_code == 409
    assert (await c.request("DELETE", path, json=dict(expected_task=task))).status_code == 409
    assert m.load_pending_tasks(s)[0].status == "done"
    name = base+"/display-name"
    assert (await c.put(name,json=dict(expected_alias="", display_name="one"))).is_success
    assert (await c.put(name,json=dict(expected_alias="", display_name="two"))).status_code == 409


async def test_review_restore_stable_task_identity(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    tasks = m.save_branch_state(s, tasks=["first","second"])[1]
    url = f"/api/v1/projects/{s.project_id}/branches/{s.branch_dir_name}/tasks"
    assert (await c.delete(url+"/"+tasks[0].id)).is_success
    body = dict(restore_id=tasks[0].id, text="first", priority="P1", position=0)
    assert (await c.post(url,json=body)).is_success
    assert (await c.post(url,json=body)).status_code == 409
    assert [t.id for t in m.load_pending_tasks(s)] == [t.id for t in tasks]


def test_review_undo_does_not_pop_other_action():
    panel("""
    await save(base+'/pinned',{text:'mine'});
    const orig=window.MEMCARD_BRIDGE.request;
    let release;
    window.MEMCARD_BRIDGE.request=async(path,opt)=>{
      if(opt.method==='PUT')await new Promise(resolve=>release=resolve);
      return orig(path,opt);
    };
    const pending=undoLastAction();
    await save(br+'/snapshot',{head_text:'overlap'});
    remember(workspace,{path:'another',body:{}});
    release();await pending;
    assert.deepEqual(workspace.undoStack.map(a=>a.path),['another']);
    assert.equal(writes.length,2);
    """)


def test_review_stale_undo_can_skip_without_write():
    panel("""
    await save(base+'/pinned',{text:'one'});
    await save(br+'/snapshot',{head_text:'two'});
    workspace.undoStack.at(-1).version='obsolete';
    await undoLastAction();
    await findBtn($('notice'),'Skip this action').onclick();
    assert.equal(writes.length,2);
    assert.ok(await undoKey());
    assert.equal(writes.at(-1).text,'first');
    """)


def test_review_task_chain_rebinds_after_undo_delete():
    panel("""
    snapshot.tasks[0].updated_at='original';
    await refresh();
    const path=br+'/tasks/a', orig=window.MEMCARD_BRIDGE.request;
    window.MEMCARD_BRIDGE.request=async(url,opt)=>{
      if(opt.method==='GET')return orig(url,opt);
      const body=JSON.parse(opt.body);writes.push(body);
      if(opt.method==='DELETE')snapshot.tasks.shift();
      else if(opt.method==='POST')snapshot.tasks.unshift({id:body.restore_id,text:body.text,status:'open',priority:body.priority,updated_at:'restored'});
      else snapshot.tasks[0].status=body.status;
      return structuredClone({tasks:snapshot.tasks});
    };
    await save(path,{status:'done'});
    await save(path,{status:'open'});
    await save(path,{},'DELETE');
    await undoLastAction();assert.equal(snapshot.tasks[0].id,'a');
    await undoLastAction();assert.equal(writes.at(-1).expected_task.updated_at,'restored');
    assert.equal(snapshot.tasks[0].status,'done');
    await undoLastAction();assert.equal(snapshot.tasks[0].status,'open');
    """)


async def test_review_probe_error_defaults_to_native(env, monkeypatch):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    meta = e.repo.find_or_create_harness_session(s.project_id,s.git_branch,"antigravity","ag")
    e.repo.update_session_host_tokens(meta.session_id, context_tokens=111)
    e.repo.find_or_create_harness_session(s.project_id,s.git_branch,"codex","idle")
    e._auto_backend = True
    monkeypatch.setattr(e.backend, "probe", AsyncMock(side_effect=OSError("unavailable")), raising=False)
    response = await c.get(f"/api/v1/projects/{s.project_id}/overview")
    info = response.raise_for_status().json()["backend_info"]
    assert info["active_backend"] == "native_mcp" and info["scoped_harness"] == "antigravity"


def test_review_follow_resets_banner_and_respects_consent():
    panel("""
    snapshot.handoff.updated_at='2026-01-03T10:00:00Z';
    await pollOverview();assert.ok(!$('handoff-banner').hidden);
    follow.checked=true;
    await $('bootstrap-btn').onclick();assert.equal(canFollow(),false);
    await findBtn($('bootstrap-panel'),'Cancel').onclick();
    const orig=window.MEMCARD_BRIDGE.request;
    window.MEMCARD_BRIDGE.request=async(url,opt)=>{
      if(url==='/api/v1/projects')return {projects:[{project_id:'b',branches:['next']}],
        latest_active:{project_id:'b',git_branch:'next',updated_at:'now'}};
      if(url.includes('/projects/b/overview'))return {...structuredClone(snapshot),project_id:'b',git_branch:'next'};
      return orig(url,opt);
    };
    await pollOverview();assert.equal(project.value,'b');assert.ok($('handoff-banner').hidden);
    """)


async def test_review_late_session_identity_change(env, tmp_path):
    e,m,c,s,path,rows = setup(env,tmp_path)
    with path.open("ab") as stream:
        stream.write(json.dumps(dict(type="session_meta",payload=dict(cwd=s.canonical_root,id="other"))).encode()+b"\n")
    assert not discover_project_transcripts(e.repo,s)


async def test_review_unselected_history_no_model_or_import(env, tmp_path):
    e,m,c,s,path,rows = setup(env,tmp_path)
    result = await apply_bootstrap(e,m,s,rows,calibrate_rhythm=False,import_latest_active=False)
    assert result["observations_added"] == 0 and not e.repo.list_sessions()


def test_architect_win_job_child_has_no_visible_console_window():
    if sys.platform != "win32":
        return
    from episodic_ctx.llm.backends._win_job import CliJob

    py = Path(sys.executable)
    pw = py.with_name("pythonw.exe")
    launcher_exe = pw if pw.is_file() else py
    probe = (
        "import ctypes;"
        "hwnd=ctypes.windll.kernel32.GetConsoleWindow();"
        "vis=bool(ctypes.windll.user32.IsWindowVisible(hwnd)) if hwnd else False;"
        "print(f'{hwnd}:{vis}')"
    )
    job = CliJob()
    try:
        argv = job.wrap([str(py), "-c", probe])
        argv[0] = str(launcher_exe)
        res = subprocess.run(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
            text=True, timeout=10, check=True,
        )
        assert res.stdout.strip() == "0:False", (res.stdout, res.stderr)
    finally:
        job.close()


async def test_architect_restore_invalid_position_and_noncanonical_track_path(env, tmp_path):
    e, m, c, p = env
    first = m.init_project(p["cwd"], task_track="alpha")
    second = m.init_project(p["cwd"], task_track="beta")
    path = log(tmp_path, p["cwd"])
    noncanonical = str(path.parent / ".." / path.parent.name / path.name)
    e.repo.find_or_create_harness_session(first.project_id, first.git_branch, "codex", "other-ext", noncanonical)
    assert not discover_project_transcripts(e.repo, second)
    url = f"/api/v1/projects/{first.project_id}/branches/{first.branch_dir_name}/tasks"
    res = await c.post(url, json=dict(restore_id="t_1", text="x", priority="P1", position="bad"))
    assert res.status_code == 422
    res_null = await c.post(url, json=dict(restore_id="t_2", text="x", priority="P1", position=None))
    assert res_null.status_code == 200
    assert any(t["id"] == "t_2" for t in res_null.json()["tasks"])


async def test_live_fix_current_session_turns_not_polluted_by_older_sessions(env):
    from episodic_ctx.mcp_server.server import overview
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    old = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "old-chat")
    for i in range(12):
        e.repo.append_turn(old.session_id, f"old u{i}", f"old a{i}", prose_token_estimate=800)
    # New conversation has only 2 turns and low context
    fresh = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "new-chat")
    for i in range(2):
        e.repo.append_turn(fresh.session_id, f"new u{i}", f"new a{i}", prose_token_estimate=500)
    e.repo.update_session_host_tokens(fresh.session_id, context_tokens=20000, host_model="gemini-4-neon-xhigh")
    ctx = overview(e, m, s)["branch_context"]
    assert ctx["current_session_id"] == fresh.session_id
    assert ctx["current_active_turns"] == 2
    assert ctx["total_active_turns"] == 14
    assert ctx["rhythm_fold_recommended"] is False


def test_live_fix_completed_overflow_native_zero_quota_and_bootstrap_hint():
    html = UI_PANEL_PATH.read_text("utf8")
    assert ".task-done-text" in html and "overflow-wrap: anywhere" in html
    assert ".task-row button { flex-shrink: 0; }" in html
    panel(r"""
    snapshot.branch_context.current_active_turns=2;
    snapshot.branch_context.current_active_prose_tokens=900;
    snapshot.branch_context.current_active_io_tokens=100;
    snapshot.branch_context.total_active_turns=14;
    snapshot.backend_info.active_backend='native_mcp';
    snapshot.quota={main_session_tokens:72000,flash_calls:0,pro_calls:0,refold_calls:0,bg_input_tokens:0,bg_output_tokens:0,estimated_overhead_pct:0};
    await refresh();
    assert.match(content($('branch-context-status')), /2 active turns.*older sessions/);
    assert.match(content($('branch-context-status')), /Target turns 2 \/ 4\.0/);
    assert.match(content($('quota-status')), /Background LLM: off/);
    assert.doesNotMatch(content($('quota-status')), /Flash 0/);
    const doneSpan=walk($('completed-tasks-details')).find(n=>n.className==='task-done-text');
    assert.ok(doneSpan);
    await $('bootstrap-btn').onclick();
    assert.match(content($('bootstrap-panel')), /mid-project onboarding/);
    """)


async def test_live_fix_byok_refuses_unauthenticated_remote_call(monkeypatch):
    from episodic_ctx.config import ModelEndpointConfig, ModelsConfig
    from episodic_ctx.llm.backends.base import BackendError
    from episodic_ctx.llm.backends.byok_http import ByokHttpBackend
    from episodic_ctx.llm.client import OpenAICompatClient

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    client = OpenAICompatClient()
    called = Mock(side_effect=AssertionError("must not hit remote network without API key"))
    monkeypatch.setattr(client, "chat_json_with_usage", called)
    backend = ByokHttpBackend(
        client,
        ModelsConfig(
            primary=ModelEndpointConfig(base_url="https://api.deepseek.com/v1", api_key_env="DEEPSEEK_API_KEY", model="deepseek-chat"),
            gatekeeper=ModelEndpointConfig(base_url="https://api.deepseek.com/v1", api_key_env="DEEPSEEK_API_KEY", model="deepseek-chat"),
        ),
    )
    with pytest.raises(BackendError, match="refusing unauthenticated remote call"):
        await backend.complete_json([{"role": "user", "content": "hi"}], tier="primary")
    called.assert_not_called()


async def test_live_fix_assistant_only_wakeup_merges_into_active_user_turn(env, tmp_path):
    e, m, c, p = env
    m.init_project(p["cwd"])
    tpath = tmp_path / "ag_transcript.jsonl"
    # Turn 1: real user message + initial planner reply
    tpath.write_text(
        json.dumps({"type": "USER_INPUT", "content": "Audit Stage 2.5"}) + "\n"
        + json.dumps({"type": "PLANNER_RESPONSE", "content": "Running pytest in background."}) + "\n",
        encoding="utf-8",
    )
    hook_req = dict(harness="antigravity", external_session_id="conv-1", cwd=p["cwd"], transcript_path=str(tpath))
    assert (await c.post("/internal/hook/stop", json=hook_req)).status_code == 202
    await e.wait_for_background_tasks()
    # Wakeup 1 & 2: system message + planner response with NO new USER_INPUT
    with tpath.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "SYSTEM_MESSAGE", "content": "Task finished"}) + "\n")
        f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "All 442 tests passed!"}) + "\n")
    assert (await c.post("/internal/hook/stop", json=hook_req)).status_code == 202
    await e.wait_for_background_tasks()
    sessions = [s for s in e.repo.list_sessions() if s.external_session_id == "conv-1"]
    turns = e.repo.get_active_turns(sessions[0].session_id)
    assert len(turns) == 1
    assert turns[0].user_content == "Audit Stage 2.5"
    assert "Running pytest in background." in turns[0].assistant_content
    assert "All 442 tests passed!" in turns[0].assistant_content


async def test_live_fix_latest_active_prefers_real_project_over_empty_ghost_and_ui_defaults_to_it(env, tmp_path):
    e, m, c, p = env
    real_dir = tmp_path / "RealProject"
    ghost_dir = tmp_path / "app"
    real_dir.mkdir(); ghost_dir.mkdir()
    real = m.init_project(real_dir)
    s_real = e.repo.find_or_create_harness_session(real.project_id, real.git_branch, "antigravity", "r1")
    e.repo.append_turn(s_real.session_id, "hello", "world")
    # Later, an empty ghost project registers a 0-turn session (e.g. Codex MSIX app dir)
    ghost = m.init_project(ghost_dir)
    e.repo.find_or_create_harness_session(ghost.project_id, ghost.git_branch, "codex", "g1")
    data = (await c.get("/api/v1/projects")).json()
    assert data["latest_active"]["project_id"] == real.project_id
    panel("""
    await loadProjects({
      projects:[{project_id:'app_ghost',display_name:'app',branches:['default']},{project_id:'real_p',display_name:'Real',branches:['default','dev']}],
      latest_active:{project_id:'real_p',git_branch:'dev',updated_at:'2026-12-22T21:00:00Z'}
    });
    assert.equal(project.value,'real_p');
    assert.equal(branch.value,'dev');
    """)


def test_live_fix_bootstrap_select_all_and_invert():
    panel("""
    const orig=window.MEMCARD_BRIDGE.request;
    window.MEMCARD_BRIDGE.request=async(path,opt)=>{
      if(path.includes('/bootstrap/discover'))return {items:[
        {transcript_path:'f1',source_harness:'codex',preview_title:'first',turn_count:3,prose_tokens:50},
        {transcript_path:'f2',source_harness:'antigravity',preview_title:'second',turn_count:5,prose_tokens:90},
      ]};
      return orig(path,opt);
    };
    await $('bootstrap-btn').onclick();
    const box=$('bootstrap-panel');
    const cbs=()=>walk(box).filter(n=>n.type==='checkbox');
    assert.deepEqual(cbs().map(n=>n.checked),[false,false,true,true,false]);
    await findBtn(box,'Select All').onclick();
    assert.deepEqual(cbs().map(n=>n.checked),[true,true,true,true,false]);
    assert.match(content(box),/Selected 2 \\/ 2/);
    cbs()[0].checked=false;
    await findBtn(box,'Invert').onclick();
    assert.deepEqual(cbs().map(n=>n.checked),[true,false,true,true,false]);
    assert.match(content(box),/Selected 1 \\/ 2/);
    """)


async def test_live_fix_native_commit_records_rhythm_only_for_real_turns(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    # Empty session synthetic marker commit must NOT pollute rhythm baseline
    await commit_card_direct(e, m, dict(cwd=p["cwd"], source_harness="antigravity", topic="empty-marker"))
    assert e.rhythm_estimator.get_baseline("engineering").sample_count == 0
    # Real active turns commit MUST feed rhythm baseline
    sess = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "real-sess")
    for i in range(4):
        e.repo.append_turn(sess.session_id, f"user {i}", f"assistant {i}", prose_token_estimate=500)
    await commit_card_direct(e, m, dict(cwd=p["cwd"], source_harness="antigravity", session_id=sess.session_id, topic="real-work"))
    base = e.rhythm_estimator.get_baseline("engineering")
    assert base.sample_count == 1
    assert base.t_hat < 10.0


async def test_live_fix_windowsapps_codex_prewarm_ignored(env):
    e, m, c, p = env
    msix_cwd = r"C:\Program Files\WindowsApps\OpenAI.Codex_26.1215.8310.0_x64__2p2nqsd0c76g0\app"
    r1 = await c.post("/internal/hook/session-start", json=dict(harness="codex", external_session_id="prewarm", cwd=msix_cwd))
    r2 = await c.post("/internal/hook/stop", json=dict(harness="codex", external_session_id="prewarm", cwd=msix_cwd))
    assert r1.status_code == 200 and r1.json().get("inject_text", "") == ""
    assert r2.status_code == 202 and r2.json().get("accepted") is False
    assert not any("windowsapps" in row["canonical_root"].lower() for row in e.repo.list_projects())


async def test_live_fix_bootstrap_preserves_mtime_and_never_hijacks_live_antigravity_session(env, tmp_path):
    import os
    from episodic_ctx.mcp_server.server import overview
    e, m, c, s, path, _ = setup(env, tmp_path, n=6)
    # Mark historical Codex file as modified 2 hours ago
    old_mtime = path.stat().st_mtime - 7200
    os.utime(path, (old_mtime, old_mtime))
    # Live Antigravity conversation is active RIGHT NOW
    ag = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "live-ag")
    e.repo.append_turn(ag.session_id, "live prompt", "live reply")
    rows = discover_project_transcripts(e.repo, s)
    await apply_bootstrap(e, m, s, rows, calibrate_rhythm=True, import_latest_active=True)
    ctx = overview(e, m, s)["branch_context"]
    assert ctx["current_session_id"] == ag.session_id
    assert ctx["active_sessions"][0]["source_harness"] == "antigravity"


def test_live_fix_bootstrap_inline_result_banner():
    panel("""
    const orig=window.MEMCARD_BRIDGE.request;
    window.MEMCARD_BRIDGE.request=async(path,opt)=>{
      if(path.includes('/bootstrap/discover'))return {items:[
        {transcript_path:'f1',source_harness:'codex',preview_title:'first',turn_count:4,prose_tokens:80},
      ]};
      if(path.includes('/bootstrap/apply'))return {
        calibrated_sessions:1,observations_added:2,sample_count:2,t_hat:6.5,k_hat:7200,imported_session_id:'mc_1'
      };
      return orig(path,opt);
    };
    await $('bootstrap-btn').onclick();
    const box=$('bootstrap-panel'), res=$('bootstrap-result');
    await findBtn(box,'Apply Selected').onclick();
    assert.equal(res.hidden,false);
    assert.match(res.textContent,/Select at least one/);
    await findBtn(box,'Select All').onclick();
    await findBtn(box,'Apply Selected').onclick();
    assert.equal(res.hidden,false);
    assert.match(res.textContent,/calibrated 1 sessions.*\\+2 samples.*n=2.*6\\.5 turns/);
    """)


async def test_live_fix_antigravity_native_fold_nudge_fires_once_per_cycle_and_resets_after_commit(env, monkeypatch):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    m.add_pinned_rule(s, "keep gates")
    e.config.orchestration.rhythm_enabled = True
    e._auto_backend = True
    e._custom_backend = False
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend", Mock(side_effect=ValueError("no agy")))
    p.update(harness="antigravity", external_session_id="ag-nudge")

    async def pre():
        return (await c.post("/internal/hook/pre-invocation", json=p)).raise_for_status().json()["inject_text"]

    # First call injects normal project memory
    assert "keep gates" in await pre()
    # Second call below threshold is debounced (empty)
    assert await pre() == ""
    # Cross threshold (10 turns >= default t_hat 10.0)
    sess = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "ag-nudge")
    for i in range(10):
        e.repo.append_turn(sess.session_id, f"u{i}", f"a{i}", prose_token_estimate=200)
    nudge1 = await pre()
    assert "[MEMCARD FOLD REQUIRED]" in nudge1 and "memcard_commit_card" in nudge1
    # Next turn before committing stays debounced (no spam)
    assert await pre() == ""
    # Commit native card -> resets active buffer and advances episode_count
    await commit_card_direct(e, m, dict(cwd=p["cwd"], source_harness="antigravity", session_id=sess.session_id, topic="cycle1"))
    assert await pre() == ""
    # Next cycle crosses threshold again -> fires a fresh reminder
    for i in range(10):
        e.repo.append_turn(sess.session_id, f"u2-{i}", f"a2-{i}", prose_token_estimate=200)
    assert "[MEMCARD FOLD REQUIRED]" in await pre()


async def test_live_fix_codex_dynamic_model_discovery_and_unsupported_model_fallback(tmp_path, monkeypatch):
    from episodic_ctx.config import BackendConfig
    from episodic_ctx.llm.backends.codex_cli import CodexCliBackend

    # 1) No ~/.codex/config.toml -> cli_default and omits -m
    cfg = BackendConfig(provider="codex_cli", codex_binary=sys.executable, neutral_cwd=tmp_path / "neutral")
    driver = CodexCliBackend(cfg)
    assert driver.model_for("primary") == "cli_default"
    assert "-m" not in driver.build_args(tier="primary", schema_path=None, output_path=tmp_path / "o.json")

    # 2) ~/.codex/config.toml present -> dynamically tracks configured model
    codex_dir = tmp_path / ".codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    (codex_dir / "config.toml").write_text('model = "gpt-6.3-astra"\n', encoding="utf-8")
    assert driver.model_for("primary") == "gpt-6.3-astra"
    assert driver.model_for("lightweight") == "gpt-6.3-astra"
    args = driver.build_args(tier="primary", schema_path=None, output_path=tmp_path / "o.json")
    assert args[args.index("-m") + 1] == "gpt-6.3-astra"

    # 3) If CLI rejects an explicit stale model, retries once without -m
    stub = tmp_path / "codex_model_stub.py"
    stub.write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '-m' in args:\n"
        "    print('error: model gpt-old is unsupported', file=sys.stderr)\n"
        "    raise SystemExit(1)\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "out.write_text(json.dumps({'ok': True}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    stale_driver = CodexCliBackend(BackendConfig(
        provider="codex_cli", codex_binary=sys.executable,
        codex_primary_model="gpt-old", neutral_cwd=tmp_path / "neutral2",
    ))
    orig = stale_driver.build_args
    stale_driver.build_args = lambda **kw: [str(stub), *orig(**kw)]  # type: ignore[method-assign]
    res = await stale_driver.complete_json([{"role": "user", "content": "hi"}], tier="primary")
    assert res.data == {"ok": True} and res.model == "cli_default" and stale_driver._omit_model is True


async def test_live_fix_antigravity_dedup_persists_across_daemon_restart_and_no_turn1_post_fold_nag(env, monkeypatch):
    import httpx
    from episodic_ctx.proxy.server import create_app
    from episodic_ctx.storage.scope import ScopeManager

    e, m, c, p = env
    s = m.init_project(p["cwd"])
    m.add_pinned_rule(s, "persist dedup")
    e.config.orchestration.rhythm_enabled = True
    e._auto_backend = True
    e._custom_backend = False
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend", Mock(side_effect=ValueError("no agy")))
    req = dict(harness="antigravity", external_session_id="persist-win", cwd=p["cwd"])

    # 1) First Daemon injects once
    r1 = (await c.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()["inject_text"]
    assert "persist dedup" in r1
    assert (await c.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()["inject_text"] == ""

    # 2) Simulate Daemon restart: brand-new FastAPI app + fresh in-memory dicts sharing the same SQLite DB
    e2_manager = ScopeManager(e.repo, memcard_home=m.memcard_home)
    app2 = create_app(e.config, engine=e, scope_manager=e2_manager, local_token="tok2")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app2), base_url="http://127.0.0.1",
        headers={"X-MemCard-Token": "tok2"},
    ) as c2:
        # Must NOT re-inject the same handoff after Daemon restart!
        assert (await c2.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()["inject_text"] == ""

        # 3) After freezing ep_001 with high host ctx (450k), a single new turn must NOT nag immediately
        sess = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "persist-win")
        for i in range(4):
            e.repo.append_turn(sess.session_id, f"u{i}", f"a{i}", prose_token_estimate=200)
        e.repo.update_session_host_tokens(sess.session_id, context_tokens=450_000, host_model="gemini-4-neon-xhigh")
        await commit_card_direct(e, m, dict(cwd=p["cwd"], source_harness="antigravity", session_id=sess.session_id, topic="ep1"))
        e.repo.append_turn(sess.session_id, "one follow-up", "ok", prose_token_estimate=100)
        assert (await c2.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()["inject_text"] == ""
        from episodic_ctx.mcp_server.server import overview
        assert overview(e, e2_manager, s)["branch_context"]["rhythm_fold_recommended"] is False
