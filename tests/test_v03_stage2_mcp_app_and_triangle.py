import json
import shutil
import subprocess
from pathlib import Path

import pytest
from episodic_ctx.mcp_server.server import create_mcp_server, MCP_TOOL_NAMES
from episodic_ctx.mcp_server.app_bridge import (
    MEMCARD_APP_URI, MEMCARD_APP_MIME, render_mcp_app_html, dispatch_app_api,
)
from test_v03_daemon_mcp_ui import env


async def test_mcp_server_default_stays_8_tools_while_app_mode_exposes_resource_and_app_tools(tmp_path):
    default = create_mcp_server(memcard_home=str(tmp_path))
    assert tuple(t.name for t in await default.list_tools())==MCP_TOOL_NAMES
    assert not await default.list_resources()
    server = create_mcp_server(enable_mcp_app=True,memcard_home=str(tmp_path))
    res, = await server.list_resources()
    assert str(res.uri)==MEMCARD_APP_URI and res.mimeType==MEMCARD_APP_MIME
    tools = {t.name:t for t in await server.list_tools()}
    assert len(tools)==11 and tools["memcard_app_api"].meta["ui"]["visibility"]==["app"]
    assert "memcard_commit_card" in tools
    panel = tools["memcard_panel"]
    assert not panel.inputSchema.get("required")
    assert [x["type"] for x in panel.meta["com.google.antigravity/ui"]["entrypoints"]]==["aux_pane","global"]
    result = await server.call_tool("memcard_panel",{})
    assert result.structuredContent["projects"]==[] and result.content[0].text


async def test_mcp_app_api_routes_crud_and_rejects_unsafe_paths_offline(env,monkeypatch):
    e,m,c,p = env
    sid = (await c.post("/internal/hook/pre-compact",json=p)).json()["session_id"]
    scope = m.resolve_scope(p["cwd"])
    async def api(method,path,body=None):
        return await dispatch_app_api(method,path,body,memcard_home=str(m.memcard_home))
    for path in ["/internal/hook/stop","/api/v1/../ui","/api/v1/%2e%2e/ui","/api/v1/https://example.invalid"]:
        with pytest.raises(ValueError):
            await api("GET",path)
    with pytest.raises(ValueError):
        await api("PATCH","/api/v1/projects")
    assert (await api("GET","/api/v1/projects"))["projects"][0]["project_id"]==scope.project_id
    base = "/api/v1/projects/"+scope.project_id
    data = await api("GET",base+"/overview")
    await api("PUT",base+"/pinned",{"text":"rule"})
    tasks = base+"/branches/"+data["branch_dir"]+"/tasks"
    items = (await api("POST",tasks,{"text":"new","priority":"P0"}))["tasks"]
    task = next(t for t in items if t["text"]=="new")
    assert task["priority"]=="P0"
    await api("DELETE",tasks+"/"+task["id"])
    await api("PUT",base+"/cards/"+sid+"/ep_001",{"confirmed":["hot"]})
    d = await api("GET",base+"/overview")
    assert d["cards"][0]["confirmed"]==["hot"] and "rule" in d["pinned_canon"]
    assert all(t["text"]!="new" for t in d["tasks"])


def test_panel_html_dual_mode_bridge_no_prompt_no_cdn_and_theme_vars():
    html = render_mcp_app_html()
    assert not any(x in html for x in ["innerHTML","http://","https://","prompt(","__MEMCARD_TOKEN__"])
    assert all(x in html for x in ['data-memcard-mode="mcp-app"','mode: "http"', "ui/initialize",
        "memcard_app_api","ui/update-model-context","--color-background-primary","--font-sans",
        "附加到下条消息","Refold 提示","ui/notifications/tool-result","lang-toggle","Attach to Next Message","Save Canon"])


def test_panel_html_mcp_app_postmessage_bridge_via_js_or_contract():
    js = render_mcp_app_html().split("<script>")[1].split("</script>")[0]
    assert js.index("addEventListener('message'")<js.index("call('ui/initialize'")
    assert "if(window.MEMCARD_BRIDGE.canAttach)" in js and "result.structuredContent" in js
    if not shutil.which("node"):
        assert "ui/notifications/initialized" in js and "ui/notifications/host-context-changed" in js
        assert "event.source!==window.parent" in js and "tools/call" in js
        return
    stub = """
const assert=require('node:assert/strict');
let listener, themeValue, calls=[];
const buttons=[];
function node(){return {style:{},append(){},replaceChildren(){},add(){}}}
const document={documentElement:{dataset:{memcardMode:'mcp-app'},style:{setProperty(k,v){themeValue=v}}},
 getElementById:node,querySelectorAll:()=>[],createElement(tag){let n=node();if(tag==='button')buttons.push(n);return n}};
const receive=data=>listener({source:window.parent,data:{jsonrpc:'2.0',...data}});
const window={addEventListener(k,l){listener=l},parent:{postMessage(msg){
 calls.push(msg);
 if(msg.id===undefined)return;
 let result={};
 if(msg.method==='ui/initialize')result={hostCapabilities:{updateModelContext:process.argv[2]==='yes'}};
 if(msg.method==='tools/call'){
   assert.equal(msg.params.name,'memcard_app_api');
   result={structuredContent:{projects:[]}};
 }
 if(msg.method)queueMicrotask(()=>receive({id:msg.id,result}));
}}};
function fetch(){throw Error('unexpected fetch')}
"""
    check = """
setImmediate(async()=>{
 assert.deepEqual(calls.map(c=>c.method),['ui/initialize','ui/notifications/initialized','tools/call']);
 receive({method:'ping',id:70});
 assert.deepEqual(calls.at(-1).result,{});
 receive({method:'ui/notifications/host-context-changed',params:{styles:{variables:{'--a':'red'}}}});
 assert.equal(themeValue,'red');
 drawCard({episode_id:'ep_001',topic:'test',confirmed:[],constraints:[],rejected:[],open_questions:[]});
 const attach=buttons.find(b=>b.textContent==='Attach to Next Message');
 assert.equal(!!attach,process.argv[2]==='yes');
 if(attach){
   await attach.onclick();
   assert.equal(calls.at(-1).method,'ui/update-model-context');
   assert.equal(calls.at(-1).params.content[0]._meta['com.google.antigravity/ui'].label,'MemCard · ep_001 test');
 }
 receive({method:'ui/notifications/host-context-changed',params:{locale:'en-US'}});
 buttons.length=0;
 drawCard({episode_id:'ep_001',topic:'test',confirmed:[],constraints:[],rejected:[],open_questions:[]});
 const enAttach=buttons.find(b=>b.textContent==='Attach to Next Message');
 assert.equal(!!enAttach,process.argv[2]==='yes');
 assert.ok(buttons.some(b=>b.textContent==='Save Card'));
});
"""
    for capability in ["yes","no"]:
        subprocess.run(["node","-",capability],input=stub+js+check,encoding="utf8",check=True,timeout=8)


def test_cli_install_and_doctor_support_antigravity_without_breaking_6_checks(tmp_path,monkeypatch):
    from typer.testing import CliRunner
    from episodic_ctx.cli_memcard import app
    monkeypatch.setattr(Path,"home",classmethod(lambda cls:tmp_path))
    monkeypatch.setenv("MEMCARD_HOME",str(tmp_path/"home"))
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS",raising=False)
    def run(*args):
        result = CliRunner().invoke(app,list(args))
        assert result.exit_code==0,result.exception
        return json.loads(result.stdout)
    command = str(tmp_path/"test bin/memcard.exe")
    args = ["install","--target","antigravity","--workspace",str(tmp_path),"--memcard-bin",command]
    assert len(run(*args)[0]["changed_files"])==5
    plugin = tmp_path/".agents/plugins/memcard"
    assert json.loads((plugin/"mcp_config.json").read_text("utf8"))["mcpServers"]["memcard"]["command"]==command
    def doctor():
        return run("doctor","--json","--cwd",str(tmp_path))["checks"]
    checks = doctor()
    assert set(checks)=={"daemon","clis","hooks","recursion_breaker","backend","ledger"}
    assert checks["hooks"]["antigravity"] and "available" in checks["clis"]["antigravity"]
    run(*args,"--uninstall")
    assert not plugin.exists() and not doctor()["hooks"]["antigravity"]


async def test_e2e_triangle_handoff_antigravity_codex_claude_same_branch_and_isolation(tmp_path):
    import httpx
    from episodic_ctx.config import build_memcard_default_config
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.llm.backends import BackendJSONResult
    from episodic_ctx.proxy.server import create_app
    from episodic_ctx.storage.scope import ScopeManager
    from test_v03_scopes_and_handoff import git, init
    from test_v03_harnesses_e2e import lines, claude

    class Offline:
        async def complete_json(self,messages,tier,**kwargs):
            props = (kwargs.get("json_schema") or {}).get("properties") or {}
            is_gate = "should_fold" in props or (not props and tier=="lightweight")
            data = {"is_close":True} if is_gate else dict(
                episode=dict(topic=host+" auth",confirmed=["auth ready"],rejected=["discard v1"]),
                state_snapshot=host+" ready",pending_tasks=["review auth"])
            return BackendJSONResult(data,"fake","mock")

        async def aclose(self):
            pass

    work = tmp_path/"work"
    work.mkdir()
    init(work)
    home = tmp_path/"home"
    e = EpisodicEngine(build_memcard_default_config(memcard_home=home),backend=Offline())
    m = ScopeManager(e.repo,memcard_home=home)
    scope = m.init_project(work)
    m.add_pinned_rule(scope,"always verify")
    app = create_app(engine=e,scope_manager=m)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as c:
            async def post(event):
                return (await c.post("/internal/hook/"+event,json=payload)).raise_for_status().json()
            previous = None
            for i,host in enumerate(["antigravity","codex","claude_code","antigravity"]):
                log = tmp_path/f"log{i}"
                payload = dict(cwd=str(work),harness=host,external_session_id=str(i),transcript_path=str(log))
                text = (await post("session-start"))["inject_text"]
                if previous:
                    assert f"HANDOFF from {previous} → {host}" in text
                    assert "review auth" in text and "discard v1" in text and "always verify" in text
                    assert "[Antigravity]" in text
                if i==3:
                    break
                with log.open("wb") as f:
                    for cue in ["discard v1","auth ready","review auth","keep API","test auth"]:
                        if host=="antigravity":
                            f.write(lines(dict(type="USER_INPUT",content=cue),dict(type="PLANNER_RESPONSE",content="ok")))
                        elif host=="codex":
                            f.write(lines(dict(type="event_msg",payload=dict(type="user_message",message=cue)),
                                          dict(type="event_msg",payload=dict(type="agent_message",message="ok"))))
                        else:
                            f.write(claude(cue))
                assert (await post("stop"))["accepted"]
                await e.wait_for_background_tasks()
                assert any(card.source_harness==host for card in m.list_project_cards(scope))
                previous = host
            assert not (await post("pre-invocation"))["inject_text"]
            log.write_bytes(lines(dict(type="SYSTEM_MESSAGE",content="context_compacted")))
            assert "POST-COMPACT RECOVERY" in (await post("pre-invocation"))["inject_text"]
            assert not (await post("pre-invocation"))["inject_text"]
            git(work,"checkout","-b","side")
            text = (await post("session-start"))["inject_text"]
            assert "always verify" in text and "review auth" not in text and "claude_code ready" not in text
    finally:
        await e.aclose()


def test_mcp_app_stdio_real_process_smoke(tmp_path):
    import os
    import queue
    import shutil
    import sys
    import threading
    import time

    repo_root = Path(__file__).resolve().parents[1]
    exe_name = "memcard.exe" if os.name == "nt" else "memcard"
    binary = Path(sys.executable).with_name(exe_name)
    if not binary.is_file():
        found = shutil.which("memcard")
        binary = Path(found) if found else None
    cmd = (
        [str(binary), "mcp", "--app"]
        if binary is not None
        else [sys.executable, "-c", "from episodic_ctx.hook_entry import cli_main; cli_main()", "mcp", "--app"]
    )
    started = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(repo_root / "src"), "MEMCARD_HOME": str(tmp_path/"home"),
             "USERPROFILE": str(tmp_path), "HOME": str(tmp_path), "PYTHONUTF8": "1"},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    lines = queue.Queue()
    def read():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)
    threading.Thread(target=read,daemon=True).start()
    def rpc(i,method,**params):
        packet = dict(jsonrpc="2.0",method=method,params=params)
        if i:
            packet["id"]=i
        proc.stdin.write(json.dumps(packet).encode()+b"\n")
        proc.stdin.flush()
        if i:
            raw = lines.get(timeout=15)
            assert raw,proc.stderr.read()
            reply = json.loads(raw)
            assert reply["id"]==i and "error" not in reply and not reply["result"].get("isError"),reply
            return reply["result"]
    try:
        rpc(1,"initialize",protocolVersion="2025-06-18",capabilities={},clientInfo=dict(name="test",version="1"))
        rpc(None,"notifications/initialized")
        tools = rpc(2,"tools/list")["tools"]
        assert len(tools)==11
        res, = rpc(3,"resources/list")["resources"]
        assert res["uri"]==MEMCARD_APP_URI and res["mimeType"]==MEMCARD_APP_MIME
        html = rpc(4,"resources/read",uri=MEMCARD_APP_URI)["contents"][0]["text"]
        assert 'data-memcard-mode="mcp-app"' in html
        assert rpc(5,"tools/call",name="memcard_panel",arguments={})["structuredContent"]["projects"]==[]
        result = rpc(6,"tools/call",name="memcard_app_api",arguments=dict(method="GET",path="/api/v1/projects"))
        assert result["structuredContent"]=={"projects":[]}
        committed = rpc(7,"tools/call",name="memcard_commit_card",arguments=dict(
            cwd=str(tmp_path),topic="native freeze",confirmed=["zero-key native commit"],
            rejected=["drop background lock thread"],state_snapshot="Ready for Codex handoff",
            pending_tasks=["verify handoff"]))
        assert committed["structuredContent"]["card"]["episode_id"]=="ep_001"
        assert committed["structuredContent"]["card"]["source_harness"]=="antigravity"
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
        print(f"stdio tools={len(tools)} bytes={len(html.encode())} exit={proc.returncode} elapsed={time.monotonic()-started:.2f}s")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


async def test_native_runtime_memcard_commit_card_freezes_and_hands_off_to_codex(tmp_path):
    import httpx
    from episodic_ctx.config import build_memcard_default_config
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.mcp_server.app_bridge import commit_native_card
    from episodic_ctx.proxy.server import create_app
    from episodic_ctx.storage.scope import ScopeManager
    from test_v03_scopes_and_handoff import init

    work = tmp_path / "repo"
    work.mkdir()
    init(work)
    home = tmp_path / "home"
    # Commit natively with zero daemon / zero API key / zero agy CLI
    committed = await commit_native_card(
        dict(
            cwd=str(work),
            topic="auth cache decision",
            confirmed=['Use SQLite WAL mode [T1] "auth cache decision"'],
            constraints=['Never export CSRF tokens [T1] "auth cache decision"'],
            rejected=['Dropped lock-file background thread [T1] "auth cache decision"'],
            state_snapshot="Native Antigravity milestone completed cleanly.",
            pending_tasks=["Add Codex regression test"],
        ),
        memcard_home=str(home),
    )
    card = committed["card"]
    assert card["episode_id"] == "ep_001"
    assert card["source_harness"] == "antigravity"
    assert card["consolidator_model"] == "antigravity-native"
    assert committed["integrity_passed"] is True

    # Open same Git branch in Codex -> automatic handoff includes the Antigravity native card & tasks
    engine = EpisodicEngine(build_memcard_default_config(memcard_home=home))
    manager = ScopeManager(engine.repo, memcard_home=home)
    app = create_app(engine=engine, scope_manager=manager)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = (
                await client.post(
                    "/internal/hook/session-start",
                    json=dict(cwd=str(work), harness="codex", external_session_id="codex-1"),
                )
            ).raise_for_status().json()
            text = resp["inject_text"]
            assert "HANDOFF from antigravity → codex" in text
            assert "[Antigravity]" in text
            assert "Dropped lock-file background thread" in text
            assert "Add Codex regression test" in text
    finally:
        await engine.aclose()
