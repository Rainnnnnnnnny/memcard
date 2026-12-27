import asyncio
import socket
import time
import httpx
import pytest
import pytest_asyncio
from episodic_ctx.config import build_memcard_default_config
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.storage.scope import ScopeManager
from episodic_ctx.llm.backends import BackendJSONResult
from episodic_ctx.proxy.server import create_app
from episodic_ctx.harnesses.base import IncrementalParseResult
from episodic_ctx.models import Turn
from episodic_ctx.daemon.lifecycle import pick_available_port
from episodic_ctx.mcp_server.server import create_mcp_server,MCP_TOOL_NAMES


class Fake:
    delay=0
    offline=False
    async def complete_json(self,messages,*,tier,**kwargs):
        if self.offline:
            raise OSError("offline")
        props = (kwargs.get("json_schema") or {}).get("properties") or {}
        is_gate = "should_fold" in props or (not props and tier=="lightweight")
        if is_gate:
            data={"is_close":True}
        else:
            await asyncio.sleep(self.delay)
            data={"episode":{"topic":"auth.py","confirmed":["landed"]},"state_snapshot":"latest","pending_tasks":["verify"]}
        return BackendJSONResult(data,"mock","stub")

    async def aclose(self):
        pass


@pytest_asyncio.fixture
async def env(tmp_path,monkeypatch):
    home=tmp_path/"home"
    cwd=tmp_path/"work"
    cwd.mkdir()
    cfg=build_memcard_default_config(memcard_home=home)
    cfg.orchestration.pre_compact_rendezvous_seconds=2
    e=EpisodicEngine(cfg,backend=Fake())
    m=ScopeManager(e.repo,memcard_home=home)
    app=create_app(cfg,engine=e,scope_manager=m,local_token="secret")
    def parse(self,path,session_id,start_offset,**kw):
        return IncrementalParseResult([] if start_offset else [
            Turn(session_id=session_id,turn_id=i,user_content=f"raw-{i}",assistant_content="ok") for i in range(1,4)],10)
    monkeypatch.setattr("episodic_ctx.harnesses.claude_code.ClaudeCodeAdapter.parse_incremental_turns",parse)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test",
                                 headers={"X-MemCard-Token":"secret"}) as c:
        yield e,m,c,dict(cwd=str(cwd),harness="claude_code",external_session_id="a",transcript_path=str(tmp_path/"fake"))
    await e.aclose()


@pytest.mark.asyncio
async def test_hook_stop_returns_202_under_50ms_and_folds_in_background(env):
    e,m,c,p=env
    e.backend.delay=.15
    await c.get("/health")
    start=time.perf_counter()
    response=await c.post("/internal/hook/stop",json=p)
    assert response.status_code==202 and time.perf_counter()-start<.05
    await e.wait_for_background_tasks()
    assert m.list_project_cards(m.resolve_scope(p["cwd"]))[0].topic=="auth.py"


@pytest.mark.asyncio
async def test_hook_pre_compact_four_step_rescue_and_non_canceling_rendezvous(env):
    e,m,c,p=env
    for mode in ("normal","slow","offline"):
        p["external_session_id"]=mode
        e.backend.delay=.35 if mode=="slow" else 0
        e.backend.offline=mode=="offline"
        e.config.orchestration.pre_compact_timeout_seconds=.1 if mode=="slow" else 2
        data=(await c.post("/internal/hook/pre-compact",json=p)).json()
        print("backup",mode,data["backup_ms"])
        assert data["backup_saved"] and data["rescued"]==(mode=="normal")
        assert data["continuing_in_background"]==(mode=="slow")
        folder=m.get_session_ledger(m.resolve_scope(p["cwd"])).archive_dir(data["session_id"])
        assert len(next(folder.glob("precompact_*_raw.jsonl")).read_bytes().splitlines())==3
        packet=(await c.post("/internal/hook/session-start",json=dict(p,source="compact"))).json()
        assert packet["mode"]=="compact_recovery" and "landed" in packet["inject_text"]
        assert packet["raw_tail_fallback_used"]==(mode=="offline")
        if mode=="offline":
            assert "raw-3" in packet["inject_text"]
        else:
            assert data["session_id"] in packet["inject_text"] and not e._rescue_tasks


@pytest.mark.asyncio
async def test_ui_api_csrf_token_and_card_inline_edit_hot_reload(env):
    e,m,c,p=env
    url="/internal/hook/pre-compact"
    assert (await c.post(url,json=p,headers={"X-MemCard-Token":"bad"})).status_code==403
    sid=(await c.post(url,json=p)).json()["session_id"]
    scope=m.resolve_scope(p["cwd"])
    base="/api/v1/projects/"+scope.project_id
    url=base+"/cards/"+sid+"/ep_001"
    assert (await c.put(url,json={},headers={"X-MemCard-Token":"bad"})).status_code==403
    assert (await c.put(url,json={"confirmed":["edited"]})).json()["card"]["user_verified"]
    assert "edited" in m.get_session_ledger(scope).card_md_path(sid,"ep_001").read_text(encoding="utf8")
    assert (await c.get(base+"/overview")).json()["cards"][0]["confirmed"]==["edited"]
    assert (await c.get(url+"/archive")).json()["turns"][0]["user_content"]=="raw-1"
    assert (await c.post(url+"/refold")).json()["card"]["revision"]==3
    assert m.repo.get_quota_summary(project_id=scope.project_id).refold_calls==1
    branch=base+"/branches/"+scope.branch_dir_name
    items=(await c.post(branch+"/tasks",json={"text":"unblock"})).json()["tasks"]
    task=next(t for t in items if t["text"]=="unblock")
    assert (await c.put(branch+"/tasks/"+task["id"],json={"status":"done"})).is_success
    assert any(t.status=="done" for t in m.load_pending_tasks(scope))
    assert (await c.delete(branch+"/tasks/"+task["id"])).is_success
    assert all(t.text!="unblock" for t in m.load_pending_tasks(scope))


@pytest.mark.asyncio
async def test_ui_panel_html_zero_external_cdn_and_bridge_present(env):
    html=(await env[2].get("/ui")).text
    assert "window.MEMCARD_BRIDGE.request" in html and "secret" in html
    assert "http://" not in html and "https://" not in html


@pytest.mark.asyncio
async def test_mcp_server_all_eight_tools(env,monkeypatch):
    e,m,c,p=env
    await c.post("/internal/hook/pre-compact",json=p)
    meta=e.repo.list_sessions()[0]
    e.repo.append_turn(meta.session_id,"another","turn")
    base=httpx.AsyncClient
    monkeypatch.setattr(httpx,"AsyncClient",lambda **kw:base(transport=c._transport,headers=c.headers))
    server=create_mcp_server(daemon_url="http://test",memcard_home=str(m.memcard_home))
    assert tuple(t.name for t in await server.list_tools())==MCP_TOOL_NAMES
    for name,args,key in zip(MCP_TOOL_NAMES,[{},{},{"query":"auth.py"},{"episode_id":"ep_001"},
            {"action":"add","rule":"never skip"},{"action":"add","text":"task"},{},{"episode_id":"ep_001"}],
            ["quota","cards","cards","turns","text","tasks","card","card"],strict=True):
        result=await server.call_tool(name,dict(args,cwd=p["cwd"]))
        assert key in str(result) and "found" not in str(result)
    assert len(m.list_project_cards(m.resolve_scope(p["cwd"])))==2


def test_dynamic_port_fallback_when_8787_occupied():
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1",8787))
        except OSError:
            pass
        assert 8788<=pick_available_port()<=8799


async def test_stage11_stop_precompact_share_ingestion_and_pro_task(env, monkeypatch):
    from episodic_ctx.daemon import routes_hooks

    engine, manager, client, payload = env
    started, release = asyncio.Event(), asyncio.Event()
    calls = []
    original = engine.backend.complete_json

    async def delayed(messages, *, tier, **kwargs):
        props = (kwargs.get("json_schema") or {}).get("properties") or {}
        if "episode" in props or "topic" in props:
            calls.append(tier)
            started.set()
            await release.wait()
        return await original(messages, tier=tier, **kwargs)

    monkeypatch.setattr(engine.backend, "complete_json", delayed)
    engine.config.orchestration.pre_compact_timeout_seconds = .05
    stop = "/internal/hook/stop"
    compact = "/internal/hook/pre-compact"
    await asyncio.gather(*(client.post(stop, json=payload) for _ in range(2)))
    await asyncio.wait_for(started.wait(), 3)
    try:
        sid = engine.repo.list_sessions()[0].session_id
        task = engine._rescue_tasks[sid]
        result = (await client.post(compact, json=payload)).json()
        assert result["continuing_in_background"] and result["backup_saved"]
        assert engine._rescue_tasks[sid] is task and calls == ["lightweight"]
        assert engine.repo.get_session(sid).transcript_offset == 10
        assert len(engine.repo.get_all_turns(sid)) == 3
    finally:
        release.set()
    await engine.wait_for_background_tasks()
    assert not engine.repo.get_active_turns(sid) and not engine._rescue_tasks
    assert manager.load_branch_state(manager.resolve_scope(payload["cwd"]))[0] == "latest"

    # Simulate a competing writer committing before the rescue's CAS.
    async def lost_cas(view, manager, scope, sid, decision, turns):
        assert view.repo.cas_mark_turns_folded(sid, [t.turn_id for t in turns], "ep_001")
        return None

    monkeypatch.setattr(routes_hooks, "fold_branch", lost_cas)
    response = await client.post(compact, json=dict(payload, external_session_id="cas"))
    assert response.json()["rescued"] and calls == ["lightweight"]


async def test_stage11_panel_guards_search_get_body_and_constraint_promotion(env):
    html = (await env[2].get("/ui")).text
    assert "innerHTML" not in html and "http://" not in html and "https://" not in html
    search = html.split("$('recall-query-input').oninput", 1)[1]
    assert search.index("if (!base) return;") < search.index("await request(")
    assert 'method === "GET" ? {method} : {method,body:JSON.stringify(body)}' in html
    promote = html.split("for(const rule of c.constraints)", 1)[1].split("保存卡片", 1)[0]
    assert "锁定红线" in promote and "save(base+'/pinned'" in promote and "lines.some" in promote
    assert "window.MEMCARD_BRIDGE.request" in html
