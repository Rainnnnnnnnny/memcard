import json
import subprocess
import sys
import tomllib
import pytest
import httpx
from typer.testing import CliRunner
from episodic_ctx.cli_memcard import app as cli
from episodic_ctx.harnesses import ClaudeCodeAdapter,CodexAdapter,CODEX_HOOK_COMMANDS
from episodic_ctx.harnesses.base import MEMCARD_CONTEXT_START,MEMCARD_CONTEXT_END
from episodic_ctx.hook_entry import run_hook_cli
from episodic_ctx.config import build_memcard_default_config
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.llm.backends import BackendJSONResult
from episodic_ctx.storage.scope import ScopeManager
from episodic_ctx.proxy.server import create_app


def lines(*events):
    return b"".join(json.dumps(e,ensure_ascii=False).encode()+b"\n" for e in events)


def claude(text):
    return lines(dict(type="user",message=dict(content=text)),
        dict(type="assistant",message=dict(content=[dict(type="text",text="ok"),dict(type="tool_use",input={"x":1})])))


def test_claude_and_codex_incremental_parsers_partial_lines_and_anti_self_echo(tmp_path):
    text=MEMCARD_CONTEXT_START+"echo"+MEMCARD_CONTEXT_END+"问题"
    codex=lines(dict(type="response_item",payload=dict(role="user",content=[dict(text=text)])),
        dict(type="event_msg",payload=dict(type="user_message",message=text)),
        dict(type="response_item",payload=dict(type="function_call_output",output="test")),
        dict(type="event_msg",payload=dict(type="agent_message",message="ok")))
    for a,raw in [(ClaudeCodeAdapter(),claude(text)),(CodexAdapter(),codex)]:
        p=tmp_path/"log"
        p.write_bytes(raw+raw[:12])
        first=a.parse_incremental_turns(p,session_id="s")
        assert first.new_offset==len(raw)
        turn,=first.turns
        assert turn.user_content=="问题" and "echo" not in str(turn.raw_messages)
        assert turn.io_token_estimate and turn.prose_token_estimate and turn.has_tool_calls
        with p.open("ab") as out:
            out.write(raw[12:]+lines(dict(type="compacted")))
        second=a.parse_incremental_turns(p,session_id="s",start_offset=first.new_offset,start_turn_id=2)
        assert second.turns[0].turn_id==2 and second.compaction_detected and second.new_offset==p.stat().st_size


def test_hook_entry_memcard_internal_circuit_breaker_zero_daemon_calls(monkeypatch):
    monkeypatch.setenv("MEMCARD_INTERNAL","1")
    calls=[]
    monkeypatch.setattr("urllib.request.build_opener",lambda *a:calls.append(1))
    monkeypatch.setattr(subprocess,"Popen",lambda *a,**kw:calls.append(2))
    for host in ("claude","codex"):
        for event in ("stop","session-start","pre-compact"):
            assert run_hook_cli([host,event])==0
    assert not calls


def test_install_idempotent_backups_codex_command_hash_lock_and_uninstall(tmp_path):
    a,b=ClaudeCodeAdapter(home_dir=tmp_path),CodexAdapter(home_dir=tmp_path)
    original={"hooks":{"Stop":[{"hooks":[{"command":"other"}]}]},"custom":True}
    for path in [a.settings_path,b.hooks_path]:
        path.parent.mkdir()
        path.write_text(json.dumps(original))
    conf="# comment\n[features]\ncodex_hooks = false # keep\n[other]\nx=1\n"
    b.config_toml_path.write_text(conf)
    for adapter in [a,b]:
        assert adapter.install().backup_files
        assert not adapter.install().changed_files
    hooks=json.loads(b.hooks_path.read_text())["hooks"]
    assert {k:v[-1]["hooks"][0]["command"] for k,v in hooks.items()}==CODEX_HOOK_COMMANDS
    assert hooks["PreCompact"][-1]["hooks"][0]["timeout"]==60
    assert tomllib.loads(b.config_toml_path.read_text())["features"]["codex_hooks"]
    a.install(http_hook=True,token="fake")
    assert json.loads(a.settings_path.read_text())["hooks"]["Stop"][-1]["hooks"][0]["type"]=="http"
    for adapter in [a,b]:
        adapter.uninstall()
    assert json.loads(b.hooks_path.read_text())==json.loads(a.settings_path.read_text())==original
    assert b.config_toml_path.read_text()==conf


async def test_e2e_claude_to_codex_same_branch_handoff_precompact_and_branch_isolation(tmp_path):
    class Backend:
        async def complete_json(self,messages,tier,**kwargs):
            props = (kwargs.get("json_schema") or {}).get("properties") or {}
            is_gate = "should_fold" in props or (not props and tier=="lightweight")
            data={"is_close":True} if is_gate else dict(episode=dict(topic="auth",constraints=["keep API"],
                rejected=["discard v1"]),state_snapshot="auth ready",pending_tasks=["test auth","review auth"])
            return BackendJSONResult(data,"fake","mock")
        async def aclose(self):
            pass
    work=tmp_path/"repo"
    work.mkdir()
    def git(*args):
        subprocess.run(["git",*args],cwd=work,check=True)
    git("init","-b","feat/v03")
    git("-c","user.name=test","-c","user.email=test@example.invalid","commit","--allow-empty","-m","init")
    home=tmp_path/"home"
    e=EpisodicEngine(build_memcard_default_config(memcard_home=home),backend=Backend())
    m=ScopeManager(e.repo,memcard_home=home)
    scope=m.init_project(work)
    m.add_pinned_rule(scope,"always verify")
    log=tmp_path/"fake.jsonl"
    log.write_bytes(b"".join(claude(x) for x in ["keep API","discard v1","auth ready","test auth","review auth"]))
    p=dict(cwd=str(work),transcript_path=str(log),harness="claude_code",external_session_id="s")
    app=create_app(engine=e,scope_manager=m)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as c:
        async def post(event,**kw):
            return (await c.post("/internal/hook/"+event,json={**p,**kw})).raise_for_status().json()
        assert (await post("stop"))["accepted"]
        await e.wait_for_background_tasks()
        assert len(m.list_project_cards(scope))==1
        rescue=await post("pre-compact")
        print("git backup ms",rescue["backup_ms"])
        assert rescue["rescued"]
        assert "auth ready" in (await post("session-start",source="compact"))["inject_text"]
        packet=await post("session-start",harness="codex")
        stdout=json.loads(CodexAdapter().format_session_start_stdout(packet["inject_text"]))
        text=stdout["hookSpecificOutput"]["additionalContext"]
        assert all(x in text for x in ["HANDOFF from claude_code → codex","always verify","test auth","review auth","discard v1"])
        git("checkout","-b","feat/other")
        other=(await post("session-start",harness="codex"))["inject_text"]
        assert "auth ready" not in other and "review auth" not in other and "always verify" in other
    await e.aclose()


def test_memcard_doctor_json_offline(tmp_path,monkeypatch):
    monkeypatch.setenv("MEMCARD_HOME",str(tmp_path/"home"))
    result=CliRunner().invoke(cli,["doctor","--json","--cwd",str(tmp_path)])
    assert result.exit_code==0,result.exception
    checks=json.loads(result.stdout)["checks"]
    assert len(checks)==6 and checks["recursion_breaker"] and checks["ledger"]["integrity"]=="ok"


def test_stage11_doctor_recognizes_only_matching_claude_http_hooks(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path / "isolated"))
    adapter = ClaudeCodeAdapter(home_dir=tmp_path)
    adapter.install(http_hook=True, daemon_url="http://127.0.0.1:8791", token="test")

    def registered():
        result = CliRunner().invoke(cli, ["doctor", "--json", "--cwd", str(tmp_path)])
        assert result.exit_code == 0, result.exception
        return json.loads(result.stdout)["checks"]["hooks"]["claude"]

    assert registered()
    data = json.loads(adapter.settings_path.read_text(encoding="utf8"))
    stop = data["hooks"]["Stop"][0]["hooks"][0]
    for wrong in ("http://127.0.0.1:8791/internal/hook/pre-compact", "http://127.0.0.2:8791/internal/hook/stop"):
        stop["url"] = wrong
        adapter.settings_path.write_text(json.dumps(data), encoding="utf8")
        assert not registered()


def test_stage11_codex_uninstall_without_toml_leaves_other_hooks(tmp_path, monkeypatch):
    adapter = CodexAdapter(home_dir=tmp_path)
    adapter.hooks_path.parent.mkdir()
    hooks = {"hooks":{"Stop":[{"hooks":[{"command":"keep"},{"command":CODEX_HOOK_COMMANDS["Stop"]}]}]}}
    adapter.hooks_path.write_text(json.dumps(hooks), encoding="utf8")
    monkeypatch.setattr(tomllib, "loads", lambda *args: pytest.fail("unexpected TOML parsing"))
    adapter.uninstall()
    data = json.loads(adapter.hooks_path.read_text(encoding="utf8"))
    assert data["hooks"]["Stop"][0]["hooks"] == [{"command":"keep"}]
    assert not adapter.config_toml_path.exists()
    assert not adapter.uninstall().changed_files
