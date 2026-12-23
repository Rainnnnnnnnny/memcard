import json
import sys
from pathlib import Path

import httpx
import pytest
from episodic_ctx.config import AppConfig, BackendConfig
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.llm.backends import BackendError, ClaudeCliBackend, CodexCliBackend, create_backend
from episodic_ctx.models import Turn
from episodic_ctx.storage.file_ledger import FileLedger


def test_load_raw_archive_preserves_unicode_u0085_line_separator(tmp_path):
    ledger = FileLedger(tmp_path)
    turn = Turn(session_id="s", turn_id=1, user_content="u\x85a", assistant_content="ok")
    p = ledger.archive_path("s", "ep_001")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(turn.model_dump_json()+"\n", encoding="utf8")
    assert ledger.load_raw_archive("s","ep_001")[0].user_content == turn.user_content


def fake_cli(tmp_path, monkeypatch, script):
    stub = tmp_path / "stub.py"
    stub.write_text("""
import os,sys,json,time,pathlib
assert not os.listdir()
assert os.environ["MEMCARD_INTERNAL"]=="1"
prompt=sys.stdin.buffer.read().decode()
assert prompt.count("测")==12500
assert "测" not in str(sys.argv)
""" + script, encoding="utf8")
    monkeypatch.setattr("episodic_ctx.llm.backends.base.resolve_cli_argv",
                        lambda binary,args:[sys.executable,str(stub),*args])
    return BackendConfig(neutral_cwd=tmp_path/"empty")


messages = [{"role":"user","content":"测"*12500}]


@pytest.mark.asyncio
async def test_claude_cli_backend_env_neutral_cwd_stdin_long_prompt_and_timeout(tmp_path,monkeypatch):
    driver = ClaudeCliBackend(fake_cli(tmp_path,monkeypatch,"""
assert os.environ["MAX_THINKING_TOKENS"]=="0"
if "--effort" in sys.argv: sys.exit("unknown option --effort")
if "sonnet" in sys.argv: time.sleep(10)
print(json.dumps(dict(structured_output=dict(ok=True),usage=dict(input_tokens=10,output_tokens=1))))
"""))
    r = await driver.complete_json(messages,tier="lightweight")
    assert r.data["ok"] and r.input_tokens==10 and not r.usage_estimated
    with pytest.raises(BackendError,match="timeout"):
        await driver.complete_json(messages,tier="primary",timeout_seconds=.2)


@pytest.mark.asyncio
async def test_codex_cli_backend_schema_file_mcp_disabled_and_cleanup(tmp_path,monkeypatch):
    driver = CodexCliBackend(fake_cli(tmp_path,monkeypatch,"""
a=sys.argv
for x in ["mcp_servers={}","model_reasoning_effort=low"]: assert a[a.index(x)-1]=="-c"
p=pathlib.Path(a[a.index("--output-schema")+1])
assert json.loads(p.read_text())=={"type":"object"}
pathlib.Path(a[a.index("-o")+1]).write_text(json.dumps(dict(schema=str(p.parent))))
"""))
    r = await driver.complete_json(messages,tier="primary",json_schema={"type":"object"})
    assert not Path(r.data["schema"]).exists()


def engine(tmp_path,anthropic):
    cfg = AppConfig()
    cfg.storage.root_dir = tmp_path
    cfg.storage.sqlite_path = tmp_path/"index.db"
    cfg.orchestration.gatekeeper_mode = "semantic_llm"
    for ep in [cfg.models.primary,cfg.models.gatekeeper]:
        ep.base_url = "https://mock.invalid"
        ep.protocol = "anthropic" if anthropic else "openai"
        ep.api_key_override = "fake"
    replies = iter([{"is_close":True},{"topic":"demo","confirmed":["ok"]}])
    def handler(req):
        data=next(replies)
        if anthropic:
            assert req.url.path=="/v1/messages" and req.headers["x-api-key"]=="fake"
            assert json.loads(req.content)["tool_choice"]["name"]=="emit_structured_json"
            return httpx.Response(200,json=dict(content=[dict(type="tool_use",input=data)],
                usage=dict(input_tokens=42,output_tokens=3)))
        return httpx.Response(200,json=dict(choices=[dict(message=dict(content=json.dumps(data)))],
            usage=dict(prompt_tokens=42,completion_tokens=3)))
    return EpisodicEngine(cfg,transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_byok_http_backend_pure_anthropic_messages_gatekeeper_and_consolidator(tmp_path):
    e=engine(tmp_path,True)
    turns=[e.repo.append_turn("demo","hello","test") for _ in range(4)]
    assert (await e.gatekeeper.evaluate(active_turns=turns)).is_close
    assert (await e.manual_fold("demo")).topic=="demo"
    assert e.get_quota_summary().bg_input_tokens==84
    await e.aclose()


def test_backend_factory_auto_detection_precedence(monkeypatch):
    cfg=AppConfig()
    cfg.backend.provider="auto"
    monkeypatch.delenv(cfg.models.primary.api_key_env,raising=False)
    monkeypatch.setattr("shutil.which",lambda binary:binary)
    def name(**kw):
        return create_backend(cfg,llm_client=None,**kw).name
    assert name()=="claude_cli"
    assert name(preferred_harness="codex")=="codex_cli"
    assert name(has_custom_transport=True)=="byok_http"
    cfg.models.primary.api_key_override="fake"
    assert name()=="byok_http"


@pytest.mark.asyncio
async def test_quota_telemetry_records_flash_pro_and_shows_in_status(tmp_path):
    e=engine(tmp_path,False)
    turns=[e.repo.append_turn("demo","hello","test") for _ in range(4)]
    await e.gatekeeper.evaluate(active_turns=turns)
    await e.manual_fold("demo")
    q=e.get_session_status("demo")["quota"]
    assert q["flash_calls"]==q["pro_calls"]==1
    assert q["bg_output_tokens"]==6 and q["estimated_overhead_pct"]>0
    await e.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("code",[400,422])
async def test_anthropic_tool_fallback_keeps_usage(code):
    from episodic_ctx.llm.client import OpenAICompatClient
    from episodic_ctx.config import ModelEndpointConfig
    seen=[]
    def handler(req):
        assert req.url.path=="/v1/messages" and req.headers["anthropic-version"]=="2023-06-01"
        data=json.loads(req.content)
        seen.append(data)
        if "tools" in data:
            return httpx.Response(code,json={"error":"no tools"})
        return httpx.Response(200,json={"content":[{"type":"text","text":'{"ok":true}'}],
                                       "usage":{"input_tokens":8,"output_tokens":4}})
    client=OpenAICompatClient(transport=httpx.MockTransport(handler))
    try:
        data,usage=await client.anthropic_json_with_usage(ModelEndpointConfig(base_url="https://mock.invalid/v1"),
            [{"role":"system","content":"return JSON"},{"role":"user","content":"hi"}],json_schema={"type":"object"})
        assert data["ok"] and usage["input_tokens"]==8 and len(seen)==2
        assert len(seen[0]["messages"])==1 and "tool_choice" not in seen[-1]
    finally:
        await client.aclose()


async def test_stage11_cli_cancellation_reaps_descendant_process(tmp_path, monkeypatch):
    import asyncio
    import subprocess

    ready = tmp_path / "ready"
    marker = tmp_path / "orphan"
    child = ("from pathlib import Path; import time; "
             f"Path({str(ready)!r}).touch(); time.sleep(1.5); Path({str(marker)!r}).touch()")
    script = "import subprocess\n"
    if sys.platform == "win32":
        script += f"subprocess.Popen([sys.executable,'-c',{child!r}])\n"
    else:
        script += child + "\n"
    driver = ClaudeCliBackend(fake_cli(tmp_path, monkeypatch, script + "time.sleep(5)\n"))
    create = asyncio.create_subprocess_exec
    launched = []

    async def capture(*args, **kwargs):
        proc = await create(*args, **kwargs)
        launched.append((proc, kwargs))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
    task = asyncio.create_task(driver.complete_json(messages, tier="primary"))
    try:
        async with asyncio.timeout(4):
            while not ready.exists():
                await asyncio.sleep(.02)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    proc, kwargs = launched[0]
    assert proc.returncode is not None
    if sys.platform == "win32":
        assert kwargs["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
    await asyncio.sleep(1.6)
    assert not marker.exists()


async def test_stage11_multiple_optional_flag_retries_and_empty_anthropic_content(tmp_path, monkeypatch):
    from episodic_ctx.config import ModelEndpointConfig
    from episodic_ctx.llm.client import OpenAICompatClient, UpstreamLLMError

    cfg = fake_cli(tmp_path, monkeypatch, """
if "exec" in sys.argv:
    flags = ["--ephemeral", "--skip-git-repo-check"]
    assert "mcp_servers={}" in sys.argv and "--output-schema" in sys.argv
else:
    flags = ["--effort", "--setting-sources", "--no-session-persistence", "--json-schema"]
    assert "--tools" in sys.argv
for flag in flags:
    if flag in sys.argv:
        sys.exit(("unexpected argument " if "exec" in sys.argv else "unknown option ") + flag)
print(json.dumps({"ok":True}))
""")
    for driver, count in [(ClaudeCliBackend(cfg), 4), (CodexCliBackend(cfg), 2)]:
        result = await driver.complete_json(messages, tier="primary", json_schema={"type":"object"})
        assert result.data["ok"] and len(driver._unsupported_flags) == count

    def handler(request):
        body = json.loads(request.content)
        assert body["messages"] == [{"role":"user","content":"hello"}]
        if "tools" in body:
            assert "system" not in body
            return httpx.Response(422)
        if body.get("system"):
            return httpx.Response(200, json={"content":[{"type":"text","text":'{"ok":true}'}]})
        return httpx.Response(200, json={"content":None})

    client = OpenAICompatClient(transport=httpx.MockTransport(handler))
    endpoint = ModelEndpointConfig(base_url="https://mock.invalid")
    chat = [{"role":"system","content":None},{"role":"user","content":"hello"}]
    try:
        with pytest.raises(UpstreamLLMError, match="Empty Anthropic"):
            await client.anthropic_json_with_usage(endpoint, chat)
        data, _ = await client.anthropic_json_with_usage(endpoint, chat, json_schema={"type":"object"})
        assert data["ok"]
    finally:
        await client.aclose()
