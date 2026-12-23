import io
import json
import sys
from unittest.mock import patch

from episodic_ctx.audit.parsers import parse_audit_transcript
from episodic_ctx.harnesses.antigravity import AntigravityAdapter, ANTIGRAVITY_ALLOWED_PLUGIN_KEYS
from episodic_ctx.hook_entry import run_hook_cli
from test_v03_daemon_mcp_ui import env
from test_v03_harnesses_e2e import lines


def transcript(tmp_path):
    p = tmp_path/"transcript.jsonl"
    p.write_bytes(lines(dict(type="USER_INPUT",content="go"),
        dict(type="SYSTEM_MESSAGE",content="MEMCARD_CONTEXT_START compacted"),
        dict(type="planner_response",response="done",input_tokens=10,output_tokens=4,cache_read_tokens=8,
             tool_calls=[dict(name="read",args={"file":"a"})]),
        dict(type="GENERIC",content="output"*100,exit_code=0),dict(type="ERROR_MESSAGE",error="skip")))
    return p


def test_antigravity_transcript_parser_handles_real_schema_tokens_compaction_and_self_echo(tmp_path):
    p = transcript(tmp_path)
    adapter = AntigravityAdapter(home_dir=tmp_path)
    r = adapter.parse_incremental_turns(p,session_id="a")
    assert r.host_delta_tokens==22 and not r.compaction_detected
    t, = r.turns
    assert t.assistant_content=="done" and t.io_token_estimate>50 and t.has_tool_calls
    with p.open("ab") as f:
        f.write(lines(dict(type="PLANNER_RESPONSE",tool_calls=[dict(name="update_running_summary")])))
        f.write(lines(dict(type="USER_INPUT",content="pending"),dict(type="PLANNER_RESPONSE",input_tokens=9)))
        f.write(b"{")
    r2 = adapter.parse_incremental_turns(p,session_id="a",start_offset=r.new_offset)
    assert r2.compaction_detected and r2.host_delta_tokens==0 and r2.new_offset<p.stat().st_size


def test_antigravity_plugin_install_idempotent_strict_schema_and_clean_uninstall(tmp_path):
    a = AntigravityAdapter(home_dir=tmp_path,workspace_dir=tmp_path/"repo")
    assert len(a.install(dry_run=True).changed_files)==5 and not a.plugin_dir.exists()
    assert len(a.install().changed_files)==5 and not a.install().changed_files
    plugin = json.loads(a.plugin_json_path.read_text("utf8"))
    assert plugin.keys() <= ANTIGRAVITY_ALLOWED_PLUGIN_KEYS and len(plugin["suggestedPrompts"])==3
    h = json.loads(a.hooks_path.read_text("utf8"))["memcard"]
    assert {k:v[0]["timeout"] for k,v in h.items()}=={"SessionStart":15,"PreInvocation":10,"Stop":10}
    assert all(x[0]["type"]=="command" and "hooks" not in x[0] for x in h.values())
    assert json.loads(a.mcp_config_path.read_text("utf8"))["mcpServers"]["memcard"]["args"]==["mcp","--app"]
    rules_text = a.rules_path.read_text("utf8")
    assert not rules_text.startswith("---") and "memcard_commit_card" in rules_text and a.skill_path.exists()
    assert a.uninstall(dry_run=True).changed_files and a.plugin_dir.exists()
    a.uninstall()
    assert not a.plugin_dir.exists() and not a.uninstall().changed_files
    assert not (tmp_path/".gemini/config/config.json").exists()


def test_antigravity_plugin_supports_bilingual_zh_and_en_bundles(tmp_path):
    import pytest

    for mode, marker, absent in (
        ("bilingual", "MemCard Workflow / 工作流指南", None),
        ("en", "Open the MemCard white-box memory panel", "打开"),
        ("zh", "打开 MemCard 白盒记忆面板", "Open the MemCard"),
    ):
        adapter = AntigravityAdapter(home_dir=tmp_path, workspace_dir=tmp_path / f"ws_{mode}")
        adapter.install(lang=mode)
        plugin_text = adapter.plugin_json_path.read_text("utf8")
        rules_text = adapter.rules_path.read_text("utf8")
        skill_text = adapter.skill_path.read_text("utf8")
        combined = plugin_text + rules_text + skill_text
        assert marker in combined
        assert "memcard_commit_card" in rules_text
        if absent:
            assert absent not in combined
    with pytest.raises(ValueError, match="bilingual"):
        AntigravityAdapter(home_dir=tmp_path).install(lang="fr")


def test_consolidator_prompt_mirrors_user_language_and_honors_card_language_override():
    from episodic_ctx.config import OrchestrationConfig
    from episodic_ctx.consolidator.prompts import build_consolidator_messages
    from episodic_ctx.models import Turn

    turn = Turn(session_id="s", turn_id=1, user_content="Use lazy TTL", assistant_content="Done")
    auto_sys = build_consolidator_messages([turn], episode_id="ep_001")[0]["content"]
    assert "语言跟随原则" in auto_sys and "Output language override" not in auto_sys and "输出语言覆盖" not in auto_sys

    en_sys = build_consolidator_messages([turn], episode_id="ep_001", card_language="en")[0]["content"]
    assert "strictly in English" in en_sys

    zh_sys = build_consolidator_messages([turn], episode_id="ep_001", card_language="zh")[0]["content"]
    assert "统一使用简体中文" in zh_sys

    assert OrchestrationConfig().card_language == "auto"
    assert OrchestrationConfig(card_language="en").card_language == "en"


def invoke(monkeypatch,capsys,home,event,**data):
    monkeypatch.setenv("MEMCARD_HOME",str(home))
    monkeypatch.setattr(sys,"stdin",io.StringIO(json.dumps(dict(conversationId="cid",**data))))
    assert run_hook_cli(["antigravity",event])==0
    return json.loads(capsys.readouterr().out)


def test_hook_entry_antigravity_fast_path_skips_nonzero_invocation_and_internal_env(tmp_path,monkeypatch,capsys):
    with patch("urllib.request.build_opener") as net, patch("subprocess.Popen") as proc:
        assert invoke(monkeypatch,capsys,tmp_path,"pre-invocation",invocationNum=2)=={}
        monkeypatch.setenv("MEMCARD_INTERNAL","1")
        assert invoke(monkeypatch,capsys,tmp_path,"stop")=={"decision":"allow"}
        assert invoke(monkeypatch,capsys,tmp_path,"session-start")=={}
        net.assert_not_called()
        proc.assert_not_called()


def live(home,opener):
    (home/"daemon.json").write_text(json.dumps(dict(pid=3,port=1234,token="secret")))
    opener.return_value.open.side_effect=[io.BytesIO(b'{"pid":3}'),io.BytesIO(b'{"inject_text":"msg"}')]


def test_hook_entry_antigravity_formats_strict_protojson_outputs(tmp_path,monkeypatch,capsys):
    a = AntigravityAdapter(home_dir=tmp_path)
    for name in ["session_start","pre_invocation","stop"]:
        with patch("urllib.request.build_opener") as opener:
            live(tmp_path,opener)
            expected = getattr(a,"format_"+name+"_stdout")(*([] if name=="stop" else ["msg"]))
            assert invoke(monkeypatch,capsys,tmp_path,name.replace("_","-"))==json.loads(expected)


async def test_pre_invocation_route_debounces_and_recovers_after_mid_session_compaction(env,tmp_path):
    e,m,c,p = env
    p.update(harness="antigravity",transcript_path=str(tmp_path/"log"))
    m.add_pinned_rule(m.init_project(p["cwd"]),"important")
    async def pre():
        return (await c.post("/internal/hook/pre-invocation",json=p)).raise_for_status().json()["inject_text"]
    assert "important" in await pre()
    assert not await pre()
    (tmp_path/"log").write_bytes(lines(dict(type="USER_INPUT",content="pending"),
                                       dict(type="SYSTEM_MESSAGE",content="context_compacted")))
    assert "POST-COMPACT RECOVERY" in await pre()
    assert not await pre()


async def test_hook_entry_antigravity_never_reads_or_forwards_csrf_or_ls_env(env,tmp_path,monkeypatch,capsys):
    e,m,c,p = env
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS","localhost:4321")
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN","synthetic-secret-must-not-export")
    with patch("urllib.request.build_opener") as opener:
        live(tmp_path,opener)
        invoke(monkeypatch,capsys,tmp_path,"session-start",workspacePaths=[p["cwd"]],
               artifactDirectoryPath=str(tmp_path/"brain/cid"))
        req = opener.return_value.open.call_args.args[0]
    sent_body = json.loads(req.data)
    assert "antigravity_csrf_token" not in sent_body
    assert "antigravity_ls_address" not in sent_body
    assert "synthetic-secret-must-not-export" not in req.data.decode("utf8")
    assert not any(b"synthetic-secret-must-not-export" in f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    # Cold-start daemon spawn MUST also scrub ANTIGRAVITY_* from inherited process environment.
    (tmp_path / "daemon.json").unlink()
    with patch("subprocess.Popen") as popen, patch("time.monotonic", side_effect=[0.0, 99.0]):
        invoke(monkeypatch, capsys, tmp_path, "stop")
        spawn_env = popen.call_args.kwargs["env"]
    assert not any(k.startswith("ANTIGRAVITY_") for k in spawn_env)


def test_audit_parser_recognizes_real_antigravity_generic_and_planner_steps(tmp_path):
    p = transcript(tmp_path)
    with p.open("ab") as f:
        f.write(lines(dict(type="SYSTEM_MESSAGE",content="running_summary")))
    report = parse_audit_transcript(p)
    t, = report.turns
    assert report.source_format=="antigravity" and len(report.compaction_events)==1
    assert t.tool_io_tokens>50 and t.tool_call_count==1 and t.assistant_text=="done"
