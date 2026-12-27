import json
import subprocess
import threading
import tomllib
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from episodic_ctx.config import build_memcard_default_config
from episodic_ctx.consolidator.validator import IntegrityValidator
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.harnesses import CODEX_HOOK_COMMANDS, CodexAdapter
from episodic_ctx.llm.backends.base import resolve_cli_binary
from episodic_ctx.mcp_server.server import call_tool
from episodic_ctx.models import EpisodeCard, EpisodeSlots, GateDecision, Turn
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.file_ledger import trim_head_text, render_structured_snapshot, parse_structured_snapshot
from episodic_ctx.storage.scope import ScopeManager
from episodic_ctx.storage.sqlite_repo import SQLiteRepository


async def test_quota_summary_uses_codex_and_claude_host_total_tokens_with_fallback(tmp_path):
    home = tmp_path / "home"
    engine = EpisodicEngine(build_memcard_default_config(memcard_home=home))
    manager = ScopeManager(engine.repo, memcard_home=home)
    scope = manager.init_project(tmp_path)
    app = create_app(engine=engine, scope_manager=manager)
    db = engine.repo.db_path
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async def ingest(harness, *events):
                path = tmp_path / (harness + ".jsonl")
                with path.open("ab") as stream:
                    for event in events:
                        stream.write(json.dumps(event).encode() + b"\n")
                payload = dict(cwd=str(tmp_path), transcript_path=str(path), harness=harness,
                               external_session_id=harness)
                (await client.post("/internal/hook/pre-compact", json=payload)).raise_for_status()
                meta = engine.repo.find_or_create_harness_session(scope.project_id, scope.git_branch, harness, harness)
                assert meta.transcript_offset == path.stat().st_size
                return meta.session_id

            count = dict(type="event_msg", payload=dict(type="token_count", info=dict(total_token_usage=dict(total_tokens=81))))
            record = dict(type="token_usage_record", payload=dict(thread_token_usage=dict(total_tokens=100)))
            codex = await ingest("codex", count)
            assert engine.repo.get_quota_summary(codex).main_session_tokens == 81
            await ingest("codex", record, count)
            await ingest("codex", count)
            usage = dict(input_tokens=1, cache_read_input_tokens=2, cache_creation_input_tokens=3, output_tokens=4)
            step = dict(type="assistant", message=dict(usage=usage))
            claude = await ingest("claude_code", step, step)
            await ingest("claude_code", step)
            await ingest("claude_code")
        engine.repo.append_turn(codex, "ignored estimate", "reply")
        fallback = engine.repo.find_or_create_harness_session(scope.project_id, "default", "codex", "legacy")
        turn = engine.repo.append_turn(fallback.session_id, "synthetic", "reply")
    finally:
        await engine.aclose()
    repo = SQLiteRepository(db)
    try:
        assert repo.get_quota_summary(codex).main_session_tokens == 100
        assert repo.get_quota_summary(claude).main_session_tokens == 30
        assert repo.get_quota_summary(project_id=scope.project_id).main_session_tokens == 130 + turn.token_estimate
        assert repo.get_quota_summary(project_id="other").main_session_tokens == 0
    finally:
        repo.close()


def test_codex_install_includes_memcard_home_env_vars_and_uninstalls_cleanly(tmp_path):
    adapter = CodexAdapter(home_dir=tmp_path)
    adapter.hooks_path.parent.mkdir()
    original = '[features]\ncodex_hooks = false\n'
    adapter.config_toml_path.write_text(original, encoding="utf8")
    adapter.hooks_path.write_text("{}\n", encoding="utf8")
    adapter.install()
    assert not adapter.install().changed_files
    config = tomllib.loads(adapter.config_toml_path.read_text(encoding="utf8"))
    assert config["mcp_servers"]["memcard"]["env_vars"] == ["MEMCARD_HOME"]
    hooks = json.loads(adapter.hooks_path.read_text(encoding="utf8"))["hooks"]
    assert {k: v[0]["hooks"][0]["command"] for k, v in hooks.items()} == CODEX_HOOK_COMMANDS == {
        "SessionStart": "memcard hook codex session-start",
        "UserPromptSubmit": "memcard hook codex user-prompt-submit",
        "PreCompact": "memcard hook codex pre-compact",
        "Stop": "memcard hook codex stop",
    }
    adapter.uninstall()
    assert adapter.config_toml_path.read_text(encoding="utf8") == original
    assert adapter.hooks_path.read_text(encoding="utf8") == "{}\n"


async def test_mcp_read_tool_uses_short_timeout_and_git_detaches_stdin(tmp_path, monkeypatch):
    home = tmp_path / "home"
    engine = EpisodicEngine(build_memcard_default_config(memcard_home=home))
    try:
        manager = ScopeManager(engine.repo, memcard_home=home)
        scope = manager.init_project(tmp_path)
        sid = engine.repo.find_or_create_harness_session(scope.project_id, scope.git_branch, "codex", "s").session_id
        turn = engine.repo.append_turn(sid, "u", "a")
        card = EpisodeCard(session_id=sid, episode_id="ep_001", topic="codec", rejected=["legacy.py unstable_codec"],
                           turn_range=(1, 1), raw_pointer="raw", token_estimate=1, consolidator_model="fake")
        manager.get_session_ledger(scope).save_episode(card, [turn])
    finally:
        await engine.aclose()
    loop_thread = threading.get_ident()

    def git(args, **kwargs):
        assert threading.get_ident() != loop_thread
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.CompletedProcess(args, 0, stdout=" M legacy.py\0")

    async def post(client, url, **kwargs):
        if url.endswith("memcard_recall"):
            assert client.timeout.read == 5.0
            raise httpx.ReadTimeout("offline")
        assert client.timeout.read == 65.0
        return httpx.Response(403, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    options = dict(daemon_url="http://test", memcard_home=str(home))
    args = dict(cwd=str(tmp_path), query="legacy.py unstable_codec")
    with patch("subprocess.run", side_effect=git) as run:
        result = await call_tool("memcard_recall", args, **options)
        assert any(c.args[0][:2] == ["git", "status"] for c in run.call_args_list)
    assert [c["topic"] for c in result["cards"]] == ["codec"]
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await call_tool("memcard_fold", args, **options)
    assert exc.value.response.status_code == 403


def test_resolve_cli_binary_discovers_windows_msix_codex_newest_version(tmp_path, monkeypatch):
    root = tmp_path / "WindowsApps"
    for version in ("1.0", "2.0"):
        exe = root / f"OpenAI.Codex_{version}" / "app" / "resources" / "codex.exe"
        exe.parent.mkdir(parents=True)
        exe.touch()
    monkeypatch.setattr("shutil.which", lambda _: None)
    assert resolve_cli_binary("codex", platform="nt", windows_apps_dir=root) == str(exe)
    assert resolve_cli_binary("codex", platform="posix", windows_apps_dir=root) is None
    with patch.object(Path, "glob", side_effect=PermissionError):
        assert resolve_cli_binary("codex.exe", platform="nt", windows_apps_dir=root) is None
    with patch("episodic_ctx.llm.backends.base._windows_msix_codex_roots", return_value=[exe.parents[2]]):
        with patch.object(Path, "glob", return_value=[]):
            assert resolve_cli_binary("codex", platform="nt") == str(exe)


def test_integrity_validator_accepts_english_code_anchors_but_rejects_long_plain_or_cjk():
    decision = GateDecision(should_fold=True, is_close=True, topic_shift=False, complexity="low",
                            trigger_source="manual_cmd", reason="test")
    good = ["All 7 tests passed", "READY_FOR_FINAL_PHASE", "store.jsonl.lock", "linear interpolation"]
    for quote in good + ["abcdefghijklmnop", "字" * 16, "a_" * 14, "one two three four five"]:
        turn = Turn(session_id="s", turn_id=1, user_content=quote, assistant_content="ok")
        slots = EpisodeSlots(topic="test", constraints=[f'rule [T1] "{quote}"'])
        report = IntegrityValidator().validate(slots, [turn], decision)
        assert ("anchor_too_long" in report.issues) == (quote not in good)
        assert "anchor_not_found" not in report.issues


def test_trim_head_text_cuts_at_sentence_boundary_and_keeps_plain_400_compat():
    for sentence in ("已完成。" * 80, "Tests passed. " * 24):
        text = sentence + "unfinished" * 20
        assert trim_head_text(text) == sentence.rstrip()
        assert parse_structured_snapshot(render_structured_snapshot(text, []))[0] == sentence.rstrip()
    assert trim_head_text("a" * 600) == "a" * 400
    assert trim_head_text("abc。defghijk", 10) == "abc。defghi"
