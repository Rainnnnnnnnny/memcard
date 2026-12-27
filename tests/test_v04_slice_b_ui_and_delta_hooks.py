"""Offline regressions for Slice B (MCP build drift + white-box overview) and Plan 1 (3-harness UserPromptSubmit delta sync)."""

from __future__ import annotations

import ast
import asyncio
import io
import json
from pathlib import Path
import sys
import urllib.request
from unittest.mock import Mock

import httpx
import pytest

from episodic_ctx import hook_entry
from episodic_ctx.daemon.lifecycle import MCP_BUILD_HEADER, PROCESS_BUILD_ID
from episodic_ctx.harnesses.base import strip_memcard_context
from episodic_ctx.harnesses.claude_code import CLAUDE_HOOK_COMMANDS, ClaudeCodeAdapter
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS, CodexAdapter
from episodic_ctx.mcp_server.app_bridge import commit_card_direct, dispatch_app_api
from episodic_ctx.mcp_server.server import call_tool
from test_v04_m2_rollover import Case, env, isolated
from test_v04_m4_pro_mode_and_canon_sync import AG, switch


def test_plan1_claude_and_codex_user_prompt_submit_install_uninstall_and_stdlib_gate(tmp_path):
    # Top-level imports of hook_entry.py remain strictly Python stdlib subset
    tree = ast.parse(Path(hook_entry.__file__).read_text(encoding="utf-8"))
    top_imports = {
        node.module if isinstance(node, ast.ImportFrom) else alias.name
        for node in tree.body
        for alias in (getattr(node, "names", []) if isinstance(node, ast.Import) else [None])
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }
    assert top_imports <= {"__future__", "os", "sys"}

    assert CODEX_HOOK_COMMANDS == {
        "SessionStart": "memcard hook codex session-start",
        "UserPromptSubmit": "memcard hook codex user-prompt-submit",
        "PreCompact": "memcard hook codex pre-compact",
        "Stop": "memcard hook codex stop",
    }
    assert CLAUDE_HOOK_COMMANDS == {
        "SessionStart": "memcard hook claude session-start",
        "UserPromptSubmit": "memcard hook claude user-prompt-submit",
        "PreCompact": "memcard hook claude pre-compact",
        "Stop": "memcard hook claude stop",
    }

    claude = ClaudeCodeAdapter(home_dir=tmp_path)
    codex = CodexAdapter(home_dir=tmp_path)
    claude.install()
    codex.install()
    assert not claude.install().changed_files
    assert not codex.install().changed_files

    c_hooks = json.loads(claude.settings_path.read_text("utf8"))["hooks"]
    x_hooks = json.loads(codex.hooks_path.read_text("utf8"))["hooks"]
    assert c_hooks["UserPromptSubmit"][0]["hooks"][0]["command"] == "memcard hook claude user-prompt-submit"
    assert c_hooks["UserPromptSubmit"][0]["hooks"][0]["timeout"] == 5
    assert x_hooks["UserPromptSubmit"][0]["hooks"][0]["command"] == "memcard hook codex user-prompt-submit"
    assert x_hooks["UserPromptSubmit"][0]["hooks"][0]["timeout"] == 5

    # HTTP hook mode for Claude Code also wires /internal/hook/user-prompt-submit
    claude.install(http_hook=True, daemon_url="http://127.0.0.1:8787", token="tok")
    c_http = json.loads(claude.settings_path.read_text("utf8"))["hooks"]
    assert c_http["UserPromptSubmit"][0]["hooks"][0]["url"] == "http://127.0.0.1:8787/internal/hook/user-prompt-submit"

    claude.uninstall()
    codex.uninstall()
    assert "hooks" not in json.loads(claude.settings_path.read_text("utf8"))
    assert "hooks" not in json.loads(codex.hooks_path.read_text("utf8"))


@pytest.mark.parametrize("cli_host,expected_harness", [("codex", "codex"), ("claude", "claude_code")])
def test_plan1_hook_entry_user_prompt_submit_cli_and_recursion_bypass(
    tmp_path, monkeypatch, capsys, cli_host, expected_harness,
):
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "daemon.json").write_text(json.dumps(dict(pid=88, port=8787, token="tok")), encoding="utf8")
    monkeypatch.setenv("MEMCARD_HOME", str(home))

    # Recursion breaker short-circuits immediately with 0 I/O
    monkeypatch.setenv("MEMCARD_INTERNAL", "1")
    opener_blocked = Mock()
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: opener_blocked)
    assert hook_entry.run_hook_cli([cli_host, "user-prompt-submit"]) == 0
    assert opener_blocked.open.call_count == 0
    monkeypatch.delenv("MEMCARD_INTERNAL", raising=False)

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps(dict(session_id="ext_ups_1", cwd=str(tmp_path), prompt="check delta"))),
    )
    opener = Mock()
    opener.open.side_effect = [
        io.BytesIO(b'{"pid":88}'),
        io.BytesIO(json.dumps(dict(inject_text="[MEMCARD CROSS-HOST DELTA] ok")).encode("utf8")),
    ]
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: opener)
    assert hook_entry.run_hook_cli([cli_host, "user-prompt-submit"]) == 0
    sent_req = opener.open.call_args_list[1].args[0]
    assert sent_req.full_url.endswith("/internal/hook/user-prompt-submit")
    sent_payload = json.loads(sent_req.data)
    assert sent_payload["harness"] == expected_harness
    assert sent_payload["external_session_id"] == "ext_ups_1"
    assert sent_payload["last_user_input"] == "check delta"
    assert "prompt" not in sent_payload

    out = json.loads(capsys.readouterr().out)
    assert out == {
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": "[MEMCARD CROSS-HOST DELTA] ok",
        }
    }


@pytest.mark.parametrize("target_host", ["codex", "claude_code"])
async def test_plan1_old_codex_and_claude_window_zero_click_delta_sync(env, isolated, target_host):
    x = Case(env)
    x.m.add_pinned_rule(x.s, "CANON_NEVER_RESEND_IN_UPS")
    await switch(x, mode="enhanced", host=target_host)

    # 1) SessionStart initializes watermark -> immediate Turn-1 UserPromptSubmit injects NOTHING (no double inject!)
    start_pkt = await x.start(f"old_{target_host}", target_host)
    old_sid = start_pkt["session_id"]
    r0 = (await x.c.post("/internal/hook/user-prompt-submit", json=dict(
        cwd=x.cwd, harness=target_host, external_session_id=f"old_{target_host}", prompt="first prompt",
    ))).raise_for_status().json()
    assert r0["inject_text"] == ""

    # 2) External Antigravity window commits a card + appends an unfolded tail turn
    await asyncio.sleep(0.02)
    ag_sid = x.session("ag_other", AG)
    x.repo.append_turn(ag_sid, "ag work step 1", "finished slice B backend")
    await commit_card_direct(
        x.e, x.m, dict(
            cwd=x.cwd, source_harness=AG, session_id=ag_sid,
            topic="Slice B backend shipped",
            confirmed=["MCP drift detection landed"],
            rejected=["Never poll twice"],
            state_snapshot="HEAD after Slice B backend",
            pending_tasks=["Audit Slice B"],
        ),
    )
    x.repo.append_turn(ag_sid, "ag latest tail", "waiting on Codex check")

    # 3) Returning to old Codex / Claude window fires UserPromptSubmit -> zero-click lightweight delta!
    r1 = (await x.c.post("/internal/hook/user-prompt-submit", json=dict(
        cwd=x.cwd, harness=target_host, external_session_id=f"old_{target_host}", prompt="continue here",
    ))).raise_for_status().json()
    delta = r1["inject_text"]
    assert "[MEMCARD CROSS-HOST DELTA" in delta
    assert "Slice B backend shipped" in delta
    assert "ag latest tail" in delta
    assert 'memcard_unfold(episode_id="active", recovery_token="rtok_' in delta
    assert "CANON_NEVER_RESEND_IN_UPS" not in delta
    assert not strip_memcard_context(delta)

    # 4) Monotonic watermark deduplicates immediate next prompt
    r2 = (await x.c.post("/internal/hook/user-prompt-submit", json=dict(
        cwd=x.cwd, harness=target_host, external_session_id=f"old_{target_host}", prompt="next prompt",
    ))).raise_for_status().json()
    assert r2["inject_text"] == ""

    # 5) Native Claude HTTP hook payload format (session_id without external_session_id) returns hookSpecificOutput
    if target_host == "claude_code":
        await asyncio.sleep(0.02)
        x.repo.append_turn(ag_sid, "ag follow-up", "done")
        r_native = (await x.c.post("/internal/hook/user-prompt-submit", json=dict(
            cwd=x.cwd, session_id=f"old_{target_host}", prompt="check native",
        ))).raise_for_status().json()
        assert r_native["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
        assert "ag follow-up" in r_native["hookSpecificOutput"]["additionalContext"]

    # 6) Standard mode keeps existing old window quiet (0 auto-injection)
    await switch(x, mode="standard", host=target_host)
    await asyncio.sleep(0.02)
    x.repo.append_turn(ag_sid, "silent in standard", "ok")
    r_std = (await x.c.post("/internal/hook/user-prompt-submit", json=dict(
        cwd=x.cwd, harness=target_host, external_session_id=f"old_{target_host}", prompt="std prompt",
    ))).raise_for_status().json()
    assert r_std["inject_text"] == ""
    assert old_sid == x.session(f"old_{target_host}", target_host)


async def test_slice_b_mcp_drift_detection_and_whitebox_overview_fields(env, isolated, monkeypatch):
    x = Case(env)
    codex_sid = x.session("cx_wb", "codex")
    x.repo.append_turn(codex_sid, "work 1", "reply 1")
    await commit_card_direct(
        x.e, x.m, dict(
            cwd=x.cwd, source_harness="codex", session_id=codex_sid,
            topic="First card", confirmed=["Done 1"], state_snapshot="HEAD 1",
        ),
    )
    # Create a 2nd card whose HEAD is NOT updated (stale_head_count == 1)
    x.repo.append_turn(codex_sid, "work 2", "reply 2")
    x.m.update_handoff_meta(
        x.s,
        last_harness="codex",
        last_session_id=codex_sid,
        head_synced_session_id=codex_sid,
        head_synced_up_to_episode="ep_001",
    )
    await commit_card_direct(
        x.e, x.m, dict(
            cwd=x.cwd, source_harness="codex", session_id=codex_sid,
            topic="Second unsynced card", confirmed=["Done 2"], state_snapshot="",
        ),
    )
    # Re-pin HEAD sync cursor back to ep_001 to verify stale_head_count == 1
    x.m.update_handoff_meta(
        x.s,
        last_harness="codex",
        last_session_id=codex_sid,
        head_synced_session_id=codex_sid,
        head_synced_up_to_episode="ep_001",
    )
    # Push Codex context past 120K -> rollover_recommended == True
    x.repo.update_session_host_tokens(codex_sid, context_tokens=130_000, context_window=200_000, host_model="gpt-5.4")
    # Record background audit events (including a sensitive-looking unrelated key to verify strict sanitization)
    x.repo.record_audit_event(codex_sid, "silent_fold_skipped", {"reason": "smart_pre_gate", "raw_secret": "DO_NOT_LEAK"})
    x.repo.record_audit_event(codex_sid, "silent_fold_error", {"stage": "gate", "type": "TimeoutError"})

    # 1) Simulate stale MCP process sending old X-MemCard-Mcp-Build header to memcard_status
    st_drifted = (await x.c.post(
        "/api/v1/tools/memcard_status",
        json=dict(cwd=x.cwd),
        headers={MCP_BUILD_HEADER: "olddeadbeef0"},
    )).raise_for_status().json()
    assert st_drifted["daemon_build_id"] == PROCESS_BUILD_ID
    assert st_drifted["mcp_build_id"] == "olddeadbeef0"
    assert st_drifted["mcp_build_drift"] is True
    assert "olddeadbeef0" in st_drifted["mcp_build_warning"]

    # 2) Browser /ui overview (no MCP header) STILL sees the recorded drift + white-box fields!
    ov = (await x.c.get(f"/api/v1/projects/{x.s.project_id}/overview?branch={x.s.git_branch}")).raise_for_status().json()
    assert ov["mcp_build_id"] == "olddeadbeef0"
    assert ov["mcp_build_drift"] is True
    assert ov["stale_head_count"] == 1
    assert ov["branch_context"]["rollover_recommended"] is True
    assert ov["branch_context"]["rollover_recommended_harness"] == "codex"
    assert 1 <= len(ov["recent_activity"]) <= 3
    assert ov["recent_activity"][0]["event_type"] == "silent_fold_error"
    assert ov["recent_activity"][0]["status"] == "error"
    assert ov["recent_activity"][1]["event_type"] == "silent_fold_skipped"
    assert ov["recent_activity"][1]["detail"] == "smart_pre_gate"
    assert "DO_NOT_LEAK" not in json.dumps(ov["recent_activity"])

    # 3) Once reloaded MCP process sends matching PROCESS_BUILD_ID, drift clears cleanly!
    st_clean = (await x.c.post(
        "/api/v1/tools/memcard_status",
        json=dict(cwd=x.cwd),
        headers={MCP_BUILD_HEADER: PROCESS_BUILD_ID},
    )).raise_for_status().json()
    assert st_clean["mcp_build_id"] == PROCESS_BUILD_ID
    assert st_clean["mcp_build_drift"] is False
    assert "mcp_build_warning" not in st_clean

    ov_clean = (await x.c.get(f"/api/v1/projects/{x.s.project_id}/overview?branch={x.s.git_branch}")).raise_for_status().json()
    assert ov_clean["mcp_build_drift"] is False

    # 4) Verify call_tool and dispatch_app_api actually forward X-MemCard-Mcp-Build header
    seen_headers: list[dict[str, str]] = []
    real_async_client = httpx.AsyncClient

    class SpyClient(real_async_client):
        async def post(self, url, *args, **kwargs):
            seen_headers.append(dict(kwargs.get("headers") or {}))
            return httpx.Response(
                200,
                json={"daemon_build_id": "different9999", "ui_url": None},
                request=httpx.Request("POST", url),
            )

        async def request(self, method, url, *args, **kwargs):
            seen_headers.append(dict(kwargs.get("headers") or {}))
            return httpx.Response(200, json={"ok": True}, request=httpx.Request(method, "http://127.0.0.1" + url))

    monkeypatch.setattr(httpx, "AsyncClient", SpyClient)
    res_tool = await call_tool("memcard_status", {"cwd": x.cwd}, daemon_url="http://127.0.0.1:8787", memcard_home=str(x.m.memcard_home))
    assert seen_headers[-1].get(MCP_BUILD_HEADER) == PROCESS_BUILD_ID
    assert res_tool["mcp_build_id"] == PROCESS_BUILD_ID
    assert res_tool["mcp_build_drift"] is True

    await dispatch_app_api("GET", "/api/v1/projects", daemon_url="http://127.0.0.1:8787", memcard_home=str(x.m.memcard_home))
    assert seen_headers[-1].get(MCP_BUILD_HEADER) == PROCESS_BUILD_ID
