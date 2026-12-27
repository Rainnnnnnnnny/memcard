"""Regression tests for real-world Codex 0.179 wire compatibility & live A/B polish fixes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

from episodic_ctx.builder.handoff_renderer import render_handoff_context
from episodic_ctx.config import BackendConfig, build_memcard_default_config
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.harnesses import CodexAdapter
from episodic_ctx.llm.backends import BackendJSONResult, CodexCliBackend
from episodic_ctx.models import EpisodeCard
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.file_ledger import capped_tasks, render_structured_snapshot
from episodic_ctx.storage.scope import ScopeManager
from episodic_ctx.storage.sqlite_repo import SQLiteRepository


def test_windows_extended_transcript_path_preserves_offset(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "index.db")
    try:
        plain = r"D:\workspace\demo\rollout-test.jsonl"
        extended = r"\\?\D:\workspace\demo\rollout-test.jsonl"
        first = repo.find_or_create_harness_session("proj_1", "main", "codex", "ext-1", plain)
        repo.update_transcript_offset(first.session_id, 12345)

        resumed = repo.find_or_create_harness_session("proj_1", "main", "codex", "ext-1", extended)
        assert resumed.session_id == first.session_id
        assert resumed.transcript_offset == 12345
    finally:
        repo.close()


def test_codex_parser_skips_environment_context_user_messages(tmp_path: Path) -> None:
    rollout = tmp_path / "rollout.jsonl"
    events = [
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<environment_context>\n<cwd>D:\\repo</cwd>\n</environment_context>"}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Actual user prompt"}],
            },
        },
        {
            "type": "event_msg",
            "payload": {"type": "agent_message", "message": "Actual assistant reply"},
        },
    ]
    rollout.write_bytes(b"".join(json.dumps(e).encode("utf-8") + b"\n" for e in events))

    parsed = CodexAdapter().parse_incremental_turns(rollout, session_id="s1")
    assert len(parsed.turns) == 1
    assert parsed.turns[0].user_content == "Actual user prompt"
    assert parsed.turns[0].assistant_content == "Actual assistant reply"


async def test_codex_cli_backend_isolation_flags_and_fallback(tmp_path: Path) -> None:
    stub = tmp_path / "codex_stub.py"
    stub.write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--ignore-user-config' in args:\n"
        "    print('error: unexpected argument --ignore-user-config', file=sys.stderr)\n"
        "    raise SystemExit(2)\n"
        "if '-o' in args:\n"
        "    out = pathlib.Path(args[args.index('-o') + 1])\n"
        "    out.write_text(json.dumps({'ok': True}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    cfg = BackendConfig(
        provider="codex_cli",
        codex_binary=sys.executable,
        neutral_cwd=tmp_path / "neutral",
    )
    backend = CodexCliBackend(cfg)
    built = backend.build_args(tier="lightweight", schema_path=None, output_path=tmp_path / "out.json")
    assert "--ignore-user-config" in built
    assert "--ignore-rules" in built

    # Wrap build_args so python executes the stub script cleanly
    orig_build = backend.build_args
    backend.build_args = lambda **kw: [str(stub), *orig_build(**kw)]  # type: ignore[method-assign]
    res = await backend.complete_json([{"role": "user", "content": "hi"}], tier="lightweight")
    assert res.data == {"ok": True}
    assert "--ignore-user-config" in backend._unsupported_flags
    assert "--ignore-rules" not in backend._unsupported_flags


async def test_same_session_resume_skips_duplicate_injection_but_compact_and_handoff_inject(tmp_path: Path) -> None:
    class FakeBackend:
        async def complete_json(self, messages, tier, **kwargs):
            props = (kwargs.get("json_schema") or {}).get("properties") or {}
            if "should_fold" in props or (not props and tier == "lightweight"):
                return BackendJSONResult({"is_close": True, "should_fold": True}, "fake", "mock")
            return BackendJSONResult(
                {
                    "episode": {
                        "topic": "retry rules",
                        "confirmed": ["max_attempts=4"],
                        "constraints": ["stdlib only"],
                        "rejected": ["daemon thread"],
                        "open_questions": [],
                        "entities": ["queue.py"],
                    },
                    "state_snapshot": "Retry rules live",
                    "pending_tasks": ["[P0] Add CSV export"],
                },
                "fake",
                "mock",
            )

        async def aclose(self) -> None:
            pass

    repo_dir = tmp_path / "proj"
    repo_dir.mkdir()
    home = tmp_path / "mc_home"
    engine = EpisodicEngine(build_memcard_default_config(memcard_home=home), backend=FakeBackend())
    manager = ScopeManager(engine.repo, memcard_home=home)
    manager.init_project(repo_dir)

    rollout = tmp_path / "rollout.jsonl"
    events = []
    for idx in range(1, 4):
        events.append({"type": "event_msg", "payload": {"type": "user_message", "message": f"Turn {idx} prompt"}})
        events.append({"type": "event_msg", "payload": {"type": "agent_message", "message": f"Turn {idx} done"}})
    rollout.write_bytes(b"".join(json.dumps(e).encode("utf-8") + b"\n" for e in events))

    app = create_app(engine=engine, scope_manager=manager)
    base = {"cwd": str(repo_dir), "transcript_path": str(rollout), "harness": "codex", "external_session_id": "s1"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/internal/hook/stop", json=base)).status_code == 202
        await engine.wait_for_background_tasks()

        # Same-session resume should NOT spam duplicate PROJECT MEMORY
        same_resume = (await client.post("/internal/hook/session-start", json={**base, "source": "resume"})).json()
        assert same_resume["inject_text"] == ""

        # Compact on the same session MUST still inject POST-COMPACT RECOVERY
        compact = (await client.post("/internal/hook/session-start", json={**base, "source": "compact"})).json()
        assert "POST-COMPACT RECOVERY" in compact["inject_text"]
        assert "Retry rules live" in compact["inject_text"]
        assert "[P0] [P0]" not in compact["inject_text"]
        assert "- [ ] [P0] Add CSV export" in compact["inject_text"]

        # Brand-new fresh session MUST inject PROJECT MEMORY
        fresh = (
            await client.post(
                "/internal/hook/session-start",
                json={**base, "external_session_id": "s2", "source": "startup"},
            )
        ).json()
        assert "PROJECT MEMORY" in fresh["inject_text"]
        assert "daemon thread" in fresh["inject_text"]

        # Cross-harness resume MUST still inject HANDOFF
        cross = (
            await client.post(
                "/internal/hook/session-start",
                json={**base, "harness": "claude_code", "external_session_id": "c1", "source": "resume"},
            )
        ).json()
        assert "HANDOFF from codex → claude_code" in cross["inject_text"]
    await engine.aclose()


def test_capped_tasks_strips_priority_prefix_no_double_badge() -> None:
    tasks = capped_tasks(["[P0] Fix crash", "[P2] Clean docs", "Plain task"])
    assert [(t.priority, t.text) for t in tasks] == [
        ("P0", "Fix crash"),
        ("P1", "Plain task"),
        ("P2", "Clean docs"),
    ]
    md = render_structured_snapshot("HEAD ok", tasks)
    assert "[P0] [P0]" not in md
    assert "- [ ] [P0] Fix crash" in md
    assert "- [ ] [P1] Plain task" in md
    assert "- [ ] [P2] Clean docs" in md


def test_handoff_deduplicates_rejected_tombstones_already_in_hot_cards() -> None:
    hot_card = EpisodeCard(
        episode_id="ep_002",
        session_id="s1",
        turn_range=(4, 6),
        topic="lazy ttl",
        confirmed=["lazy expiration active"],
        constraints=["stdlib only"],
        rejected=["drop background thread"],
        open_questions=[],
        raw_pointer="archive/ep_002_raw.jsonl",
        token_estimate=200,
        consolidator_model="mock",
        source_harness="codex",
    )
    pkt = render_handoff_context(
        project_slug="demo",
        git_branch="main",
        current_harness="codex",
        hot_cards=[hot_card],
        rejected_tombstones=["drop background thread", "older lockfile approach"],
    )
    assert pkt.inject_text.count("drop background thread") == 1
    assert "Rejected: older lockfile approach" in pkt.inject_text
