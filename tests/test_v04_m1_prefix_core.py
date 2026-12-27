"""Acceptance test suite for MemCard v0.4.0 M1 (Unified Prefix Core & Subagent/Continuation Boundaries).

Covers:
- R01, R02, R03, R04, R05, R09, R10, R17, R18a, R18b, R23, R24
- M1-Worker (persistent sessions.is_internal_worker across restarts & hook short-circuit)
- M1-Offline (app_bridge.commit_native_card offline fallback parity)
- Legacy DB idempotent migration & 6 locked compatibility gates
"""

from __future__ import annotations

import ast
import asyncio
import json
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from episodic_ctx.config import build_memcard_default_config
from episodic_ctx.daemon.lifecycle import compute_code_build_id
from episodic_ctx.daemon.routes_hooks import fold_branch
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.harnesses.antigravity import AntigravityAdapter
from episodic_ctx.harnesses.base import (
    action_correlation_id,
    is_turn_closed,
    select_safe_prefix,
)
from episodic_ctx.harnesses.claude_code import ClaudeCodeAdapter
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS, CodexAdapter
from episodic_ctx.llm.backends import BackendJSONResult
from episodic_ctx.mcp_server.app_bridge import (
    MCP_APP_TOOL_NAMES,
    commit_card_direct,
    commit_native_card,
)
from episodic_ctx.mcp_server.server import MCP_TOOL_NAMES, create_mcp_server, overview
from episodic_ctx.models import EpisodeCard, GateDecision, PendingTask, Turn
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.prefix_commit import (
    capture_prefix_snapshot,
    commit_folded_prefix,
    compute_turns_digest,
    merge_tasks_r10_safe,
)
from episodic_ctx.storage.scope import ScopeManager
from episodic_ctx.storage.sqlite_repo import SQLiteRepository


def _jsonl(*events: dict) -> bytes:
    return b"".join(json.dumps(e, ensure_ascii=False).encode("utf-8") + b"\n" for e in events)


class _ScriptedBackend:
    """Deterministic offline backend for M1 concurrency & coverage tests."""

    name = "mock_m1"

    def __init__(self, *, delay: float = 0.0, offline: bool = False) -> None:
        self.delay = delay
        self.offline = offline
        self.calls = 0
        self.started: asyncio.Event | None = None
        self.release: asyncio.Event | None = None
        self.fail_after: int | None = None
        self.topic = "m1-card"
        self.state_snapshot = "m1 head state"
        self.pending_tasks: list[str] = []

    async def probe(self):
        from episodic_ctx.llm.backends.base import BackendProbeResult
        return BackendProbeResult(backend_name=self.name, available=not self.offline, detail="mock")

    async def complete_json(self, messages, tier, **kwargs):
        self.calls += 1
        if self.started is not None:
            self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.offline or (self.fail_after is not None and self.calls > self.fail_after):
            raise RuntimeError("offline")
        props = (kwargs.get("json_schema") or {}).get("properties") or {}
        if "should_fold" in props or (not props and tier == "lightweight"):
            data = {"is_close": True, "topic_shift": False, "complexity": "low", "reason": "done"}
        else:
            data = {
                "episode": {
                    "topic": self.topic,
                    "confirmed": ["confirmed fact"],
                    "constraints": ["keep invariant"],
                    "rejected": ["old draft"],
                    "open_questions": [],
                },
                "state_snapshot": self.state_snapshot,
                "pending_tasks": list(self.pending_tasks),
            }
        return BackendJSONResult(data, self.name, "mock-pro")

    async def aclose(self) -> None:
        return None


@pytest.fixture
async def m1_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "memcard_home"
    work = tmp_path / "workspace"
    work.mkdir()
    monkeypatch.setenv("MEMCARD_HOME", str(home))
    monkeypatch.delenv("MEMCARD_TASK_TRACK", raising=False)
    backend = _ScriptedBackend()
    cfg = build_memcard_default_config(memcard_home=home)
    cfg.orchestration.pre_compact_timeout_seconds = 2.0
    cfg.orchestration.pre_compact_rendezvous_seconds = 1.0
    engine = EpisodicEngine(cfg, backend=backend)
    manager = ScopeManager(engine.repo, memcard_home=home)
    app = create_app(engine=engine, scope_manager=manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield engine, manager, client, work, home, backend
    await engine.aclose()


# ---------------------------------------------------------------------------
# R01: Prefix commit preserves newly appended suffix turns T6/T7
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r01_prefix_commit_preserves_suffix_turns_and_updates_active_start(m1_env):
    engine, manager, _, work, _, _ = m1_env
    scope = manager.init_project(work)
    sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "r01-sess"
    ).session_id
    for i in range(1, 6):
        engine.repo.append_turn(sid, f"user turn {i}", f"assistant turn {i}")

    snap = capture_prefix_snapshot(
        engine.repo, sid, archive_turns=engine.repo.get_active_turns(sid), manager=manager, scope=scope
    )
    # Main chat continues while T1-T5 is being summarized.
    t6 = engine.repo.append_turn(sid, "user turn 6 new topic", "assistant turn 6")
    t7 = engine.repo.append_turn(sid, "user turn 7 follow up", "assistant turn 7")

    res = await commit_card_direct(
        engine,
        manager,
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            topic="Prefix T1-T5",
            confirmed=['[T1] "user turn 1"'],
            state_snapshot="stale pre-T6 head",
            prefix_snapshot=snap,
        ),
    )
    assert res["status"] == "committed"
    assert res["card"].episode_id == "ep_001"
    assert res["card"].turn_range == (1, 5)
    remaining = engine.repo.get_active_turns(sid)
    assert [t.turn_id for t in remaining] == [t6.turn_id, t7.turn_id]
    assert engine.repo.get_session(sid).active_start_turn == 6
    assert res["has_newer_unarchived_turns"] is True
    assert res["head_published"] is False

    # Also verify direct up_to_turn_id prefix cutoff without an explicit PrefixSnapshot
    engine.repo.append_turn(sid, "user turn 8", "assistant turn 8")
    res2 = await commit_card_direct(
        engine,
        manager,
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            topic="Prefix T6-T7 via up_to_turn_id",
            up_to_turn_id=7,
        ),
    )
    assert res2["status"] == "committed"
    assert res2["card"].episode_id == "ep_002"
    assert res2["card"].turn_range == (6, 7)
    assert [t.turn_id for t in engine.repo.get_active_turns(sid)] == [8]
    assert engine.repo.get_session(sid).active_start_turn == 8
    assert res2["has_newer_unarchived_turns"] is True
    assert res2["head_published"] is False


# ---------------------------------------------------------------------------
# R02: extend_active_turn mutating T5 invalidates old snapshot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r02_extend_active_turn_on_t5_rejects_stale_snapshot(m1_env):
    engine, manager, _, work, _, _ = m1_env
    scope = manager.init_project(work)
    sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "r02-sess"
    ).session_id
    for i in range(1, 6):
        engine.repo.append_turn(sid, f"u{i}", f"a{i}")

    snap = capture_prefix_snapshot(
        engine.repo, sid, archive_turns=engine.repo.get_active_turns(sid), manager=manager, scope=scope
    )
    # T5 receives a late assistant continuation before commit lands.
    engine.repo.extend_active_turn(sid, 5, "appended extra decision on T5", prose_token_estimate=12)

    res = await commit_card_direct(
        engine,
        manager,
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            topic="Stale T1-T5",
            prefix_snapshot=snap,
        ),
    )
    assert res["status"] == "stale_snapshot"
    assert res["card"] is None
    assert res["head_published"] is False
    # Nothing archived, range NOT shortened to T1-T4.
    assert [t.turn_id for t in engine.repo.get_active_turns(sid)] == [1, 2, 3, 4, 5]
    assert manager.list_project_cards(scope) == []


# ---------------------------------------------------------------------------
# R03: Same-ID turn regenerated with different content -> stale_snapshot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r03_regenerated_same_turn_id_rejected_by_content_digest(m1_env):
    engine, manager, _, work, _, _ = m1_env
    scope = manager.init_project(work)
    sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "r03-sess"
    ).session_id
    for i in range(1, 6):
        engine.repo.append_turn(sid, f"prompt {i}", f"reply {i}")

    snap = capture_prefix_snapshot(
        engine.repo, sid, archive_turns=engine.repo.get_active_turns(sid), manager=manager, scope=scope
    )
    # Roll back T5 and regenerate same turn_id=5 with different content.
    assert engine.repo.rollback_active_turns(sid, 4) == [5]
    regen = engine.repo.append_turn(sid, "prompt 5", "completely different regenerated reply")
    assert regen.turn_id == 5

    res = await commit_card_direct(
        engine,
        manager,
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            topic="Stale regenerated",
            prefix_snapshot=snap,
        ),
    )
    assert res["status"] == "stale_snapshot"
    assert res["card"] is None
    assert [t.turn_id for t in engine.repo.get_active_turns(sid)] == [1, 2, 3, 4, 5]
    assert manager.list_project_cards(scope) == []


# ---------------------------------------------------------------------------
# R04: Concurrent manual direct commit & prefix fold freeze strictly once
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r04_concurrent_manual_and_prefix_commit_freezes_once_without_orphans(m1_env):
    engine, manager, _, work, _, backend = m1_env
    scope = manager.init_project(work)
    sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "codex", "r04-sess"
    ).session_id
    for i in range(1, 5):
        engine.repo.append_turn(sid, f"work {i}", f"done {i}")
    turns = engine.repo.get_active_turns(sid)
    snap = capture_prefix_snapshot(engine.repo, sid, archive_turns=turns, manager=manager, scope=scope)

    # Race 1: Concurrent fold_branch (paused mid-LLM) vs commit_card_direct on same turns.
    backend.started = asyncio.Event()
    backend.release = asyncio.Event()
    decision = GateDecision(
        should_fold=True, is_close=True, topic_shift=False,
        complexity="low", trigger_source="manual_cmd", reason="manual fold",
    )
    view = engine
    view.ledger = manager.get_session_ledger(scope)
    fold_task = asyncio.create_task(fold_branch(view, manager, scope, sid, decision, turns))
    await asyncio.wait_for(backend.started.wait(), 5.0)

    manual_res = await commit_card_direct(
        engine,
        manager,
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="codex",
            topic="Manual winner",
            prefix_snapshot=snap,
        ),
    )
    backend.release.set()
    fold_card = await fold_task

    assert manual_res["status"] == "committed" and manual_res["card"].episode_id == "ep_001"
    assert fold_card is None
    cards = manager.list_project_cards(scope)
    assert len(cards) == 1 and cards[0].episode_id == "ep_001"
    ledger = manager.get_session_ledger(scope)
    assert sorted(p.name for p in ledger.cards_dir(sid).glob("*.json")) == ["ep_001.json"]
    assert sorted(p.name for p in ledger.archive_dir(sid).glob("ep_*_raw.jsonl")) == ["ep_001_raw.jsonl"]

    # Race 2: Two concurrent commit_card_direct calls with identical snapshot.
    for i in range(5, 8):
        engine.repo.append_turn(sid, f"phase2 {i}", f"ok {i}")
    snap2 = capture_prefix_snapshot(
        engine.repo, sid, archive_turns=engine.repo.get_active_turns(sid), manager=manager, scope=scope
    )
    r1, r2 = await asyncio.gather(
        commit_card_direct(engine, manager, dict(cwd=str(work), session_id=sid, source_harness="codex", topic="A", prefix_snapshot=snap2)),
        commit_card_direct(engine, manager, dict(cwd=str(work), session_id=sid, source_harness="codex", topic="B", prefix_snapshot=snap2)),
    )
    statuses = sorted([r1["status"], r2["status"]])
    assert statuses == ["committed", "stale_snapshot"]
    assert len(manager.list_project_cards(scope)) == 2


# ---------------------------------------------------------------------------
# R05: PreCompact target coverage tracking (partial / in_progress / raw_backup_only / complete)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r05_precompact_tracks_exact_target_coverage_across_all_statuses(m1_env):
    engine, manager, client, work, _, backend = m1_env
    scope = manager.init_project(work)

    # Another harness owns HEAD so PreCompact does not set _backup_heads[sid];
    # an in-flight prefix fold of T1-T5 finishes without folding T6-T8 -> partial!
    await commit_card_direct(engine, manager, dict(cwd=str(work), source_harness="antigravity", topic="ag-owner"))

    sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "codex", "r05-partial"
    ).session_id
    for i in range(1, 9):
        engine.repo.append_turn(sid, f"step {i}", f"reply {i}")
    all_turns = engine.repo.get_active_turns(sid)

    backend.started = asyncio.Event()
    backend.release = asyncio.Event()
    decision = GateDecision(
        should_fold=True, is_close=True, topic_shift=False,
        complexity="low", trigger_source="llm_gatekeeper", reason="prefix fold",
    )
    view = engine
    view.ledger = manager.get_session_ledger(scope)
    prefix_task = asyncio.create_task(fold_branch(view, manager, scope, sid, decision, all_turns[:5]))
    engine._rescue_tasks[sid] = prefix_task
    await asyncio.wait_for(backend.started.wait(), 5.0)

    # Case 1: in_progress (timeout expires before prefix_task finishes)
    engine.config.orchestration.pre_compact_timeout_seconds = 0.05
    res_in_prog = (
        await client.post(
            "/internal/hook/pre-compact",
            json=dict(cwd=str(work), harness="codex", external_session_id="r05-partial"),
        )
    ).raise_for_status().json()
    assert res_in_prog["rescue_status"] == "in_progress"
    assert res_in_prog["rescued"] is False
    assert res_in_prog["continuing_in_background"] is True
    assert res_in_prog["target_turn_ids"] == list(range(1, 9))
    assert res_in_prog["covered_turn_ids"] == []
    assert res_in_prog["uncovered_turn_ids"] == list(range(1, 9))

    # Case 2: partial (prefix_task finishes covering ONLY T1-T5, leaving T6-T8 uncovered!)
    engine.config.orchestration.pre_compact_timeout_seconds = 2.0
    async def _release_soon():
        await asyncio.sleep(0.03)
        backend.release.set()

    releaser = asyncio.create_task(_release_soon())
    res_partial = (
        await client.post(
            "/internal/hook/pre-compact",
            json=dict(cwd=str(work), harness="codex", external_session_id="r05-partial"),
        )
    ).raise_for_status().json()
    await releaser
    engine._rescue_tasks.pop(sid, None)
    assert res_partial["rescue_status"] == "partial"
    assert res_partial["rescued"] is False
    assert res_partial["backup_saved"] is True
    assert res_partial["continuing_in_background"] is False
    assert res_partial["target_turn_ids"] == list(range(1, 9))
    assert res_partial["covered_turn_ids"] == [1, 2, 3, 4, 5]
    assert res_partial["uncovered_turn_ids"] == [6, 7, 8]

    # Case 3: complete (subsequent PreCompact rescues remaining T6-T8; T9 arriving mid-rescue does NOT expand target_turn_ids)
    backend.started = asyncio.Event()
    backend.release = asyncio.Event()

    async def _append_t9_mid_rescue():
        await asyncio.wait_for(backend.started.wait(), 5.0)
        engine.repo.append_turn(sid, "new turn 9 after trigger", "reply 9")
        backend.release.set()

    mid_writer = asyncio.create_task(_append_t9_mid_rescue())
    res_complete = (
        await client.post(
            "/internal/hook/pre-compact",
            json=dict(cwd=str(work), harness="codex", external_session_id="r05-partial"),
        )
    ).raise_for_status().json()
    await mid_writer
    backend.started = None
    backend.release = None
    assert res_complete["rescue_status"] == "complete"
    assert res_complete["rescued"] is True
    assert res_complete["target_turn_ids"] == [6, 7, 8]
    assert res_complete["covered_turn_ids"] == [6, 7, 8]
    assert res_complete["uncovered_turn_ids"] == []
    # All 8 original turns are now archived; T9 remains safely active!
    assert engine.repo.get_turn_coverage(sid, list(range(1, 9))) == (list(range(1, 9)), [])
    assert [t.turn_id for t in engine.repo.get_active_turns(sid)] == [9]

    # Case 4: raw_backup_only (offline backend -> 0 covered, raw backup saved)
    sid_off = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "codex", "r05-offline"
    ).session_id
    for i in range(1, 4):
        engine.repo.append_turn(sid_off, f"off {i}", f"rep {i}")
    backend.offline = True
    res_raw = (
        await client.post(
            "/internal/hook/pre-compact",
            json=dict(cwd=str(work), harness="codex", external_session_id="r05-offline"),
        )
    ).raise_for_status().json()
    assert res_raw["rescue_status"] == "raw_backup_only"
    assert res_raw["rescued"] is False
    assert res_raw["backup_saved"] is True
    assert res_raw["continuing_in_background"] is False
    assert res_raw["target_turn_ids"] == [1, 2, 3]
    assert res_raw["covered_turn_ids"] == []
    assert res_raw["uncovered_turn_ids"] == [1, 2, 3]


# ---------------------------------------------------------------------------
# R09: Archive vs HEAD/owner/head_synced_up_to_episode decoupling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r09_decoupled_archive_preserves_newer_head_owner_and_sync_cursor(m1_env):
    engine, manager, _, work, _, _ = m1_env
    scope = manager.init_project(work)
    sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "r09-main"
    ).session_id

    # Baseline up-to-date commit advances HEAD & head_synced_up_to_episode -> ep_001
    engine.repo.append_turn(sid, "init", "init ok")
    r0 = await commit_card_direct(
        engine, manager,
        dict(cwd=str(work), session_id=sid, source_harness="antigravity", confirmed=["checkpoint"], topic="Init", state_snapshot="HEAD v1"),
    )
    assert r0["status"] == "committed" and r0["head_published"] is True
    assert r0["head_synced_up_to_episode"] == "ep_001"
    meta0 = manager.load_handoff_meta(scope)
    assert meta0.head_synced_up_to_episode == "ep_001"
    assert meta0.head_synced_session_id == sid

    # Subcase A: User edits HEAD manually after snapshot -> archive succeeds, HEAD/owner/cursor preserved!
    engine.repo.append_turn(sid, "plan A", "ok A")
    snap_a = capture_prefix_snapshot(
        engine.repo, sid, archive_turns=engine.repo.get_active_turns(sid), manager=manager, scope=scope
    )
    manager.save_branch_state(scope, head_text="User curated HEAD v2")
    r_a = await commit_card_direct(
        engine, manager,
        dict(
            cwd=str(work), session_id=sid, source_harness="antigravity",
            confirmed=["checkpoint"], topic="Plan A", state_snapshot="Stale HEAD A", prefix_snapshot=snap_a,
        ),
    )
    assert r_a["status"] == "committed" and r_a["card"].episode_id == "ep_002"
    assert r_a["head_published"] is False
    assert manager.load_branch_state(scope)[0] == "User curated HEAD v2"
    assert manager.load_handoff_meta(scope).head_synced_up_to_episode == "ep_001"

    # Subcase B: Active buffer gets T4 (new decision B) after snapshot of T3 -> archive only, HEAD untouched!
    engine.repo.append_turn(sid, "choose A", "using A")
    snap_b = capture_prefix_snapshot(
        engine.repo, sid, archive_turns=engine.repo.get_active_turns(sid), manager=manager, scope=scope
    )
    engine.repo.append_turn(sid, "switch to B", "switching to B now")
    r_b = await commit_card_direct(
        engine, manager,
        dict(
            cwd=str(work), session_id=sid, source_harness="antigravity",
            confirmed=["checkpoint"], topic="Old A", state_snapshot="Stale choose A", prefix_snapshot=snap_b,
        ),
    )
    assert r_b["status"] == "committed" and r_b["card"].episode_id == "ep_003"
    assert r_b["head_published"] is False
    assert r_b["has_newer_unarchived_turns"] is True
    assert manager.load_branch_state(scope)[0] == "User curated HEAD v2"
    assert manager.load_handoff_meta(scope).head_synced_up_to_episode == "ep_001"

    # Subcase C: Explicit allow_head_publish=False (Worker archive-only mode) -> cursor stays ep_001!
    r_c = await commit_card_direct(
        engine, manager,
        dict(
            cwd=str(work), session_id=sid, source_harness="antigravity",
            confirmed=["checkpoint"], topic="Worker Archive Only", state_snapshot="Must not publish",
            allow_head_publish=False,
        ),
    )
    assert r_c["status"] == "committed" and r_c["card"].episode_id == "ep_004"
    assert r_c["head_published"] is False
    assert manager.load_branch_state(scope)[0] == "User curated HEAD v2"
    assert manager.load_handoff_meta(scope).head_synced_up_to_episode == "ep_001"


# ---------------------------------------------------------------------------
# R10: Safe task merge (never reopen done, never recreate deleted/rephrased, hard replace lock)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r10_task_merge_never_reopens_done_or_recreates_deleted_and_locks_replace(m1_env):
    engine, manager, _, work, _, _ = m1_env
    scope = manager.init_project(work)
    sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "r10-sess"
    ).session_id
    engine.repo.append_turn(sid, "review tasks", "ok")

    # Initial branch tasks before snapshot
    manager.save_branch_state(
        scope,
        head_text="Working",
        tasks=[
            PendingTask(id="t_done", text="Verify OAuth token refresh", priority="P0", status="open"),
            PendingTask(id="t_del_en", text="Fix login redirect bug", priority="P1", status="open"),
            PendingTask(id="t_del_zh", text="修复支付回调超时", priority="P1", status="open"),
            PendingTask(id="t_keep", text="Keep existing open task", priority="P2", status="open"),
        ],
    )
    snap = capture_prefix_snapshot(
        engine.repo, sid, archive_turns=engine.repo.get_active_turns(sid), manager=manager, scope=scope
    )

    # Another window marks t_done as done and deletes t_del_en & t_del_zh
    manager.save_branch_state(
        scope,
        tasks=[
            PendingTask(id="t_done", text="Verify OAuth token refresh", priority="P0", status="done"),
            PendingTask(id="t_keep", text="Keep existing open task", priority="P2", status="open"),
        ],
    )

    # Old snapshot submits stale + rephrased tasks + 1 genuinely new task
    res = await commit_card_direct(
        engine,
        manager,
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            confirmed=["checkpoint"], topic="Stale task batch",
            prefix_snapshot=snap,
            pending_tasks=[
                "Verify OAuth token refresh",        # exact done -> must NOT reopen
                "Verify OAuth token refresh flow",   # rephrased done -> must NOT duplicate
                "Fix login redirect bug",            # exact deleted -> must NOT recreate
                "Fix the login redirect issue",      # rephrased deleted (EN) -> must NOT recreate
                "处理支付回调超时问题",                # rephrased deleted (ZH) -> must NOT recreate
                "Add prometheus metrics endpoint",   # genuinely new -> MUST be added
            ],
        ),
    )
    assert res["status"] == "committed"
    _, tasks = manager.load_branch_state(scope)
    by_text = {t.text: t for t in tasks}
    assert by_text["Verify OAuth token refresh"].status == "done"
    assert "Verify OAuth token refresh flow" not in by_text
    assert "Fix login redirect bug" not in by_text
    assert "Fix the login redirect issue" not in by_text
    assert "处理支付回调超时问题" not in by_text
    assert "Keep existing open task" in by_text and by_text["Keep existing open task"].status == "open"
    assert "Add prometheus metrics endpoint" in by_text and by_text["Add prometheus metrics endpoint"].status == "open"

    # Hard lock: allow_replace_tasks=False forbids whole-table replacement even when replace_tasks=True
    engine.repo.append_turn(sid, "worker commit", "done")
    res_locked = await commit_card_direct(
        engine,
        manager,
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            confirmed=["checkpoint"], topic="Worker locked replace",
            pending_tasks=[],
            replace_tasks=True,
            allow_replace_tasks=False,
        ),
    )
    assert res_locked["status"] == "committed"
    _, tasks_after = manager.load_branch_state(scope)
    assert {t.text for t in tasks_after} == {
        "Verify OAuth token refresh",
        "Keep existing open task",
        "Add prometheus metrics endpoint",
    }

    # Direct unit test on merge_tasks_r10_safe with allow_replace_tasks=False and non-empty replacement
    merged = merge_tasks_r10_safe(
        baseline_tasks=tasks_after,
        current_tasks=tasks_after,
        incoming=["Brand new item"],
        replace_requested=True,
        allow_replace_tasks=False,
    )
    assert {t.text for t in merged} == {t.text for t in tasks_after} | {"Brand new item"}


# ---------------------------------------------------------------------------
# R17: select_safe_prefix & is_turn_closed across harnesses, parallel/out-of-order,
#      event ID vs call_id, failure/cancel, no-ID degradation, non-tail breaks, cross-incremental
# ---------------------------------------------------------------------------


def test_r17_select_safe_prefix_and_is_turn_closed_all_harnesses(tmp_path: Path):
    # 1. Codex: event own `id` != correlation `call_id` (both function_call & custom_tool_call)
    codex_log = tmp_path / "codex.jsonl"
    codex_log.write_bytes(_jsonl(
        {"type": "event_msg", "payload": {"type": "user_message", "message": "run tools"}},
        {"type": "response_item", "payload": {"type": "function_call", "id": "fc_evt_1", "call_id": "call_A", "name": "shell", "arguments": "{}"}},
        {"type": "response_item", "payload": {"type": "custom_tool_call", "id": "ctc_evt_2", "call_id": "call_B", "name": "apply_patch", "input": "{}"}},
        # Out-of-order returns with distinct event `id`s
        {"type": "response_item", "payload": {"type": "custom_tool_call_output", "id": "ctco_evt_9", "call_id": "call_B", "output": "patched"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "id": "fco_evt_8", "call_id": "call_A", "output": "Error: exit 1 (cancelled)"}},
        {"type": "event_msg", "payload": {"type": "agent_message", "message": "Handled cancelled shell and patch."}},
    ))
    codex_turns = CodexAdapter().parse_incremental_turns(codex_log, session_id="s1").turns
    assert len(codex_turns) == 1
    assert is_turn_closed(codex_turns[0], harness="codex") is True

    # Mismatched call_id even when event `id` collides -> MUST be UNCLOSED
    t_codex_mismatch = Turn(
        session_id="s1", turn_id=2, user_content="u", assistant_content="interim",
        raw_messages=[
            {"role": "assistant", "tool_calls": [{"id": "fc_1", "function": {"name": "shell"}}],
             "original": {"type": "function_call", "id": "fc_1", "call_id": "call_real"}},
            {"role": "tool", "tool_call_id": "fc_1",
             "original": {"type": "function_call_output", "id": "fc_1", "call_id": "call_wrong"}, "content": "wrong"},
        ],
    )
    assert is_turn_closed(t_codex_mismatch, harness="codex") is False

    # 2. Claude: parallel out-of-order, error/cancel result, ignoring tool_result.id vs tool_use_id
    claude_log = tmp_path / "claude.jsonl"
    claude_log.write_bytes(_jsonl(
        {"type": "user", "message": {"content": "check two files"}},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "a.py"}},
            {"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {"cmd": "pytest"}},
        ]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "id": "evt_r2", "tool_use_id": "toolu_2", "is_error": True, "content": "cancelled by user"},
            {"type": "tool_result", "id": "evt_r1", "tool_use_id": "toolu_1", "content": "file body"},
        ]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Read a.py; pytest was cancelled."}]}},
    ))
    claude_turns = ClaudeCodeAdapter().parse_incremental_turns(claude_log, session_id="s2").turns
    assert len(claude_turns) == 1
    assert is_turn_closed(claude_turns[0], harness="claude_code") is True

    # Claude partial parallel (1 of 2 pending) -> UNCLOSED even if pre-tool text present
    t_claude_partial = Turn(
        session_id="s2", turn_id=2, user_content="u", assistant_content="Checking...",
        raw_messages=[
            {"role": "assistant", "content": "Checking..."},
            {"role": "assistant", "tool_calls": [{"id": "toolu_1", "function": {"name": "Read"}}],
             "original": {"type": "tool_use", "id": "toolu_1", "name": "Read"}},
            {"role": "assistant", "tool_calls": [{"id": "toolu_2", "function": {"name": "Bash"}}],
             "original": {"type": "tool_use", "id": "toolu_2", "name": "Bash"}},
            {"role": "tool", "tool_call_id": "toolu_2",
             "original": {"type": "tool_result", "tool_use_id": "toolu_2", "content": "ok"}, "content": "ok"},
        ],
    )
    assert is_turn_closed(t_claude_partial, harness="claude_code") is False

    # Tool error without assistant closing text -> UNCLOSED (fails condition 1)
    t_err_no_reply = Turn(
        session_id="s2", turn_id=3, user_content="u", assistant_content="",
        raw_messages=[
            {"role": "assistant", "tool_calls": [{"id": "toolu_3", "function": {"name": "Bash"}}],
             "original": {"type": "tool_use", "id": "toolu_3", "name": "Bash"}},
            {"role": "tool", "tool_call_id": "toolu_3",
             "original": {"type": "tool_result", "tool_use_id": "toolu_3", "is_error": True, "content": "failed"}, "content": "failed"},
        ],
    )
    assert is_turn_closed(t_err_no_reply, harness="claude_code") is False

    # 3. Antigravity: no-ID degradation (unpaired -> UNCLOSED; paired GENERIC -> CLOSED; closing prose -> CLOSED)
    ag_unclosed = tmp_path / "ag_unclosed.jsonl"
    ag_unclosed.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "inspect"},
        {"type": "PLANNER_RESPONSE", "response": "Let me read it", "tool_calls": [{"name": "read_file", "args": {"p": "x"}}]},
    ))
    t_ag_open, = AntigravityAdapter().parse_incremental_turns(ag_unclosed, session_id="s3").turns
    assert is_turn_closed(t_ag_open, harness="antigravity") is False

    ag_paired = tmp_path / "ag_paired.jsonl"
    ag_paired.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "inspect"},
        {"type": "PLANNER_RESPONSE", "response": "Done reading", "tool_calls": [{"name": "read_file", "args": {"p": "x"}}]},
        {"type": "GENERIC", "content": "contents", "exit_code": 0},
    ))
    t_ag_paired, = AntigravityAdapter().parse_incremental_turns(ag_paired, session_id="s3").turns
    assert is_turn_closed(t_ag_paired, harness="antigravity") is True

    ag_closing_prose = tmp_path / "ag_closing.jsonl"
    ag_closing_prose.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "inspect"},
        {"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "internal_ui_step", "args": {}}]},
        {"type": "PLANNER_RESPONSE", "response": "Finished everything cleanly."},
    ))
    t_ag_prose, = AntigravityAdapter().parse_incremental_turns(ag_closing_prose, session_id="s3").turns
    assert is_turn_closed(t_ag_prose, harness="antigravity") is True

    # 4. Non-tail broken chain: T1 closed, T2 broken tool chain, T3 closed -> select_safe_prefix returns ONLY [T1]
    t1 = Turn(session_id="s4", turn_id=1, user_content="q1", assistant_content="a1")
    t2_broken = t_claude_partial.model_copy(update={"session_id": "s4", "turn_id": 2})
    t3 = Turn(session_id="s4", turn_id=3, user_content="q3", assistant_content="a3")
    safe = select_safe_prefix([t1, t2_broken, t3], harness="claude_code")
    assert [t.turn_id for t in safe] == [1]

    # 5. action_correlation_id sanity
    assert action_correlation_id({"type": "function_call", "id": "fc_1", "call_id": "c_1"}, is_result=False) == "c_1"
    assert action_correlation_id({"type": "tool_result", "id": "evt_1", "tool_use_id": "u_1"}, is_result=True) == "u_1"


@pytest.mark.asyncio
async def test_r17_cross_incremental_tool_completion_and_precompact_recovery(m1_env, tmp_path: Path):
    engine, manager, client, work, _, _ = m1_env
    manager.init_project(work)
    log = tmp_path / "ag_inc.jsonl"
    # Increment 1: T1 closed, T2 mid-tool-call (unclosed)
    log.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "first task"},
        {"type": "PLANNER_RESPONSE", "response": "first done"},
        {"type": "USER_INPUT", "content": "second task"},
        {"type": "PLANNER_RESPONSE", "tool_calls": [{"id": "ag_c2", "name": "run_command", "args": {"cmd": "pytest"}}]},
    ))
    req = dict(cwd=str(work), harness="antigravity", external_session_id="r17-inc", transcript_path=str(log))
    assert (await client.post("/internal/hook/stop", json=req)).status_code == 202
    await engine.wait_for_background_tasks()

    scope = manager.resolve_scope(work)
    sid = engine.repo.harness_session_id(scope.project_id, scope.git_branch, "antigravity", "r17-inc")
    active = engine.repo.get_active_turns(sid)
    assert len(active) == 2
    assert [t.turn_id for t in select_safe_prefix(active, harness="antigravity")] == [1]

    # Increment 2: matching GENERIC tool result + closing prose arrives -> merges into T2 and closes it!
    with log.open("ab") as f:
        f.write(_jsonl(
            {"type": "GENERIC", "tool_call_id": "ag_c2", "content": "546 passed", "exit_code": 0},
            {"type": "PLANNER_RESPONSE", "response": "All tests passed!"},
        ))
    assert (await client.post("/internal/hook/stop", json=req)).status_code == 202
    await engine.wait_for_background_tasks()

    active2 = engine.repo.get_active_turns(sid)
    assert len(active2) == 2
    assert [t.turn_id for t in select_safe_prefix(active2, harness="antigravity")] == [1, 2]
    assert "All tests passed!" in active2[1].assistant_content

    # Degradation / emergency recovery: PreCompact still rescues even an unclosed tool turn without deadlocking!
    # Meanwhile enforce_safe_prefix=True rejects committing an unclosed tool turn.
    log2 = tmp_path / "ag_stuck.jsonl"
    log2.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "stuck tool"},
        {"type": "PLANNER_RESPONSE", "tool_calls": [{"id": "stuck_1", "name": "run_command", "args": {}}]},
    ))
    stuck_sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "r17-enforce-check"
    ).session_id
    engine.repo.append_turn(
        stuck_sid, "stuck tool", "",
        raw_messages=[
            {"role": "assistant", "tool_calls": [{"id": "stuck_1", "function": {"name": "run_command"}}],
             "original": {"type": "tool_use", "id": "stuck_1", "name": "run_command"}},
        ],
    )
    refused = await commit_card_direct(
        engine, manager,
        dict(
            cwd=str(work),
            session_id=stuck_sid,
            source_harness="antigravity",
            topic="Should reject unclosed",
            enforce_safe_prefix=True,
        ),
    )
    assert refused["status"] == "stale_snapshot" and refused["reason"] == "unsafe_unclosed_prefix"
    assert refused["card"] is None

    res = (
        await client.post(
            "/internal/hook/pre-compact",
            json=dict(cwd=str(work), harness="antigravity", external_session_id="r17-stuck", transcript_path=str(log2)),
        )
    ).raise_for_status().json()
    assert res["rescue_status"] == "complete" and res["rescued"] is True


# ---------------------------------------------------------------------------
# R18a: Late continuation after fold (active empty) -> isolated, immutable card, nudge & rhythm immune
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r18a_late_continuation_after_empty_active_buffer_and_count_immunity(m1_env, tmp_path: Path, monkeypatch):
    engine, manager, client, work, _, _ = m1_env
    scope = manager.init_project(work)
    manager.add_pinned_rule(scope, "keep immutable cards")
    engine.config.orchestration.rhythm_enabled = True
    engine._auto_backend = True
    engine._custom_backend = False
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend", Mock(side_effect=ValueError("no agy")))

    log = tmp_path / "r18a.jsonl"
    log.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "task 1"},
        {"type": "PLANNER_RESPONSE", "response": "done 1"},
    ))
    req = dict(cwd=str(work), harness="antigravity", external_session_id="r18a-sess", transcript_path=str(log))
    # First pre-invocation injects initial handoff & ingests T1
    init_resp = (await client.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()
    sid = init_resp["session_id"]

    # Freeze ep_001 -> active buffer now empty
    c1 = await commit_card_direct(
        engine, manager,
        dict(cwd=str(work), session_id=sid, source_harness="antigravity", topic="Episode 1"),
    )
    assert c1["card"].episode_id == "ep_001"
    ledger = manager.get_session_ledger(scope)
    ep1_json_before = ledger.card_json_path(sid, "ep_001").read_bytes()
    ep1_md_before = ledger.card_md_path(sid, "ep_001").read_bytes()
    assert engine.repo.get_active_turns(sid) == []

    # Late continuation arrives with no user_content after fold cleared active buffer
    with log.open("ab") as f:
        f.write(_jsonl(
            {"type": "SYSTEM_MESSAGE", "content": "Background job completed"},
            {"type": "PLANNER_RESPONSE", "response": "Late summary from T1 job"},
        ))
    assert (await client.post("/internal/hook/stop", json=req)).status_code == 202
    await engine.wait_for_background_tasks()

    # ep_001 MUST remain byte-for-byte immutable
    assert ledger.card_json_path(sid, "ep_001").read_bytes() == ep1_json_before
    assert ledger.card_md_path(sid, "ep_001").read_bytes() == ep1_md_before

    active = engine.repo.get_active_turns(sid)
    assert len(active) == 1
    assert active[0].source_kind == "late_continuation"
    assert active[0].continued_from_episode == "ep_001"
    assert active[0].user_content == ""

    # Turn-count & nudge immunity: lock rhythm low + add 1 real user turn + 2 more late continuations
    # Total active rows = 4, but real user turns = 1 (< 2 floor!) -> NO nudge and overview reports active_turns=1!
    engine.rhythm_estimator.lock("engineering", t_hat=4.0, k_hat=3000.0)
    engine.repo.append_turn(sid, "only one real turn", "ok", prose_token_estimate=5000)
    engine.repo.append_turn(sid, "", "late extra 1", prose_token_estimate=2000, source_kind="late_continuation", continued_from_episode="ep_001")
    engine.repo.append_turn(sid, "", "late extra 2", prose_token_estimate=2000, source_kind="late_continuation", continued_from_episode="ep_001")

    stats = [r for r in engine.repo.branch_session_stats(scope.project_id, scope.git_branch) if r["session_id"] == sid][0]
    assert stats["active_turns"] == 1
    ov = overview(engine, manager, scope)
    assert ov["branch_context"]["current_active_turns"] == 1

    # PreInvocation must NOT trigger [MEMCARD FOLD REQUIRED] on 1 real turn + 3 late continuations
    nudge_resp = (await client.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()
    assert "[MEMCARD FOLD REQUIRED]" not in nudge_resp.get("inject_text", "")

    # One normal turn plus three late continuations is a single milestone, excluded from calibration.
    engine.rhythm_estimator.unlock("engineering")
    engine.rhythm_estimator.reset("engineering")
    await commit_card_direct(
        engine, manager,
        dict(cwd=str(work), session_id=sid, source_harness="antigravity", topic="Episode 2"),
    )
    with engine.repo._connect() as conn:
        obs = conn.execute(
            "SELECT turns_count FROM rhythm_observations WHERE session_id=? ORDER BY id DESC LIMIT 1",
            (sid,),
        ).fetchone()
    assert obs is None
    event = engine.repo.list_audit_events(sid, event_type="native_commit", limit=1)[0]["payload"]
    assert event["episode_id"] == "ep_002" and event["trigger_kind"] == "single_turn_milestone"
    assert not event["synthetic"] and len(event["archived_turn_ids"]) == 4


# ---------------------------------------------------------------------------
# R18b / R23: T5 folded & T6 started, T5 late background result MUST NOT merge into T6
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r18b_r23_late_result_from_t5_never_merges_into_t6(m1_env, tmp_path: Path):
    engine, manager, client, work, _, _ = m1_env
    scope = manager.init_project(work)

    # Case A: Explicit tool_call_id matching folded T5 in ep_001 while T6 has its own active turn
    log_a = tmp_path / "r23_id.jsonl"
    log_a.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "start slow job in T5"},
        {"type": "PLANNER_RESPONSE", "response": "Started job", "tool_calls": [{"id": "call_t5", "name": "bg_job", "args": {}}]},
    ))
    req_a = dict(cwd=str(work), harness="antigravity", external_session_id="r23-id", transcript_path=str(log_a))
    assert (await client.post("/internal/hook/stop", json=req_a)).status_code == 202
    await engine.wait_for_background_tasks()
    sid_a = engine.repo.harness_session_id(scope.project_id, scope.git_branch, "antigravity", "r23-id")

    await commit_card_direct(
        engine, manager,
        dict(cwd=str(work), session_id=sid_a, source_harness="antigravity", topic="T5 Episode"),
    )
    # T6 starts with its own pending tool call
    with log_a.open("ab") as f:
        f.write(_jsonl(
            {"type": "USER_INPUT", "content": "T6 new user prompt"},
            {"type": "PLANNER_RESPONSE", "response": "Working on T6", "tool_calls": [{"id": "call_t6", "name": "read", "args": {}}]},
        ))
    assert (await client.post("/internal/hook/stop", json=req_a)).status_code == 202
    await engine.wait_for_background_tasks()

    # T5's late background tool output arrives!
    with log_a.open("ab") as f:
        f.write(_jsonl(
            {"type": "GENERIC", "tool_call_id": "call_t5", "content": "T5 background result payload", "exit_code": 0},
            {"type": "PLANNER_RESPONSE", "response": "T5 job finished late"},
        ))
    assert (await client.post("/internal/hook/stop", json=req_a)).status_code == 202
    await engine.wait_for_background_tasks()

    turns_a = engine.repo.get_active_turns(sid_a)
    assert len(turns_a) == 2
    t6_row, late_row = turns_a
    assert t6_row.source_kind == "normal" and t6_row.user_content == "T6 new user prompt"
    assert "T5 job finished late" not in t6_row.assistant_content
    assert late_row.source_kind == "late_continuation"
    assert late_row.continued_from_episode == "ep_001"
    assert "T5 job finished late" in late_row.assistant_content

    # Case B: Anonymous late continuation (no tool_call_id) after T6 already closed and ep_001 exists
    log_b = tmp_path / "r18b_anon.jsonl"
    log_b.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "T5 task"},
        {"type": "PLANNER_RESPONSE", "response": "T5 initial reply"},
    ))
    req_b = dict(cwd=str(work), harness="antigravity", external_session_id="r18b-anon", transcript_path=str(log_b))
    assert (await client.post("/internal/hook/stop", json=req_b)).status_code == 202
    await engine.wait_for_background_tasks()
    sid_b = engine.repo.harness_session_id(scope.project_id, scope.git_branch, "antigravity", "r18b-anon")
    await commit_card_direct(
        engine, manager,
        dict(cwd=str(work), session_id=sid_b, source_harness="antigravity", topic="T5 Folded"),
    )

    with log_b.open("ab") as f:
        f.write(_jsonl(
            {"type": "USER_INPUT", "content": "T6 completely new question"},
            {"type": "PLANNER_RESPONSE", "response": "T6 answer"},
        ))
    assert (await client.post("/internal/hook/stop", json=req_b)).status_code == 202
    await engine.wait_for_background_tasks()

    with log_b.open("ab") as f:
        f.write(_jsonl(
            {"type": "SYSTEM_MESSAGE", "content": "Background notification"},
            {"type": "PLANNER_RESPONSE", "response": "Delayed output without user input"},
        ))
    assert (await client.post("/internal/hook/stop", json=req_b)).status_code == 202
    await engine.wait_for_background_tasks()

    turns_b = engine.repo.get_active_turns(sid_b)
    assert len(turns_b) == 2
    assert turns_b[0].source_kind == "normal" and turns_b[0].assistant_content == "T6 answer"
    assert turns_b[1].source_kind == "late_continuation"
    assert turns_b[1].continued_from_episode is None
    assert "Delayed output without user input" in turns_b[1].assistant_content


# ---------------------------------------------------------------------------
# R24: T1-T5 unchanged, decision-dependency turn T6 regenerated -> stale_snapshot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r24_dependency_turn_t6_regenerated_invalidates_t1_t5_commit(m1_env):
    engine, manager, _, work, _, _ = m1_env
    scope = manager.init_project(work)
    sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "r24-sess"
    ).session_id
    for i in range(1, 6):
        engine.repo.append_turn(sid, f"draft A step {i}", f"built A step {i}")
    engine.repo.append_turn(sid, "Scrap A, switch to B!", "Understood, discarding A.")

    active = engine.repo.get_active_turns(sid)
    # Archive scope is T1-T5, while dependency scope includes invalidation cue turn T6!
    snap = capture_prefix_snapshot(
        engine.repo,
        sid,
        archive_turns=active[:5],
        dependency_turns=active[:6],
        manager=manager,
        scope=scope,
    )
    assert snap.archive_turn_ids == (1, 2, 3, 4, 5)
    assert snap.dependency_turn_ids == (1, 2, 3, 4, 5, 6)

    # User edits/regenerates T6 to KEEP A instead of scrapping it (T1-T5 untouched!).
    assert engine.repo.rollback_active_turns(sid, 5) == [6]
    t6_new = engine.repo.append_turn(sid, "Actually keep A and optimize it", "Keeping A.")
    assert t6_new.turn_id == 6

    res = await commit_card_direct(
        engine,
        manager,
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            topic="Draft A",
            rejected=["Scrap A"],
            prefix_snapshot=snap,
        ),
    )
    assert res["status"] == "stale_snapshot"
    assert res["reason"] == "dependency_digest_mismatch"
    assert res["card"] is None
    assert manager.list_project_cards(scope) == []
    assert [t.turn_id for t in engine.repo.get_active_turns(sid)] == [1, 2, 3, 4, 5, 6]


# ---------------------------------------------------------------------------
# M1-Worker: Persistent sessions.is_internal_worker across restarts & hook short-circuit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m1_worker_persistent_isolation_across_restart_and_hook_short_circuit(m1_env, tmp_path: Path):
    engine, manager, client, work, _, _ = m1_env
    scope = manager.init_project(work)
    manager.add_pinned_rule(scope, "strict canon rule")

    # Create a normal session and an internal worker session on the same branch
    main_sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "main-conv"
    ).session_id
    engine.repo.append_turn(main_sid, "real work", "real reply", prose_token_estimate=100)

    worker_log = tmp_path / "worker.jsonl"
    worker_log.write_bytes(_jsonl(
        {"type": "USER_INPUT", "content": "Never use eval() anywhere"},
        {"type": "PLANNER_RESPONSE", "response": "Worker output"},
    ))
    worker_sid = engine.repo.find_or_create_harness_session(
        scope.project_id, scope.git_branch, "antigravity", "worker-conv", transcript_path=str(worker_log)
    ).session_id
    engine.repo.update_session_host_tokens(worker_sid, total_tokens=999_999, context_tokens=200_000)
    engine.repo.mark_session_internal_worker(worker_sid)

    # Verify persistence across a brand-new SQLiteRepository connection (simulated daemon restart)
    reopened = SQLiteRepository(engine.repo.db_path)
    try:
        assert reopened.is_session_internal_worker(worker_sid) is True
        assert reopened.get_session(worker_sid).is_internal_worker is True
        assert worker_sid not in {s.session_id for s in reopened.list_sessions()}
        assert worker_sid in {s.session_id for s in reopened.list_sessions(include_internal_workers=True)}
        assert worker_sid not in {r["session_id"] for r in reopened.branch_session_stats(scope.project_id, scope.git_branch)}
        assert worker_sid not in {r["session_id"] for r in reopened.recent_active_turns(scope.project_id, scope.git_branch)}
    finally:
        reopened.close()

    # Excluded from overview() sessions, meter, and quota main_session_tokens
    ov = overview(engine, manager, scope)
    assert [s["session_id"] for s in ov["branch_context"]["active_sessions"]] == [main_sid]
    assert ov["branch_context"]["total_main_tokens"] < 999_999
    assert ov["quota"].main_session_tokens < 999_999

    # Delayed Stop, PreInvocation, SessionStart, PreCompact MUST all short-circuit safely (0 ingest, 0 inject, 0 nudge)
    worker_req = dict(
        cwd=str(work),
        harness="antigravity",
        external_session_id="worker-conv",
        transcript_path=str(worker_log),
    )
    r_stop = (await client.post("/internal/hook/stop", json=worker_req)).raise_for_status().json()
    await engine.wait_for_background_tasks()
    assert r_stop["accepted"] is True
    assert engine.repo.get_active_turns(worker_sid) == []

    r_start = (await client.post("/internal/hook/session-start", json=worker_req)).raise_for_status().json()
    assert r_start["inject_text"] == "" and r_start.get("internal_worker") is True

    r_preinv = (await client.post("/internal/hook/pre-invocation", json=worker_req)).raise_for_status().json()
    assert r_preinv["inject_text"] == "" and r_preinv.get("internal_worker") is True

    r_precompact = (await client.post("/internal/hook/pre-compact", json=worker_req)).raise_for_status().json()
    assert r_precompact["backup_saved"] is False and r_precompact["rescue_status"] == "complete"
    assert r_precompact.get("internal_worker") is True
    assert engine.repo.get_active_turns(worker_sid) == []
    assert engine.repo.load_antigravity_hook_state(worker_sid) is None

    # Direct commit targeting internal worker must be rejected
    with pytest.raises(ValueError, match="Internal worker"):
        await commit_card_direct(
            engine, manager,
            dict(cwd=str(work), session_id=worker_sid, source_harness="antigravity", topic="forbidden"),
        )


# ---------------------------------------------------------------------------
# M1-Offline: commit_native_card offline fallback shares exact commit_folded_prefix logic
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m1_offline_commit_native_card_fallback_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "offline_home"
    work = tmp_path / "offline_work"
    work.mkdir()
    monkeypatch.setenv("MEMCARD_HOME", str(home))
    monkeypatch.delenv("MEMCARD_TASK_TRACK", raising=False)

    # Seed state via local engine, then close it (no running daemon)
    cfg = build_memcard_default_config(memcard_home=home)
    engine = EpisodicEngine(cfg)
    try:
        manager = ScopeManager(engine.repo, memcard_home=home)
        scope = manager.init_project(work)
        sid = engine.repo.find_or_create_harness_session(
            scope.project_id, scope.git_branch, "antigravity", "offline-sess"
        ).session_id
        for i in range(1, 4):
            engine.repo.append_turn(sid, f"u{i}", f"a{i}")
        manager.save_branch_state(
            scope,
            head_text="Initial HEAD",
            tasks=[
                PendingTask(id="done1", text="Already finished", priority="P0", status="done"),
                PendingTask(id="open1", text="Still open", priority="P1", status="open"),
            ],
        )
        snap = capture_prefix_snapshot(
            engine.repo, sid, archive_turns=engine.repo.get_active_turns(sid), manager=manager, scope=scope
        )
        # Add T4 after snapshot -> offline prefix commit must preserve T4 & NOT overwrite HEAD
        engine.repo.append_turn(sid, "u4 newer", "a4 newer")
    finally:
        await engine.aclose()

    # Offline fallback (daemon_url=None, no daemon.json) with serialized PrefixSnapshot
    res = await commit_native_card(
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            topic="Offline Prefix",
            state_snapshot="Stale Offline HEAD",
            pending_tasks=["Already finished"],
            replace_tasks=True,
            allow_replace_tasks=False,
            prefix_snapshot=snap,
        ),
        daemon_url=None,
        memcard_home=str(home),
    )
    assert res["status"] == "committed"
    assert res["card"]["episode_id"] == "ep_001"
    assert res["card"]["turn_range"] == [1, 3]
    assert res["head_published"] is False
    assert res["has_newer_unarchived_turns"] is True

    # Verify offline stale_snapshot rejection on mutated turn T4
    engine2 = EpisodicEngine(build_memcard_default_config(memcard_home=home))
    try:
        manager2 = ScopeManager(engine2.repo, memcard_home=home)
        scope2 = manager2.resolve_scope(work)
        assert [t.turn_id for t in engine2.repo.get_active_turns(sid)] == [4]
        assert engine2.repo.get_session(sid).active_start_turn == 4
        head_now, tasks_now = manager2.load_branch_state(scope2)
        assert head_now == "Initial HEAD"
        assert {t.text: t.status for t in tasks_now} == {"Already finished": "done", "Still open": "open"}
        snap_t4 = capture_prefix_snapshot(
            engine2.repo, sid, archive_turns=engine2.repo.get_active_turns(sid), manager=manager2, scope=scope2
        )
        engine2.repo.extend_active_turn(sid, 4, "mutated before offline commit")
    finally:
        await engine2.aclose()

    res_stale = await commit_native_card(
        dict(
            cwd=str(work),
            session_id=sid,
            source_harness="antigravity",
            topic="Stale T4",
            prefix_snapshot=snap_t4,
        ),
        daemon_url=None,
        memcard_home=str(home),
    )
    assert res_stale["status"] == "stale_snapshot"
    assert res_stale["card"] is None


# ---------------------------------------------------------------------------
# Idempotent Legacy Migration & 6 Locked Compatibility Gates Verification
# ---------------------------------------------------------------------------


def test_m1_legacy_db_idempotent_migration(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    # Create a v0.3.3-like DB without M1 columns
    repo = SQLiteRepository(db_path)
    repo.close()
    conn = sqlite3.connect(str(db_path))
    try:
        for table, col in (
            ("sessions", "is_internal_worker"),
            ("turns", "source_kind"),
            ("turns", "continued_from_episode"),
            ("branch_handoffs", "head_synced_up_to_episode"),
            ("branch_handoffs", "head_synced_session_id"),
        ):
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
            if col in cols:
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {col}")
        conn.commit()
    finally:
        conn.close()

    # Opening SQLiteRepository twice must idempotently restore all M1 columns
    r1 = SQLiteRepository(db_path)
    r1.close()
    r2 = SQLiteRepository(db_path)
    try:
        with r2._connect() as c:
            assert "is_internal_worker" in {r[1] for r in c.execute("PRAGMA table_info(sessions)")}
            t_cols = {r[1] for r in c.execute("PRAGMA table_info(turns)")}
            assert {"source_kind", "continued_from_episode"} <= t_cols
            bh_cols = {r[1] for r in c.execute("PRAGMA table_info(branch_handoffs)")}
            assert {"head_synced_up_to_episode", "head_synced_session_id"} <= bh_cols
    finally:
        r2.close()


@pytest.mark.asyncio
async def test_m1_locked_compatibility_gates_and_build_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from typer.testing import CliRunner
    from episodic_ctx.cli_memcard import app as cli_app
    from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH

    # Gate 1: MCP 8 tools default / 11 tools with --app
    s8 = create_mcp_server(enable_mcp_app=False)
    s11 = create_mcp_server(enable_mcp_app=True)
    t8 = tuple(t.name for t in await s8.list_tools())
    t11 = tuple(t.name for t in await s11.list_tools())
    assert t8 == MCP_TOOL_NAMES and len(t8) == 8
    assert len(t11) == 11 and set(t11) == set(MCP_TOOL_NAMES) | set(MCP_APP_TOOL_NAMES)

    # Gate 2: doctor --json strictly 6 keys in checks
    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path / "doc_home"))
    doc_res = await asyncio.to_thread(CliRunner().invoke, cli_app, ["doctor", "--json", "--cwd", str(tmp_path)])
    assert doc_res.exit_code == 0
    doc_json = json.loads(doc_res.stdout)
    assert len(doc_json["checks"]) == 6

    # Gate 3: panel.html zero banned patterns & single setInterval
    panel_html = UI_PANEL_PATH.read_text(encoding="utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in panel_html
    assert panel_html.count("setInterval(") == 1

    # Gate 4: hook_entry.py top-level strictly stdlib (__future__, os, sys)
    src_root = Path(__file__).resolve().parents[1] / "src" / "episodic_ctx"
    hook_tree = ast.parse((src_root / "hook_entry.py").read_text(encoding="utf-8"))
    top_imports = set()
    for node in hook_tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module)
    assert top_imports <= {"__future__", "os", "sys"}

    # Gate 5: Zero `await` inside any `fold_transaction()` or `.transaction()` block across src/episodic_ctx
    violations: list[str] = []
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                is_tx = any(
                    isinstance(item.context_expr, ast.Call)
                    and ast.unparse(item.context_expr.func).split(".")[-1] in ("fold_transaction", "transaction")
                    for item in node.items
                )
                if is_tx:
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Await):
                            violations.append(f"{py_file.name}:{sub.lineno}")
    assert violations == [], f"Found await inside transaction blocks: {violations}"

    # Gate 6: CODEX_HOOK_COMMANDS immutable (4 fixed commands since v0.4.0 Plan 1)
    assert CODEX_HOOK_COMMANDS == {
        "SessionStart": "memcard hook codex session-start",
        "UserPromptSubmit": "memcard hook codex user-prompt-submit",
        "PreCompact": "memcard hook codex pre-compact",
        "Stop": "memcard hook codex stop",
    }

    # Build ID covers new storage/prefix_commit.py
    assert len(compute_code_build_id()) == 12
    assert "storage/prefix_commit.py" in (src_root / "daemon" / "lifecycle.py").read_text(encoding="utf-8")
