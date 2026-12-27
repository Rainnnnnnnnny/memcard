"""Acceptance tests for v0.4.0 Direction 1: Project-Level Profile Manual Switching (engineering / creative / general)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from episodic_ctx.config import PROFILE_SPECS, build_memcard_default_config
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.llm.backends import BackendJSONResult
from episodic_ctx.mcp_server.app_bridge import MCP_APP_TOOL_NAMES, commit_card_direct, dispatch_app_api
from episodic_ctx.mcp_server.server import MCP_TOOL_NAMES, create_mcp_server, overview
from episodic_ctx.models import GateDecision
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.scope import ScopeManager
from episodic_ctx.storage.sqlite_repo import SQLiteRepository
from test_v03_stage23_ux_and_windows_polish import run_panel


class _CaptureConsolidatorBackend:
    name = "capture_profile"

    def __init__(self) -> None:
        self.seen_messages: list[list[dict]] = []

    async def probe(self):
        from episodic_ctx.llm.backends.base import BackendProbeResult
        return BackendProbeResult(backend_name=self.name, available=True, detail="mock")

    async def complete_json(self, messages, tier, **kwargs):
        self.seen_messages.append(messages)
        props = (kwargs.get("json_schema") or {}).get("properties") or {}
        if "should_fold" in props or (not props and tier == "lightweight"):
            data = {"is_close": True, "topic_shift": False, "complexity": "low", "reason": "done"}
        else:
            data = {
                "episode": {
                    "topic": "chapter-1",
                    "confirmed": ["fact"],
                    "constraints": ["rule"],
                    "rejected": [],
                    "open_questions": [],
                },
                "state_snapshot": "chapter 1 summary",
                "pending_tasks": [],
            }
        return BackendJSONResult(data, self.name, "mock-pro")

    async def aclose(self) -> None:
        return None


@pytest.fixture
async def profile_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "memcard_home"
    work_code = tmp_path / "repo_code"
    work_novel = tmp_path / "repo_novel"
    work_code.mkdir()
    work_novel.mkdir()
    monkeypatch.setenv("MEMCARD_HOME", str(home))
    monkeypatch.delenv("MEMCARD_TASK_TRACK", raising=False)
    backend = _CaptureConsolidatorBackend()
    cfg = build_memcard_default_config(memcard_home=home)
    engine = EpisodicEngine(cfg, backend=backend)
    manager = ScopeManager(engine.repo, memcard_home=home)
    app = create_app(engine=engine, scope_manager=manager, local_token="secret-tok")
    headers = {"X-MemCard-Token": "secret-tok"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        yield engine, manager, client, work_code, work_novel, home, backend
    await engine.aclose()


def test_project_profile_legacy_db_idempotent_migration_and_project_json_hydration(tmp_path: Path):
    db_path = tmp_path / "index.db"
    repo = SQLiteRepository(db_path)
    repo.close()
    conn = sqlite3.connect(str(db_path))
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(projects)")}
        if "profile" in cols:
            conn.execute("ALTER TABLE projects DROP COLUMN profile")
        conn.commit()
    finally:
        conn.close()

    r1 = SQLiteRepository(db_path)
    r1.close()
    r2 = SQLiteRepository(db_path)
    try:
        with r2._connect() as c:
            assert "profile" in {r[1] for r in c.execute("PRAGMA table_info(projects)")}
        # Hydrate profile from pre-existing white-box .memcard/project.json on first registration
        novel_dir = tmp_path / "my_novel"
        (novel_dir / ".memcard").mkdir(parents=True)
        (novel_dir / ".memcard" / "project.json").write_text(
            json.dumps({"profile": "creative"}), encoding="utf-8"
        )
        mgr = ScopeManager(r2, memcard_home=tmp_path / "home")
        scope = mgr.init_project(novel_dir)
        assert mgr.get_project_profile(scope) == "creative"
        assert r2.get_project_profile(scope.project_id) == "creative"
    finally:
        r2.close()


@pytest.mark.asyncio
async def test_project_profile_api_csrf_validation_persistence_and_session_sync(profile_env):
    engine, manager, client, work_code, work_novel, home, _ = profile_env
    s_code = manager.init_project(work_code)
    s_novel = manager.init_project(work_novel)

    # Default is engineering for both projects
    assert manager.get_project_profile(s_code) == "engineering"
    assert manager.get_project_profile(s_novel) == "engineering"
    assert json.loads((s_novel.ledger_dir / "project.json").read_text("utf-8"))["profile"] == "engineering"

    # Existing active session + internal worker on novel project
    existing = engine.repo.find_or_create_harness_session(
        s_novel.project_id, s_novel.git_branch, "antigravity", "existing-conv"
    )
    old_updated_at = existing.updated_at
    worker = engine.repo.find_or_create_harness_session(
        s_novel.project_id, s_novel.git_branch, "antigravity", "worker-conv"
    )
    engine.repo.mark_session_internal_worker(worker.session_id)

    # CSRF check (403 on wrong token)
    bad_tok = await client.put(
        f"/api/v1/projects/{s_novel.project_id}/profile",
        json={"profile": "creative"},
        headers={"X-MemCard-Token": "wrong"},
    )
    assert bad_tok.status_code == 403

    # Validation check (422 on invalid profile)
    for bad in ("novel", "", None, 123):
        resp = await client.put(f"/api/v1/projects/{s_novel.project_id}/profile", json={"profile": bad})
        assert resp.status_code == 422

    # Valid switch to creative on novel project; code project remains engineering!
    ok = (
        await client.put(f"/api/v1/projects/{s_novel.project_id}/profile", json={"profile": "creative"})
    ).raise_for_status().json()
    assert ok == {"project_id": s_novel.project_id, "profile": "creative"}
    assert manager.get_project_profile(s_novel) == "creative"
    assert manager.get_project_profile(s_code) == "engineering"
    assert json.loads((s_novel.ledger_dir / "project.json").read_text("utf-8"))["profile"] == "creative"

    # Existing non-worker session synced without bumping updated_at; internal worker untouched
    refreshed = engine.repo.get_session(existing.session_id)
    assert refreshed.profile == "creative"
    assert refreshed.updated_at == old_updated_at
    assert engine.repo.get_session(worker.session_id).profile == "engineering"

    # Newly created companion session inherits project's creative profile
    new_sess = engine.repo.find_or_create_harness_session(
        s_novel.project_id, s_novel.git_branch, "codex", "fresh-novel-conv"
    )
    assert new_sess.profile == "creative"

    # GET /api/v1/projects exposes profile per project
    listed = (await client.get("/api/v1/projects")).raise_for_status().json()["projects"]
    by_id = {p["project_id"]: p for p in listed}
    assert by_id[s_novel.project_id]["profile"] == "creative"
    assert by_id[s_code.project_id]["profile"] == "engineering"

    # Works via offline MCP App bridge `dispatch_app_api` with 0 new MCP tools
    bridged = await dispatch_app_api(
        "PUT",
        f"/api/v1/projects/{s_novel.project_id}/profile",
        {"profile": "general"},
        daemon_url=None,
        memcard_home=str(home),
    )
    assert bridged == {"project_id": s_novel.project_id, "profile": "general"}
    assert engine.repo.get_project_profile(s_novel.project_id) == "general"


@pytest.mark.asyncio
async def test_project_profile_drives_overview_preview_nudge_consolidator_and_rhythm_isolation(
    profile_env, monkeypatch: pytest.MonkeyPatch
):
    engine, manager, client, work_code, work_novel, _, backend = profile_env
    s_code = manager.init_project(work_code)
    s_novel = manager.init_project(work_novel)
    manager.set_project_profile(s_novel, "creative")

    # 1. Overview & active-preview follow active project profile (creative k_hat=16000 vs engineering k_hat=8000)
    sid_code = engine.repo.find_or_create_harness_session(
        s_code.project_id, s_code.git_branch, "antigravity", "c1"
    ).session_id
    sid_novel = engine.repo.find_or_create_harness_session(
        s_novel.project_id, s_novel.git_branch, "antigravity", "n1"
    ).session_id
    # Both have 2 turns totaling 10,000 prose tokens:
    # exceeds engineering k_hat (8000) -> recommended, but below creative k_hat (16000) -> NOT recommended!
    for sid in (sid_code, sid_novel):
        engine.repo.append_turn(sid, "part 1", "draft 1", prose_token_estimate=5000)
        engine.repo.append_turn(sid, "part 2", "draft 2", prose_token_estimate=5000)

    ov_code = overview(engine, manager, s_code)
    ov_novel = overview(engine, manager, s_novel)
    assert ov_code["project_profile"] == "engineering"
    assert ov_novel["project_profile"] == "creative"
    assert ov_code["branch_context"]["rhythm_fold_recommended"] is True
    assert ov_novel["branch_context"]["rhythm_fold_recommended"] is False

    # Changing profile mutates state_version so polling panels always notice
    v_before = ov_novel["state_version"]
    manager.set_project_profile(s_novel, "engineering")
    ov_novel_eng = overview(engine, manager, s_novel)
    assert ov_novel_eng["state_version"] != v_before
    assert ov_novel_eng["branch_context"]["rhythm_fold_recommended"] is True
    manager.set_project_profile(s_novel, "creative")

    # /active-preview rhythm_progress uses creative baseline (16000) vs engineering (8000)
    prev_code = (
        await client.get(f"/api/v1/projects/{s_code.project_id}/active-preview?branch={s_code.git_branch}")
    ).raise_for_status().json()
    prev_novel = (
        await client.get(f"/api/v1/projects/{s_novel.project_id}/active-preview?branch={s_novel.git_branch}")
    ).raise_for_status().json()
    assert prev_code["project_profile"] == "engineering" and prev_code["rhythm_progress"]["k_hat"] == 8000.0
    assert prev_novel["project_profile"] == "creative" and prev_novel["rhythm_progress"]["k_hat"] == 16000.0

    # 2. Consolidator receives creative profile_instruction (人物核心设定 / 人物信息差)
    engine.ledger = manager.get_session_ledger(s_novel)
    decision = GateDecision(
        should_fold=True, is_close=True, topic_shift=False,
        complexity="low", trigger_source="manual_cmd", reason="manual fold",
    )
    card = await engine._fold_turns(sid_novel, engine.repo.get_active_turns(sid_novel), decision, "")
    assert card is not None
    prompt_blob = json.dumps(backend.seen_messages[-1], ensure_ascii=False)
    assert PROFILE_SPECS["creative"].consolidator_focus in prompt_blob
    assert PROFILE_SPECS["creative"].snapshot_focus in prompt_blob
    # Rhythm observation recorded under creative, NOT engineering!
    assert engine.rhythm_estimator.get_baseline("creative").sample_count == 1
    assert engine.rhythm_estimator.get_baseline("engineering").sample_count == 0

    # 3. Antigravity PreInvocation nudge honors creative threshold (10k prose does NOT trigger premature nudge!)
    engine._auto_backend = True
    engine._custom_backend = False
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend", Mock(side_effect=ValueError("no agy")))
    manager.add_pinned_rule(s_novel, "keep character voices consistent")
    req = dict(cwd=str(work_novel), harness="antigravity", external_session_id="novel-nudge")
    # Initial startup injection
    first = (await client.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()
    sid_nudge = first["session_id"]
    assert engine.repo.get_session(sid_nudge).profile == "creative"
    for i in range(2):
        engine.repo.append_turn(sid_nudge, f"chapter scene {i}", f"prose {i}", prose_token_estimate=5000)
    # 10k < 16k creative k_hat -> no nudge
    second = (await client.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()
    assert "[MEMCARD FOLD REQUIRED]" not in second["inject_text"]
    # Add 7k more -> 17k >= 16k -> now triggers nudge cleanly!
    engine.repo.append_turn(sid_nudge, "chapter scene 2", "prose 2", prose_token_estimate=7000)
    third = (await client.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()
    assert "[MEMCARD FOLD REQUIRED]" in third["inject_text"]

    # Native commit records rhythm closure under creative (sample_count stays isolated from engineering)
    await commit_card_direct(
        engine, manager,
        dict(cwd=str(work_novel), session_id=sid_nudge, source_harness="antigravity", topic="Ch 1"),
    )
    assert engine.rhythm_estimator.get_baseline("engineering").sample_count == 0


def test_panel_html_profile_selector_pure_dom_and_live_switch_via_node():
    html = UI_PANEL_PATH.read_text(encoding="utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html
    assert html.count("setInterval(") == 1

    run_panel(r"""
    snapshot.project_profile = 'engineering';
    snapshot.rhythm = [
      {task_type:'engineering', t_hat:10, k_hat:8000, sample_count:2, wake_ratio:0.35, locked:false},
      {task_type:'general', t_hat:10, k_hat:12000, sample_count:0, wake_ratio:0.35, locked:false},
      {task_type:'creative', t_hat:9, k_hat:16000, sample_count:1, wake_ratio:0.35, locked:false},
    ];
    const origReq = window.MEMCARD_BRIDGE.request;
    const putCalls = [];
    window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
      if (opt.method === 'PUT' && path.endsWith('/profile')) {
        const body = JSON.parse(opt.body);
        putCalls.push({path, body});
        snapshot.project_profile = body.profile;
        return {project_id: 'p', profile: body.profile};
      }
      return origReq(path, opt);
    };

    renderOverview(snapshot);
    const sel = $('project-profile-select');
    assert.equal(sel.value, 'engineering');
    assert.equal(sel.className, 'profile-select profile-engineering');
    assert.match(content($('branch-context-status')), /10\.0.*8000 tok/);
    assert.equal($('rhythm-status').children[0].className, 'rhythm-row rhythm-active');
    assert.equal($('rhythm-status').children[2].className, 'rhythm-row');
    assert.doesNotMatch(content($('rhythm-status')), /\((engineering|creative|general)\)/);

    // Switch to creative via dropdown -> PUT /api/v1/projects/p/profile & refresh rhythm target to 9.0 / 16000 tok
    sel.value = 'creative';
    await sel.onchange();
    assert.equal(putCalls.length, 1);
    assert.equal(putCalls[0].path, '/api/v1/projects/p/profile');
    assert.deepEqual(putCalls[0].body, {profile: 'creative'});
    assert.equal(sel.value, 'creative');
    assert.equal(sel.className, 'profile-select profile-creative');
    assert.match(content($('branch-context-status')), /9\.0.*16000 tok/);
    assert.equal($('rhythm-status').children[2].className, 'rhythm-row rhythm-active');

    // Switch language to zh -> verify bilingual labels
    $('lang-toggle').onclick();
    assert.equal($('profile-label-text').textContent, '项目属性');
    assert.equal($('profile-opt-engineering').textContent, '工程');
    assert.equal($('profile-opt-creative').textContent, '创作');
    assert.equal($('profile-opt-general').textContent, '通用');
    assert.match(content($('rhythm-status').children[2]), /创作 · n=1/);
    assert.match(content($('rhythm-status').children[2]), /当前生效/);
    assert.doesNotMatch(content($('rhythm-status')), /\((engineering|creative|general)\)/);
    """)


@pytest.mark.asyncio
async def test_direction1_keeps_mcp_tool_counts_strictly_locked():
    s8 = create_mcp_server(enable_mcp_app=False)
    s11 = create_mcp_server(enable_mcp_app=True)
    assert tuple(t.name for t in await s8.list_tools()) == MCP_TOOL_NAMES
    assert len(await s11.list_tools()) == 11
    assert set(t.name for t in await s11.list_tools()) == set(MCP_TOOL_NAMES) | set(MCP_APP_TOOL_NAMES)
