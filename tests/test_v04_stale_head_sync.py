"""Tests for Enhanced-Mode safe auto-HEAD sync, manual HEAD cursor advance, white-box stale preview & live-tasks rules."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from episodic_ctx import __version__
from episodic_ctx.cli_memcard import app as cli_app
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.harnesses.antigravity import AntigravityAdapter
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS
from episodic_ctx.mcp_server.app_bridge import MCP_APP_TOOL_NAMES, commit_card_direct
from episodic_ctx.mcp_server.server import MCP_TOOL_NAMES, create_mcp_server
from episodic_ctx.storage import corrections, fold_lease, rollover
from episodic_ctx.storage.scope import text_sha256
from test_v03_stage23_ux_and_windows_polish import NODE
from test_v04_m2_rollover import Case, env
from test_v04_m4_pro_mode_and_canon_sync import AG, COMMIT, UNFOLD, isolated, pre, pressured, switch


async def _seed_unsynced_ag_card(x: Case, *, topic: str = "Shipped webhook guard", confirmed: list[str] | None = None):
    """Create a real Enhanced-Mode Antigravity lease-committed card leaving Branch HEAD behind."""
    await switch(x, mode="enhanced", host=AG)
    x.m.save_branch_state(x.s, head_text="Old curated HEAD", tasks=["Keep my existing task"])
    sid = await pressured(x)
    prompt = await pre(x)
    key = fold_lease.active_id(x.repo, sid)
    assert key and key in prompt
    (await x.c.post(UNFOLD, json=dict(cwd=x.cwd, lease=key, episode_id="active"))).raise_for_status()
    res = (await x.c.post(
        COMMIT,
        json=dict(
            cwd=x.cwd,
            lease=key,
            topic=topic,
            confirmed=confirmed or ["Enforced 180s replay window"],
            constraints=["Verify HMAC before JSON parse"],
            state_snapshot="IGNORED_BY_LEASE",
            pending_tasks=["SHOULD_NOT_BE_ADDED"],
        ),
    )).raise_for_status().json()
    # Lease commit MUST still strictly preserve R04/R09/R10/R15 (archive only, untouched HEAD & tasks!)
    assert res["head_published"] is False
    assert x.m.load_branch_state(x.s)[0] == "Old curated HEAD"
    assert [t.text for t in x.m.load_pending_tasks(x.s)] == ["Keep my existing task"]
    return sid


@pytest.mark.asyncio
async def test_manual_snapshot_save_advances_sync_cursor_and_tasks_only_does_not(env, isolated):
    x = Case(env)
    await _seed_unsynced_ag_card(x)
    ov_before = (await x.c.get(f"{x.base}/overview?branch={x.s.git_branch}")).raise_for_status().json()
    assert ov_before["stale_head_count"] == 1
    assert len(ov_before["stale_head_cards"]) == 1
    assert ov_before["stale_head_cards"][0]["episode_id"] == "ep_001"
    assert ov_before["stale_head_cards"][0]["topic"] == "Shipped webhook guard"

    snap_url = f"{x.base}/branches/{x.s.branch_dir_name}/snapshot"
    # 1) Updating tasks ONLY must NOT falsely clear stale_head_count
    r_tasks = await x.c.put(
        snap_url,
        json={"tasks": ["Keep my existing task", "Added task"], "expected_tasks_sha256": ov_before["tasks_sha256"]},
    )
    assert r_tasks.status_code == 200
    ov_mid = (await x.c.get(f"{x.base}/overview?branch={x.s.git_branch}")).raise_for_status().json()
    assert ov_mid["stale_head_count"] == 1

    # 2) Bad expected_sha256 -> 409 and cursor remains stale
    r_bad = await x.c.put(snap_url, json={"head_text": "Manual HEAD", "expected_sha256": "wrong"})
    assert r_bad.status_code == 409

    # 3) Saving head_text with matching CAS clears stale_head_count immediately
    r_ok = (await x.c.put(
        snap_url,
        json={"head_text": "Manual synced HEAD", "expected_sha256": ov_mid["head_sha256"], "expected_cards_version": ov_mid["head_cards_version"]},
    )).raise_for_status().json()
    assert r_ok["stale_head_count"] == 0
    assert r_ok["stale_head_cards"] == []
    ov_after = (await x.c.get(f"{x.base}/overview?branch={x.s.git_branch}")).raise_for_status().json()
    assert ov_after["stale_head_count"] == 0
    assert ov_after["stale_head_cards"] == []
    assert ov_after["head_text"] == "Manual synced HEAD"
    assert len(ov_after["tasks"]) == 2


@pytest.mark.asyncio
async def test_antigravity_enhanced_auto_syncs_head_on_stop_and_preinvocation_without_touching_tasks(env, isolated):
    x = Case(env)
    sid = await _seed_unsynced_ag_card(x)

    # Mother session settles on Stop -> single host, no active lease, no revision cue -> auto-syncs HEAD!
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness=AG, external_session_id="mother"))
    await x.e.wait_for_background_tasks()

    head_after, tasks_after = x.m.load_branch_state(x.s)
    assert "Shipped webhook guard" in head_after
    assert "Enforced 180s replay window" in head_after
    assert "[T1]" not in head_after
    # R10 ironclad: Open Tasks untouched!
    assert [t.text for t in tasks_after] == ["Keep my existing task"]
    ov = (await x.c.get(f"{x.base}/overview?branch={x.s.git_branch}")).raise_for_status().json()
    assert ov["stale_head_count"] == 0
    assert ov["stale_head_cards"] == []
    assert any(a["event_type"] == "head_auto_synced" for a in ov["recent_activity"])

    # Also test PreInvocation path: freeze ep_002 via lease, then next clean PreInvocation auto-syncs!
    for i in range(4):
        x.repo.append_turn(sid, f"follow up {i}", f"reply {i}")
    prompt2 = await pre(x)
    key2 = fold_lease.active_id(x.repo, sid)
    assert key2 and key2 in prompt2
    (await x.c.post(UNFOLD, json=dict(cwd=x.cwd, lease=key2, episode_id="active"))).raise_for_status()
    (await x.c.post(
        COMMIT,
        json=dict(cwd=x.cwd, lease=key2, topic="Shipped DLQ metrics", confirmed=["Exported Prometheus counter"]),
    )).raise_for_status()
    assert (await x.c.get(f"{x.base}/overview?branch={x.s.git_branch}")).json()["stale_head_count"] == 1

    # Next normal PreInvocation (no revision cue, no active lease) seamlessly syncs HEAD without emitting self-delta!
    nudge = (await x.c.post(
        "/internal/hook/pre-invocation",
        json=dict(cwd=x.cwd, harness=AG, external_session_id="mother", last_user_input="Now check the grafana dashboard"),
    )).raise_for_status().json()["inject_text"]
    assert "CROSS-HOST DELTA" not in nudge
    head2, tasks2 = x.m.load_branch_state(x.s)
    assert "Shipped DLQ metrics" in head2
    assert [t.text for t in tasks2] == ["Keep my existing task"]
    assert (await x.c.get(f"{x.base}/overview?branch={x.s.git_branch}")).json()["stale_head_count"] == 0


@pytest.mark.asyncio
async def test_auto_head_sync_vetoes_dual_host_revision_lease_corrections_and_prompt_sync(env, isolated):
    # 1) Dual-host active source veto (Codex active on same branch -> Antigravity MUST NOT clobber HEAD)
    x = Case(env)
    sid = await _seed_unsynced_ag_card(x)
    codex_sid = x.session("cx_parallel", "codex")
    x.repo.append_turn(codex_sid, "codex working in parallel", "in progress")
    res_dual = rollover.sync_stale_head_if_safe(x.m, x.s, sid=sid, harness=AG, require_single_host=True)
    assert res_dual["synced"] is False and res_dual["reason"] == "multiple_sources"
    assert x.m.load_branch_state(x.s)[0] == "Old curated HEAD"

    # 2) Recent foreign HEAD veto (Codex updated HEAD 2 min ago, even if Codex has 0 active turns right now!)
    from datetime import datetime, timedelta, timezone
    x.repo.rollback_active_turns(codex_sid, after_turn_id=0)
    x.m.update_handoff_meta(x.s, last_harness="codex", last_session_id=codex_sid)
    two_min_ago = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
    with x.repo._connect() as db:
        db.execute("UPDATE branch_handoffs SET updated_at=? WHERE project_id=?", (two_min_ago, x.s.project_id))
    res_foreign = rollover.sync_stale_head_if_safe(x.m, x.s, sid=sid, harness=AG, require_single_host=True)
    assert res_foreign["synced"] is False and res_foreign["reason"] == "multiple_sources"

    # 3) Revision cue veto (R09: user says "不对，改用方案B" -> MUST NOT promote old card!)
    x.m.update_handoff_meta(x.s, last_harness=AG, last_session_id=sid, head_synced_up_to_episode="", head_synced_session_id="")
    with x.repo._connect() as db:
        db.execute("UPDATE branch_handoffs SET updated_at='2020-01-01T00:00:00+00:00' WHERE project_id=?", (x.s.project_id,))
    res_rev = rollover.sync_stale_head_if_safe(
        x.m, x.s, sid=sid, harness=AG, require_single_host=True,
        latest_user_input="不对，刚才的 180s 方案有问题，改用方案B",
    )
    assert res_rev["synced"] is False and res_rev["reason"] == "pending_revision"

    # 4) prompt_sync policy veto in Stop hook
    x.e.config.handoff.stale_head_policy = "prompt_sync"
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness=AG, external_session_id="mother"))
    await x.e.wait_for_background_tasks()
    assert x.m.load_branch_state(x.s)[0] == "Old curated HEAD"
    x.e.config.handoff.stale_head_policy = "auto_augment"

    # 4b) Active fold lease in-flight veto
    x.repo.append_turn(sid, "new turn", "reply")
    fls_id = fold_lease.issue_lease(x.m, x.s, sid)
    assert fls_id
    res_flight = rollover.sync_stale_head_if_safe(x.m, x.s, sid=sid, harness=AG, require_single_host=True)
    assert res_flight["synced"] is False and res_flight["reason"] == "in_flight"
    fold_lease.fail_lease(x.repo, x.s, fls_id["lease_id"], "test_cleanup")

    # 5) Active correction superseding card vetoes BOTH auto-sync AND explicit POST /head/sync (409)!
    corrections.append(
        x.m, x.s,
        dict(action="replace", scope="branch", invalidated_claim="180s replay window", replacement_claim="60s replay window"),
        kind="user_panel", sid=sid,
    )
    res_corr = rollover.sync_stale_head_if_safe(x.m, x.s, sid=sid, harness=AG, require_single_host=True)
    assert res_corr["synced"] is False and res_corr["reason"] == "superseded_by_correction"
    sync_url = f"{x.base}/branches/{x.s.branch_dir_name}/head/sync"
    ov = (await x.c.get(f"{x.base}/overview?branch={x.s.git_branch}")).raise_for_status().json()
    r_block = await x.c.post(sync_url, json={"expected_head_sha256": ov["head_sha256"], "expected_cards_version": ov["head_cards_version"]})
    assert r_block.status_code == 409

    # 6) Retract correction -> CAS mismatch gives 409, valid CAS succeeds via 1-click POST /head/sync!
    cid = corrections.state(x.m, x.s, sid)["active"][0]["correction_id"]
    (await x.c.post(f"{x.base}/branches/{x.s.branch_dir_name}/corrections/{cid}/retract", json={})).raise_for_status()
    assert (await x.c.post(sync_url, json={"expected_head_sha256": "stale_sha", "expected_cards_version": ov["head_cards_version"]})).status_code == 409
    r_sync = (await x.c.post(sync_url, json={"expected_head_sha256": ov["head_sha256"], "expected_cards_version": ov["head_cards_version"]})).raise_for_status().json()
    assert r_sync["synced"] is True
    assert r_sync["stale_head_count"] == 0
    assert "Shipped webhook guard" in r_sync["head_text"]
    assert [t.text for t in x.m.load_pending_tasks(x.s)] == ["Keep my existing task"]


def test_panel_stale_head_preview_sync_button_and_antigravity_live_tasks_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1) Antigravity plugin rules across all 3 languages include live memcard_tasks guidance
    for lang, expected in (
        ("en", "Keep Open Tasks live with memcard_tasks"),
        ("zh", "实时维护待办"),
        ("bilingual", "Keep Open Tasks live with memcard_tasks"),
    ):
        adp = AntigravityAdapter(home_dir=tmp_path, workspace_dir=tmp_path / f"ws_{lang}")
        adp.install(lang=lang)
        assert expected in adp.rules_path.read_text("utf-8")
        skill = adp.skill_path.read_text("utf-8")
        assert expected in skill
        assert "300" in skill and "最多五条待办" not in skill

    # 2) Pure-DOM Node test for #stale-head-details, #stale-head-sync-btn, dirty-draft guard & bilingual toggle
    script = UI_PANEL_PATH.read_text("utf-8").split("<script>")[1].split("</script>")[0]
    check_js = r"""
    const walk = n => [n, ...(n.children || []).flatMap(walk)];
    const textOf = n => (n.textContent || '') + (n.children || []).map(textOf).join(' ');
    const calls = [];
    let synced = false, noChange = false;
    const origReq = window.MEMCARD_BRIDGE.request;
    const makeOverview = () => ({
      ...structuredClone(snapshot),
      project_id: 'p1', display_name: 'demo', git_branch: 'main', branch_dir: 'main_111111',
      head_text: synced ? 'Shipped webhook guard: Enforced 180s replay window' : 'Old HEAD',
      head_sha256: synced ? 'h_new' : 'h_old', head_cards_version: 'v1',
      stale_head_count: synced ? 0 : 2,
      stale_head_cards: synced ? [] : [
        {session_id:'s1', episode_id:'ep_004', source_harness:'antigravity', topic:'Shipped webhook guard', confirmed:['Enforced 180s replay window']},
        {session_id:'s1', episode_id:'ep_003', source_harness:'antigravity', topic:'Previous step', confirmed:['Done earlier']},
      ],
      recent_activity: [{event_type:'head_auto_synced', source_harness:'antigravity', created_at:'2026-12-27T10:00:00Z', status:'ok', detail:'ep_004 (+2)'}],
    });
    window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
      calls.push({path, method: opt.method || 'GET', body: opt.body ? JSON.parse(opt.body) : null});
      if (path === '/api/v1/projects') return {projects:[{project_id:'p1', display_name:'demo', canonical_root:'/tmp/demo', branches:['main']}]};
      if (path.includes('/projects/p1/overview')) return makeOverview();
      if (path.endsWith('/snapshot') && opt.method === 'PUT')return {head_sha256:'manual',head_cards_version:'v3'};
      if (path.endsWith('/head/sync') && opt.method === 'POST') {
        if(noChange)return {synced:false,reason:'manual_review_required',stale_head_count:2};
        synced = true;
        return {synced: true, head_text: 'Shipped webhook guard: Enforced 180s replay window', head_sha256: 'h_new', stale_head_count: 0};
      }
      return origReq(path, opt);
    };

    await loadProjects({projects:[{project_id:'p1', display_name:'demo', canonical_root:'/tmp/demo', branches:['main']}], active_project_id:'p1', active_branch:'main'});
    assert.equal($('stale-head-badge').hidden, false);
    assert.equal($('stale-head-details').hidden, false);
    assert.match(textOf($('stale-head-details')), /ep_004/);
    assert.match(textOf($('stale-head-details')), /Shipped webhook guard/);

    // Bilingual toggle updates summary and button text cleanly
    $('lang-toggle').onclick();
    assert.match(textOf($('stale-head-details')), /查看 2 张未同步新卡摘要/);
    const btnZh = walk($('stale-head-details')).find(n => n.id === 'stale-head-sync-btn');
    assert.equal(btnZh.textContent, '同步到 HEAD');

    // Dirty HEAD draft blocks sync button to avoid clobbering unsaved user edits
    const brPath = '/projects/p1/branches/main_111111';
    edits.set(brPath + '/snapshot', {version: 'h_old'});
    await btnZh.onclick();
    assert.equal(calls.some(c => c.path.endsWith('/head/sync')), false);
    assert.match($('notice').textContent, /未保存草稿/);

    // Clean state -> clicking Sync to HEAD posts CAS hash and clears stale badge + details
    edits.delete(brPath + '/snapshot');
    noChange=true;
    await btnZh.onclick();
    assert.match($('notice').textContent,/未同步。请核对/);
    assert.equal($('stale-head-badge').hidden,false);
    noChange=false;
    await walk($('stale-head-details')).find(n=>n.id==='stale-head-sync-btn').onclick();
    const syncCall = calls.find(c => c.path.endsWith('/head/sync'));
    assert.ok(syncCall);
    assert.deepEqual(syncCall.body, {expected_head_sha256: 'h_old', expected_cards_version:'v1'});
    assert.match($('notice').textContent,/已将未同步卡片摘要/);
    assert.equal($('stale-head-badge').hidden, true);
    assert.equal($('stale-head-details').hidden, true);

    // Draft versions belong to the original preview even after a re-render.
    const editor=$('head-state-editor');
    editor.value='manual';
    editor.oninput();
    renderOverview({...makeOverview(),head_cards_version:'v2'});
    await save(brPath+'/snapshot',{head_text:'manual'});
    const sent=calls.find(c=>c.path.endsWith('/snapshot') && c.method==='PUT');
    assert.equal(sent.body.expected_cards_version,'v1');
    """
    subprocess.run(
        ["node", "--unhandled-rejections=strict", "-"],
        input=NODE + script + "\nsetImmediate(async () => {\n" + check_js + "\n});",
        encoding="utf-8",
        timeout=12,
        check=True,
    )

    # 3) Verify all 6 locked compatibility gates + version 0.4.0
    assert __version__ == "0.4.0"
    html = UI_PANEL_PATH.read_text("utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html
    assert html.count("setInterval(") == html.count("window.setInterval(pollOverview,5000)") == 1
    assert set(CODEX_HOOK_COMMANDS.keys()) == {"SessionStart", "UserPromptSubmit", "PreCompact", "Stop"}
    # AST check: 0 await in fold_transaction / transaction blocks in rollover.py & routes_ui.py
    src_root = Path(__file__).resolve().parents[1] / "src" / "episodic_ctx"
    for rel in ("storage/rollover.py", "daemon/routes_ui.py", "daemon/routes_hooks.py"):
        tree = ast.parse((src_root / rel).read_text("utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                if any(
                    isinstance(item.context_expr, ast.Call)
                    and isinstance(item.context_expr.func, ast.Attribute)
                    and item.context_expr.func.attr in ("fold_transaction", "transaction")
                    for item in node.items
                ):
                    for sub in ast.walk(node):
                        assert not isinstance(sub, ast.Await), f"Found await inside transaction in {rel}"
