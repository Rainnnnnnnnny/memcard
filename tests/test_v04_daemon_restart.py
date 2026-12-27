"""Acceptance tests for one-click safe Daemon restart (`POST /api/v1/daemon/restart` + pure-DOM UI)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from episodic_ctx.config import build_memcard_default_config
from episodic_ctx.daemon import lifecycle
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.mcp_server.app_bridge import MCP_APP_TOOL_NAMES
from episodic_ctx.mcp_server.server import MCP_TOOL_NAMES, create_mcp_server
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.scope import ScopeManager
from test_v03_stage23_ux_and_windows_polish import run_panel


@pytest.fixture
async def restart_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "memcard_home"
    home.mkdir()
    monkeypatch.setenv("MEMCARD_HOME", str(home))
    monkeypatch.delenv("MEMCARD_TASK_TRACK", raising=False)
    cfg = build_memcard_default_config(memcard_home=home)
    engine = EpisodicEngine(cfg)
    manager = ScopeManager(engine.repo, memcard_home=home)
    app = create_app(engine=engine, scope_manager=manager, local_token="restart-tok")
    headers = {"X-MemCard-Token": "restart-tok"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        yield engine, manager, client, home
    await engine.aclose()


@pytest.mark.asyncio
async def test_daemon_restart_api_guards_csrf_in_flight_bad_config_and_spawns_detached(
    restart_env, monkeypatch: pytest.MonkeyPatch
):
    engine, manager, client, home = restart_env

    # 1. CSRF check -> 403
    bad_tok = await client.post("/api/v1/daemon/restart", headers={"X-MemCard-Token": "wrong"})
    assert bad_tok.status_code == 403

    # 2. In-flight fold blocks restart with 409 (zero data loss)
    engine._in_flight_folds.add("sid_busy")
    busy = await client.post("/api/v1/daemon/restart", json={})
    assert busy.status_code == 409
    assert "Active fold" in busy.text
    engine._in_flight_folds.clear()

    # 3. Invalid config.yaml blocks restart with 422 before touching live daemon
    (home / "config.yaml").write_text("backend:\n  timeout_primary_seconds: not-a-number\n", encoding="utf-8")
    bad_cfg = await client.post("/api/v1/daemon/restart", json={})
    assert bad_cfg.status_code == 422
    (home / "config.yaml").unlink()

    # 4. Offline / no standalone daemon -> 409
    monkeypatch.setattr(lifecycle, "live_state", lambda h: None)
    offline = await client.post("/api/v1/daemon/restart", json={})
    assert offline.status_code == 409

    # 5. Live standalone daemon -> 202 and invokes detached restart helper
    spawned: list[Path] = []
    fake_state = lifecycle.DaemonState(pid=43210, host="127.0.0.1", port=8787, token="tok", build_id="oldbuild1234")
    monkeypatch.setattr(lifecycle, "live_state", lambda h: fake_state)
    monkeypatch.setattr(lifecycle, "spawn_detached_restart", lambda h: spawned.append(Path(h)))
    ok = await client.post("/api/v1/daemon/restart", json={})
    assert ok.status_code == 202
    payload = ok.json()
    assert payload == {
        "restarting": True,
        "previous_pid": 43210,
        "previous_build_id": "oldbuild1234",
        "target_build_id": lifecycle.compute_code_build_id(),
    }
    assert spawned == [home]


def test_spawn_detached_restart_sanitizes_env_and_replaces_live_standalone_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    home = tmp_path / "live_home"
    home.mkdir()
    monkeypatch.setenv("MEMCARD_HOME", str(home))
    monkeypatch.setenv("MEMCARD_PORT", "0")
    monkeypatch.setenv("MEMCARD_TASK_TRACK", "isolated-lane")
    monkeypatch.setenv("ANTIGRAVITY_SECRET_TEST", "strip-me")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, sys.path)))
    monkeypatch.setattr(sys, "executable", getattr(sys, "_base_executable", sys.executable))

    # Verify spawn_detached_restart env hygiene & argv
    captured: list[tuple[list[str], dict]] = []

    def fake_popen(argv, **kwargs):
        captured.append((argv, kwargs))
        return SimpleNamespace(pid=999)

    lifecycle.spawn_detached_restart(home, popen=fake_popen)
    assert len(captured) == 1
    argv, kw = captured[0]
    assert argv[1:] == ["-m", "episodic_ctx.daemon.lifecycle", "restart"]
    assert kw["env"]["MEMCARD_HOME"] == str(home.resolve())
    assert "MEMCARD_TASK_TRACK" not in kw["env"]
    assert not any(k.startswith("ANTIGRAVITY_") for k in kw["env"])

    # Real end-to-end live daemon restart on isolated temp home & ephemeral port
    first = lifecycle.ensure_daemon_running(memcard_home=home, timeout_seconds=10.0)
    assert first is not None
    try:
        rc = lifecycle.restart_daemon_cli(home=home, settle_seconds=0.05)
        assert rc == 0
        deadline = time.monotonic() + 10.0
        second = lifecycle.live_state(home)
        while (not second or second.pid == first.pid) and time.monotonic() < deadline:
            time.sleep(0.1)
            second = lifecycle.live_state(home)
        assert second is not None
        assert second.pid != first.pid
        assert second.build_id == lifecycle.compute_code_build_id()
    finally:
        current = lifecycle.live_state(home)
        if current:
            try:
                httpx.post(
                    current.base_url + "/internal/shutdown",
                    headers={lifecycle.TOKEN_HEADER: current.token},
                    trust_env=False,
                    timeout=3.0,
                )
            except Exception:
                pass
            end = time.monotonic() + 5.0
            while lifecycle.live_state(home) and time.monotonic() < end:
                time.sleep(0.1)


def test_panel_html_one_click_restart_button_warning_action_and_reload_via_node():
    html = UI_PANEL_PATH.read_text(encoding="utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html
    assert html.count("setInterval(") == 1

    run_panel(r"""
    // 1. Drift banner preserves legacy textContent contract AND attaches one-click Restart button
    window.MEMCARD_DISK_BUILD_ID = 'new_build';
    snapshot.daemon_build_id = 'old_build';
    snapshot.disk_build_id = 'new_build';
    renderOverview(snapshot);
    const warning = $('build-warning');
    assert.equal(warning.hidden, false);
    assert.match(warning.textContent, /memcard daemon restart/);
    const warnBtn = warning.children.find(n => n.id === 'build-restart-btn');
    assert.ok(warnBtn);
    assert.equal(warnBtn.textContent, 'Restart Now');

    // 2. Clicking one-click restart calls POST /api/v1/daemon/restart, waits for new build, and reloads page
    const restartPosts = [];
    let reloaded = 0;
    window.location = { reload() { reloaded++; } };
    const origReq = window.MEMCARD_BRIDGE.request;
    window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
      if (path === '/api/v1/daemon/restart' && opt.method === 'POST') {
        restartPosts.push(opt);
        snapshot.daemon_build_id = 'new_build';
        return {restarting: true, previous_pid: 100, previous_build_id: 'old_build', target_build_id: 'new_build'};
      }
      return origReq(path, opt);
    };
    await $('restart-daemon-btn').onclick();
    assert.equal(restartPosts.length, 1);
    assert.equal(reloaded, 1);
    assert.equal($('notice').textContent, t('restartedNotice'));

    // 3. When backend updated but page HTML is old, warning shows Reload Page button
    window.MEMCARD_DISK_BUILD_ID = 'old_page';
    snapshot.daemon_build_id = 'new_build';
    snapshot.disk_build_id = 'new_build';
    renderOverview(snapshot);
    assert.match(warning.textContent, /Reload this page/);
    const reloadBtn = warning.children.find(n => n.id === 'build-reload-btn');
    assert.ok(reloadBtn);
    await reloadBtn.onclick();
    assert.equal(reloaded, 2);

    // 4. Bilingual labels switch cleanly
    $('lang-toggle').onclick();
    assert.equal($('restart-daemon-btn').textContent, '重启服务');
    """)


@pytest.mark.asyncio
async def test_daemon_restart_keeps_mcp_tools_strictly_locked():
    s8 = create_mcp_server(enable_mcp_app=False)
    s11 = create_mcp_server(enable_mcp_app=True)
    assert tuple(t.name for t in await s8.list_tools()) == MCP_TOOL_NAMES
    assert len(await s11.list_tools()) == 11
    assert set(t.name for t in await s11.list_tools()) == set(MCP_TOOL_NAMES) | set(MCP_APP_TOOL_NAMES)


@pytest.mark.asyncio
async def test_overview_exposes_daemon_pid_and_panel_waits_for_pid_change_on_same_build(
    restart_env, tmp_path: Path,
):
    from test_v04_m4_pro_mode_ui_framework import _run_panel_node

    _, manager, client, _ = restart_env
    proj = tmp_path / "proj"
    proj.mkdir()
    scope = manager.resolve_scope(proj)
    manager.register(scope)
    r = await client.get(f"/api/v1/projects/{scope.project_id}/overview?branch={scope.git_branch}")
    assert r.status_code == 200
    assert r.json()["daemon_pid"] == os.getpid()

    # #notice CSS aligns cleanly with #mcp-drift-warning and #build-warning
    html = UI_PANEL_PATH.read_text(encoding="utf-8")
    notice_block = html.split("#notice {", 1)[1].split("}", 1)[0]
    assert "max-width: 1312px;" in notice_block
    assert "width: calc(100% - 48px);" in notice_block

    # Same-build restart waits until daemon_pid actually changes in BOTH browser and embedded modes,
    # and embedded mode surfaces host-managed MCP drift guidance when mcp_build_drift persists.
    for embedded in (False, True):
        _run_panel_node(
            r"""
            project.value = 'proj_1';
            branch.value = 'default';
            const d = structuredClone(baseOverview);
            d.daemon_build_id = 'same_build';
            d.daemon_pid = 40148;
            d.mcp_build_id = 'old_mcp_build';
            d.mcp_build_drift = true;
            renderOverview(d);
            assert.ok($('mcp-drift-warning').textContent.includes('Restart Daemon only reloads the backend'));

            let polls = 0;
            let reloaded = 0;
            window.location = { reload() { reloaded++; } };
            const origReq = window.MEMCARD_BRIDGE.request;
            window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
              if (path === '/api/v1/daemon/restart' && opt.method === 'POST') {
                return {restarting: true, previous_pid: 40148, previous_build_id: 'same_build', target_build_id: 'same_build'};
              }
              if (path === '/api/v1/projects') {
                return {projects: [{project_id: 'proj_1', display_name: 'Proj 1', branches: ['default'], project_profile: 'engineering'}]};
              }
              if (path.includes('/overview')) {
                polls++;
                if (polls === 1) {
                  return {...structuredClone(d), daemon_pid: 40148, daemon_build_id: 'same_build'};
                }
                if (polls === 2) {
                  throw new Error('connection refused during restart');
                }
                return {...structuredClone(d), daemon_pid: 44080, daemon_build_id: 'same_build'};
              }
              return origReq(path, opt);
            };
            await $('restart-daemon-btn').onclick();
            assert.ok(polls >= 3, 'must wait for old PID to exit and new PID to appear even when build_id is unchanged');
            if (embedded) {
              assert.equal(reloaded, 0);
              assert.equal($('notice').textContent, t('restartedMcpDriftNotice'));
            } else {
              assert.equal(reloaded, 1);
              assert.equal($('notice').textContent, t('restartedNotice'));
            }

            // Switching to ZH updates MCP drift guidance cleanly
            $('lang-toggle').onclick();
            assert.ok($('mcp-drift-warning').textContent.includes('仅重启后台 Daemon'));
            """,
            embedded=embedded,
        )
