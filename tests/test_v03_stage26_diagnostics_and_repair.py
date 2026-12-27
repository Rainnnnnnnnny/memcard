"""Stage 2.6. Synthetic files, isolated homes and no real daemon lifecycle calls."""
import ast
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

from episodic_ctx.cli_memcard import app
from episodic_ctx.daemon import lifecycle
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.diagnostics import repair, self_check as sc
from episodic_ctx.harnesses import AntigravityAdapter, ClaudeCodeAdapter, CodexAdapter, CODEX_HOOK_COMMANDS
from episodic_ctx.mcp_server.app_bridge import dispatch_app_api
from episodic_ctx.mcp_server.server import create_mcp_server
from test_v03_daemon_mcp_ui import env
from test_v03_stage23_ux_and_windows_polish import check_hook, run_panel

API = "/api/v1/diagnostics"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    user = tmp_path / "SyntheticUser26"
    user.mkdir()
    home = tmp_path / "runtime"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: user))
    monkeypatch.setenv("MEMCARD_HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(user))
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.delenv("PRIMARY_API_KEY", raising=False)
    monkeypatch.delenv("GATEKEEPER_API_KEY", raising=False)
    monkeypatch.setattr(sc.shutil, "which", lambda name: sys.executable if name == "memcard" else None)
    monkeypatch.setattr(lifecycle, "ensure_daemon_running", Mock(side_effect=AssertionError))
    monkeypatch.setattr(httpx, "post", Mock(side_effect=AssertionError))
    monkeypatch.setattr(httpx, "get", Mock(side_effect=AssertionError))
    return home


def online(home, monkeypatch, build=None):
    state = lifecycle.DaemonState(99, "127.0.0.1", 8791, "fake-token",
                                  build_id=lifecycle.compute_code_build_id() if build is None else build)
    lifecycle.write_daemon_state(state, memcard_home=home)
    def health(url, **kw):
        assert url == state.base_url + "/health" and not kw["trust_env"] and kw["timeout"] <= .5
        return httpx.Response(200, json={"pid": 99}, request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", health)
    return state


def find(key, **kw):
    return next(i for i in sc.run_diagnostics(**kw).items if i.id == key)


def invoke(*args):
    result = CliRunner().invoke(app, ["doctor", "--cwd", str(Path.home()), *args])
    assert result.exit_code == 0, result.exception
    return result.stdout


def test_healthy(isolated, monkeypatch):
    online(isolated, monkeypatch)
    repair._runtime(isolated)
    with closing(sqlite3.connect(isolated / "index.db")) as db:
        db.execute("CREATE TABLE example(id INTEGER)")
    report = sc.run_diagnostics(cwd=Path.home())
    assert report.overall == "ok" and report.legacy_checks["recursion_breaker"]
    assert not report.fixable_actions and report.legacy_checks["ledger"]["integrity"] == "ok"
    assert len(set(i.category for i in report.items)) == 6


def test_offline(isolated):
    assert find("daemon.offline").fix_action == "start_daemon"
    assert not isolated.exists()


def test_stale_pid_and_empty_token(isolated, monkeypatch):
    online(isolated, monkeypatch)
    (isolated / "local.token").write_text("  ")
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(
        200, json={"pid": 100}, request=httpx.Request("GET", url)))
    assert find("daemon.stale_state").severity == "warn"
    result = repair.apply_repairs(allow_cli_actions=True)
    assert result["applied"] == ["ensure_home_runtime", "clean_stale_daemon_state"]
    assert not (isolated / "daemon.json").exists()
    assert len((isolated / "local.token").read_text()) == 64
    assert (isolated / "tmp/neutral_cwd").is_dir()


@pytest.mark.parametrize("build", ["", "old"])
def test_drift_never_http_restart(isolated, monkeypatch, build):
    online(isolated, monkeypatch, build)
    i = find("daemon.build_drift")
    assert (i.severity, i.fix_action, i.fix_via_http) == ("warn", "restart_daemon", False)
    result = repair.apply_repairs(allow_cli_actions=False)
    assert result["requires_cli"][0]["command"] == "memcard daemon restart"
    httpx.post.assert_not_called()
    lifecycle.ensure_daemon_running.assert_not_called()


def test_desktop_without_agy():
    (Path.home() / ".gemini/config").mkdir(parents=True)
    i = find("cli.antigravity")
    assert i.severity == "info" and "memcard_commit_card" in i.detail_zh


@pytest.mark.parametrize("file", ["hooks_path", "mcp_config_path", "rules_path", "plugin_json_path"])
def test_plugin_repair(isolated, tmp_path, file):
    adapter = AntigravityAdapter(workspace_dir=tmp_path)
    adapter.install(memcard_command=sys.executable, lang="zh")
    path = getattr(adapter, file)
    if file.endswith("json_path") or file == "rules_path":
        path.unlink()
    else:
        path.write_text(path.read_text("utf8").replace(json.dumps(sys.executable)[1:-1], "missing.exe"), "utf8")
    i = find("hooks.antigravity", cwd=tmp_path)
    assert i.severity == "fail" and i.fix_via_http
    assert "repair_installed_hooks" in repair.apply_repairs(cwd=tmp_path)["applied"]
    assert find("hooks.antigravity", cwd=tmp_path).severity == "ok"
    assert "跨" in json.loads(adapter.plugin_json_path.read_text("utf8"))["description"]
    assert not AntigravityAdapter().plugin_dir.exists()


@pytest.mark.parametrize("damage", ["hooks", "switch"])
def test_codex_repair(damage):
    adapter = CodexAdapter()
    adapter.install(enable_app=True)
    path = adapter.config_toml_path
    path.write_text('# retain\n' + path.read_text("utf8").replace("hooks = true", "hooks = false"
                    if damage == "switch" else "hooks = true"), "utf8")
    if damage == "hooks":
        adapter.hooks_path.unlink()
    assert find("hooks.codex").severity == "fail"
    repair.apply_repairs()
    assert find("hooks.codex").severity == "ok"
    assert "--app" in path.read_text("utf8") and "# retain" in path.read_text("utf8")
    assert CODEX_HOOK_COMMANDS == {"SessionStart": "memcard hook codex session-start",
                                  "UserPromptSubmit": "memcard hook codex user-prompt-submit",
                                  "PreCompact": "memcard hook codex pre-compact", "Stop": "memcard hook codex stop"}
    assert all(cmd in adapter.hooks_path.read_text("utf8") for cmd in CODEX_HOOK_COMMANDS.values())


def test_claude_port(isolated, monkeypatch):
    state = online(isolated, monkeypatch)
    adapter = ClaudeCodeAdapter()
    adapter.install(enable_app=True, http_hook=True, token="old")
    assert find("hooks.claude").severity == "warn"
    repair.apply_repairs()
    text = adapter.settings_path.read_text("utf8")
    assert text.count(state.base_url) == text.count(state.token) == 4
    assert "--app" in (Path.home() / ".claude.json").read_text("utf8")
    assert find("hooks.claude").severity == "ok"


@pytest.mark.parametrize("config,expected", [("backend: [", "L1"), ("backend: {provider: nope}", "provider")])
def test_bad_yaml(isolated, config, expected):
    isolated.mkdir()
    (isolated / "config.yaml").write_text(config)
    item = find("config.yaml")
    assert item.severity == "fail" and expected in item.detail_en


@pytest.mark.parametrize("provider", ["byok_http", "ollama"])
def test_no_external_requests(isolated, provider):
    isolated.mkdir()
    (isolated / "config.yaml").write_text(
        f"backend:\n  provider: {provider}\n  ollama_base_url: http://127.0.0.1@example.org/v1")
    assert find("backend.driver").severity == ("warn" if provider == "byok_http" else "info")
    httpx.get.assert_not_called()


@pytest.mark.parametrize("host", ["127.0.0.1", "[::1]", "localhost"])
def test_ollama_loopback(isolated, monkeypatch, host):
    isolated.mkdir()
    (isolated / "config.yaml").write_text(f"backend:\n  provider: ollama\n  ollama_base_url: http://{host}:11434/v1")
    def get(url, **kw):
        assert str(url) == f"http://{host}:11434/api/tags" and kw == dict(timeout=.5, trust_env=False)
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(httpx, "get", get)
    assert find("backend.driver").severity == "warn"


def test_ledger_and_bundle(isolated, tmp_path):
    repair._runtime(isolated)
    secret = "sk-testsecret1234567890"
    token = (isolated / "local.token").read_text()
    path = isolated / "index.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE audit_events(id INTEGER PRIMARY KEY,event_type,created_at,payload_json)")
        db.executemany("INSERT INTO audit_events VALUES(NULL,?,'2026-01-10','private-dialogue')",
                       [(s,) for s in ["fold_error", "ok", "fold_error", "fallback"]])
        for name in ("cards", "pinned_canon", "tasks"):
            db.execute(f"CREATE TABLE {name}(body)")
            db.execute(f"INSERT INTO {name} VALUES('private-body')")
        db.commit()
    before = path.read_bytes()
    root = tmp_path / "PrivateProject"
    root.mkdir()
    report = sc.run_diagnostics(cwd=root)
    i = next(i for i in report.items if i.id == "ledger.recent_errors")
    assert i.severity == "warn" and i.meta["counts"] == {"fold_error": 2, "fallback": 1}
    i.detail_en += f" {secret} {token} {Path.home()} {isolated} {root} Bearer hidden123"
    i.meta["arbitrary"] = "private-dialogue"
    bundle = json.dumps(sc.build_redacted_bundle(report, project_root=root))
    for x in (secret, token, Path.home().name, "PrivateProject", "private-dialogue", "private-body", "hidden123"):
        assert x not in bundle
    CodexAdapter().install()
    CodexAdapter().hooks_path.unlink()
    repair.apply_repairs()
    assert before == path.read_bytes()


def test_regex_redaction():
    hidden = ["ghp_abc123", "AIza" + "j"*17, "f"*48, "X-MemCard-Token: short", "Secret=custom"]
    assert sc.redact_text(" ".join(hidden)) == " ".join(["<REDACTED>"] * len(hidden))
    assert sc.redact_text("c:/USER/abc", paths_to_mask={r"C:\user\ABC": "<HOME>"}) == "<HOME>"


def test_no_unowned_host_creation(isolated):
    user = Path.home()
    for p in (".claude", ".codex", ".gemini"):
        (user / p).mkdir()
    path = user / ".codex/hooks.json"
    path.write_text('{"hooks":{"Stop":[{"hooks":[{"command":"other"}]}]}}')
    before = {p: p.read_bytes() if p.is_file() else None for p in user.rglob("*")}
    repair.apply_repairs()
    assert before == {p: p.read_bytes() if p.is_file() else None for p in user.rglob("*")}
    assert not repair.apply_repairs()["applied"]


def test_unknown_action():
    with pytest.raises(ValueError):
        repair.apply_repairs(requested_actions=["drop_all"])


def test_preview_no_writes_or_process(isolated, monkeypatch):
    monkeypatch.setattr(sc.subprocess, "Popen", Mock(side_effect=AssertionError))
    assert "start_daemon" in invoke("--fix", "--dry-run")
    assert "Dry run" in invoke("--dry-run")
    assert not isolated.exists()
    lifecycle.ensure_daemon_running.assert_not_called()
    sc.subprocess.Popen.assert_not_called()


def test_cli_rich():
    out = invoke()
    assert "Overall" in out and "WARN" in out and "memcard doctor --fix" in out
    assert "总体" in invoke("--lang", "zh")


def test_cli_contract():
    checks = json.loads(invoke("--json"))["checks"]
    assert set(checks) == {"daemon", "clis", "hooks", "recursion_breaker", "backend", "ledger"}
    assert {"overall", "counts", "items", "fixable_actions"} <= json.loads(invoke("--report-json")).keys()


def test_cli_bundle(isolated, tmp_path):
    repair._runtime(isolated)
    file = tmp_path / "report.json"
    invoke("--bundle", "-o", str(file))
    data = file.read_text("utf8")
    assert json.loads(data)["schema"] == "memcard.diagnostics.bundle.v1"
    assert (isolated / "local.token").read_text() not in data and "legacy_checks" not in data


def test_cli_fix(isolated, monkeypatch):
    def start(**kw):
        assert kw["memcard_home"] == isolated
        return online(isolated, monkeypatch)
    monkeypatch.setattr(lifecycle, "ensure_daemon_running", start)
    out = invoke("--fix")
    assert "Applied start_daemon" in out and "WARN -> OK" in out


def test_cli_restart_verified(isolated, monkeypatch):
    old = online(isolated, monkeypatch, "old")
    def shutdown(url, **options):
        assert url == old.base_url + "/internal/shutdown"
        assert options["headers"] == {lifecycle.TOKEN_HEADER: old.token}
        assert options["trust_env"] is False
        (isolated / "daemon.json").unlink()
        return httpx.Response(200, request=httpx.Request("POST", url))
    def start(**options):
        assert not (isolated / "daemon.json").exists()
        assert options["memcard_home"] == isolated
        state = lifecycle.DaemonState(105, "127.0.0.1", 8793, "fresh")
        lifecycle.write_daemon_state(state, memcard_home=isolated)
        monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(
            200, json={"pid": 105}, request=httpx.Request("GET", url)))
        return state
    monkeypatch.setattr(httpx, "post", shutdown)
    monkeypatch.setattr(lifecycle, "ensure_daemon_running", start)
    assert "Applied restart_daemon" in invoke("--fix")
    assert sc.live_state(isolated).port == 8793


def test_wal_mode_without_side_effects(isolated):
    isolated.mkdir()
    db = isolated / "index.db"
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        conn.execute("CREATE TABLE example(id INTEGER)")
    before = db.read_bytes()
    assert find("ledger.sqlite").meta["journal_mode"] == "wal"
    assert list(isolated.iterdir()) == [db] and db.read_bytes() == before


def test_git_without_binary(tmp_path, monkeypatch):
    from episodic_ctx.harnesses import git_context
    monkeypatch.setattr(git_context, "_git", Mock(side_effect=FileNotFoundError))
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/HEAD").write_text("ref: refs/heads/checks/fixture\n")
    item = find("ledger.sqlite", cwd=tmp_path)
    assert item.meta["branch"] == "checks/fixture" and item.meta["project_id"]


def test_repair_continues_after_failed_action(isolated, monkeypatch):
    monkeypatch.setattr(repair, "_runtime", Mock(side_effect=PermissionError("private-path")))
    adapter = ClaudeCodeAdapter()
    adapter.install(enable_app=True)
    adapter.settings_path.unlink()
    result = repair.apply_repairs()
    assert result["applied"] == ["repair_installed_hooks"]
    assert result["skipped"] == [{"action": "ensure_home_runtime", "reason": "PermissionError"}]
    assert "memcard hook claude stop" in adapter.settings_path.read_text("utf8")
    assert not (Path.home() / ".codex").exists()


def test_active_wal_preview(isolated):
    isolated.mkdir()
    with closing(sqlite3.connect(isolated / "index.db")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE example(id INTEGER)")
        before = {p: p.read_bytes() for p in isolated.iterdir()}
        repair.apply_repairs(dry_run=True)
        assert before == {p: p.read_bytes() for p in isolated.iterdir()}


def test_global_bilingual_plugin(isolated):
    adapter = AntigravityAdapter()
    adapter.install(memcard_command=str(isolated / "missing.exe"), lang="bilingual")
    adapter.plugin_json_path.unlink()
    repair.apply_repairs()
    assert " / " in json.loads(adapter.plugin_json_path.read_text("utf8"))["description"]
    assert find("hooks.antigravity").severity == "ok"


async def test_get_and_scope(env):
    _, manager, client, p = env
    response = await client.get(API)
    assert "redacted_bundle" in response.json()
    assert (await client.get(API, params={"cwd": "X:/untrusted"})).status_code == 422
    assert (await client.get(API + "?project_id=invalid")).status_code == 404
    scope = manager.init_project(p["cwd"])
    assert (await client.get(API, params={"project_id": scope.project_id})).status_code == 200


async def test_post_strict_and_csrf(env, monkeypatch):
    _, manager, client, _ = env
    online(manager.memcard_home, monkeypatch, "old")
    path = API + "/fix"
    for bad in ({"actions": ["unknown"]}, {"cwd": "bad"}, {"dry_run": 1}):
        assert (await client.post(path, json=bad)).status_code == 422
    result = (await client.post(path, json={})).json()
    assert result["requires_cli"][0]["command"] == "memcard daemon restart"
    assert result["applied"] == ["ensure_home_runtime"]
    httpx.post.assert_not_called()
    del client.headers["X-MemCard-Token"]
    assert (await client.post(path, json={})).status_code == 403


async def test_app_bridge(isolated):
    result = await dispatch_app_api("GET", API, memcard_home=str(isolated))
    assert result["report"]["items"]
    preview = await dispatch_app_api("POST", API + "/fix", {"dry_run": True}, memcard_home=str(isolated))
    assert preview["dry_run"] and preview["requires_cli"]


def test_drawer():
    run_panel(r"""
    assert.ok(diag('panel').hidden);
    const requests=[];
    window.MEMCARD_BRIDGE.request=async(path,opt)=>{
      requests.push(path);
      const data={report:{overall:'warn',fixable_actions:['restart_daemon'],
        items:[{severity:'warn',title_en:'Service',title_zh:'后台服务',detail_en:'Old',detail_zh:'旧版'}]},
        redacted_bundle:{schema:'safe'}};
      if(opt.method==='POST'){
        assert.equal(path,'/api/v1/diagnostics/fix');
        Object.assign(data,{applied:[],skipped:[],requires_cli:[{command:'memcard daemon restart'}]});
      }
      return data;
    };
    await $('diagnostics-btn').onclick();
    assert.ok(!diag('panel').hidden && requests[0].startsWith('/api/v1/diagnostics?'));
    const checkLang=()=>assert.ok(content(diag('list')).includes(lang==='zh'?'后台服务':'Service'));
    checkLang();$('lang-toggle').onclick();checkLang();
    await diag('fix-btn').onclick();
    assert.ok(diag('result').textContent.includes('memcard daemon restart'));
    await diag('copy-btn').onclick();
    assert.ok(!diag('bundle-pre').hidden && JSON.parse(diag('bundle-pre').textContent).schema==='safe');
    await diag('recheck-btn').onclick();
    assert.equal(requests.length,3);
    diag('close-btn').onclick();assert.ok(diag('panel').hidden);
    """)


async def test_compatibility_gates(isolated):
    check_hook()
    for enabled, count in ((False, 8), (True, 11)):
        server = create_mcp_server(memcard_home=str(isolated), enable_mcp_app=enabled)
        assert len(await server.list_tools()) == count
    html = UI_PANEL_PATH.read_text("utf8")
    assert not any(t in html for t in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("))
    assert html.count("setInterval(") == html.count("window.setInterval(pollOverview,5000)") == 1
    count = 0
    for path in UI_PANEL_PATH.parents[1].rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8-sig"))):
            if isinstance(node, (ast.With, ast.AsyncWith)) and any(
                isinstance(i.context_expr, ast.Call) and
                ast.unparse(i.context_expr.func).split(".")[-1] in ("transaction", "fold_transaction")
                for i in node.items):
                count += 1
                assert not any(isinstance(n, ast.Await) for n in ast.walk(node)), (path, node.lineno)
    assert count >= 40


def test_review_busy_daemon_cannot_lose_state(isolated, monkeypatch):
    online(isolated, monkeypatch)
    monkeypatch.setattr(httpx, "get", Mock(side_effect=httpx.ReadTimeout("slow")))
    path = isolated / "daemon.json"
    before = path.read_bytes()
    with lifecycle.daemon_lease(isolated) as acquired:
        assert acquired
        result = repair.apply_repairs(allow_cli_actions=True, requested_actions=["clean_stale_daemon_state"])
    assert path.read_bytes() == before
    assert result["skipped"] == [{"action": "clean_stale_daemon_state", "reason": "BlockingIOError"}]


def test_review_live_token_recovery(isolated, monkeypatch):
    state = online(isolated, monkeypatch)
    repair.apply_repairs(requested_actions=["ensure_home_runtime"])
    assert (isolated / "local.token").read_text() == state.token
    assert not repair.apply_repairs()["applied"]


def test_review_foreign_loopback_not_install_evidence():
    adapter = ClaudeCodeAdapter()
    adapter.settings_path.parent.mkdir()
    hook = {"type": "http", "url": "http://127.0.0.1:8788/internal/hook/stop"}
    data = json.dumps({"hooks": {"Stop": [{"hooks": [hook]}]}})
    adapter.settings_path.write_text(data)
    assert find("hooks.claude").severity == "info"
    repair.apply_repairs()
    assert adapter.settings_path.read_text() == data
    assert not (Path.home() / ".claude.json").exists()


def test_review_codex_mixed_flags_and_unrelated_http():
    adapter = CodexAdapter()
    adapter.install(enable_app=True)
    path = adapter.config_toml_path
    path.write_text(path.read_text("utf8").replace(
        "hooks = true", "hooks = false\ncodex_hooks = true"), "utf8")
    data = json.loads(adapter.hooks_path.read_text("utf8"))
    foreign = {"type": "http", "url": "http://127.0.0.1:8989/internal/hook/stop"}
    data["hooks"]["Stop"].append({"hooks": [foreign]})
    adapter.hooks_path.write_text(json.dumps(data), "utf8")
    assert find("hooks.codex").severity == "fail"
    assert "repair_installed_hooks" in repair.apply_repairs()["applied"]
    assert find("hooks.codex").severity == "ok"
    assert foreign["url"] in adapter.hooks_path.read_text("utf8")
    assert "--app" in path.read_text("utf8")


def test_review_http_no_live_service_preserves_mode():
    adapter = ClaudeCodeAdapter()
    adapter.install(http_hook=True, token="dummy")
    path = adapter.settings_path
    data = json.loads(path.read_text("utf8"))
    del data["hooks"]["Stop"]
    path.write_text(json.dumps(data), "utf8")
    original = path.read_bytes()
    result = repair.apply_repairs(requested_actions=["repair_installed_hooks"])
    assert result["skipped"] and path.read_bytes() == original


def test_review_hardlink_target_refused(tmp_path, monkeypatch):
    adapter = CodexAdapter()
    adapter.install()
    adapter.hooks_path.write_text("{}", "utf8")
    other = tmp_path / "protected"
    try:
        other.hardlink_to(adapter.hooks_path)
    except PermissionError:
        # Restricted Windows jobs may deny link creation. Exercise the same
        # st_nlink check there and run with real links in the full host suite.
        import os
        other.write_bytes(adapter.hooks_path.read_bytes())
        stat = Path.stat
        def linked(path, *args, **kwargs):
            result = stat(path, *args, **kwargs)
            if path != adapter.hooks_path:
                return result
            fields = list(result)
            fields[3] = 2
            return os.stat_result(fields)
        monkeypatch.setattr(Path, "stat", linked)
    result = repair.apply_repairs(requested_actions=["repair_installed_hooks"])
    assert result["skipped"] and other.read_bytes() == adapter.hooks_path.read_bytes() == b"{}"


def test_review_invalid_environment_name(isolated):
    isolated.mkdir()
    (isolated / "config.yaml").write_text('models:\n  primary:\n    api_key_env: "name\\0x"')
    assert find("config.yaml").severity == "fail"
    assert find("safety.recursion_breaker").severity == "ok"


@pytest.mark.parametrize("flag", ["--json", "--report-json", "--bundle"])
def test_review_byok_endpoint_not_echoed(isolated, flag):
    isolated.mkdir()
    (isolated / "config.yaml").write_text(
        "backend: {provider: byok_http}\nmodels:\n  primary:\n"
        "    base_url: https://person:private-pass@example.org/private-path?secret=private-query\n")
    text = invoke(flag)
    assert all(s not in text for s in ("private-pass", "private-path", "private-query"))
    httpx.get.assert_not_called()


def test_review_cli_machine_preview(isolated):
    result = json.loads(invoke("--fix", "--dry-run", "--report-json"))
    assert result["repairs"]["dry_run"] and result["repairs"]["planned"]
    assert not isolated.exists()


async def test_review_bridge_no_bootstrap_on_broken_config(isolated):
    isolated.mkdir()
    (isolated / "config.yaml").write_text("backend: [")
    snapshot = {p: p.read_bytes() for p in isolated.iterdir()}
    data = await dispatch_app_api("GET", API, memcard_home=str(isolated))
    assert next(i for i in data["report"]["items"] if i["id"] == "config.yaml")["severity"] == "fail"
    await dispatch_app_api("POST", API + "/fix", {"dry_run": True}, memcard_home=str(isolated))
    assert snapshot == {p: p.read_bytes() for p in isolated.iterdir()}


async def test_review_bridge_missing_home(isolated):
    data = await dispatch_app_api("GET", API, memcard_home=str(isolated))
    assert "start_daemon" in data["report"]["fixable_actions"]
    assert not isolated.exists()
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await dispatch_app_api("GET", API + "?project_id=bad", memcard_home=str(isolated))
    assert exc.value.response.status_code == 404 and not isolated.exists()


async def test_review_bridge_scope(env, monkeypatch):
    _, manager, _, p = env
    scope = manager.init_project(p["cwd"])
    home = str(manager.memcard_home)
    monkeypatch.setattr(sc.subprocess, "Popen", Mock(side_effect=AssertionError))
    data = await dispatch_app_api("POST", API + "/fix", {"project_id": scope.project_id, "dry_run": True},
                                  memcard_home=home)
    assert data["dry_run"] and data["requires_cli"]
    sc.subprocess.Popen.assert_not_called()
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await dispatch_app_api("GET", API + "?project_id=" + scope.project_id + "&branch=bad", memcard_home=home)
    assert exc.value.response.status_code == 404


async def test_review_http_action_subset(env):
    _, manager, client, _ = env
    adapter = CodexAdapter()
    adapter.install()
    adapter.hooks_path.unlink()
    result = (await client.post(API + "/fix", json={"actions": ["ensure_home_runtime"]})).json()
    assert result["applied"] == ["ensure_home_runtime"]
    assert not adapter.hooks_path.exists()
    assert (manager.memcard_home / "local.token").exists()
    assert (await client.post(API + "/fix?cwd=anything", json={})).status_code == 422
    assert (await client.post(API + "/fix", json={"actions": []})).json()["applied"] == []
    assert (await client.post(API + "/fix", json={"project_id": "bad"})).status_code == 404


async def test_review_http_legacy_projection(env):
    _, manager, client, _ = env
    (manager.memcard_home / "config.yaml").write_text(
        "backend: {provider: byok_http}\nmodels:\n  primary:\n    model: secret-model-name\n")
    data = (await client.get(API)).json()
    assert len(data["report"]["legacy_checks"]) == 6
    assert "secret-model-name" not in json.dumps(data)
    assert "legacy_checks" not in data["redacted_bundle"]


def test_review_drawer_action_scope_and_clipboard_race():
    run_panel(r"""
    let n=0, reject;
    Object.defineProperty(globalThis,'navigator',{configurable:true,value:{
      clipboard:{writeText(){return new Promise((_,fail)=>{reject=fail})}}
    }});
    window.MEMCARD_BRIDGE.request=async(path,opt)=>{
      n++;
      if(opt.method==='POST'){
        assert.deepEqual(JSON.parse(opt.body).actions,['ensure_home_runtime']);
        assert.equal(JSON.parse(opt.body).project_id,'p');
      }
      return {report:{overall:'ok',fixable_actions:['ensure_home_runtime'],items:[]},
              redacted_bundle:{schema:'safe',revision:n}};
    };
    await diag('btn').onclick();
    const pending=diag('copy-btn').onclick();
    await diag('fix-btn').onclick();
    reject(Error('denied'));
    await pending;
    assert.equal(n,2);
    assert.equal(diag('bundle-pre').hidden,true);
    const retry=diag('copy-btn').onclick();
    reject(Error('denied'));
    await retry;
    assert.equal(JSON.parse(diag('bundle-pre').textContent).revision,2);
    """)


def test_audit_antigravity_repair_does_not_hardcode_default_memcard_home(tmp_path):
    user = tmp_path / "DefaultHomeUser"
    user.mkdir()
    default_home = user / ".memcard"
    adapter = AntigravityAdapter(home_dir=user)
    adapter.install(memcard_command=sys.executable, lang="en", memcard_home=None)
    assert "env" not in json.loads(adapter.mcp_config_path.read_text("utf8"))["mcpServers"]["memcard"]
    adapter.hooks_path.unlink()
    result = repair.apply_repairs(
        home_dir=user, memcard_home=default_home,
        allow_cli_actions=False, requested_actions=["repair_installed_hooks"],
    )
    assert result["applied"] == ["repair_installed_hooks"]
    assert "env" not in json.loads(adapter.mcp_config_path.read_text("utf8"))["mcpServers"]["memcard"]


def test_audit_short_username_redaction_preserves_english_words(tmp_path):
    short_user = tmp_path / "li"
    short_user.mkdir()
    mc_home = tmp_path / "mc_home"
    report = sc.run_diagnostics(home_dir=short_user, memcard_home=mc_home, cwd=short_user, preview=True)
    report.items[0].detail_en += r" extra path D:\work\li\repo"
    bundle = sc.build_redacted_bundle(report, home_dir=short_user, memcard_home=mc_home, project_root=short_user)
    details = {item["id"]: item["detail_en"] for item in bundle["items"]}
    assert "Valid settings or defaults." in details["config.yaml"]
    assert "CLI" in details["cli.claude"]
    assert "initialized" in details["ledger.sqlite"]
    assert r"D:\work\<USER>\repo" in details[report.items[0].id]


def test_audit_cli_bundle_existing_output_friendly_error(isolated, tmp_path):
    target = tmp_path / "already_exists.json"
    target.write_text("keep", encoding="utf8")
    res = CliRunner().invoke(app, ["doctor", "--cwd", str(Path.home()), "--bundle", "-o", str(target)])
    assert res.exit_code != 0
    assert "already exists" in (res.output or "")
    assert target.read_text("utf8") == "keep"
