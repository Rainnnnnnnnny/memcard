import sys
from unittest.mock import patch

import pytest

from episodic_ctx.config import AppConfig, BackendConfig
from episodic_ctx.llm.backends import AntigravityBackend, BackendError, create_backend
from test_v03_backends_and_quota import fake_cli, messages


@pytest.mark.asyncio
async def test_antigravity_backend_runs_unmodified_agy_cli_with_guardrails(tmp_path, monkeypatch):
    cfg = fake_cli(
        tmp_path,
        monkeypatch,
        "assert sys.argv[1:3]==['-p','--model']\nprint(json.dumps(dict(ok=True)))",
    )
    cfg.antigravity_binary = sys.executable
    result = await AntigravityBackend(cfg).complete_json(messages, tier="primary")
    assert result.data["ok"] and result.backend_name == "antigravity" and result.model == "pro"


@pytest.mark.asyncio
async def test_antigravity_backend_raises_clear_error_when_agy_missing():
    driver = AntigravityBackend(BackendConfig(antigravity_binary="absent-agy-test"))
    with pytest.raises(BackendError, match="memcard_commit_card"):
        await driver.complete_json([{"role": "user", "content": "hi"}], tier="lightweight")


@pytest.mark.asyncio
async def test_antigravity_backend_probe_checks_only_local_agy_binary_zero_network(monkeypatch):
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "localhost:9999")
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "must-never-be-read")
    with patch("httpx.AsyncClient") as http_client:
        present = await AntigravityBackend(BackendConfig(antigravity_binary=sys.executable)).probe()
        assert present.available and present.detail == "agy" and present.binary_path == sys.executable

        absent = await AntigravityBackend(BackendConfig(antigravity_binary="absent-agy-test")).probe()
        assert not absent.available and "native MCP commit" in absent.detail
        http_client.assert_not_called()


def test_backend_factory_compliance_hard_lock_blocks_external_harnesses_and_proxy(monkeypatch):
    cfg = AppConfig()
    monkeypatch.delenv(cfg.models.primary.api_key_env, raising=False)

    def make(host=None):
        return create_backend(cfg, llm_client=None, preferred_harness=host)

    # Explicit subscription providers strictly reject mismatched external harnesses and /v1/* proxy.
    for prov, own_host, disallowed in (
        ("antigravity", "antigravity", ("codex", "claude_code", "proxy")),
        ("claude_cli", "claude_code", ("codex", "antigravity", "proxy")),
        ("codex_cli", "codex", ("claude_code", "antigravity", "proxy")),
    ):
        cfg.backend.provider = prov
        assert make(own_host).name == prov
        assert make(None).name == prov
        for external in disallowed:
            with pytest.raises(ValueError, match="external harness"):
                make(external)

    # provider="auto": strict Zero-Cross-Host isolation across all three hosts and proxy.
    cfg.backend.provider = "auto"
    cfg.backend.claude_binary = "absent-claude-test"
    cfg.backend.codex_binary = "absent-codex-test"
    cfg.backend.antigravity_binary = sys.executable
    monkeypatch.setattr("shutil.which", lambda b: b if b == sys.executable else None)

    assert make("antigravity").name == "antigravity"
    assert make(None).name == "byok_http"
    assert make("codex").name == "byok_http"
    assert make("claude_code").name == "byok_http"
    assert make("proxy").name == "byok_http"

    # Claude present only -> claude_code uses claude_cli; codex / antigravity / proxy NEVER borrow it.
    cfg.backend.claude_binary = "claude"
    cfg.backend.codex_binary = "absent-codex-test"
    cfg.backend.antigravity_binary = "absent-agy-test"
    monkeypatch.setattr("shutil.which", lambda b: b if b == "claude" else None)
    assert make("claude_code").name == "claude_cli"
    assert make("codex").name == "byok_http"
    assert make("antigravity").name == "byok_http"
    assert make("proxy").name == "byok_http"

    # Codex present only -> codex uses codex_cli; claude_code / antigravity / proxy NEVER borrow it.
    cfg.backend.claude_binary = "absent-claude-test"
    cfg.backend.codex_binary = "codex"
    monkeypatch.setattr("shutil.which", lambda b: b if b == "codex" else None)
    assert make("codex").name == "codex_cli"
    assert make("claude_code").name == "byok_http"
    assert make("antigravity").name == "byok_http"
    assert make("proxy").name == "byok_http"

    # Explicit BYOK API key still wins for all harnesses.
    cfg.backend.antigravity_binary = sys.executable
    cfg.models.primary.api_key_override = "fake-key"
    assert make("antigravity").name == "byok_http"
    assert make("codex").name == "byok_http"


@pytest.mark.asyncio
async def test_scoped_engine_blocks_explicit_cross_host_provider_without_breaking_session_start(tmp_path):
    import httpx
    from episodic_ctx.config import build_memcard_default_config
    from episodic_ctx.daemon.routes_hooks import scoped_engine
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.proxy.server import create_app
    from episodic_ctx.storage.scope import ScopeManager

    cfg = build_memcard_default_config(memcard_home=tmp_path / "home")
    cfg.backend.provider = "codex_cli"
    engine = EpisodicEngine(cfg)
    manager = ScopeManager(engine.repo, memcard_home=tmp_path / "home")
    work = tmp_path / "proj"
    work.mkdir()
    scope = manager.init_project(work)
    manager.add_pinned_rule(scope, "Never cross-host call codex_cli from Antigravity")
    try:
        view = scoped_engine(engine, manager, scope, harness="antigravity")
        assert view.backend.name == "blocked_cross_host"
        assert view.consolidator.backend is view.backend
        probe = await view.backend.probe()
        assert not probe.available and "external harness" in probe.detail
        with pytest.raises(RuntimeError, match="external harness"):
            await view.backend.complete_json([{"role": "user", "content": "hi"}], tier="lightweight")

        # Zero-LLM SessionStart handoff injection still works cleanly for Antigravity.
        app = create_app(cfg, engine=engine, scope_manager=manager)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            resp = (
                await client.post(
                    "/internal/hook/session-start",
                    json=dict(cwd=str(work), harness="antigravity", external_session_id="ag-1"),
                )
            ).raise_for_status().json()
            assert "Never cross-host call codex_cli from Antigravity" in resp["inject_text"]
    finally:
        await engine.aclose()


@pytest.mark.asyncio
async def test_standalone_proxy_app_uses_byok_even_when_subscription_clis_exist(tmp_path, monkeypatch):
    from episodic_ctx.config import build_memcard_default_config
    from episodic_ctx.proxy.server import create_app

    cfg = build_memcard_default_config(memcard_home=tmp_path / "home")
    cfg.backend.provider = "auto"
    monkeypatch.delenv(cfg.models.primary.api_key_env, raising=False)
    monkeypatch.setattr("shutil.which", lambda b: b if b in ("claude", "codex", "agy") else None)

    app = create_app(cfg)
    try:
        assert app.state.engine.backend.name == "byok_http"
    finally:
        await app.state.engine.aclose()
