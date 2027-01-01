"""Offline M4 integration checks using the production HTTP routers and SQLite."""
import io
import json
import sys
import urllib.request
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from episodic_ctx import __version__, hook_entry
from episodic_ctx.config import EnhancedModeProfile
from episodic_ctx.daemon.lifecycle import companion_config
from episodic_ctx.harnesses.base import strip_memcard_context
from episodic_ctx.harnesses.claude_code import ClaudeCodeAdapter
from episodic_ctx.modes import resolve_mode
from episodic_ctx.storage.fold_lease import active_id, issue_lease
from episodic_ctx.storage.scope import text_sha256
from test_v04_m2_rollover import Case, env, isolated
from test_v04_m3_fold_lease_and_error_stub import COMMIT, UNFOLD, seed, status

URL = "/api/v1/modes"
AG = "antigravity"


async def switch(x, mode="enhanced", host=AG, scope="harness"):
    response = await x.c.put(URL, json=dict(mode=mode, harness=host, scope=scope, project_id=x.s.project_id))
    return response.raise_for_status().json()


async def pre(x, name="mother"):
    response = await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness=AG, external_session_id=name))
    return response.raise_for_status().json()["inject_text"]


async def test_modes_contract_and_persistence(env, isolated):
    x = Case(env)
    home = x.m.memcard_home
    path = home / "config.yaml"
    original = dict(backend=dict(provider="auto"), orchestration=dict(rhythm_enabled=False),
                    models=x.e.config.models.model_dump(mode="json"), daemon=dict(port=8787), other="keep")
    path.write_text(yaml.safe_dump(original), encoding="utf8")
    body = dict(mode="enhanced", harness=AG, scope="harness")
    assert (await x.c.put(URL, json=body, headers={"X-MemCard-Token":"bad"})).status_code == 403
    for invalid in [dict(harness="proxy"), dict(mode="pro"), dict(scope="bogus"),
                    dict(scope="project_harness"), dict(scope="project_harness", project_id="bad")]:
        assert (await x.c.put(URL, json=body | invalid)).status_code == 422
    before = (await x.c.get(x.base + "/overview")).json()
    assert before["mode_state"]["harnesses"][AG]["source"] == "default"
    assert (await switch(x))["harnesses"][AG]["source"] == "harness"
    after = (await x.c.get(x.base + "/overview")).json()
    assert before["state_version"] != after["state_version"]
    assert after["mode_state"] == (await x.c.get(URL, params=dict(project_id=x.s.project_id))).json()
    state = await switch(x, "standard", scope="project_harness")
    assert state["harnesses"][AG]["source"] == "project_harness"
    restored = companion_config(home)
    assert resolve_mode(restored, AG, x.s.project_id).effective_mode == "standard"
    assert resolve_mode(restored, AG, "other").effective_mode == "enhanced"
    assert (await switch(x, scope="project_harness"))["harnesses"][AG]["source"] == "harness"
    saved = yaml.safe_load(path.read_text(encoding="utf8"))
    assert all(saved[k] == v for k, v in original.items())


async def test_d5_and_gate0(env, isolated, tmp_path):
    x = Case(env)
    for n in (0, 3, True):
        with pytest.raises(ValueError):
            EnhancedModeProfile(max_concurrent_workers=n)
    x.e.backend.offline = True
    assert (await switch(x, host="codex"))["harnesses"]["codex"]["downgrade_reason"] == "backend_unavailable"
    cfg = x.e.config
    cfg.modes.active = "enhanced"
    cfg.modes.enhanced.executors.claude_code = cfg.modes.enhanced.executors.codex = "subagent_inherit"
    hosts = (await x.c.get(URL)).json()["harnesses"]
    assert hosts["claude_code"]["downgrade_reason"] == "gate0_unverified"
    assert hosts["codex"]["downgrade_reason"] == "requires_app_mode"
    assert hosts["codex"]["configured_mode"] == "enhanced" and hosts["codex"]["effective_mode"] == "standard"
    (tmp_path / ".codex").mkdir(exist_ok=True)
    (tmp_path / ".codex/config.toml").write_text('[mcp_servers.memcard]\nargs=["mcp","--app","--harness","codex"]')
    assert resolve_mode(cfg, "codex").effective_mode == "enhanced"


@pytest.mark.parametrize("event", ["stop", "session-start", "pre-invocation"])
def test_r15_r22_short_circuit(event, isolated, monkeypatch, capsys):
    data = dict(conversationId="child", rootConversationId="root")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(data)))
    access = Mock(side_effect=AssertionError)
    monkeypatch.setattr(urllib.request, "urlopen", access)
    monkeypatch.setattr(Path, "read_text", access)
    assert hook_entry.run_hook_cli([AG, event]) == 0
    assert json.loads(capsys.readouterr().out) == ({"decision":"allow"} if event == "stop" else {})
    access.assert_not_called()


async def pressured(x, name="mother"):
    x.e.config.orchestration.rhythm_enabled = True
    x.e.rhythm_estimator.lock("engineering", t_hat=4., k_hat=4000.)
    await x.start(name, AG)
    sid = seed(x, name, AG)
    x.repo.append_turn(sid, "four", "ok")
    return sid


async def test_standard_and_global_limit(env, isolated):
    x = Case(env)
    sid = await pressured(x)
    prompt = await pre(x)
    assert "FOLD REQUIRED" in prompt and "invoke_subagent" not in prompt and not active_id(x.repo, sid)
    await switch(x)
    x.e._in_flight_folds.update({"a","b"})
    other = await pressured(x, "other")
    assert not await pre(x, "other") and not active_id(x.repo, other)
    x.e._in_flight_folds.clear()
    assert "invoke_subagent" in await pre(x, "other")


@pytest.mark.parametrize("policy", ["cancel", "drain"])
async def test_r30_r21_downgrade_and_stale_head(env, isolated, policy):
    x = Case(env)
    x.e.config.handoff.on_downgrade = policy
    await switch(x)
    sid = await pressured(x)
    before = x.m.load_branch_state(x.s)
    prompt = await pre(x)
    key = active_id(x.repo, sid)
    assert key and key.startswith("fls_")
    for term in ('Model="inherit"', "lease="+key, "EnableWriteTools=False", "memcard_commit_card",
                 'memcard_unfold(episode_id="active", lease=', "[Author Intent Notes]", "[T#]", "first-person"):
        assert term in prompt
    assert not await pre(x)
    worker = x.session("worker", AG)
    x.repo.mark_session_internal_worker(worker)
    args = dict(cwd=x.cwd, lease=key)
    (await x.c.post(UNFOLD, json=args | dict(episode_id="active"))).raise_for_status()
    assert status(x, key) == "CLAIMED"
    await x.prepare(sid, target_harness="codex")
    x.e._in_flight_folds.add(sid)
    assert (await x.c.get(URL)).json()["active_folds_count"] == 1
    x.e._in_flight_folds.clear()
    await switch(x, "standard")
    payload = args | dict(topic="saved", confirmed=["unique conclusion"], state_snapshot="bad")
    result = await x.c.post(COMMIT, json=payload)
    if policy == "cancel":
        assert status(x, key) == "FAILED" and result.status_code == 422
    else:
        assert result.raise_for_status().json()["card"]["episode_id"] == "ep_001"
        assert status(x, key) == "COMMITTED" and x.m.load_branch_state(x.s) == before
        packet = await x.start("next", "codex")
        assert packet["rollover_ticket_id"] and "unique conclusion" in packet["inject_text"]
    assert (await x.c.post(COMMIT, json=payload | dict(topic="changed"))).status_code == 422
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness=AG, external_session_id="worker"))
    await x.e.wait_for_background_tasks()
    assert x.repo.is_session_internal_worker(worker) and not x.repo.get_active_turns(worker)


@pytest.mark.parametrize("host", ["claude_code", "codex"])
async def test_silent_primary(env, isolated, host, monkeypatch):
    x = Case(env)
    x.e.rhythm_estimator.lock("engineering", t_hat=4., k_hat=4000.)
    monkeypatch.setattr("episodic_ctx.harnesses.codex.CodexAdapter.parse_incremental_turns",
                        ClaudeCodeAdapter.parse_incremental_turns)
    assert (await switch(x, host=host))["harnesses"][host]["effective_mode"] == "enhanced"
    from episodic_ctx.daemon import routes_hooks
    real = routes_hooks.fold_branch
    calls = []

    async def observe(*args, **kwargs):
        calls.append((args[4].complexity, kwargs["enforce_safe_prefix"]))
        return await real(*args, **kwargs)

    monkeypatch.setattr(routes_hooks, "fold_branch", observe)
    issue_lease(x.m, x.s, seed(x, "busy"))
    x.e._in_flight_folds.add("other")
    for name in ("blocked", "free"):
        response = await x.c.post("/internal/hook/stop", json=env[3] | dict(harness=host, external_session_id=name))
        assert response.json() == {"accepted": True}
        await x.e.wait_for_background_tasks()
        if name == "blocked":
            assert not calls
            x.e._in_flight_folds.clear()
    assert calls == [("high", True)]
    assert x.repo.get_session(x.session("free", host)).episode_count == 1


async def test_canon_changes_and_single_cliff(env, isolated):
    x = Case(env)
    await x.start("mother", AG)
    sid = x.session("mother", AG)
    assert x.repo.get_injected_pinned_sha256(sid) == text_sha256("")
    await switch(x)
    assert not await pre(x)
    for value in ("alpha", "alpha\nbeta", "alpha\ngamma", "gamma", ""):
        x.m.save_project_pinned_canon(x.s, value)
        text = await pre(x)
        assert ("CANON UPDATED" if value else "CANON CLEARED") in text
        assert value in text and not strip_memcard_context(text) and not await pre(x)
    assert len(x.repo.list_audit_events(sid, event_type="canon_synced")) == 5
    x.m.save_project_pinned_canon(x.s, "unchanged")
    await pre(x)
    x.repo.update_session_host_tokens(sid, context_tokens=120000)
    hint = await pre(x)
    assert "ROLLOVER HINT" in hint and "unchanged" not in hint and not await pre(x)


async def test_combined_packet(env, isolated):
    x = Case(env)
    sid = await pressured(x)
    await switch(x)
    x.m.save_project_pinned_canon(x.s, "latest")
    x.repo.update_session_host_tokens(sid, context_tokens=120001)
    text = await pre(x)
    assert all(term in text for term in ("CANON UPDATED", "ROLLOVER HINT", "FOLD REQUIRED"))
    assert text.count("MEMCARD_CONTEXT_START") == text.count("MEMCARD_CONTEXT_END") == 1
    assert not strip_memcard_context(text) and not await pre(x)


def test_fingerprint_and_version(isolated):
    from episodic_ctx.daemon import lifecycle
    assert __version__ == "0.4.1"
    source = Path(lifecycle.__file__).read_text(encoding="utf8")
    assert '"config.py"' in source and '"modes.py"' in source


async def test_drain_running_silent_fold(env, isolated, monkeypatch):
    import asyncio
    from episodic_ctx.daemon import routes_hooks
    x = Case(env)
    x.e.rhythm_estimator.lock("engineering", t_hat=4., k_hat=4000.)
    await switch(x, host="claude_code")
    started, release = asyncio.Event(), asyncio.Event()
    original = routes_hooks.fold_branch

    async def hold(*args, **kwargs):
        started.set()
        await release.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(routes_hooks, "fold_branch", hold)
    await x.c.post("/internal/hook/stop", json=env[3])
    try:
        await asyncio.wait_for(started.wait(), 5)
        state = await switch(x, "standard", host="claude_code")
        assert state["active_folds_count"] == 1
    finally:
        release.set()
    await x.e.wait_for_background_tasks()
    assert x.repo.get_session(x.session("a", "claude_code")).episode_count == 1
    assert (await x.c.get(URL)).json()["active_folds_count"] == 0


async def test_cancel_rollback_on_write_failure(env, isolated, monkeypatch):
    x = Case(env)
    x.e.config.handoff.on_downgrade = "cancel"
    await switch(x)
    key = issue_lease(x.m, x.s, seed(x, "active", AG))["lease_id"]
    monkeypatch.setattr("episodic_ctx.modes._atomic_write_text", Mock(side_effect=OSError("read only")))
    result = await x.c.put(URL, json=dict(harness=AG, scope="harness", mode="standard"))
    assert result.status_code == 500 and status(x, key) == "ISSUED"
    for config in [x.e.config, companion_config(x.m.memcard_home)]:
        assert resolve_mode(config, AG).effective_mode == "enhanced"


async def test_app_harness_and_status(env, isolated):
    x = Case(env)
    await switch(x, host="codex")
    await pressured(x)
    headers = {"X-MemCard-Harness":"codex"}
    overview = (await x.c.get(x.base + "/overview", headers=headers)).raise_for_status().json()
    assert overview["mode_state"]["current_harness"] == "codex"
    result = await x.c.post("/api/v1/tools/memcard_status", json=dict(cwd=x.cwd))
    assert result.raise_for_status().json()["mode_state"]["harnesses"]["codex"]["effective_mode"] == "enhanced"


async def test_off_and_project_cancel_isolation(env, isolated):
    x = Case(env)
    path = x.m.memcard_home / "config.yaml"
    path.write_text("handoff:\n  on_downgrade: cancel\nmodes:\n  enhanced:\n    canon_sync: off\n    rollover_assist: false\n")
    await switch(x)
    sid = await pressured(x)
    x.m.save_project_pinned_canon(x.s, "never repeat")
    x.repo.update_session_host_tokens(sid, context_tokens=120001)
    text = await pre(x)
    assert "ROLLOVER HINT" not in text and "CANON UPDATED" not in text
    key = active_id(x.repo, sid)
    other = issue_lease(x.m, x.s, seed(x, "other", "codex"))["lease_id"]
    await switch(x, "standard", scope="project_harness")
    assert status(x, key) == "FAILED" and status(x, other) == "ISSUED"


@pytest.mark.parametrize("host,enhanced,count", [
    ("codex", True, 5), ("claude_code", True, 4),
    ("codex", False, 5), ("codex", True, 3),
])
async def test_stop_pressure_without_semantic_close(env, isolated, monkeypatch, host, enhanced, count):
    from episodic_ctx.llm.backends import BackendJSONResult
    x = Case(env)
    if enhanced:
        await switch(x, host=host)
    x.e.config.orchestration.rhythm_enabled = True
    sid = x.session("pressure", host)
    x.e.rhythm_estimator.lock(x.repo.get_session(sid).profile, t_hat=4., k_hat=4266.)
    for i in range(count - 3):
        x.repo.append_turn(sid, "prior", "done")
    monkeypatch.setattr("episodic_ctx.harnesses.codex.CodexAdapter.parse_incremental_turns",
                        ClaudeCodeAdapter.parse_incremental_turns)
    original = x.e.backend.complete_json
    tiers = []

    async def ongoing(messages, *, tier, **kwargs):
        tiers.append(tier)
        if tier == "lightweight":
            return BackendJSONResult(dict(is_close=False, should_fold=False), "mock", "stub")
        return await original(messages, tier=tier, **kwargs)

    monkeypatch.setattr(x.e.backend, "complete_json", ongoing)
    before = x.m.load_branch_state(x.s)
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness=host, external_session_id="pressure"))
    await x.e.wait_for_background_tasks()
    assert len(x.repo.get_active_turns(sid)) == count
    assert "primary" not in tiers
    assert x.m.load_branch_state(x.s) == before
    if enhanced:
        audit = x.repo.list_audit_events(sid, event_type="silent_fold_gate")[0]["payload"]
        assert not audit["should_fold"] and not audit["fallback"]
        assert not x.repo.list_audit_events(sid, event_type="consolidation")


@pytest.mark.parametrize("failure", ["lightweight", "primary"])
async def test_silent_failure_is_audited_without_raw_output(env, isolated, monkeypatch, failure):
    x = Case(env)
    x.e.rhythm_estimator.lock("engineering", t_hat=4., k_hat=4000.)
    await switch(x, host="claude_code")
    original = x.e.backend.complete_json

    async def fail(messages, *, tier, **kwargs):
        if tier == failure:
            raise OSError("private backend details")
        return await original(messages, tier=tier, **kwargs)

    monkeypatch.setattr(x.e.backend, "complete_json", fail)
    await x.c.post("/internal/hook/stop", json=env[3])
    await x.e.wait_for_background_tasks()
    sid = x.session("a", "claude_code")
    event = x.repo.list_audit_events(sid, event_type="silent_fold_error")[0]
    assert event["payload"] == dict(stage="gate" if failure == "lightweight" else "primary", type="OSError")
    assert len(x.repo.get_active_turns(sid)) == 3


@pytest.mark.parametrize("window,model,used,estimated,expected,source,emergency", [
    (258400, "gpt-6.3-astra", 117396, 126889, 258400, "captured", False),
    (258400, "gpt-6.3-astra", 232559, 300000, 258400, "captured", False),
    (258400, "gpt-6.3-astra", 232560, 100, 258400, "captured", True),
    (258400, "", 0, 126889, 258400, "captured", False),
    (0, "gpt-6.3-astra", 126889, 126889, 272000, "model_inferred", False),
    (0, "", 0, 126889, 128000, "config", True),
    (64000, "", 57600, 100, 64000, "captured", True),
])
async def test_stop_session_window(env, isolated, monkeypatch, window, model, used, estimated,
                                   expected, source, emergency):
    from episodic_ctx.harnesses.base import IncrementalParseResult
    from episodic_ctx.llm.backends import BackendJSONResult
    from episodic_ctx.models import Turn

    x = Case(env)
    await switch(x, host="codex")
    sid = x.session("meter", "codex")
    x.repo.update_session_host_tokens(x.session("other"), context_window=512000, context_tokens=500000)
    x.e.rhythm_estimator.lock(x.repo.get_session(sid).profile, t_hat=4., k_hat=4266.)

    def parse(self, path, session_id, **kwargs):
        turns = [Turn(session_id=session_id, turn_id=i, user_content="ongoing", assistant_content="discussion",
                      prose_token_estimate=10, io_token_estimate=estimated-50 if i == 1 else 0)
                 for i in range(1, 6)]
        return IncrementalParseResult(turns, 100, host_context_tokens=used, host_context_window=window,
                                      host_model=model, host_total_tokens=3000000)

    monkeypatch.setattr("episodic_ctx.harnesses.codex.CodexAdapter.parse_incremental_turns", parse)
    original = x.e.backend.complete_json
    tiers = []

    async def backend(messages, *, tier, **kwargs):
        tiers.append(tier)
        if tier == "lightweight":
            return BackendJSONResult(dict(is_close=False, should_fold=False), "mock", "stub")
        return await original(messages, tier=tier, **kwargs)

    monkeypatch.setattr(x.e.backend, "complete_json", backend)
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness="codex", external_session_id="meter"))
    await x.e.wait_for_background_tasks()
    audit = x.repo.list_audit_events(sid, event_type="silent_fold_gate")[0]["payload"]
    assert audit["context_tokens"] == (used or estimated)
    assert audit["context_tokens_source"] == ("captured" if used else "estimated")
    assert audit["context_window_tokens"] == expected
    assert audit["context_window_source"] == source
    assert audit["should_fold"] is emergency and not audit["fallback"]
    assert (audit["trigger_source"] == "safety_guardrail") is emergency
    assert tiers == (["primary"] if emergency else ["lightweight"])
    assert x.repo.get_session(sid).episode_count == int(emergency)
    assert x.e.config.orchestration.context_window_tokens == 128000
    overview = (await x.c.get(x.base + "/overview")).raise_for_status().json()["branch_context"]
    assert overview["context_window_tokens"] == expected and overview["context_window_source"] == source
