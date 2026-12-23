"""Regression cases for v0.3.2 audit fa258d8028."""
import re

import httpx
import pytest

from episodic_ctx.mcp_server.app_bridge import commit_card_direct, commit_native_card, dispatch_app_api
from episodic_ctx.mcp_server.server import overview
from test_v03_daemon_mcp_ui import env
from test_v03_stage23_ux_and_windows_polish import run_panel


async def test_meter_tracks_visible_session_even_after_fold(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    sid, shell = [e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", k).session_id
                  for k in ("current", "shell")]

    def meter():
        e.repo.update_session_host_tokens(shell, context_tokens=200000, context_window=400000,
                                          host_model="shell", total_tokens=200000)
        return overview(e, m, s)["branch_context"]

    empty = meter()
    assert empty["current_session_id"] is None and empty["current_context_tokens"] == 200000
    e.repo.append_turn(sid, "hello", "world")
    e.repo.update_session_host_tokens(sid, context_tokens=10000, context_window=100000, host_model="active")
    for folded in (False, True):
        if folded:
            await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="test", source_harness="codex", session_id=sid))
        x = meter()
        assert x["current_session_id"] == sid and x["total_main_tokens"] >= 200000
        assert x["host_model"] == "active" and x["context_window_tokens"] == 100000
        assert x["current_context_tokens"] == x["active_sessions"][0]["current_context_tokens"]
        assert x["context_usage_pct"] == x["current_context_tokens"] / 1000


async def test_refold_failure_infers_audit_owner(env, monkeypatch):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    sid = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "a").session_id
    e.repo.append_turn(sid, "hello", "world")
    await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="test", source_harness="codex", session_id=sid))

    async def fail(*args, **kwargs):
        raise TimeoutError("secret")

    monkeypatch.setattr(type(e), "refold_episode", fail)
    r = await c.post("/api/v1/tools/memcard_refold", json=dict(cwd=p["cwd"], episode_id="ep_001"))
    assert r.status_code == 504 and "secret" not in r.text
    detail = r.json()["detail"]
    assert detail["harness"] == "codex"
    assert detail["audit_id"] == e.repo.list_audit_events(sid, event_type="fold_failed")[0]["id"]


@pytest.mark.parametrize("status", [422, 502, 504])
@pytest.mark.parametrize("native", [True, False])
async def test_app_error_detail_without_replay(monkeypatch, tmp_path, status, native):
    calls = []

    async def respond(self, method, url, **kwargs):
        calls.append(method)
        return httpx.Response(status, json={"detail": {"code": "test_detail"}},
                              request=httpx.Request(method, url))

    monkeypatch.setattr(httpx.AsyncClient, "request", respond)
    opts = dict(daemon_url="http://127.0.0.1", memcard_home=str(tmp_path))
    with pytest.raises(httpx.HTTPStatusError, match=f"{status}.*test_detail"):
        if native:
            await commit_native_card({}, **opts)
        else:
            await dispatch_app_api("POST", "/api/v1/tools/memcard_refold", {}, **opts)
    assert calls == ["POST"]


async def test_native_samples_skip_tags_and_keep_full_audit(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    m.add_pinned_rule(s, "rule")
    req = dict(cwd=p["cwd"], harness="antigravity", external_session_id="window")
    url = "/internal/hook/pre-invocation"
    sid = (await c.post(url, json=req)).json()["session_id"]
    for i in range(1, 16):
        msg = f'<USER_REQUEST>\n<text lang="zh">问题{i}</text>补充</USER_REQUEST>'
        e.repo.append_turn(sid, msg, "ok", prose_token_estimate=1000)
    text = (await c.post(url, json=req)).json()["inject_text"]
    assert "turn_range=[1, 15]" in text
    assert re.findall(r'\[T(\d+)\] "([^"]+)"', text) == [(str(i), f"问题{i}") for i in range(4, 16)]
    assert e.repo.list_audit_events(sid, event_type="native_nudge")[0]["payload"]["turn_ids"] == list(range(1, 16))


def test_fold_choice_survives_refresh_only_while_valid():
    run_panel(r"""
    snapshot.branch_context.active_sessions.push({session_id:'s1',active_turns:2,source_harness:'antigravity'});
    Object.assign(snapshot,{can_auto_fold:true,fold_session_id:null,fold_candidates:['s0','s1']});
    function redraw(data){
      renderOverview({...data});
      const nodes=$('branch-context-status').children;
      return [nodes.find(n=>n.tag==='select'),nodes.find(n=>n.textContent==='Fold Now')];
    }
    const [first]=redraw(snapshot);
    first.value='s1';first.onchange();
    const [again,fold]=redraw(snapshot);
    assert.equal(again.value,'s1'); assert.ok(!fold.disabled);
    redraw({...snapshot,fold_candidates:[]});
    const [reset,off]=redraw(snapshot);
    assert.equal(reset.value,''); assert.ok(off.disabled);
    reset.value='s1';reset.onchange();
    assert.ok(redraw({...snapshot,git_branch:'other'})[1].disabled);
    """)


async def test_recently_updated_frozen_session_cannot_override_active(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    frozen, live = [e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", k).session_id
                    for k in ("past", "live")]
    e.repo.append_turn(frozen, "past", "done")
    await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="test", session_id=frozen))
    e.repo.append_turn(live, "current", "ok", prose_token_estimate=7, io_token_estimate=3)
    e.repo.update_session_host_tokens(frozen, context_tokens=200000, host_model="past")
    x = overview(e, m, s)["branch_context"]
    assert x["current_session_id"] == live and x["current_context_tokens"] == 10
    assert x["host_model"] != "past" and not x["rhythm_fold_recommended"]


async def test_antigravity_gemini_context_window_defaults_to_512k(env):
    from episodic_ctx.mcp_server.server import infer_model_context_window

    assert infer_model_context_window("gemini-4-neon-xhigh", harness="antigravity") == 512_000
    assert infer_model_context_window("gemini-4-neon-xhigh[1m]", harness="antigravity") == 1_000_000
    assert infer_model_context_window("gemini-4-neon-xhigh") == 1_000_000

    e, m, _, p = env
    s = m.init_project(p["cwd"])
    sid = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "ag-512k").session_id
    e.repo.append_turn(sid, "hello", "world")
    e.repo.update_session_host_tokens(sid, context_tokens=256_000, host_model="gemini-4-neon-xhigh")
    bc = overview(e, m, s)["branch_context"]
    assert bc["context_window_tokens"] == 512_000
    assert bc["context_window_source"] == "model_inferred"
    assert bc["context_usage_pct"] == 50.0
