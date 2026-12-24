"""Regression cases for v0.3.2 audit fa258d8028."""
import json
import re
from unittest.mock import Mock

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


def test_antigravity_subagent_root_conversation_id_short_circuits_hooks(monkeypatch, capsys):
    import io
    from episodic_ctx.hook_entry import run_hook_cli

    network_called = []

    def fail_if_called(*args, **kwargs):
        network_called.append((args, kwargs))
        raise AssertionError("Subagent hook must not contact daemon")

    monkeypatch.setattr("urllib.request.build_opener", fail_if_called)
    for event, expected_out in (
        ("session-start", "{}"),
        ("pre-invocation", "{}"),
        ("stop", '{"decision":"allow"}'),
    ):
        payload = json.dumps({
            "conversationId": "subagent-cid-1",
            "rootConversationId": "parent-cid-0",
            "cwd": "D:/MemoryTestProject",
            "invocationNum": 0,
        }).encode("utf-8")
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8"))
        rc = run_hook_cli(["antigravity", event])
        assert rc == 0
        assert capsys.readouterr().out.strip() == expected_out
    assert network_called == []


async def test_antigravity_native_fold_renudges_after_meaningful_progress_without_spam(env, monkeypatch):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    m.add_pinned_rule(s, "keep gates")
    e.config.orchestration.rhythm_enabled = True
    e._auto_backend = True
    e._custom_backend = False
    monkeypatch.setattr("episodic_ctx.llm.backends.create_backend", Mock(side_effect=ValueError("no agy")))
    req = dict(cwd=p["cwd"], harness="antigravity", external_session_id="ag-renudge")

    async def pre():
        return (await c.post("/internal/hook/pre-invocation", json=req)).raise_for_status().json()["inject_text"]

    assert "keep gates" in await pre()
    sid = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "ag-renudge").session_id
    e.rhythm_estimator.lock("engineering", t_hat=4.0, k_hat=4000.0)
    for i in range(4):
        e.repo.append_turn(sid, f"turn {i}", "ok", prose_token_estimate=300)
    first = await pre()
    assert "[MEMCARD FOLD REQUIRED]" in first and "turn_range=[1, 4]" in first
    # Immediate retry and small follow-ups (1-3 turns) stay debounced
    assert await pre() == ""
    for i in range(4, 7):
        e.repo.append_turn(sid, f"turn {i}", "ok", prose_token_estimate=300)
        assert await pre() == ""
    # Once another full t_hat step (4 new turns since turn 4 -> turn 8) accumulates, re-nudge once
    e.repo.append_turn(sid, "turn 7", "ok", prose_token_estimate=300)
    second = await pre()
    assert "[MEMCARD FOLD REQUIRED]" in second and "turn_range=[1, 8]" in second
    assert await pre() == ""


def test_panel_html_sticky_header_dedup_card_title_and_cross_host_fold_hint():
    from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH

    html = UI_PANEL_PATH.read_text(encoding="utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html
    assert "html { min-height: 100%;" in html and "body { min-height: 100%; }" in html
    run_panel(r"""
    snapshot.cards = [{
      episode_id:'ep_002', session_id:'mc_a44e9be4b066772f', source_harness:'antigravity',
      created_at:'2026-12-24T16:14:59Z', revision:1, topic:'Gate 0',
      confirmed:['ok'], constraints:[], rejected:[], open_questions:[], entities:[]
    }];
    snapshot.branch_context.active_sessions.push({session_id:'c1', active_turns:3, source_harness:'codex', display_label:'codex-old'});
    Object.assign(snapshot, {can_auto_fold:false, fold_session_id:null, fold_candidates:['c1']});
    renderOverview(snapshot);
    const cardTitleRow = $('cards-list').children[0].children[0].children[0];
    assert.equal(cardTitleRow.children[0].textContent, 'Antigravity');
    assert.equal(cardTitleRow.children[1].textContent, 'ep_002 · v1');
    const nodes = $('branch-context-status').children;
    assert.ok(nodes.some(n => /Other sessions with background fold/i.test(n.textContent)));
    assert.ok(nodes.find(n => n.tag === 'select'));
    assert.ok(nodes.find(n => n.textContent === 'Fold Now'));
    """)
