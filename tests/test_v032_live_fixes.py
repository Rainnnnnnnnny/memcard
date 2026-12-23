"""v0.3.2 regression tests. No live backend, host config or persistent ledger required."""
import json
import re

import httpx
import pytest

from episodic_ctx.consolidator.consolidator import ConsolidationSchemaError
from episodic_ctx.daemon.lifecycle import fold_request_timeout
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.harnesses.base import (
    MEMCARD_CONTEXT_START as START, MEMCARD_CONTEXT_END as END, strip_memcard_context,
)
from episodic_ctx.llm.backends.base import BackendError
from episodic_ctx.llm.client import UpstreamLLMError
from episodic_ctx.mcp_server.app_bridge import commit_card_direct
from episodic_ctx.mcp_server.server import call_tool, overview
from test_v03_daemon_mcp_ui import env


@pytest.mark.parametrize("error,status", [
    (BackendError("secret"), 502), (UpstreamLLMError("secret"), 502),
    (ConsolidationSchemaError("secret"), 502), (TimeoutError("secret"), 504),
    (httpx.ReadTimeout("secret"), 504),
])
async def test_fold_errors_are_safe_and_audited(env, error, status):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    sid = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "a").session_id
    e.repo.append_turn(sid, "test", "ok")

    async def fail(*args, **kwargs):
        raise error

    e.backend.complete_json = fail
    r = await c.post("/api/v1/tools/memcard_fold", json={"cwd": p["cwd"]})
    assert r.status_code == status
    detail = r.json()["detail"]
    audit = e.repo.list_audit_events(sid, event_type="fold_failed")[0]
    assert detail["audit_id"] == audit["id"] and detail["harness"] == "codex"
    assert "secret" not in r.text + json.dumps(audit)
    assert len(e.repo.get_active_turns(sid)) == 1


async def test_cli_timeout_and_mcp_detail(env, monkeypatch):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    sid = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "a").session_id
    e.repo.append_turn(sid, "test", "ok")

    async def fail(*args, **kwargs):
        raise BackendError("codex_cli timeout") from TimeoutError()

    e.backend.complete_json = fail
    r = await c.post("/api/v1/tools/memcard_fold", json={"cwd": p["cwd"]})
    assert r.status_code == 504 and r.json()["detail"]["code"] == "backend_timeout"
    assert e.config.backend.timeout_primary_seconds > 45

    async def respond(self, url, **kw):
        assert kw["timeout"].read > e.config.backend.timeout_primary_seconds
        return r

    monkeypatch.setattr(httpx.AsyncClient, "post", respond)
    with pytest.raises(httpx.HTTPStatusError, match="backend_timeout"):
        await call_tool("memcard_fold", {}, daemon_url="http://test", memcard_home=str(m.memcard_home))
    (m.memcard_home / "config.yaml").write_text("backend:\n  timeout_primary_seconds: 180\n")
    assert fold_request_timeout(m.memcard_home).read > 180


@pytest.mark.parametrize("extra,ctx", [(False, 0), (False, 120000), (True, 120000)])
async def test_pressure_matches_only_reminded_turns(env, extra, ctx):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    m.add_pinned_rule(s, "rule")
    req = dict(cwd=p["cwd"], harness="antigravity", external_session_id="window")
    url = "/internal/hook/pre-invocation"
    sid = (await c.post(url, json=req)).json()["session_id"]
    turns = [e.repo.append_turn(sid, f'问{i} "测试" 后续文本', "ok", prose_token_estimate=5000)
             for i in range(2)]
    e.repo.update_session_host_tokens(sid, context_tokens=ctx)
    text = (await c.post(url, json=req)).json()["inject_text"]
    assert sid in text and "turn_range=[1, 2]" in text
    samples = re.findall(r'\[T(\d+)\] "([^"]+)"', text)
    assert len(samples) == len(turns)
    for (idx, quote), turn in zip(samples, turns):
        assert int(idx) == turn.turn_id and quote in turn.user_content and 0 < len(quote) <= 15
    if extra:
        e.repo.append_turn(sid, "new", "text")
    await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="test", session_id=sid))
    kind = e.repo.list_audit_events(sid, event_type="native_commit")[0]["payload"]["trigger_kind"]
    assert kind == ("manual_fold" if extra else "cliff" if ctx else "pressure")
    with e.repo._connect() as db:
        assert db.execute("SELECT count(*) FROM rhythm_observations").fetchone()[0] == int(extra)


async def test_shell_and_multiple_candidates(env):
    e, m, c, p = env
    s = m.init_project(p["cwd"])
    ids = [e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", k).session_id
           for k in ("empty", "one", "two")]
    e.repo.update_session_host_tokens(ids[0], context_tokens=200000, total_tokens=200000)
    for sid in ids[1:]:
        e.repo.append_turn(sid, "test", "ok")
    data = overview(e, m, s)
    assert {r["session_id"] for r in data["branch_context"]["active_sessions"]} == set(ids[1:])
    assert data["branch_context"]["current_session_id"] != ids[0]
    assert data["branch_context"]["total_active_turns"] == 2
    assert not data["branch_context"]["rhythm_fold_recommended"]
    assert data["quota"].main_session_tokens >= 200000  # host billing remains lossless
    assert (await c.get(f"/api/v1/projects/{s.project_id}/overview")).json()["fold_session_id"] is None
    for name in ("memcard_fold", "memcard_commit_card"):
        r = await c.post("/api/v1/tools/"+name, json=dict(cwd=p["cwd"], topic="test"))
        assert r.status_code == 422 and "session_id" in r.text
    assert all(e.repo.get_session(sid).episode_count == 0 for sid in ids)


def test_prose_code_and_damaged_packets():
    packet = START+"echo"+END
    for text in ("讨论 "+packet+" 文本", "\n~~~\n"+packet+"\n~~~", START+"broken\n正文",
                 START+"broken\n"+packet+"正文", START+"\n示例\n"+END+"正文", "代码 "+packet):
        assert strip_memcard_context(text) == text
    assert strip_memcard_context(packet+"问题") == "问题"
    assert strip_memcard_context(packet+"\n"+packet+"正文 "+packet) == "正文 "+packet


def test_panel_layout():
    html = UI_PANEL_PATH.read_text("utf8")
    assert re.search(r"#build-warning\s*\{[^}]*max-width:\s*1312px;[^}]*margin:\s*12px auto", html)
    assert "hops.slice(-4)" in html and "trail.title" in html


async def test_codex_primary_nullable_envelope_and_usage(env, monkeypatch):
    from pathlib import Path
    from episodic_ctx.llm.backends.codex_cli import CodexCliBackend
    from episodic_ctx.llm.schemas import CONSOLIDATOR_ENVELOPE_JSON_SCHEMA

    e, m, c, p = env
    s = m.init_project(p["cwd"])
    sid = e.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "a").session_id
    e.repo.append_turn(sid, "example", "ok")
    e.config.backend.codex_primary_model = "test"
    e.consolidator.backend = CodexCliBackend(e.config.backend)

    async def cli(driver, binary, args, messages, tier, timeout):
        assert tier == "primary" and args[0] == "exec"
        schema = Path(args[args.index("--output-schema")+1])
        assert json.loads(schema.read_text()) == CONSOLIDATOR_ENVELOPE_JSON_SCHEMA
        episode = dict(topic="test", confirmed=['[T1] "example"'], constraints=[], rejected=[],
                       open_questions=[], entities=[])
        return json.dumps(dict(episode=episode, state_snapshot=None, pending_tasks=None))

    monkeypatch.setattr("episodic_ctx.llm.backends.codex_cli.run_cli", cli)
    r = await c.post("/api/v1/tools/memcard_fold", json={"cwd": p["cwd"]})
    assert r.status_code == 200 and r.json()["card"]["topic"] == "test"
    assert e.repo.get_quota_summary(sid).pro_calls == 1


def test_multi_session_fold_requires_selection_and_trail_collapses():
    from test_v03_stage23_ux_and_windows_polish import run_panel
    run_panel(r"""
    snapshot.cards=Array.from({length:8},(_,i)=>({...snapshot.cards[i%2],episode_id:'ep_00'+i}));
    snapshot.branch_context.active_sessions.push({session_id:'s1',active_turns:2,source_harness:'antigravity'});
    Object.assign(snapshot,{can_auto_fold:true,fold_session_id:null,fold_candidates:['s0','s1']});
    renderOverview(snapshot);
    const trail=$('handoff-trail');
    assert.equal(trail.title.split(' → ').length,8);
    assert.equal(trail.textContent.split(' → ').length,5);
    const children=$('branch-context-status').children;
    const select=children.find(n=>n.tag==='select'), fold=children.find(n=>n.textContent==='Fold Now');
    assert.ok(fold.disabled);
    select.value='s1';select.onchange();assert.ok(!fold.disabled);
    """)
