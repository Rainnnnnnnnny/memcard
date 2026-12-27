"""Independent regressions for Slice A. No external CLI or daemon required."""
import asyncio
from datetime import datetime, timedelta, timezone
import re

import pytest

from episodic_ctx.builder.handoff_renderer import render_handoff_context
from episodic_ctx.config import BackendConfig
from episodic_ctx.harnesses.base import MEMCARD_CONTEXT_START, MEMCARD_CONTEXT_END, strip_memcard_context
from episodic_ctx.llm.backends import codex_cli
from episodic_ctx.models import EpisodeCard, PendingTask, estimate_tokens, utc_now_iso
from episodic_ctx.storage import fold_lease, rollover
from test_v04_m2_rollover import Case, env, isolated
from test_v04_m3_fold_lease_and_error_stub import COMMIT, seed
from test_v04_m4_pro_mode_and_canon_sync import AG, pre, pressured, switch


async def test_background_read_survives_commit_only_for_handed_range(env, isolated):
    x = Case(env)
    a = x.session("a")
    x.repo.append_turn(a, "previous", "archived")
    await x.commit(a, confirmed=["previous"])
    x.repo.append_turn(a, "decision", "yes")
    x.e.backend.delay = .2
    p = await x.start("b", AG, request_budget_seconds=2)
    await x.e.wait_for_background_tasks()
    assert not x.repo.get_active_turns(a)
    x.repo.append_turn(a, "future", "no")
    url = "/api/v1/tools/memcard_unfold"
    r = await x.c.post(url, json=dict(cwd=x.cwd, episode_id="active", recovery_token=p["recovery_token"]))
    result = r.raise_for_status().json()
    assert result["turns"] == [] and result["read_only"]
    assert result["archived_ranges"] == [dict(session_id=a, episode_id="ep_002", first_turn=2, last_turn=2)]
    r = await x.c.post(url, json=dict(cwd=x.cwd, session_id=a, episode_id="ep_002"))
    assert [t["user_content"] for t in r.raise_for_status().json()["turns"]] == ["decision"]


async def test_ticket_arrives_during_git_discovery(env, isolated, monkeypatch):
    x = Case(env)
    a = seed(x, "a", AG)
    def racing_snapshot(scope):
        monkeypatch.setattr(rollover, "git_snapshot", lambda s: ([], ""))
        rollover.prepare(x.m, scope, a, "codex", "")
        return [], ""
    monkeypatch.setattr(rollover, "git_snapshot", racing_snapshot)
    p = await x.start("b")
    assert not p["recovery_token"] and "raw-2" not in p["inject_text"]
    assert x.status() == "READY"


async def test_busy_then_failure_no_lost_tail(env, isolated):
    x = Case(env)
    await switch(x)
    await x.start("old", AG)
    b = seed(x)
    x.e._in_flight_folds.add(b)
    try:
        assert not await pre(x, "old")
    finally:
        x.e._in_flight_folds.remove(b)
    assert "raw-2" in await pre(x, "old")
    assert not await pre(x, "old")


async def test_model_failure_does_not_disable_primary(monkeypatch, isolated):
    async def fake(driver, binary, args, *rest):
        if "bad-model" in args:
            raise codex_cli.BackendError("model unsupported")
        return "{}"
    monkeypatch.setattr(codex_cli, "run_cli", fake)
    monkeypatch.setattr(codex_cli, "resolve_codex_configured_model", lambda: None)
    cfg = BackendConfig(codex_binary="test-cache-only", codex_lightweight_model="bad-model",
                        codex_primary_model="good-model")
    for tier, expected in [("lightweight", "cli_default"), ("primary", "good-model")]:
        result = await codex_cli.CodexCliBackend(cfg).complete_json([], tier=tier)
        assert result.model == expected


@pytest.mark.parametrize("budget", [400, 2200])
async def test_sweep_budget_and_dispatcher_stop(env, isolated, budget):
    x = Case(env)
    await switch(x)
    a = seed(x, "a", AG)
    x.e.config.orchestration.handoff_max_tokens = budget
    x.m.save_branch_state(x.s, head_text="head " * 1000)
    p = await x.start("b", AG)
    key = fold_lease.active_id(x.repo, a)
    assert key and key in p["inject_text"]
    assert estimate_tokens(p["inject_text"]) == p["estimated_tokens"] <= budget
    fold_lease.mark_mother_stopped(x.repo, p["session_id"], grace_seconds=0)
    assert not fold_lease.active_id(x.repo, a)


async def test_revision_blocks_retry(env, isolated):
    x = Case(env)
    await switch(x)
    a = await pressured(x)
    key = fold_lease.issue_lease(x.m, x.s, a)["lease_id"]
    fold_lease.fail_lease(x.repo, x.s, key, "failed")
    with x.repo._connect() as db:
        db.execute("UPDATE fold_leases SET completed_at='2020-01-01T00:00:00+00:00'")
    p = await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness=AG, external_session_id="mother", last_user_input="scrap it"))
    assert not p.raise_for_status().json()["inject_text"]
    assert not fold_lease.active_id(x.repo, a)
    assert "FOLD REQUIRED" in await pre(x)


async def test_status_caller_and_cursor(env, isolated):
    x = Case(env)
    a = seed(x)
    async def pull(**kw):
        r = await x.c.post("/api/v1/tools/memcard_status", json=dict(cwd=x.cwd, session_id=a, **kw))
        return r.raise_for_status().json()["cross_host_delta"]
    assert not (await pull())["has_updates"]
    b = seed(x, "b", AG)
    d = await pull()
    assert [v["session_id"] for v in d["source_sessions"]] == [b]
    assert not (await pull(since=d["cursor"]))["has_updates"]


async def test_terminal_validation_no_retry(env, isolated):
    x = Case(env)
    a = seed(x, "a", AG)
    key = fold_lease.issue_lease(x.m, x.s, a)["lease_id"]
    for remaining in (1, 0):
        r = await x.c.post(COMMIT, json=dict(cwd=x.cwd, lease=key, topic="empty"))
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert detail["remaining_attempts"] == remaining
        assert ("resubmit" in detail["message"]) == bool(remaining)


def card(i, text):
    return EpisodeCard(session_id="a", episode_id=f"ep_{i:03}", topic=f"topic-{i}",
                       turn_range=(i, i), confirmed=[text], rejected=["never-xml"],
                       raw_pointer="archive", token_estimate=100, consolidator_model="mock")


@pytest.mark.parametrize("stale", [True, False])
def test_hot_and_stale_budget(stale):
    latest = card(2, "decision-B " * 1500)
    older = card(1, "old").model_copy(update={"rejected": [] if stale else ["never-xml"]})
    p = render_handoff_context(project_slug="p", git_branch="main", current_harness="codex",
                               branch_head_state="head", hot_cards=[older, latest],
                               stale_head_cards=[latest] if stale else [], rejected_tombstones=["never-xml"])
    assert "topic-2" in p.inject_text and "decision-B" in p.inject_text
    assert p.inject_text.count("never-xml") == 1 and p.estimated_tokens <= 2200


async def test_explicit_lineage_bound(env, isolated):
    x = Case(env)
    a = seed(x, "a", AG)
    await x.prepare(a, target_harness="claude_code")
    b = (await x.start("b"))["session_id"]
    rollover.delivered(x.repo, x.s, b, utc_now_iso())
    x.repo.append_turn(a, "unrelated later", "private")
    x.repo.append_turn(b, "continue", "ok")
    await x.prepare(b, target_harness="codex")
    p = await x.start("c", "codex")
    assert "raw-2" in p["inject_text"] and "unrelated later" not in p["inject_text"]
    token = re.search(r'Upstream .*?recovery_token="(rtok_\w+)"', p["inject_text"])[1]
    assert len(rollover.recover(x.repo, x.s, token, a)["turns"]) == 3


async def test_auto_lineage_and_parent_fork(env, isolated):
    x = Case(env)
    a = seed(x)
    b = (await x.start("b", AG))["session_id"]
    assert x.repo.get_session(a).episode_count == 1
    x.repo.append_turn(b, "next goal", "ok")
    p = await x.start("c")
    assert "next goal" in p["inject_text"] and not p["ambiguous_candidates"]
    x.repo.append_turn(a, "separate branch of work", "ok")
    assert (await x.start("d"))["ambiguous_candidates"]


async def test_reserved_source_not_in_delta(env, isolated):
    x = Case(env)
    await switch(x)
    await x.start("d", AG)
    a = seed(x, "a", "claude_code")
    await x.prepare(a, target_harness="codex")
    assert not await pre(x, "d")
    assert x.status() == "READY"


async def test_receipt_during_rendezvous_and_second_ticket(env, isolated):
    x = Case(env)
    a, b = seed(x, "a"), seed(x, "b")
    d = x.session("d", AG)
    await x.prepare(a, target_sid=d)
    async def premature():
        while x.status() == "READY":
            await asyncio.sleep(.005)
        rollover.delivered(x.repo, x.s, d, utc_now_iso())
    task = x.e._rescue_tasks[a] = asyncio.create_task(asyncio.wait_for(premature(), 4))
    p = await x.start("d", AG)
    await task
    x.e._rescue_tasks.pop(a)
    assert p["rollover_ticket_id"] and x.status() == "CLAIMED"
    await x.prepare(b, target_sid=d)
    await pre(x, "d")
    assert [t["status"] for t in rollover.tickets(x.repo, x.s)] == ["CLAIMED", "READY"]
    rollover.delivered(x.repo, x.s, d, utc_now_iso())
    assert [t["mother_sid"] for t in rollover.tickets(x.repo, x.s)] == [b]


async def test_delta_budget_uses_latest_and_recovery(env, isolated):
    x = Case(env)
    await switch(x)
    await x.start("old", AG)
    a = x.session("a")
    z = "\u4e2d"
    for msg in ["OLD", "LATEST"]:
        x.repo.append_turn(a, msg + z*90, z*110)
    x.m.save_branch_state(x.s, head_text=z*200, tasks=[PendingTask(id="t", text=z*40)])
    d = await pre(x, "old")
    assert "LATEST" in d and "rtok_" in d and "Updated Tasks" in d
    assert estimate_tokens(d) <= 400


async def test_same_30_minute_window(env, isolated):
    x = Case(env)
    seed(x, "a")
    seed(x, "b")
    with x.repo._connect() as db:
        db.execute("UPDATE turns SET created_at=?", ((datetime.now(timezone.utc)-timedelta(minutes=20)).isoformat(),))
    assert (await x.start("new"))["ambiguous_candidates"]


async def test_delta_revision_extension_and_literal_markers(env, isolated):
    x = Case(env)
    await switch(x)
    await x.start("old", AG)
    a = x.session("a")
    x.repo.append_turn(a, "explain " + MEMCARD_CONTEXT_START, "ok")
    d = await pre(x, "old")
    assert "explain" in d and not strip_memcard_context(d)
    x.repo.extend_active_turn(a, 1, "tool completed")
    assert "tool completed" in await pre(x, "old")
    x.repo.rollback_active_turns(a, 0)
    x.repo.append_turn(a, "replacement", MEMCARD_CONTEXT_END)
    d = await pre(x, "old")
    assert "replacement" in d and not strip_memcard_context(d)
    assert not await pre(x, "old")


async def test_delta_clear_and_close(env, isolated):
    x = Case(env)
    await switch(x)
    await x.start("old", AG)
    a = seed(x)
    x.m.save_branch_state(x.s, head_text="prior", tasks=["pending"])
    assert "pending" in await pre(x, "old")
    x.m.save_branch_state(x.s, head_text="", tasks=[])
    d = await pre(x, "old")
    assert "[cleared]" in d and "[no open tasks]" in d
