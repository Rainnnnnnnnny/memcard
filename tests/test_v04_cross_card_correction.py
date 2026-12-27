"""Cross-mode decision history and evidence invariants."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from episodic_ctx.storage import corrections as cr, fold_lease
from episodic_ctx.storage.prefix_commit import capture_prefix_snapshot
from episodic_ctx.mcp_server.app_bridge import commit_card_direct
from episodic_ctx.mcp_server.server import dispatch
from episodic_ctx.consolidator.router import ConsolidationRouter
from test_v04_m2_rollover import Case, env, isolated
from test_v04_m4_pro_mode_and_canon_sync import switch, pre, AG


def url(x):
    return x.base + "/branches/" + x.s.branch_dir_name + "/corrections"


async def decide(x, old="alpha", new="beta", action="replace", **kw):
    data = dict(action=action, invalidated_claim=old, replacement_claim=new, **kw)
    return (await x.c.post(url(x), json=data)).raise_for_status().json()["correction"]


async def test_c01_invalidate(env, isolated):
    x = Case(env)
    r = await decide(x, action="invalidate")
    assert r["replacement_claim"] is None
    assert next(cr.parse("选项 A 是错的"))["replacement_claim"] is None
    assert next(cr.parse("选项 A 是错的，改为 B"))["replacement_claim"] == "B"
    assert "替代值尚未确认" in (await x.start("new"))["inject_text"]


async def test_c02_rank(env, isolated):
    x = Case(env)
    a = x.session("A")
    for fact in ["alpha", "beta"]:
        x.repo.append_turn(a, fact, "ok")
        await x.commit(a, confirmed=["use " + fact], entities=[fact])
    r = await decide(x)
    for query in ("alpha", "beta"):
        data = await dispatch(
            x.e, x.m, "memcard_recall", dict(cwd=x.cwd, query=query, limit=1, include_git_diff=False)
        )
        assert data["active_corrections"][0]["correction_id"] == r["correction_id"]
        assert data["cards"][0].episode_id == "ep_002"
    body = (await x.c.get(x.base + "/recall?q=alpha")).json()
    assert body["cards"][-1]["superseded_by"] == r["correction_id"]


async def test_c03_restore(env, isolated):
    x = Case(env)
    await x.commit(x.session("a"), confirmed=["other"], rejected=["alpha"])
    await decide(x)
    await decide(x, "beta", "gamma")
    await decide(x, "alpha", None, "restore")
    data = (await x.c.get(url(x))).json()
    assert len(data["history"]) == 3 and len(data["active"]) == 1
    assert data["active"][0]["invalidated_claims"] == ["gamma", "beta"]
    text = (await x.start("target"))["inject_text"].lower()
    assert "rejected: alpha" not in text


async def test_c04_canon(env, isolated):
    x = Case(env)
    x.m.save_project_pinned_canon(x.s, "use alpha")
    path = x.s.ledger_dir / "pinned_canon.md"
    raw = path.read_bytes()
    sid = x.session("a")
    for i in range(3):
        x.repo.append_turn(sid, "alpha", "ok")
        await x.commit(sid, confirmed=["use alpha"], state_snapshot="alpha")
    x.m.save_branch_state(x.s, tasks=["use alpha"])
    r = await decide(x)
    text = (await x.start("target"))["inject_text"]
    assert text.index("Active User Corrections") < text.index("Pinned Canon")
    assert "依据已变更" in text and "SUPERSEDED" in text and "⚠" in text
    assert path.read_bytes() == raw and x.m.load_pending_tasks(x.s)[0].text == "use alpha"
    assert (await x.c.post(x.base + f"/cards/{sid}/ep_001/distill-global", json={})).status_code == 409
    view = (await x.c.get(x.base + "/overview")).json()
    assert view["canon_conflicts_count"] == 1
    res = await x.c.post(
        url(x) + "/" + r["correction_id"] + "/sync-canon", json=view["canon_sync_proposals"][0]
    )
    assert res.raise_for_status().json()["canon_conflicts_count"] == 0
    assert x.m.load_project_pinned_canon(x.s) == "use beta"


async def test_c05_scopes(env, isolated):
    x = Case(env)
    a = x.session("a")
    await decide(x, scope="session", session_id=a)
    assert cr.sequence(x.repo, x.s, a) > 0 and not cr.sequence(x.repo, x.s, x.session("b"))
    other = replace(x.s, git_branch="elsewhere")
    await decide(x)
    assert not cr.sequence(x.repo, other)
    await decide(x, scope="project")
    assert cr.sequence(x.repo, other)
    assert not list(cr.parse("这次alpha是错的，改为beta"))


async def test_c06_role(env, isolated):
    x = Case(env)
    sid = x.session("a")
    for text in [
        "方案A是错的吗？",
        "我没说方案A是错的",
        "“方案A是错的”",
        "方案A是错的?",
        "\x60\x60\x60\n方案A是错的\n\x60\x60\x60",
        "<!-- MEMCARD_CONTEXT_START -->方案A是错的<!-- MEMCARD_CONTEXT_END -->",
    ]:
        assert not ConsolidationRouter.has_revision_cue(text)
    x.repo.append_turn(
        sid, "实际用户说错了", "方案A是错的", raw_messages=[{"role": "tool", "content": "方案A是错的"}]
    )
    await x.commit(
        sid,
        confirmed=["ok"],
        corrections=[
            dict(action="invalidate", invalidated_claim="方案A", quote_turn=1, verbatim_quote="方案A是错的")
        ],
    )
    assert not cr.state(x.m, x.s)["history"]


async def test_c07_polarity(env, isolated):
    x = Case(env)
    x.m.save_branch_state(x.s, head_text="keep", tasks=["keep"])
    a = x.session("a")
    x.repo.append_turn(a, "方案A是错的", "ok")
    value = ['采用方案A [T1] "方案A"']
    res = await x.commit(a, confirmed=value, state_snapshot="bad", replace_tasks=True, pending_tasks=[])
    assert "polarity_inversion" in res["integrity_issues"] and not res["head_published"]
    assert x.m.load_branch_state(x.s)[0] == "keep" and x.m.load_pending_tasks(x.s)
    b = x.session("b", AG)
    x.repo.append_turn(b, "方案A是错的", "ok")
    item = fold_lease.issue_lease(x.m, x.s, b)
    with pytest.raises(fold_lease.LeaseValidationError) as err:
        await commit_card_direct(
            x.e, x.m, dict(cwd=x.cwd, lease=item["lease_id"], topic="test", confirmed=value)
        )
    res = json.loads(str(err.value))
    assert "polarity_inversion" in res["issues"] and res["anchor_samples"]
    assert not x.repo.get_session(b).episode_count


async def test_c08_cas_and_refold(env, isolated):
    x = Case(env)
    a = x.session("a")
    t = x.repo.append_turn(a, "alpha", "ok")
    snap = capture_prefix_snapshot(x.repo, a, archive_turns=[t], manager=x.m, scope=x.s)
    await decide(x)
    res = await x.commit(a, confirmed=["alpha"], pending_tasks=["use alpha"], prefix_snapshot=snap)
    assert res["reason"] == "superseded_by_correction" and not res["head_published"]
    assert x.m.load_branch_state(x.s) == ("", [])
    assert (await x.c.post(x.base + f"/cards/{a}/ep_001/refold", json={})).status_code == 200
    data = cr.state(x.m, x.s)
    assert data["stale_publish_blocked_count"] == 1 and data["active"][0]["replacement_claim"] == "beta"


async def test_c09_conflict(env, isolated):
    x = Case(env)
    first = await decide(x, base_seq=0, verbatim_quote="one")
    await decide(x, new="gamma", base_seq=0, verbatim_quote="two")
    assert cr.state(x.m, x.s)["conflicted_corrections_count"] == 2
    text = (await x.start("next"))["inject_text"]
    assert "one" in text and "two" in text and "待用户裁决" in text
    data = (await x.c.post(url(x) + "/" + first["correction_id"] + "/confirm")).raise_for_status().json()
    assert len(data["active"]) == 1 and data["active"][0]["replacement_claim"] == "beta"


async def test_c10_rollback(env, isolated):
    x = Case(env)
    a = x.session("a")
    t = x.repo.append_turn(a, "alpha是错的，改为beta", "ok")
    cr.extract(x.m, x.s, [t], kind="user_explicit_chat")
    assert cr.sequence(x.repo, x.s) == 1
    await decide(x, new="gamma")
    x.repo.rollback_active_turns(a, 0)
    assert [r["replacement_claim"] for r in cr.state(x.m, x.s)["active"]] == ["gamma"]
    earlier = await decide(x, new="delta")
    await decide(x, new="zulu")
    data = (await x.c.post(url(x) + "/" + earlier["correction_id"] + "/retract")).json()
    assert [r["replacement_claim"] for r in data["active"]] == ["zulu"]


async def test_c11_budget(env, isolated):
    x = Case(env)
    a = x.session("a")
    await x.commit(a, confirmed=["alpha"])
    await x.commit(a, confirmed=["beta" + "details" * 1200])
    await decide(x)
    x.e.config.orchestration.handoff_max_tokens = 400
    packet = await x.start("next")
    from episodic_ctx.models import estimate_tokens

    assert estimate_tokens(packet["inject_text"]) <= 400
    assert "alpha → beta" in packet["inject_text"]


async def test_c12_pending(env, isolated, tmp_path):
    x = Case(env)
    msg = "z" * 30000 + "。alpha是错的，改为beta"
    hook = dict(cwd=x.cwd, external_session_id="source", harness="codex", last_user_input=msg)

    async def stage():
        (await x.c.post("/internal/hook/user-prompt-submit", json=hook)).raise_for_status()

    await stage()
    view = cr.state(x.m, x.s)
    assert view["pending_inputs"][0]["input_text"] == msg and not view["history"]
    assert "[UNCONFIRMED PENDING INPUT]" in (await x.start("new"))["inject_text"]
    assert (await x.c.delete(url(x).replace("corrections", "pending-inputs"))).json()["cleared"] == 1
    await stage()
    with x.repo._connect() as db:
        db.execute("UPDATE pending_user_inputs SET expires_at='2000'")
    assert not cr.state(x.m, x.s)["pending_inputs"]
    await stage()
    log = tmp_path / "stream.jsonl"
    log.write_text(
        "".join(
            json.dumps(dict(type="response_item", payload=dict(type="message", role=role, content=text)))
            + "\n"
            for role, text in [("user", msg), ("assistant", "ok")]
        ),
        "utf8",
    )
    (await x.c.post("/internal/hook/stop", json=dict(hook, transcript_path=str(log)))).raise_for_status()
    await x.e.wait_for_background_tasks()
    result = cr.state(x.m, x.s)
    assert not result["pending_inputs"] and result["active"][0]["replacement_claim"] == "beta"


async def test_c13_dual(env, isolated):
    x = Case(env)
    await switch(x)
    await x.start("mother", AG)
    a = x.session("a", AG)
    x.m.save_project_pinned_canon(x.s, "alpha")
    x.repo.append_turn(a, "废弃alpha，采用beta", "ok")
    item = fold_lease.issue_lease(x.m, x.s, a)
    body = dict(cwd=x.cwd, lease=item["lease_id"])
    read = await dispatch(x.e, x.m, "memcard_unfold", dict(body, episode_id="active"))
    assert "[Existing Active Claims]" in read["existing_active_claims"]
    record = dict(
        action="replace",
        invalidated_claim="alpha",
        replacement_claim="beta",
        quote_turn=1,
        verbatim_quote="废弃alpha，采用beta",
    )
    await commit_card_direct(
        x.e, x.m, dict(body, topic="topic", confirmed=["beta"], rejected=["alpha"], corrections=[record])
    )
    assert x.m.load_branch_state(x.s) == ("", [])
    assert "MEMCARD CORRECTION ALERT" in await pre(x)
    assert "MEMCARD CORRECTION ALERT" not in await pre(x)
    await switch(x, "standard")
    x.repo.close()
    assert "alpha → beta" in (await x.start("other"))["inject_text"]


async def test_c14_evidence(env, isolated, tmp_path):
    from episodic_ctx.diagnostics import self_check as sc

    x = Case(env)
    a = x.session("a")
    secret = "private-c14-alpha是错的"
    x.repo.append_turn(a, secret, "assistant")
    await x.commit(a, confirmed=["other"])
    body = dict(cwd=x.cwd, episode_id="ep_001", session_id=a)
    result = await dispatch(x.e, x.m, "memcard_unfold", body)
    assert result["turns"][0].user_content == secret and result["correction_annotations"]
    other = tmp_path / "other"
    other.mkdir()
    assert not (await dispatch(x.e, x.m, "memcard_unfold", dict(body, cwd=str(other))))["found"]
    import asyncio

    report = await asyncio.to_thread(sc.run_diagnostics, cwd=Path(x.cwd))
    bundle = sc.build_redacted_bundle(report, project_root=Path(x.cwd))
    assert secret not in json.dumps(bundle, ensure_ascii=False)


async def test_c07_empty_and_invalid_anchor(env, isolated):
    x = Case(env)
    sid = x.session("a")
    for items, issue in [([], "all_empty"), (['[T99] "not real"'], "invalid_turn_anchor")]:
        x.repo.append_turn(sid, "user", "answer")
        result = await x.commit(sid, confirmed=items, state_snapshot="bad", pending_tasks=["bad"])
        assert issue in result["integrity_issues"] and not result["head_published"]
        assert x.m.load_branch_state(x.s) == ("", [])


async def test_c07_automatic_and_schema(env, isolated, monkeypatch):
    from episodic_ctx.llm.backends import BackendJSONResult

    x = Case(env)
    sid = x.session("a")
    x.m.save_project_pinned_canon(x.s, "方案A")
    x.repo.append_turn(sid, "方案A是错的", "ok")
    calls = []

    async def backend(messages, **kw):
        calls.append(messages)
        assert "corrections" in kw["json_schema"]["properties"]
        return BackendJSONResult(
            dict(
                episode=dict(topic="bad", confirmed=['采用方案A [T1] "方案A"']),
                state_snapshot="bad",
                pending_tasks=["bad"],
                corrections=[],
            ),
            "mock",
            "stub",
        )

    monkeypatch.setattr(x.e.backend, "complete_json", backend)
    await dispatch(x.e, x.m, "memcard_fold", dict(cwd=x.cwd, session_id=sid))
    assert "Existing Active Claims" in str(calls)
    assert "polarity_inversion" in str(x.repo.list_audit_events(sid, event_type="integrity_warning"))
    assert x.m.load_branch_state(x.s) == ("", [])


@pytest.mark.parametrize("host", ["codex", "claude_code", AG])
async def test_c13_probe(env, isolated, host, monkeypatch):
    from episodic_ctx.llm.backends import BackendJSONResult
    from episodic_ctx.harnesses.base import IncrementalParseResult
    from episodic_ctx.models import Turn

    x = Case(env)
    await switch(x, host=host)
    x.m.save_project_pinned_canon(x.s, "alpha")
    sid = x.session("p", host)
    calls = []

    def parse(self, path, session_id, start_offset, **kwargs):
        turns = (
            []
            if start_offset
            else [
                Turn(
                    session_id=session_id,
                    turn_id=1,
                    user_content="废弃alpha，采用beta",
                    assistant_content="ok",
                )
            ]
        )
        return IncrementalParseResult(turns, 50)

    async def backend(messages, **kw):
        calls.append(kw["tier"])
        return BackendJSONResult(
            dict(
                corrections=[
                    dict(
                        quote_turn=1,
                        verbatim_quote="废弃alpha，采用beta",
                        action="replace",
                        invalidated_claim="alpha",
                        replacement_claim="beta",
                    )
                ]
            ),
            "mock",
            "stub",
        )

    monkeypatch.setattr(x.e.backend, "complete_json", backend)
    adapter = {
        "codex": "codex.CodexAdapter",
        "claude_code": "claude_code.ClaudeCodeAdapter",
        AG: "antigravity.AntigravityAdapter",
    }[host]
    monkeypatch.setattr("episodic_ctx.harnesses." + adapter + ".parse_incremental_turns", parse)
    for _ in range(2):
        await x.c.post("/internal/hook/stop", json=env[3] | dict(harness=host, external_session_id="p"))
        await x.e.wait_for_background_tasks()
    assert calls == ([] if host == AG else ["primary"])
    assert cr.sequence(x.repo, x.s) == int(host != AG)
    assert not x.repo.get_session(sid).episode_count


async def test_c09_delayed_lease_and_refold(env, isolated, monkeypatch):
    import asyncio
    from episodic_ctx.llm.backends import BackendJSONResult

    x = Case(env)
    a = x.session("late", AG)
    x.repo.append_turn(a, "废弃alpha，采用beta", "ok")
    lease = fold_lease.issue_lease(x.m, x.s, a)
    await decide(x, new="gamma")
    proposal = dict(
        quote_turn=1,
        verbatim_quote="废弃alpha，采用beta",
        action="replace",
        invalidated_claim="alpha",
        replacement_claim="beta",
    )
    res = await commit_card_direct(
        x.e,
        x.m,
        dict(
            cwd=x.cwd,
            lease=lease["lease_id"],
            topic="old",
            confirmed=["beta"],
            rejected=["alpha"],
            corrections=[proposal],
            pending_tasks=["bad"],
            state_snapshot="bad",
        ),
    )
    assert not res["head_published"] and x.m.load_branch_state(x.s) == ("", [])
    assert [r["replacement_claim"] for r in cr.state(x.m, x.s)["active"]] == ["gamma"]
    paused = asyncio.Event()
    resume = asyncio.Event()

    async def backend(*args, **kwargs):
        paused.set()
        await resume.wait()
        return BackendJSONResult(dict(topic="past", confirmed=["gamma"]), "mock", "stub")

    monkeypatch.setattr(x.e.backend, "complete_json", backend)
    job = asyncio.create_task(x.c.post(x.base + f"/cards/{a}/ep_001/refold", json={}))
    await asyncio.wait_for(paused.wait(), 5)
    await decide(x, "gamma", "delta")
    resume.set()
    assert (await job).status_code == 200
    view = cr.state(x.m, x.s)
    assert view["stale_publish_blocked_count"] >= 1
    assert [r["replacement_claim"] for r in view["active"]] == ["delta"]
    assert "alpha" in x.m.list_project_cards(x.s)[0].rejected

    sid = x.session("same-content")
    initial = x.repo.append_turn(sid, "same", "answer")
    snap = capture_prefix_snapshot(x.repo, sid, archive_turns=[initial], manager=x.m, scope=x.s)
    x.repo.rollback_active_turns(sid, 0)
    x.repo.append_turn(sid, "same", "answer")
    stale = await x.commit(sid, confirmed=["stale"], prefix_snapshot=snap)
    assert stale["reason"] == "history_epoch_changed" and not stale["card"]


async def test_c12_cleanup(env, isolated):
    x = Case(env)
    await decide(x)
    raw = "H" * 100000 + "T" * 33000 + "。alpha是错的"
    payload = dict(cwd=x.cwd, external_session_id="pending", harness=AG, last_user_input=raw)
    (await x.c.post("/internal/hook/pre-invocation", json=payload)).raise_for_status()
    row = cr.state(x.m, x.s)["pending_inputs"][0]
    assert row["truncated"] and row["input_text"] == raw[:8192] + raw[-32768:]
    x.m.delete_project(x.s.project_id)
    with x.repo._connect() as db:
        for name in ("pending_user_inputs", "correction_records"):
            assert not db.execute("SELECT * FROM " + name).fetchall()


async def test_f1_self_and_later_commit_not_blocked_by_existing_correction(env, isolated):
    x = Case(env)
    a = x.session("a")
    x.repo.append_turn(a, "alpha是错的，改为beta", "收到，改为beta")
    res = await x.commit(
        a,
        confirmed=['[T1] "alpha是错的，改为beta" 确认放弃 alpha 改用 beta'],
        rejected=["alpha"],
        state_snapshot="已将 alpha 改为 beta，下一步回归测试",
        pending_tasks=["验证 beta 替代 alpha 后的兼容性"],
    )
    assert res["status"] == "committed" and res["head_published"] is True and not res["reason"]
    assert "beta" in x.m.load_branch_state(x.s)[0]
    b = x.session("b")
    x.repo.append_turn(b, "完成从 alpha 迁移到 beta 的文档", "ok")
    res2 = await x.commit(
        b,
        confirmed=['[T1] "完成从 alpha 迁移到 beta 的文档" 已完成 beta 迁移文档'],
        state_snapshot="已完成迁移文档（移除了旧 alpha 配置）",
    )
    assert res2["status"] == "committed" and res2["head_published"] is True and not res2["reason"]


async def test_f2_async_lease_preserves_correction_across_unrelated_turn_and_correction(env, isolated):
    x = Case(env)
    a = x.session("a", AG)
    x.repo.append_turn(a, "废弃alpha，采用beta", "ok")
    lease = fold_lease.issue_lease(x.m, x.s, a)
    x.repo.append_turn(a, "现在帮我写个README", "好的")
    await decide(x, "foo", "bar")
    proposal = dict(
        quote_turn=1,
        verbatim_quote="废弃alpha，采用beta",
        action="replace",
        invalidated_claim="alpha",
        replacement_claim="beta",
    )
    await commit_card_direct(
        x.e,
        x.m,
        dict(cwd=x.cwd, lease=lease["lease_id"], topic="t", confirmed=["beta"], rejected=["alpha"], corrections=[proposal]),
    )
    active = {(r["invalidated_claim"], r["replacement_claim"]) for r in cr.state(x.m, x.s)["active"]}
    assert ("foo", "bar") in active and ("alpha", "beta") in active
    # If a newer active turn explicitly overturns the same claim, the older lease extract stays superseded.
    b = x.session("b", AG)
    x.repo.append_turn(b, "废弃gamma，采用delta", "ok")
    lease2 = fold_lease.issue_lease(x.m, x.s, b)
    x.repo.append_turn(b, "delta是错的，改为epsilon", "ok")
    proposal2 = dict(
        quote_turn=1,
        verbatim_quote="废弃gamma，采用delta",
        action="replace",
        invalidated_claim="gamma",
        replacement_claim="delta",
    )
    await commit_card_direct(
        x.e,
        x.m,
        dict(cwd=x.cwd, lease=lease2["lease_id"], topic="t", confirmed=["delta"], rejected=["gamma"], corrections=[proposal2]),
    )
    assert ("gamma", "delta") not in {(r["invalidated_claim"], r["replacement_claim"]) for r in cr.state(x.m, x.s)["active"]}


async def test_f3_project_scope_correction_isolated_by_task_track(env, isolated):
    x = Case(env)
    s_alpha = x.m.init_project(x.cwd, task_track="alpha")
    s_beta = x.m.init_project(x.cwd, task_track="beta")
    cr.append(
        x.m,
        s_alpha,
        dict(action="replace", invalidated_claim="secret_a", replacement_claim="secret_b", scope="project"),
    )
    assert len(cr.state(x.m, s_alpha)["active"]) == 1
    assert cr.state(x.m, s_beta)["active"] == []
    assert cr.state(x.m, x.s)["active"] == []


async def test_f4_f5_multi_turn_rollback_and_conflicted_retract_recovery(env, isolated):
    x = Case(env)
    sa = x.session("a")
    await decide(x, "alpha", "beta")
    t1 = x.repo.append_turn(sa, "beta是错的，改为gamma", "ok")
    cr.extract(x.m, x.s, [t1], kind="user_explicit_chat")
    t2 = x.repo.append_turn(sa, "gamma是错的，改为delta", "ok")
    cr.extract(x.m, x.s, [t2], kind="user_explicit_chat")
    x.repo.rollback_active_turns(sa, 0)
    assert [r["replacement_claim"] for r in cr.state(x.m, x.s)["active"]] == ["beta"]
    # Retracting earlier record of a conflicted pair promotes the sole survivor to active.
    base = cr.sequence(x.repo, x.s)
    r1 = await decide(x, "foo", "bar", base_seq=base, verbatim_quote="q1")
    await decide(x, "foo", "baz", base_seq=base, verbatim_quote="q2")
    assert cr.state(x.m, x.s)["conflicted_corrections_count"] == 2
    res = (await x.c.post(url(x) + "/" + r1["correction_id"] + "/retract", json={})).raise_for_status().json()
    assert res["conflicted_corrections_count"] == 0
    foo_active = [r for r in res["active"] if r["invalidated_claim"] == "foo"]
    assert len(foo_active) == 1 and foo_active[0]["status"] == "active" and foo_active[0]["replacement_claim"] == "baz"


async def test_f6_f7_f8_case_insensitive_sync_retract_baseline_and_cancel_cleanup(env, isolated):
    x = Case(env)
    await switch(x)
    # F6: case-insensitive + word-boundary canon sync, and no sync proposal for unconfirmed conflict.
    x.m.save_project_pinned_canon(x.s, "- Use Alpha for caching\n- Keep alphabet intact")
    r = await decide(x, "alpha", "beta")
    view = cr.state(x.m, x.s)
    assert view["canon_conflicts_count"] == 1 and len(view["canon_sync_proposals"]) == 1
    synced = (
        await x.c.post(url(x) + "/" + r["correction_id"] + "/sync-canon", json=view["canon_sync_proposals"][0])
    ).raise_for_status().json()
    assert synced["canon_conflicts_count"] == 0
    assert x.m.load_project_pinned_canon(x.s) == "- Use beta for caching\n- Keep alphabet intact"
    # F7: fresh window after all corrections retracted does not get spurious alert.
    await x.c.post(url(x) + "/" + r["correction_id"] + "/retract", json={})
    await x.start("mother", AG)
    assert "MEMCARD CORRECTION ALERT" not in await pre(x)
    # F8: subsequent normal prompt in same session clears abandoned pending_user_inputs.
    hook = dict(cwd=x.cwd, external_session_id="src1", harness="codex")
    (await x.c.post("/internal/hook/user-prompt-submit", json=dict(hook, last_user_input="alpha是错的，改为beta"))).raise_for_status()
    assert cr.state(x.m, x.s)["pending_inputs_count"] == 1
    (await x.c.post("/internal/hook/user-prompt-submit", json=dict(hook, last_user_input="帮我看看 README"))).raise_for_status()
    assert cr.state(x.m, x.s)["pending_inputs_count"] == 0
    # Extended polarity_inversion verb coverage.
    s2 = x.session("p2")
    x.repo.append_turn(s2, "废弃方案A", "ok")
    res = await x.commit(s2, confirmed=['使用方案A [T1] "方案A"'], state_snapshot="bad")
    assert "polarity_inversion" in res["integrity_issues"] and not res["head_published"]
