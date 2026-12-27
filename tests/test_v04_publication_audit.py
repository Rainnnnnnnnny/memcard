"""Publication and cross-project regressions from the v0.4.0 release audit."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from episodic_ctx.mcp_server.app_bridge import commit_card_direct
from episodic_ctx.storage import corrections, file_ledger, fold_lease, rollover
from test_v04_m2_rollover import Case, env, isolated
from test_v04_m4_pro_mode_and_canon_sync import AG, COMMIT, UNFOLD, pre, pressured, switch
from test_v04_stale_head_sync import _seed_unsynced_ag_card as seed


def branch(x):
    return f"{x.base}/branches/{x.s.branch_dir_name}"


async def overview(x):
    response = await x.c.get(x.base + "/overview", params={"branch": x.s.git_branch})
    return response.raise_for_status().json()


def version(d):
    return dict(expected_head_sha256=d["head_sha256"], expected_cards_version=d["head_cards_version"])


async def sync(x, d):
    return await x.c.post(branch(x) + "/head/sync", json=version(d))


async def stop(x, name="mother"):
    r = await x.c.post("/internal/hook/stop", json=dict(cwd=x.cwd, harness=AG, external_session_id=name))
    r.raise_for_status()
    await x.e.wait_for_background_tasks()


async def finish(x, key, topic="Old plan"):
    args = dict(cwd=x.cwd, lease=key)
    (await x.c.post(UNFOLD, json=dict(args, episode_id="active"))).raise_for_status()
    r = await x.c.post(COMMIT, json=dict(args, topic=topic, confirmed=["Earlier decision"]))
    assert not r.raise_for_status().json()["head_published"]


async def add_card(x, sid):
    for i in range(4):
        x.repo.append_turn(sid, f"More work {i}", "yes")
    key = fold_lease.issue_lease(x.m, x.s, sid)["lease_id"]
    await finish(x, key, "New checkpoint")


@pytest.mark.parametrize("edit", ["save", "same_text", "markdown"])
async def test_f01_preserve_manual_head(env, isolated, edit):
    x = Case(env)
    await switch(x)
    x.m.save_branch_state(x.s, head_text="Original", tasks=["Keep"])
    sid = await pressured(x)
    await pre(x)
    key = fold_lease.active_id(x.repo, sid)
    expected = "Original" if edit == "same_text" else "New decision"
    if edit == "markdown":
        await finish(x, key)
        md = x.m.branch_dir(x.s) / "state_snapshot.md"
        md.write_text(md.read_text("utf8").replace("Original", expected), encoding="utf8")
    else:
        r = await x.c.put(branch(x) + "/snapshot", json=dict(head_text=expected, **version(await overview(x))))
        r.raise_for_status()
        await finish(x, key)
    await stop(x)
    view = await overview(x)
    assert view["head_text"] == expected and view["stale_head_count"] == 1
    assert [t.text for t in x.m.load_pending_tasks(x.s)] == ["Keep"]


async def test_f02_invalid_anchor_never_republished(env, isolated):
    x = Case(env)
    await switch(x)
    await x.start("mother", AG)
    sid = x.session("mother", AG)
    x.repo.append_turn(sid, "Check build", "failed")
    x.m.save_branch_state(x.s, head_text="Build not approved")
    r = await x.c.post(COMMIT, json=dict(cwd=x.cwd, session_id=sid, source_harness=AG,
        topic="Release", confirmed=['[T99] "invented" Build approved']))
    assert r.raise_for_status().json()["reason"] == "integrity_failed"
    await pre(x)
    await stop(x)
    d = await overview(x)
    assert d["head_text"] == "Build not approved" and d["stale_head_count"] == 1
    r = await sync(x, d)
    assert r.status_code == 409 and "integrity_failed" in r.text
    assert x.m.load_branch_state(x.s)[0] == d["head_text"]


@pytest.mark.parametrize("case", ["continued", "lease", "cross_host", "quiet"])
async def test_f03_handoff_boundary(env, isolated, case):
    x = Case(env)
    parent = await seed(x)
    if case == "cross_host":
        await x.prepare(parent, target_harness="codex")
        parent = (await x.start("codex-parent", "codex"))["session_id"]
        x.repo.append_turn(parent, "Check work", "ok")
    if case == "lease":
        x.repo.append_turn(parent, "Additional work", "ok")
    await x.prepare(parent, target_harness=AG)
    child = (await x.start("child", AG))["session_id"]
    assert parent in rollover.lineage_sids(x.repo, x.s, child)
    if case == "lease":
        assert fold_lease.issue_lease(x.m, x.s, parent)["status"] == "ISSUED"
    elif case != "quiet":
        x.repo.append_turn(parent, "New independent work", "busy")
    await stop(x, "child")
    assert (await overview(x))["stale_head_count"] == (0 if case == "quiet" else 1)


@pytest.mark.parametrize("change", ["append", "revise", "missing", "null", "cursor"])
async def test_f04_bind_sync_and_save_to_preview(env, isolated, change):
    x = Case(env)
    sid = await seed(x)
    d = await overview(x)
    args = version(d)
    if change == "append":
        await add_card(x, sid)
    elif change == "revise":
        r = await x.c.put(x.base + f"/cards/{sid}/ep_001", json=dict(expected_revision=1, confirmed=["Revised"]))
        r.raise_for_status()
    elif change == "missing":
        assert (await x.c.post(branch(x) + "/head/sync")).status_code == 409
        args.pop("expected_cards_version")
    elif change == "null":
        r = await x.c.put(branch(x) + "/snapshot", json=dict(args, head_text=None, tasks=[]))
        assert r.status_code == 422 and (await overview(x))["stale_head_count"] == 1
        assert x.m.load_pending_tasks(x.s)
        return
    else:
        x.m.update_handoff_meta(x.s, last_harness=AG, last_session_id=sid,
                                head_synced_up_to_episode="ep_001", head_synced_session_id=sid)
    for method, path, body in [("POST", "/head/sync", args), ("PUT", "/snapshot", dict(args, head_text="Draft"))]:
        assert (await x.c.request(method, branch(x) + path, json=body)).status_code == 409
    assert (await overview(x))["head_text"] == d["head_text"]


@pytest.mark.parametrize("case", ["session", "pending", "quoted", "conflict"])
async def test_f05_manual_and_auto_corrections(env, isolated, case):
    x = Case(env)
    quoted = case == "quoted"
    sid = await seed(x, confirmed=['[T1] "raw-0" Switch to beta'] if quoted else None)
    if case == "pending":
        r = await x.c.post("/internal/hook/pre-invocation", json=dict(
            cwd=x.cwd, harness=AG, external_session_id="mother",
            last_user_input="不对，180s replay window 是错的，改为 60s replay window"))
        r.raise_for_status()
        assert (await overview(x))["pending_inputs_count"] == 1
    else:
        data = dict(action="replace", scope="session" if case == "session" else "branch",
                    invalidated_claim="raw-0" if quoted else "180s replay window", replacement_claim="beta")
        corrections.append(x.m, x.s, data, sid=sid)
        if case == "conflict":
            corrections.append(x.m, x.s, dict(data, replacement_claim="gamma", base_seq=0), sid=sid)
    if not quoted:
        assert not rollover.sync_stale_head_if_safe(x.m, x.s, sid=sid)["synced"]
    r = await sync(x, await overview(x))
    assert r.status_code == (200 if quoted else 409)
    d = await overview(x)
    assert d["stale_head_count"] == (0 if quoted else 1)
    if quoted:
        assert "Switch to beta" in d["head_text"] and "raw-0" not in d["head_text"]


@pytest.mark.parametrize("slot", ["topic", "constraints", "entities", "rejected", "open_questions"])
async def test_f06_distill_checks_all_slots(env, isolated, slot):
    x = Case(env)
    sid = x.session("source")
    old = "Always use alpha for every review"
    fields = dict(topic="Review", confirmed=["Always check assumptions before publishing"])
    fields[slot] = old if slot == "topic" else [old]
    x.repo.append_turn(sid, "Review", "ok")
    await commit_card_direct(x.e, x.m, dict(cwd=x.cwd, session_id=sid, source_harness="codex", **fields))
    corrections.append(x.m, x.s, dict(action="invalidate", invalidated_claim=old), sid=sid)
    r = await x.c.post(x.base + f"/cards/{sid}/ep_001/distill-global", json={})
    assert r.status_code == 409 and not x.m.global_hub.list_cards()


async def test_f07_canon_requires_both_versions_and_atomic_rule(env, isolated):
    x = Case(env)
    x.m.save_project_pinned_canon(x.s, "Use alpha")
    corrections.append(x.m, x.s, dict(action="replace", invalidated_claim="alpha", replacement_claim="beta"))
    p = corrections.state(x.m, x.s)["canon_sync_proposals"][0]
    url = branch(x) + "/corrections/" + p["correction_id"] + "/sync-canon"
    for args in [{}, {"expected_sha256": p["expected_sha256"]}, {"base_seq": p["base_seq"]},
                 dict(p, base_seq=0), dict(p, expected_sha256="stale")]:
        assert (await x.c.post(url, json=args)).status_code == 409
        assert x.m.load_project_pinned_canon(x.s) == "Use alpha"
    for rule in ["Keep alpha for tests, but never deploy.", "Never use alpha", "默认启用 alpha，但仅限本地"]:
        x.m.save_project_pinned_canon(x.s, rule)
        current = corrections.state(x.m, x.s)["canon_sync_proposals"][0]
        assert (await x.c.post(url, json=current)).status_code == 409
        assert x.m.load_project_pinned_canon(x.s) == rule


@pytest.mark.parametrize("offline", [True, False])
async def test_f08_manual_first_head_survives_precompact(env, isolated, offline):
    x = Case(env)
    x.e.backend.offline = offline
    sid = x.session("earlier")
    x.repo.append_turn(sid, "Old work", "Old reply")
    r = await x.c.put(branch(x) + "/snapshot", json=dict(head_text="Manual first", **version(await overview(x))))
    r.raise_for_status()
    owner = x.m.load_handoff_meta(x.s)
    assert owner and owner.last_session_id is None
    r = await x.c.post("/internal/hook/pre-compact", json=dict(cwd=x.cwd, harness="codex", external_session_id="earlier"))
    r.raise_for_status()
    await x.e.wait_for_background_tasks()
    assert x.m.load_branch_state(x.s)[0] == "Manual first"
    assert x.m.load_handoff_meta(x.s) == owner


async def test_f09_multi_card_preview_and_bounded_backlog(env, isolated):
    x = Case(env)
    sid = await seed(x)
    await add_card(x, sid)
    d = await overview(x)
    assert d["stale_head_count"] == 2
    for claim in ["Earlier decision", "180s replay window"]:
        assert claim in d["stale_head_summary"]
    tasks = x.m.branch_dir(x.s) / "pending_tasks.json"
    original = tasks.read_bytes()
    r = (await sync(x, d)).raise_for_status().json()
    assert r["synced_count"] == 2 and r["head_text"] == d["stale_head_summary"]
    assert tasks.read_bytes() == original
    cards = x.m.list_project_cards(x.s)
    assert not rollover.synthesize_head_from_cards(cards * 10)
    assert len(rollover.synthesize_head_from_cards(cards, max_chars=100)) <= 100


@pytest.mark.parametrize("operation", ["create", "update", "delete"])
async def test_f10_card_pair_rollback(env, isolated, monkeypatch, operation):
    x = Case(env)
    hub = x.m.global_hub
    c = hub.create_card(topic="Original")
    def state():
        return {p.name: p.read_bytes() for p in hub.cards_dir.glob("gc_*")}
    before = state()
    write, unlink = file_ledger._atomic_write_text, Path.unlink

    def fail_md(path, *args, **kwargs):
        if path.suffix == ".md":
            raise OSError("Injected MD failure")
        return (unlink if operation == "delete" else write)(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        if operation == "delete":
            mp.setattr(Path, "unlink", fail_md)
        else:
            mp.setattr(file_ledger, "_atomic_write_text", fail_md)
        with pytest.raises(OSError, match="Injected MD failure"):
            if operation == "create":
                hub.create_card(topic="Other")
            elif operation == "update":
                hub.update_card(c.card_id, dict(topic="Changed"), expected_revision=1)
            else:
                hub.delete_card(c.card_id, expected_revision=1)
    assert state() == before and hub.list_cards() == [c]
    assert not (hub.cards_dir / ".ledger-pending.json").exists()


async def test_f11_distill_does_not_restore_filtered_topic(env, isolated):
    x = Case(env)
    sid = x.session("source")
    x.repo.append_turn(sid, "Review", "ok")
    await commit_card_direct(x.e, x.m, dict(
        cwd=x.cwd, source_harness="codex", session_id=sid, topic="src/internal/synthetic_client.py",
        confirmed=["Always verify assumptions before proceeding"], entities=["SQLite", "synthetic_client"]))
    r = await x.c.post(x.base + f"/cards/{sid}/ep_001/distill-global", json={})
    card = r.raise_for_status().json()["card"]
    assert card["topic"] == "Global Insight" and card["entities"] == ["SQLite"]
    assert not x.m.global_hub.recall_cards("synthetic_client")

@pytest.mark.parametrize("new_correction", [False, True])
async def test_f06_f11_distill_rechecks_model_output(env, isolated, monkeypatch, new_correction):
    x = Case(env)
    sid = x.session("source")
    x.repo.append_turn(sid, "Review", "ok")
    await x.commit(sid, confirmed=["Always verify published changes"])
    old = "Always choose alpha for reviews"

    async def probe():
        return SimpleNamespace(available=True)

    async def complete(*args, **kwargs):
        if new_correction:
            corrections.append(x.m, x.s, dict(action="invalidate", invalidated_claim=old), sid=sid)
        return SimpleNamespace(data=dict(topic="src/internal/example.py", constraints=[old],
                                         entities=["public", "src/example.py"]))

    monkeypatch.setattr(x.e.backend, "probe", probe, raising=False)
    monkeypatch.setattr(x.e.backend, "complete_json", complete)
    r = await x.c.post(x.base + f"/cards/{sid}/ep_001/distill-global", json={})
    if new_correction:
        assert r.status_code == 409 and not x.m.global_hub.list_cards()
    else:
        data = r.raise_for_status().json()
        assert data["mode"] == "llm" and data["card"]["topic"] == "Global Insight"
        assert data["card"]["entities"] == ["public"]


async def test_f01_legacy_migration_fails_closed(env, isolated):
    x = Case(env)
    sid = await seed(x)
    with x.repo._connect() as db:
        for col in ("head_eligibility", "head_baseline", "head_source_revision"):
            db.execute(f"ALTER TABLE episodes DROP COLUMN {col}")
        db.execute("ALTER TABLE fold_leases DROP COLUMN baseline_owner_json")
    for _ in range(2):
        x.repo._upgrade_memcard()
    assert x.repo.get_episode_index(sid)["ep_001"]["head_eligibility"] == "unknown"
    await stop(x)
    assert (await overview(x))["stale_head_count"] == 1
    assert x.m.load_branch_state(x.s)[0] == "Old curated HEAD"
