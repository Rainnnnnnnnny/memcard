"""Positive regression cases for v0.4 hardening, based on audit/current/observations.py."""

import ast
import os
import json
from pathlib import Path
import pytest
from test_v04_m2_rollover import Case, env, isolated
from test_v04_m4_pro_mode_and_canon_sync import pre, switch, AG
from episodic_ctx.consolidator.router import ConsolidationRouter
from episodic_ctx.mcp_server.server import build_cross_host_delta
from episodic_ctx.storage.scope import text_sha256
from episodic_ctx.storage import fold_lease
from episodic_ctx.models import utc_now_iso


async def test_id_reuse(env, isolated):
    x = Case(env)
    url = "/api/v1/global/cards"
    old = (await x.c.post(url, json=dict(topic="old"))).raise_for_status().json()["card"]
    path = url + "/" + old["card_id"]
    (await x.c.delete(path)).raise_for_status()
    new = (await x.c.post(url, json=dict(topic="new"))).raise_for_status().json()["card"]
    stale = await x.c.put(path, json=dict(topic="edit of old", expected_revision=old["revision"]))
    assert old["card_id"] != new["card_id"] and stale.status_code in (404, 409)
    assert old["instance_id"] != new["instance_id"]
    assert (
        await x.c.delete(url + "/" + new["card_id"], params={"expected_instance_id": old["instance_id"]})
    ).status_code == 409
    assert x.m.global_hub.get_card(new["card_id"]).topic == "new"
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        ids = list(pool.map(lambda i: x.m.global_hub.create_card(topic=str(i)).card_id, range(8)))
    assert len(set(ids)) == 8


async def test_snapshot_race(env, isolated):
    x = Case(env)
    h, t = x.m.save_branch_state(x.s, head_text="baseline", tasks=["first"])
    x.m.save_branch_state(x.s, tasks=["first", "second"])
    path = x.base + "/branches/" + x.s.branch_dir_name + "/snapshot"
    r = await x.c.put(
        path,
        json={"head_text": "new", "expected_sha256": text_sha256(h), "tasks": [i.model_dump() for i in t]},
    )
    assert r.status_code == 409
    r = await x.c.put(path, json={"tasks": [f"item{i}" for i in range(301)]})
    assert r.status_code == 422 and x.m.load_branch_state(x.s)[0] == h
    from episodic_ctx.storage.prefix_commit import compute_tasks_digest

    assert (
        await x.c.put(path, json={"head_text": "only", "expected_sha256": text_sha256(h)})
    ).status_code == 200
    assert len(x.m.load_pending_tasks(x.s)) == 2
    assert (
        await x.c.put(path, json={"tasks": [], "expected_tasks_sha256": compute_tasks_digest(t)})
    ).status_code == 409
    assert (await x.c.put(path, json={"tasks": [str(i) for i in range(300)]})).status_code == 200


async def test_precompact_owner(env, isolated):
    x = Case(env)
    b = x.session("new")
    x.repo.append_turn(b, "correct", "yes")
    await x.commit(b, confirmed=["beta"], state_snapshot="correct beta")
    a = x.session("old")
    x.repo.append_turn(a, "old alpha", "old answer")
    x.e.backend.offline = True
    r = await x.c.post(
        "/internal/hook/pre-compact", json=dict(cwd=x.cwd, harness="codex", external_session_id="old")
    )
    assert r.status_code == 200 and x.m.load_branch_state(x.s)[0] == "correct beta"
    assert x.m.load_handoff_meta(x.s).last_session_id == b
    assert list(x.s.ledger_dir.rglob("precompact_*_raw.jsonl"))


async def test_incomplete_delete(env, isolated, monkeypatch):
    x = Case(env)
    a = x.session("source")
    x.repo.append_turn(a, "keep data", "ok")
    await x.commit(a, confirmed=["keep data"])

    def locked(*args, **kwargs):
        raise PermissionError("simulated busy dir")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", locked)
        try:
            x.m.delete_project(x.s.project_id)
        except PermissionError:
            pass
        else:
            pytest.fail("rename should fail")
    assert x.s.ledger_dir.is_dir() and x.repo.get_session(a) and x.repo.list_projects()
    assert x.m.delete_project(x.s.project_id)["removed_ledger_dir"]


async def test_global_remove(env, isolated):
    x = Case(env)
    x.m.save_global_canon("## engineering\n- 每次合并前执行测试\n## creative\n- 避免测试数据进入成品")
    with pytest.raises(ValueError):
        x.m.remove_global_rule(rule="测试")
    assert x.m.load_global_canon().count("测试") == 2
    assert len(x.m.remove_global_rule(rule="测试数据")[1]) == 1
    hub = x.m.global_hub
    (event,) = hub.observe_turn_for_global_promotion(
        project_id=x.s.project_id,
        project_profile="engineering",
        user_content="以后所有项目都先给三行结论再展开细节。",
    )
    hub.acknowledge_auto_event(event.id)
    x.m.remove_global_rule(rule=event.rule_text)
    x.m.add_global_rule(event.rule_text, category=event.scope)
    before = x.m.load_global_canon()
    hub.undo_auto_event(event.id)
    assert before and x.m.load_global_canon() == before


async def test_scope_tasks(env, isolated):
    x = Case(env)
    hub = x.m.global_hub
    first, _ = hub.add_task("review", scope="engineering", remind=False)
    second, all_tasks = hub.add_task("review", scope="creative", priority="P0")
    removed, _ = hub.remove_task("obsolete-id", match_text="review")
    assert not removed and second.scope == "creative" and len(hub.list_tasks()) == 2
    assert not hub.active_reminders("engineering") and len(hub.active_reminders("creative")) == 1


async def test_global_mcp_scope(tmp_path, isolated):
    from episodic_ctx.mcp_server.server import create_mcp_server

    server = create_mcp_server(
        enable_mcp_app=True, default_harness="codex", memcard_home=str(tmp_path / "home")
    )
    args = dict(scope="global", cwd=str(tmp_path))
    created = (
        await server.call_tool("memcard_commit_card", dict(**args, category="creative", topic="initial"))
    )[1]["card"]
    changed = (
        await server.call_tool(
            "memcard_commit_card", dict(**args, card_id=created["card_id"], confirmed=["new fact"])
        )
    )[1]["card"]
    assert changed["scope"] == created["scope"] == "creative"


async def test_attached_refold(env, isolated, tmp_path):
    from test_v04_m2_polish_and_single_turn import stop

    x = Case(env)
    for n in [0, 1]:
        a = x.session("A")
        if n:
            x.repo.append_turn(a, "user", "yes")
        result = await x.commit(a, confirmed=["alpha"])
        card = result["card"]
        await stop(x, tmp_path / "stream.jsonl", f"real tail {n}")
        turns = x.m.get_session_ledger(x.s).load_raw_archive(a, card.episode_id)
        try:
            r = await x.c.post(x.base + f"/cards/{a}/{card.episode_id}/refold", json={})
            detail = r.status_code
        except ValueError as exc:
            detail = str(exc)
        assert detail == 200
        assert x.m.get_session_ledger(x.s).load_raw_archive(a, card.episode_id) == turns
        assert turns[-1].user_content == f"real tail {n}"


async def test_refold_order(env, isolated):
    x = Case(env)
    a = x.session("A")
    for i in ["old", "new"]:
        x.repo.append_turn(a, i, "yes")
        await x.commit(a, confirmed=[i], rejected=["old"] if i == "new" else [], state_snapshot=i)
    r = await x.c.post(x.base + f"/cards/{a}/ep_001/refold", json={})
    assert r.status_code == 200
    assert [c.episode_id for c in x.m.list_project_cards(x.s)] == ["ep_001", "ep_002"]
    assert "Previous HEAD" not in (await x.start("other"))["inject_text"]


async def test_rev_delta(env, isolated):
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "old value", "ok")
    await x.commit(a, confirmed=["alpha"], state_snapshot="alpha")
    await switch(x)
    await x.start("mother", AG)
    since = utc_now_iso()
    r = await x.c.put(x.base + f"/cards/{a}/ep_001", json={"confirmed": ["beta"], "rejected": ["alpha"]})
    assert build_cross_host_delta(x.m, x.s, since=since)["has_updates"]
    assert "beta" in await pre(x)


async def test_trunc_canon(env, isolated):
    x = Case(env)
    await switch(x)
    x.e.config.orchestration.handoff_max_tokens = 400
    x.m.save_project_pinned_canon(x.s, "长规则" * 600 + "末条")
    p = await x.start("mother", AG)
    x.m.save_project_pinned_canon(x.s, "更正后的新规则")
    assert "末条" not in p["inject_text"]
    assert "CANON UPDATED" in await pre(x)
    assert "CANON UPDATED" not in await pre(x)
    x.m.save_project_pinned_canon(x.s, "")
    assert "CANON CLEARED" in await pre(x)


async def test_ticket_after_edit(env, isolated):
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "work", "ok")
    x.m.save_branch_state(x.s, head_text="alpha", tasks=["do old_work"])
    await x.prepare(a, target_harness="claude_code")
    x.m.save_branch_state(x.s, head_text="beta", tasks=[])
    p = await x.start("target")
    assert "beta" in p["inject_text"] and "old_work" not in p["inject_text"]


async def test_auto_old(env, isolated):
    x = Case(env)
    old = x.session("old", "claude_code")
    x.repo.append_turn(old, "independent", "ok")
    a = x.session("source", AG)
    x.repo.append_turn(a, "other work", "ok")
    p = await x.start("old")
    assert "other work" not in p["inject_text"]


async def test_rollback_stop(env, isolated, tmp_path):
    x = Case(env)
    log = tmp_path / "events.jsonl"
    x.e.config.modes.active = "enhanced"

    def write(n):
        with log.open("a", encoding="utf8") as f:
            for role in ("user", "assistant"):
                f.write(
                    json.dumps(
                        dict(
                            type="response_item",
                            payload=dict(type="message", role=role, content=f"{role}-{n}"),
                        )
                    )
                    + "\n"
                )

    async def stop():
        (
            await x.c.post(
                "/internal/hook/stop",
                json=dict(cwd=x.cwd, harness="codex", external_session_id="A", transcript_path=str(log)),
            )
        ).raise_for_status()
        await x.e.wait_for_background_tasks()

    a = x.session("A")
    x.e._in_flight_folds.add(a)
    for i in range(4):
        write(i)
    await stop()
    x.e._in_flight_folds.discard(a)
    x.repo.rollback_active_turns(a, 0)
    write(5)
    await stop()
    assert [t.user_content for t in x.repo.get_active_turns(a)] == ["user-5"]
    assert x.repo.list_audit_events(a, event_type="silent_fold_gate") or any(
        e["payload"]["reason"] == "smart_pre_gate"
        for e in x.repo.list_audit_events(a, event_type="silent_fold_skipped")
    )
    assert all(
        e["payload"]["reason"] != "superseded_stop"
        for e in x.repo.list_audit_events(a, event_type="silent_fold_skipped")
    )


async def test_equal_len_rewrite(env, isolated, tmp_path):
    x = Case(env)
    path = tmp_path / "log.jsonl"
    data = dict(cwd=x.cwd, harness=AG, external_session_id="source", transcript_path=str(path))
    for line in ("alpha", "bravo"):
        path.write_text(
            json.dumps(dict(type="USER_INPUT", content=line))
            + "\n"
            + json.dumps(dict(type="PLANNER_RESPONSE", response="done"))
            + "\n",
            encoding="utf8",
        )
        (await x.c.post("/internal/hook/pre-invocation", json=data)).raise_for_status()
    sid = x.session("source", AG)
    assert x.repo.history_epoch(sid) > 0 and [t.user_content for t in x.repo.get_active_turns(sid)] == [
        "bravo"
    ]


async def test_cue_early(env, isolated):
    from test_v04_m4_pro_mode_and_canon_sync import pressured

    x = Case(env)
    a = await pressured(x)
    await switch(x)
    for msg in ["方案A不对", "方案A是错的"]:
        r = await x.c.post(
            "/internal/hook/pre-invocation",
            json=dict(cwd=x.cwd, harness=AG, external_session_id="mother", last_user_input=msg),
        )
        assert "FOLD REQUIRED" not in r.raise_for_status().json()["inject_text"] and not fold_lease.active_id(
            x.repo, a
        )


async def test_missed_approval(env, isolated):
    x = Case(env)
    hub = x.m.global_hub

    def observe(pid, text):
        return hub.observe_turn_for_global_promotion(
            project_id=pid, project_profile="engineering", user_content=text
        )

    assert not observe("P1", "请始终使用简体中文回答所有问题")
    assert not observe("P2", "请不要使用简体中文回答所有问题")


async def test_global_fields(env, isolated):
    x = Case(env)
    r = await x.c.post("/api/v1/global/cards", json={"topic": "sample", "confirmed": "alpha"})
    assert r.status_code == 422 and not x.m.global_hub.list_cards()


async def test_card_etag(env, isolated):
    x = Case(env)
    a = x.session("A")
    x.repo.append_turn(a, "text", "yes")
    old = (await x.commit(a, confirmed=["ok"]))["card"]
    path = x.base + f"/cards/{a}/ep_001"
    edited = (await x.c.put(path, json=dict(confirmed=["新增" * 500]))).raise_for_status().json()["card"]
    assert edited["token_estimate"] > old.token_estimate + 300
    assert x.repo.get_episode_index(a)["ep_001"]["token_estimate"] == edited["token_estimate"]
    assert (await x.c.put(path, json=dict(confirmed=["字"]))).json()["card"]["token_estimate"] < edited[
        "token_estimate"
    ]


async def test_lease_epoch(env, isolated):
    x = Case(env)
    a = x.session("A", AG)
    x.repo.append_turn(a, "first", "yes")
    for i in range(3):
        item = fold_lease.issue_lease(x.m, x.s, a, base_backoff=0)
        fold_lease.fail_lease(x.repo, x.s, item["lease_id"], "sample")
    x.repo.rollback_active_turns(a, 0)
    x.repo.append_turn(a, "replacement", "yes")
    assert fold_lease.issue_lease(x.m, x.s, a, base_backoff=0)["status"] == "ISSUED"


async def test_corrupt_state(env, isolated):
    from episodic_ctx.storage.global_hub import CorruptStateError

    x = Case(env)
    hub = x.m.global_hub
    hub.add_task("keep me")
    for raw in (b"{", b"false", b"[42]"):
        hub.tasks_path.write_bytes(raw)
        with pytest.raises(CorruptStateError):
            hub.add_task("another")
        assert hub.tasks_path.read_bytes() == raw
        assert (await x.c.get("/api/v1/global/tasks")).status_code == 422
        hub.auto_path.write_bytes(raw)
        with pytest.raises(CorruptStateError):
            hub.observe_turn_for_global_promotion(
                project_id=x.s.project_id,
                project_profile="engineering",
                user_content="以后所有项目都先给三行结论再展开细节。",
            )
        assert hub.auto_path.read_bytes() == raw


async def test_duplicate(env, isolated):
    x = Case(env)
    tasks = [dict(id="task_1", text="one"), dict(id="task_1", text="two", status="done")]
    sid = x.session("A")
    with pytest.raises(ValueError):
        await x.commit(sid, confirmed=["ok"], pending_tasks=tasks, replace_tasks=True)
    assert not x.repo.get_session(sid).episode_count
    x.m.save_branch_state(x.s, tasks=["first"])
    path = x.m.branch_dir(x.s) / "pending_tasks.json"
    raw = json.dumps(tasks)
    path.write_text(raw, "utf8")
    r = await x.c.delete(x.base + "/branches/" + x.s.branch_dir_name + "/tasks/task_1")
    assert r.status_code in (409, 422) and path.read_text("utf8") == raw


def test_signal_and_cap():
    from episodic_ctx import hook_entry

    tree = ast.parse(Path(hook_entry.__file__).read_text("utf8"))
    assert [
        n.module if isinstance(n, ast.ImportFrom) else n.names[0].name
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
    ] == ["__future__", "os", "sys"]
    for n in (30000, 131072, 131073):
        raw = "H" * (n - 32768) + "T" * 32768 if n > 32768 else "a" * n
        data = dict(last_user_input=raw)
        hook_entry.bound_input(data)
        assert data["last_user_input"] == (raw if n <= 131072 else raw[:8192] + raw[-32768:])
        assert bool(data.get("last_user_input_truncated")) == (n > 131072)
    for t in [
        "是错的",
        "说错了",
        "搞错了",
        "记错了",
        "有误",
        "不成立",
        "之前记反了",
        "is wrong",
        "that's wrong",
        "incorrect",
    ]:
        assert ConsolidationRouter.has_revision_cue(t)


def test_error_signal():
    from episodic_ctx.consolidator.error_stub import detect_tool_error_signal

    for s in ["Process exited with code 1", "exit_code=1", "Exit code: -1"]:
        assert detect_tool_error_signal(dict(content=s), tool_name="shell")
    for s in [
        "0 failed",
        "没有异常",
        "无报错",
        "0 errors",
        "No error",
        "Showing lines 1-3 of 3\nError: failure",
    ]:
        assert not detect_tool_error_signal(dict(content=s), tool_name="shell")
    assert detect_tool_error_signal(
        dict(content="Showing lines 1-3 of 3", exit_code=-1), tool_name="read_file"
    )


def test_build(tmp_path, monkeypatch):
    from episodic_ctx.daemon import lifecycle

    monkeypatch.setattr(lifecycle, "__file__", str(tmp_path / "daemon/lifecycle.py"))
    p = tmp_path / "builder/recall.py"
    p.parent.mkdir()
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui/panel.html").touch()
    p.write_bytes(b"aaaa")
    t = p.stat().st_mtime_ns
    old = lifecycle.compute_code_build_id()
    p.write_bytes(b"bbbb")
    os.utime(p, ns=(t, t))
    assert lifecycle.compute_code_build_id() != old


def test_hws():
    from episodic_ctx.storage.rollover import working_set
    from episodic_ctx.models import Turn

    turn = Turn(
        session_id="x",
        turn_id=1,
        user_content="0.3.3 v0.4.0 work.py\n# error\n|failure|错误|",
        assistant_content="",
    )
    data = working_set("", [], [turn], ([], ""))
    assert data["recent_files"] == ["work.py"] and not data["recent_errors"]


async def test_gate_window(env, isolated):
    x = Case(env)
    gate = x.e.gatekeeper
    gate.orchestration.min_turns_before_fold = 1
    gate.rhythm_estimator = None
    t = x.repo.append_turn(x.session("g"), "ongoing", "discussion")
    for win in [512000, 200000, 258000]:
        result = await gate.evaluate(
            active_turns=[t], smart_pre_gate=True, context_window_tokens=win, context_tokens=121000
        )
        assert (result.reason == "smart_pre_gate") == (win == 512000)


async def test_restart_allocator(env, isolated):
    x = Case(env)
    hub = x.m.global_hub
    a = hub.create_card(topic="old")
    path = hub.cards_dir / (a.card_id + ".json")
    data = json.loads(path.read_bytes())
    del data["instance_id"]
    path.write_text(json.dumps(data), "utf8")
    (hub.root_dir / "card_sequence").unlink()
    old = hub.get_card(a.card_id)
    assert old.instance_id and old.instance_id == hub.get_card(a.card_id).instance_id
    hub.delete_card(a.card_id)
    x.repo.close()
    new = hub.create_card(topic="new")
    assert new.card_id != a.card_id and new.instance_id != old.instance_id
    assert (
        await x.c.put("/api/v1/global/cards/" + new.card_id, json={"confirmed": ["ok", 123]})
    ).status_code == 422


async def test_hot_reload_and_tamper(env, isolated):
    x = Case(env)
    a = x.session("hot")
    x.repo.append_turn(a, "alpha", "reply")
    old = (await x.commit(a, confirmed=["alpha"]))["card"]
    path = x.m.get_session_ledger(x.s).card_json_path(a, "ep_001")
    data = json.loads(path.read_bytes())
    data.update(confirmed=["长" * 1000], created_at=utc_now_iso())
    path.write_text(json.dumps(data), "utf8")
    changed = x.m.list_project_cards(x.s)[0]
    assert changed.created_at == old.created_at and changed.token_estimate > old.token_estimate + 400
    assert x.repo.get_episode_index(a)["ep_001"]["token_estimate"] == changed.token_estimate
    raw = x.m.get_session_ledger(x.s).archive_path(a, "ep_001")
    raw.write_bytes(raw.read_bytes().replace(b"alpha", b"bravo"))
    response = await x.c.post(x.base + f"/cards/{a}/ep_001/refold", json={})
    assert response.status_code == 422 and "folded evidence" in response.text
