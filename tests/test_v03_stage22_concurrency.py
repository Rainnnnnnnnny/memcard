"""Stage 2.2 concurrency contracts. All workers use isolated temporary homes."""
import asyncio
import hashlib
import json
import multiprocessing
import threading
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import httpx
import pytest

from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.mcp_server.app_bridge import commit_card_direct, commit_native_card, dispatch_app_api
from episodic_ctx.mcp_server.server import call_tool, change_tasks, dispatch
from episodic_ctx.storage.file_ledger import (
    FileLedger, merge_pending_tasks, render_card_markdown, render_structured_snapshot,
)
from episodic_ctx.storage.pin_proposals import PinProposalDetector
from episodic_ctx.storage.scope import ScopeManager, text_sha256
from episodic_ctx.storage.sqlite_repo import SQLiteRepository
from test_v03_daemon_mcp_ui import env
from test_v03_scopes_and_handoff import init

SPAWN = multiprocessing.get_context("spawn")


def _setup_worker(gate):
    global _gate
    _gate = gate


def _race(db, home, scope, i, action, proposal=None, gate=None):
    repo = SQLiteRepository(db)
    try:
        manager = ScopeManager(repo, memcard_home=home)
        (gate or _gate).wait(timeout=30)
        if action == "shared":
            change_tasks(manager, scope, dict(action="add", text=f"task {i}"))
            manager.add_pinned_rule(scope, f"rule {i}")
        elif action == "commit":
            args = dict(cwd=scope.canonical_root, confirmed=["checkpoint"], topic=f"topic {i}", pending_tasks=[f"task {i}"])
            return asyncio.run(commit_native_card(args, memcard_home=str(home)))["card"]["episode_id"]
        elif action == "observe":
            PinProposalDetector(repo).observe_turn(project_id=scope.project_id, turn_id=i,
                                                    user_content="Never discard archives")
        else:
            writes = []

            def publish(rule):
                writes.append(manager.add_pinned_rule(scope, rule))

            assert PinProposalDetector(repo).accept_proposal(proposal, publish).status == "accepted"
            return len(writes)
    finally:
        repo.close()


def _pool(size, gate):
    return ProcessPoolExecutor(size, mp_context=SPAWN, initializer=_setup_worker, initargs=(gate,))


@pytest.mark.asyncio
async def test_concurrent_tasks_and_pinned_canon_multiprocess_zero_lost_updates(env):
    _, m, _, p = env
    init(p["cwd"])
    s = m.init_project(p["cwd"])
    with _pool(5, SPAWN.Barrier(5)) as pool:
        jobs = [pool.submit(_race, m.repo.db_path, m.memcard_home, s, i, "shared") for i in range(5)]
        for job in jobs:
            job.result(timeout=60)
    directory = m.branch_dir(s)
    data = json.loads((directory / "pending_tasks.json").read_bytes())
    assert len(data) == 5 and {t["text"] for t in data} == {f"task {i}" for i in range(5)}
    assert (directory / "state_snapshot.md").read_text(encoding="utf8") == render_structured_snapshot("", data)
    assert sorted(m.load_project_pinned_canon(s).splitlines()) == [f"- rule {i}" for i in range(5)]
    m.save_branch_state(s, tasks=data + [f"task {i}" for i in range(5, 300)])
    with pytest.raises(ValueError):
        change_tasks(m, s, dict(action="add", text="overflow"))


@pytest.mark.asyncio
async def test_concurrent_commit_card_coroutines_and_multiprocess_no_422_and_preserves_tasks(env):
    e, m, _, p = env
    init(p["cwd"])
    s = m.init_project(p["cwd"])
    real = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "log", p["transcript_path"])
    m.repo.update_transcript_offset(real.session_id, 171)
    gate = SPAWN.Barrier(4)
    with _pool(3, gate) as pool:
        jobs = [pool.submit(_race, m.repo.db_path, m.memcard_home, s, i, "commit") for i in range(3)]
        await asyncio.to_thread(gate.wait, 30)
        results = await asyncio.gather(*(commit_card_direct(e, m, dict(
            cwd=p["cwd"], confirmed=["checkpoint"], topic=f"topic {i}", pending_tasks=[f"task {i}"])) for i in (3, 4)))
        ids = [job.result(timeout=60) for job in jobs] + [r["card"].episode_id for r in results]
    assert sorted(ids) == [f"ep_{i:03}" for i in range(1, 6)]
    meta = m.repo.get_session(real.session_id)
    assert meta.turn_count == 0 and meta.transcript_offset == 171
    native, = [x for x in m.repo.list_sessions() if x.external_session_id == "native"]
    assert native.turn_count == 5 and not m.repo.get_active_turns(native.session_id)
    assert {t.text for t in m.load_pending_tasks(s)} == {f"task {i}" for i in range(5)}
    empty = dict(cwd=p["cwd"], confirmed=["checkpoint"], topic="follow up", pending_tasks=[])
    assert len((await commit_card_direct(e, m, empty))["tasks"]) == 5
    assert not (await commit_card_direct(e, m, dict(empty, replace_tasks=True)))["tasks"]


@pytest.mark.asyncio
async def test_fold_branch_preserves_concurrent_cross_harness_head_tasks_and_handoff_meta(env, monkeypatch):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "log").session_id
    m.repo.append_turn(sid, "please verify", "ok")
    started, resume = asyncio.Event(), asyncio.Event()
    complete = e.backend.complete_json

    async def slow(*args, **kwargs):
        started.set()
        await resume.wait()
        return await complete(*args, **kwargs)

    monkeypatch.setattr(e.backend, "complete_json", slow)
    job = asyncio.create_task(dispatch(e, m, "memcard_fold", dict(cwd=p["cwd"], harness="codex")))
    await asyncio.wait_for(started.wait(), 5)
    await commit_card_direct(e, m, dict(cwd=p["cwd"], confirmed=["checkpoint"], topic="curated", pending_tasks=["review"]))
    meta = m.load_handoff_meta(s)
    resume.set()
    assert (await job)["card"].source_harness == "codex"
    head, tasks = m.load_branch_state(s)
    assert head == "curated" and {t.text for t in tasks} == {"review", "verify"}
    assert m.load_handoff_meta(s) == meta and meta.last_harness == "antigravity"


@pytest.mark.asyncio
async def test_precompact_does_not_clobber_other_harness_curated_head_while_preserving_raw_backup(env):
    e, m, client, p = env
    await commit_card_direct(e, m, dict(cwd=p["cwd"], confirmed=["checkpoint"], topic="curated"))
    s = m.resolve_scope(p["cwd"])
    meta = m.load_handoff_meta(s)
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "log").session_id
    turns = [m.repo.append_turn(sid, f"raw-{i}", "reply") for i in range(3)]
    payload = dict(cwd=p["cwd"], harness="codex", external_session_id="log")
    e.config.orchestration.pre_compact_timeout_seconds = .05
    e.backend.delay = .3
    for offline in (True, False):
        e.backend.offline = offline
        res = (await client.post("/internal/hook/pre-compact", json=payload)).raise_for_status().json()
        assert res["backup_saved"] and res["continuing_in_background"] == (not offline)
        assert m.load_branch_state(s)[0] == "curated" and m.load_handoff_meta(s) == meta
        files = list(m.get_session_ledger(s).archive_dir(sid).glob("precompact_*_raw.jsonl"))
        assert len(files) == (1 if offline else 2)
        for file in files:
            assert [json.loads(line) for line in file.read_bytes().splitlines()] == [json.loads(t.model_dump_json()) for t in turns]
        packet = (await client.post("/internal/hook/session-start", json=dict(payload, source="compact"))).json()
        assert packet["mode"] == "compact_recovery"
        assert ("raw-2" if offline else "landed") in packet["inject_text"]


@pytest.mark.asyncio
async def test_mcp_write_timeout_never_replays_locally_while_read_and_connect_error_behave_safely(env, monkeypatch):
    _, m, _, p = env
    s = m.init_project(p["cwd"])
    base = "/api/v1/projects/" + s.project_id
    branch = base + "/branches/" + s.branch_dir_name
    options = dict(memcard_home=str(m.memcard_home), daemon_url="http://127.0.0.1:1")
    original = httpx.AsyncClient.request
    error = httpx.ReadTimeout
    seen = []

    async def fail(self, *args, **kwargs):
        if isinstance(self._transport, httpx.ASGITransport):
            return await original(self, *args, **kwargs)
        seen.append(self.timeout.read)
        raise error("simulated")

    monkeypatch.setattr(httpx.AsyncClient, "request", fail)
    args = dict(cwd=p["cwd"], action="add", text="task", rule="rule")
    writes = [
        (lambda: call_tool("memcard_tasks", args, **options), 15),
        (lambda: call_tool("memcard_pin", args, **options), 15),
        (lambda: commit_native_card(dict(cwd=p["cwd"], topic="native", confirmed=["checkpoint"]), **options), 15),
        (lambda: dispatch_app_api("PUT", branch+"/snapshot", {"head_text":"saved"}, **options), 15),
        (lambda: dispatch_app_api("POST", branch+"/tasks", {"text":"other"}, **options), 15),
        (lambda: call_tool("memcard_fold", args, **options), 65),
        (lambda: call_tool("memcard_refold", args, **options), 65),
        (lambda: dispatch_app_api("POST", base+"/cards/s/ep_001/refold", **options), 65),
    ]
    for write, timeout in writes:
        with pytest.raises(httpx.ReadTimeout):
            await write()
        assert seen[-1] == timeout
    assert not m.repo.list_sessions() and not m.branch_dir(s).exists()
    assert not (s.ledger_dir / "pinned_canon.md").exists()
    assert "cards" in await call_tool("memcard_recall", dict(cwd=p["cwd"], query="test"), **options)
    assert "projects" in await dispatch_app_api("GET", "/api/v1/projects", **options)
    assert seen[-2:] == [5, 5]
    error = httpx.ConnectError
    for write, _ in writes[:5]:
        await write()
    assert m.load_project_pinned_canon(s) == "- rule"
    assert m.load_branch_state(s)[0] == "saved"
    assert [t.text for t in m.load_pending_tasks(s)] == ["task", "other"]
    assert len(m.list_project_cards(s)) == 1


@pytest.mark.asyncio
async def test_cross_harness_fold_unfold_refold_disambiguation_and_pin_remove_by_rule(env):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    hosts = ("codex", "antigravity")
    ids = {h: m.repo.find_or_create_harness_session(s.project_id, s.git_branch, h, "log").session_id for h in hosts}
    for h in hosts:
        m.repo.append_turn(ids[h], h, "ok")

    async def run(tool, **args):
        return await dispatch(e, m, "memcard_"+tool, dict(cwd=p["cwd"], **args))

    for h in hosts:
        assert (await run("fold", harness=h))["card"].session_id == ids[h]
        if h == "codex":
            assert m.repo.get_active_turns(ids["antigravity"])
    result = await run("unfold", episode_id="ep_001")
    assert result["ambiguous"] and "found" not in result
    assert {x["source_harness"]: x["session_id"] for x in result["matched_sessions"]} == ids
    assert result["turns"][0].session_id == result["session_id"]
    with pytest.raises(ValueError) as exc:
        await run("refold", episode_id="ep_001")
    assert all(h in str(exc.value) and ids[h] in str(exc.value) for h in hosts)
    for h, selector in zip(hosts, [dict(harness="codex"), dict(session_id=ids["antigravity"])]):
        card = (await run("refold", episode_id="ep_001", **selector))["card"]
        assert card.session_id == ids[h] and card.revision == 2
    await run("pin", action="add", rule="target rule")
    m.save_project_pinned_canon(s, "- new\n" + m.load_project_pinned_canon(s))
    assert (await run("pin", action="remove", index=1, rule="- target  rule"))["text"] == "- new"
    assert not (await run("pin", action="remove", index=1))["text"]


@pytest.mark.asyncio
async def test_ui_optimistic_locking_returns_409_on_stale_card_pinned_and_snapshot_edits(env):
    e, m, client, p = env
    card = (await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="first")))["card"]
    base = "/api/v1/projects/" + card.project_id
    a, b = [(await client.get(base+"/overview")).json() for _ in range(2)]
    assert a["cards"] == b["cards"]
    cases = [
        ("/cards/"+card.session_id+"/ep_001", "topic", dict(expected_revision=b["cards"][0]["revision"])),
        ("/pinned", "text", dict(expected_sha256=b["pinned_sha256"])),
        ("/branches/"+a["branch_dir"]+"/snapshot", "head_text", dict(expected_sha256=b["head_sha256"])),
    ]
    for route, field, check in cases:
        if field == "head_text":
            # The preceding card edit invalidated the old preview. Retain the
            # original HEAD hash to exercise the independent text CAS below.
            preview = (await client.get(base+"/overview")).raise_for_status().json()
            check["expected_cards_version"] = preview["head_cards_version"]
        ok = await client.put(base+route, json={field:"winner", **check})
        assert ok.status_code == 200
        if field != "topic":
            assert text_sha256("winner") in ok.json().values()
        stale = await client.put(base+route, json={field:"loser", **check})
        assert stale.status_code == 409
    latest = (await client.get(base+"/overview")).json()
    assert latest["cards"][0]["topic"] == latest["pinned_canon"] == latest["head_text"] == "winner"
    assert (await client.put(base+cases[0][0], json={"topic":None})).status_code == 422
    for route, field, _ in cases:
        assert (await client.put(base+route, json={field:"legacy"})).status_code == 200


def test_panel_html_optimistic_locking_and_conflict_refresh_keeps_all_guards():
    html = UI_PANEL_PATH.read_text(encoding="utf8")
    assert "expected_revision: c.revision" in html and html.count("expected_sha256") >= 2
    assert "lastOverview?.pinned_sha256" in html and "lastOverview?.head_sha256" in html
    assert html.count("conflictNotice:") == 2
    catch = html.split("async function save(")[1].split("function drawCard")[0].split("catch")[1]
    assert catch.index("409|conflict") < catch.index("await refresh()") < catch.index("t('conflictNotice')")
    for token in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert token not in html
    assert "window.MEMCARD_BRIDGE.request" in html
    assert 'method === "GET" ? {method} : {method,body:JSON.stringify(body)}' in html
    guard = html.split("for(const rule of c.constraints)")[1].split("保存卡片")[0]
    assert all(t in guard for t in ("锁定红线", "save(base+'/pinned'", "lines.some"))
    query = html.split("$('recall-query-input').oninput")[1]
    assert query.index("if (!base) return;") < query.index("await request(")
    if shutil.which("node"):
        save = html[html.index("async function save("):html.index("function drawCard")]
        stub = """
const assert = require('node:assert/strict');
const notice={}, $=()=>notice, t=x=>x, base='/project', br='/branch';
const project={value:'p'}, branch={value:'b'};
const lastOverview={project_id:'p',git_branch:'b',pinned_sha256:'pin', head_sha256:'head'};
let refreshes=0;
async function refresh(){ refreshes++; notice.textContent=''; }
async function request(path,method,body){
  assert.equal(body.expected_sha256,path.startsWith(base)?'pin':'head');
  throw Error('HTTP 409');
}
"""
        check = """
(async()=>{
  await save(base+'/pinned');
  assert.equal(notice.textContent,'conflictNotice');
  await save(br+'/snapshot');
  assert.equal(notice.textContent,'conflictNotice');
  project.value='another';
  await save(base+'/pinned');
  assert.equal(refreshes,2);
})().catch(error=>{console.error(error); process.exitCode=1});
"""
        subprocess.run(["node", "-"], input=stub+save+check, encoding="utf8", check=True, timeout=8)


@pytest.mark.asyncio
async def test_pin_proposals_concurrent_observe_and_accept_zero_integrity_error(env):
    _, m, _, p = env
    s = m.init_project(p["cwd"])
    gate = SPAWN.Barrier(6)
    with _pool(3, gate) as processes, ThreadPoolExecutor(3) as threads:
        def run(action, pid=None):
            jobs = [pool.submit(_race, m.repo.db_path, m.memcard_home, s, i, action, pid,
                                gate if pool is threads else None)
                    for i, pool in enumerate([processes]*3 + [threads]*3, 1)]
            return [job.result(timeout=60) for job in jobs]

        run("observe")
        detector = PinProposalDetector(m.repo)
        proposal, = detector.list_pending(s.project_id)
        assert sorted(proposal.evidence_turns) == list(range(1, 7))
        assert sum(run("accept", proposal.id)) == 1
    assert not detector.list_pending(s.project_id)
    assert m.load_project_pinned_canon(s) == "- Never discard archives"


@pytest.mark.asyncio
async def test_file_ledger_load_cards_concurrent_with_save_episode_no_false_hot_reload(env, monkeypatch):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "native").session_id
    writer = m.get_session_ledger(s)
    reader_db = SQLiteRepository(m.repo.db_path)
    reader = FileLedger(writer.root_dir, repo=reader_db)
    reader.cards_dir(sid).mkdir(parents=True, exist_ok=True)
    scanning, published, captured = (threading.Event() for _ in range(3))
    scan = reader._read_directory
    write = writer._write

    def read_partial(directory):
        scanning.set()
        assert published.wait(10)
        files = scan(directory)
        captured.set()
        assert "ep_001.json" in files and "ep_001.md" not in files
        return files

    def pause_after_json(path, content, **kwargs):
        result = write(path, content, **kwargs)
        if path.name == "ep_001.json":
            published.set()
            assert captured.wait(10)
        return result

    monkeypatch.setattr(reader, "_read_directory", read_partial)
    monkeypatch.setattr(writer, "_write", pause_after_json)
    try:
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(reader.load_cards, sid)
            assert scanning.wait(10)
            saved = (await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="published")))["card"]
            assert job.result(timeout=10) == [saved]
        monkeypatch.setattr(reader, "_read_directory", scan)
        json_path, md_path = writer.card_json_path(sid, "ep_001"), writer.card_md_path(sid, "ep_001")
        stale = scan(json_path.parent)
        old_index = reader_db.get_episode_index(sid)["ep_001"]
        updated = writer.replace_episode_via_refold(saved.model_copy(update={"topic":"new"}), old_card=saved)
        stale[md_path.name] = scan(json_path.parent)[md_path.name]
        assert reader._load_or_hot_reload_single(sid, "ep_001", json_path, old_index, stale) == updated
        assert reader.load_cards(sid) == [updated] and not updated.user_verified
        row = reader_db.get_episode_index(sid)["ep_001"]
        assert row["revision"] == 2 and json.loads(json_path.read_bytes()) == updated.model_dump(mode="json")
        assert md_path.read_text(encoding="utf8") == render_card_markdown(updated)
        for kind, path in (("json", json_path), ("md", md_path)):
            assert row[kind+"_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    finally:
        reader.close()
        reader_db.close()


def test_pending_merge_preserves_ids_history_and_normalizes_priorities():
    original = merge_pending_tasks([], ["[P2] Check  API", "ship"])
    by_text = {t.text: t for t in original}
    merged = merge_pending_tasks(original, [{"text":"check api", "status":"done"}, "[P0] SHIP", "extra"],
                                 max_open=1)
    assert [(t.id, t.priority, t.status) for t in merged] == [
        (by_text["ship"].id, "P0", "open"), (by_text["Check  API"].id, "P1", "done")]
    assert by_text["Check  API"].status == "open" and by_text["ship"].priority == "P1"
    assert text_sha256(" a\r\nb ") == text_sha256("a\nb")


@pytest.mark.asyncio
async def test_native_and_fold_rollback_all_files_on_handoff_failure(env, monkeypatch):
    import episodic_ctx.storage.file_ledger as files

    e, m, _, p = env
    args = dict(cwd=p["cwd"], confirmed=["checkpoint"], topic="original", pending_tasks=["original"])
    saved = (await commit_card_direct(e, m, args))["card"]
    scope = m.resolve_scope(p["cwd"])
    branch = m.branch_dir(scope)
    before = {f.name: f.read_bytes() for f in branch.iterdir()}
    old_meta = m.load_handoff_meta(scope)
    write = files._atomic_write_text

    def fail(path, text):
        if path.name == "handoff_meta.json":
            raise OSError("handoff failure")
        return write(path, text)

    with pytest.raises(ValueError):
        await commit_card_direct(e, m, dict(args, pending_tasks=[{"priority":"invalid"}]))
    assert m.repo.get_session(saved.session_id).turn_count == 1
    monkeypatch.setattr(files, "_atomic_write_text", fail)
    with pytest.raises(OSError, match="handoff failure"):
        await commit_card_direct(e, m, dict(args, topic="other", pending_tasks=["other"]))
    sid = m.repo.find_or_create_harness_session(scope.project_id, scope.git_branch, "codex", "fold").session_id
    m.repo.append_turn(sid, "keep active", "reply")
    with pytest.raises(OSError, match="handoff failure"):
        await dispatch(e, m, "memcard_fold", dict(cwd=p["cwd"], session_id=sid))
    assert len(m.repo.get_active_turns(sid)) == 1
    assert m.repo.get_session(saved.session_id).turn_count == 1
    assert [c.topic for c in m.list_project_cards(scope)] == ["original"]
    assert {f.name: f.read_bytes() for f in branch.iterdir()} == before
    assert m.load_handoff_meta(scope) == old_meta


def _interrupt_shared_write(db, home, scope):
    import os
    repo = SQLiteRepository(db)
    m = ScopeManager(repo, memcard_home=home)
    with repo.fold_transaction():
        m.save_branch_state(scope, head_text="uncommitted", tasks=["lost"])
        m.add_pinned_rule(scope, "uncommitted")
        m.update_handoff_meta(scope, last_harness="codex", last_session_id="lost")
        os._exit(33)


@pytest.mark.asyncio
async def test_interrupted_multi_file_write_recovers_on_existing_manager(env):
    _, m, _, p = env
    s = m.init_project(p["cwd"])
    m.save_branch_state(s, head_text="stable", tasks=["stable"])
    worker = SPAWN.Process(target=_interrupt_shared_write, args=(m.repo.db_path, m.memcard_home, s))
    worker.start()
    worker.join(30)
    assert worker.exitcode == 33
    assert m.load_handoff_meta(s) is None
    assert not m.load_project_pinned_canon(s)
    assert m.load_branch_state(s)[0] == "stable"
    assert [t.text for t in m.load_pending_tasks(s)] == ["stable"]


@pytest.mark.asyncio
async def test_rollback_during_directory_scan_does_not_resurrect_card(env, monkeypatch):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "antigravity", "native").session_id
    ledger = m.get_session_ledger(s)
    original = ledger._read_directory
    captured = {}

    def rollback(*args):
        captured.update(original(ledger.cards_dir(sid)))
        raise RuntimeError("injected rollback")

    monkeypatch.setattr(m.repo, "cas_mark_turns_folded", rollback)
    with pytest.raises(RuntimeError, match="injected"):
        await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="cancelled"))
    assert "ep_001.json" in captured
    monkeypatch.setattr(ledger, "_read_directory", lambda directory: captured)
    assert ledger.load_cards(sid) == []
    assert not m.repo.get_episode_index(sid)


@pytest.mark.asyncio
async def test_outer_transaction_rollback_keeps_nested_ledger_undo(env):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    ledger = m.get_session_ledger(s)
    with pytest.raises(RuntimeError, match="abort outer"):
        with m.repo.fold_transaction():
            with ledger.transaction():
                ledger.save_state_snapshot("nested", "temporary")
            m.save_branch_state(s, head_text="temporary")
            raise RuntimeError("abort outer")
    assert not ledger.load_state_snapshot("nested")
    assert m.load_branch_state(s) == ("", [])


@pytest.mark.asyncio
async def test_transcript_cursor_rechecked_after_another_writer_ingests(env, monkeypatch):
    from episodic_ctx.harnesses.claude_code import ClaudeCodeAdapter

    e, m, client, p = env
    e.backend.offline = True
    parse = ClaudeCodeAdapter.parse_incremental_turns
    other = SQLiteRepository(m.repo.db_path)

    def race(self, path, session_id, start_offset, **kw):
        batch = parse(self, path, session_id, start_offset, **kw)
        if start_offset == 0:
            with other.fold_transaction():
                for t in batch.turns:
                    other.append_turn(session_id, t.user_content, t.assistant_content)
                other.update_transcript_offset(session_id, batch.new_offset)
        return batch

    monkeypatch.setattr(ClaudeCodeAdapter, "parse_incremental_turns", race)
    try:
        response = await client.post("/internal/hook/pre-compact", json=p)
        sid = response.raise_for_status().json()["session_id"]
        assert len(m.repo.get_all_turns(sid)) == 3
        assert m.repo.get_session(sid).transcript_offset == 10
    finally:
        other.close()


@pytest.mark.asyncio
async def test_same_head_new_owner_and_concurrently_completed_task_are_preserved(env, monkeypatch):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    m.save_branch_state(s, head_text="same")
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "log").session_id
    m.repo.append_turn(sid, "fold", "ok")
    complete = e.backend.complete_json

    async def race(*args, **kwargs):
        await commit_card_direct(e, m, dict(cwd=p["cwd"], confirmed=["checkpoint"], topic="same", pending_tasks=["verify"]))
        task, = m.load_pending_tasks(s)
        change_tasks(m, s, dict(action="done", task_id=task.id))
        return await complete(*args, **kwargs)

    monkeypatch.setattr(e.backend, "complete_json", race)
    await dispatch(e, m, "memcard_fold", dict(cwd=p["cwd"], session_id=sid))
    assert m.load_branch_state(s)[0] == "same"
    assert m.load_handoff_meta(s).last_harness == "antigravity"
    assert m.load_pending_tasks(s)[0].status == "done"


@pytest.mark.asyncio
async def test_manual_card_edit_invalidates_stale_ui_and_index_rollback_is_retryable(env, monkeypatch):
    e, m, client, p = env
    card = (await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="original")))["card"]
    ledger = m.get_session_ledger(m.resolve_scope(p["cwd"]))
    sid = card.session_id
    path = ledger.card_json_path(sid, card.episode_id)
    md = ledger.card_md_path(sid, card.episode_id)
    original_md = md.read_bytes()
    edited = card.model_copy(update={"topic":"manual"}).model_dump_json().encode()
    path.write_bytes(edited)

    def fail(*args, **kwargs):
        raise OSError("index failed")

    with monkeypatch.context() as patch:
        patch.setattr(m.repo, "update_episode_from_hot_reload", fail)
        with pytest.raises(OSError, match="index failed"):
            ledger.load_cards(sid)
    assert path.read_bytes() == edited and md.read_bytes() == original_md
    url = f"/api/v1/projects/{card.project_id}/cards/{sid}/{card.episode_id}"
    assert (await client.put(url, json=dict(topic="stale", expected_revision=1))).status_code == 409
    latest = ledger.load_card(sid, card.episode_id)
    assert latest.topic == "manual" and latest.revision == 2
    assert m.repo.get_episode_index(sid)[card.episode_id]["revision"] == 2
    assert (await client.put(url, json=dict(topic="approved", expected_revision=2))).status_code == 200


@pytest.mark.asyncio
async def test_caught_inner_failure_cannot_commit_partial_outer_write(env, monkeypatch):
    _, m, _, p = env
    s = m.init_project(p["cwd"])
    ledger = m.get_session_ledger(s)
    original = ledger.write_project_file

    def fail(path, text):
        if path.name == "state_snapshot.md":
            raise OSError("injected failure")
        return original(path, text)

    monkeypatch.setattr(ledger, "write_project_file", fail)
    with pytest.raises(RuntimeError, match="rollback"):
        with m.repo.fold_transaction():
            try:
                m.save_branch_state(s, head_text="bad", tasks=["partial"])
            except OSError:
                pass
    assert not (m.branch_dir(s) / "pending_tasks.json").exists()


@pytest.mark.asyncio
async def test_refold_racing_ui_edit_returns_conflict_without_holding_writer(env, monkeypatch):
    e, m, client, p = env
    card = (await commit_card_direct(e, m, dict(cwd=p["cwd"], topic="initial")))["card"]
    url = f"/api/v1/projects/{card.project_id}/cards/{card.session_id}/{card.episode_id}"
    complete = e.backend.complete_json

    async def concurrent_edit(*args, **kwargs):
        assert m.repo._transaction is None
        response = await client.put(url, json={"expected_revision":1, "topic":"winner"})
        assert response.status_code == 200
        return await complete(*args, **kwargs)

    monkeypatch.setattr(e.backend, "complete_json", concurrent_edit)
    assert (await client.post(url+"/refold")).status_code == 409
    latest = m.list_project_cards(m.resolve_scope(p["cwd"]))[0]
    assert latest.topic == "winner" and latest.revision == 2


@pytest.mark.asyncio
async def test_reopening_sixth_task_cannot_evict_another_open_task(env):
    _, m, _, p = env
    s = m.init_project(p["cwd"])
    m.save_branch_state(s, tasks=[{"id":"done", "text":"done", "status":"done"}] + [f"t{i}" for i in range(300)])
    before = m.load_pending_tasks(s)
    with pytest.raises(ValueError):
        change_tasks(m, s, dict(action="update", task_id="done", status="open", priority="P0"))
    assert m.load_pending_tasks(s) == before


@pytest.mark.asyncio
async def test_shared_ledger_threads_do_not_join_uncommitted_publication(env):
    _, m, _, p = env
    s = m.init_project(p["cwd"])
    ledger = m.get_session_ledger(s)
    published, reading, abort = (threading.Event() for _ in range(3))

    def writer():
        with pytest.raises(RuntimeError, match="cancel"):
            with ledger.transaction():
                ledger.save_state_snapshot("race", "temporary")
                m.save_branch_state(s, head_text="temporary", tasks=["temporary"])
                published.set()
                assert abort.wait(5)
                raise RuntimeError("cancel")

    def reader():
        assert published.wait(5)
        assert ledger._undo is None
        reading.set()
        return ledger.load_state_snapshot("race"), m.load_branch_state(s)

    with ThreadPoolExecutor(2) as pool:
        write, read = pool.submit(writer), pool.submit(reader)
        try:
            assert reading.wait(5)
        finally:
            abort.set()
        write.result(timeout=10)
        assert read.result(timeout=10) == ("", ("", []))
    assert not ledger._journal.exists()


@pytest.mark.asyncio
async def test_markdown_insert_does_not_alias_task_id_or_lose_done_history(env):
    _, m, _, p = env
    s = m.init_project(p["cwd"])
    _, tasks = m.save_branch_state(s, tasks=["original", "history"])
    change_tasks(m, s, dict(action="done", task_id=tasks[1].id))
    path = m.branch_dir(s) / "state_snapshot.md"
    text = path.read_text(encoding="utf8")
    path.write_text(text.replace("- [ ] [P1] original", "- [ ] [P1] new\n- [ ] [P1] original"), encoding="utf8")
    items = m.load_pending_tasks(s)
    assert len({t.id for t in items}) == 3
    remaining = change_tasks(m, s, dict(action="remove", task_id=tasks[0].id))
    assert [(t.text, t.status) for t in remaining] == [("new", "open"), ("history", "done")]


@pytest.mark.asyncio
async def test_markdown_repeated_title_preserves_done_history(env):
    _, manager, _, project = env
    scope = manager.init_project(project["cwd"])
    _, [original] = manager.save_branch_state(scope, tasks=["weekly review"])
    change_tasks(manager, scope, dict(action="done", task_id=original.id))
    path = manager.branch_dir(scope) / "state_snapshot.md"
    with path.open("a", encoding="utf8") as stream:
        stream.write("\n- [ ] [P1] weekly review\n")
    current, history = manager.load_pending_tasks(scope)
    assert current.text == history.text == original.text
    assert current.status == "open" and current.id != original.id
    assert history.status == "done" and history.id == original.id


@pytest.mark.asyncio
async def test_explicit_native_session_rejects_cross_harness_write(env):
    e, m, _, p = env
    s = m.init_project(p["cwd"])
    sid = m.repo.find_or_create_harness_session(s.project_id, s.git_branch, "codex", "log").session_id
    m.repo.append_turn(sid, "keep", "reply")
    with pytest.raises(ValueError, match="harness"):
        await commit_card_direct(e, m, dict(cwd=p["cwd"], session_id=sid, topic="wrong", source_harness="antigravity"))
    assert len(m.repo.get_active_turns(sid)) == 1
    assert not m.repo.get_episode_index(sid)

