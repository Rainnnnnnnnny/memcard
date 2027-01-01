"""Acceptance tests for v0.4.0 Direction 2 (Upgraded): White-Box Global Memory Hub.

Covers:
1. Global Canon (`~/.memcard/global_canon.md`): `all/engineering/creative/general` (+ `work/chat` shortcut aliases),
   100,000-char storage cap + 32,000-token per-profile hot-injection ceiling, Project Pinned Canon precedence,
   and non-starving handoff budget expansion for large active Global Canon.
2. Global Tasks & Cross-Project Reminders (`~/.memcard/global/pending_tasks.json`): CRUD, scope filtering,
   1,000 open task capacity, selective startup injection (only `remind=True`, max 20, zero bloat).
3. Global 4-Slot Cold Memory Cards (`~/.memcard/global/cards/gc_XXX.{json,md}`): CRUD, 409 revision CAS,
   0 default prompt token overhead, unlimited cold storage/listing, BM25/keyword recall on demand.
4. Cross-Project Repeated-Preference Auto-Promotion: zero-LLM deterministic detection across >= 2 projects
   or explicit global intent, filtering out project-specific paths/files, plus erase/dismiss blacklist.
5. Conversational AI Write / Erase / Recall via existing 8/11 MCP tools (0 new MCP tools!).
6. Pure-DOM Global Hub dedicated page, locked bilingual layout & all 6 locked compatibility gates.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from episodic_ctx import __version__
from episodic_ctx.builder.handoff_renderer import render_handoff_context
from episodic_ctx.cli_memcard import app as cli_app
from episodic_ctx.config import build_memcard_default_config
from episodic_ctx.daemon.lifecycle import compute_code_build_id
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.harnesses.base import strip_memcard_context
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS
from episodic_ctx.mcp_server.app_bridge import MCP_APP_TOOL_NAMES, commit_card_direct, dispatch_app_api
from episodic_ctx.mcp_server.server import MCP_TOOL_NAMES, create_mcp_server, dispatch, overview
from episodic_ctx.models import estimate_tokens
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.global_canon import (
    GLOBAL_CANON_FILENAME,
    GLOBAL_CANON_HEADING,
    GLOBAL_CANON_MAX_CHARS,
    GLOBAL_CANON_MAX_INJECT_TOKENS,
    GLOBAL_MAX_OPEN_TASKS,
    GLOBAL_REMINDER_INJECT_LIMIT,
    describe_global_canon,
    filter_global_canon_for_profile,
    parse_global_canon,
    render_effective_global_canon,
    validate_global_canon,
)
from episodic_ctx.storage.pin_proposals import PinProposalDetector
from episodic_ctx.storage.scope import ScopeManager
from test_v03_stage23_ux_and_windows_polish import run_panel


@pytest.fixture
async def global_canon_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "memcard_home"
    work_code = tmp_path / "repo_code"
    work_code_b = tmp_path / "repo_code_b"
    work_novel = tmp_path / "repo_novel"
    work_fresh = tmp_path / "repo_fresh"
    for d in (work_code, work_code_b, work_novel, work_fresh):
        d.mkdir()
    monkeypatch.setenv("MEMCARD_HOME", str(home))
    monkeypatch.delenv("MEMCARD_TASK_TRACK", raising=False)
    cfg = build_memcard_default_config(memcard_home=home)
    engine = EpisodicEngine(cfg)
    manager = ScopeManager(engine.repo, memcard_home=home)
    app = create_app(engine=engine, scope_manager=manager, local_token="gc-secret")
    headers = {"X-MemCard-Token": "gc-secret"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        yield engine, manager, client, work_code, work_code_b, work_novel, work_fresh, home
    await engine.aclose()


def test_global_canon_parsing_aliases_profile_filtering_dedup_and_hard_limits():
    raw = """
<!-- top comment ignored -->
- Top unheaded rule defaults to all

## all (通用)
- Reply in concise Chinese
- Top unheaded rule defaults to all

## engineering
- Prefer minimal diffs and deterministic tests

## work
- Keep shell commands repeatable
- Reply in concise Chinese

## creative (小说创作)
- Keep character voices distinct across chapters

## chat
- Preserve playful banter tone

## general
- Lead with a direct conclusion
"""
    sections = parse_global_canon(raw)
    assert sections["all"] == [
        "- Top unheaded rule defaults to all",
        "- Reply in concise Chinese",
        "- Top unheaded rule defaults to all",
    ]
    assert sections["engineering"] == [
        "- Prefer minimal diffs and deterministic tests",
        "- Keep shell commands repeatable",
        "- Reply in concise Chinese",
    ]
    assert sections["creative"] == [
        "- Keep character voices distinct across chapters",
        "- Preserve playful banter tone",
    ]
    assert sections["general"] == ["- Lead with a direct conclusion"]

    eng = filter_global_canon_for_profile(raw, "engineering")
    cre = filter_global_canon_for_profile(raw, "creative")
    gen = filter_global_canon_for_profile(raw, "general")

    assert "- Prefer minimal diffs and deterministic tests" in eng
    assert "- Keep shell commands repeatable" in eng
    assert "character voices" not in eng and "direct conclusion" not in eng
    assert eng.count("Reply in concise Chinese") == 1

    assert "- Keep character voices distinct across chapters" in cre
    assert "- Preserve playful banter tone" in cre
    assert "minimal diffs" not in cre and "direct conclusion" not in cre

    assert "- Lead with a direct conclusion" in gen
    assert "minimal diffs" not in gen and "character voices" not in gen

    assert GLOBAL_CANON_MAX_CHARS == 100_000
    assert GLOBAL_CANON_MAX_INJECT_TOKENS == 32_000
    assert GLOBAL_MAX_OPEN_TASKS == 1_000
    assert GLOBAL_REMINDER_INJECT_LIMIT == 20

    # Large personal canon (~25,000 Chinese chars / ~18,750 tokens) saves cleanly!
    generous_work = "## all\n- 始终直接给结论\n\n## work\n" + "\n".join(
        f"- 工程规范第{i:03d}条：保持最小改动与确定性单测覆盖边界条件" for i in range(600)
    )
    assert len(generous_work) > 15_000
    assert validate_global_canon(generous_work) == generous_work.strip()

    # Hard char cap enforced on save (100,000 chars)
    with pytest.raises(ValueError, match="max length"):
        validate_global_canon("a" * (GLOBAL_CANON_MAX_CHARS + 1))

    # Hard per-profile injection token cap enforced across ALL 3 profiles at save time (32,000 tokens)
    over_creative = "## all\n- concise\n\n## chat\n" + "\n".join(
        f"- 人物设定规则第{i:04d}条必须严格保持台词风格与世界观因果连贯不得随意漂移并保留核心冲突线索" for i in range(1100)
    )
    assert len(over_creative) <= GLOBAL_CANON_MAX_CHARS
    with pytest.raises(ValueError, match="profile 'creative'"):
        validate_global_canon(over_creative)

    # Defensive runtime clipping if hand-edited on disk past budget
    clipped = render_effective_global_canon(over_creative, "creative")
    assert clipped and estimate_tokens(clipped) <= GLOBAL_CANON_MAX_INJECT_TOKENS
    meta = describe_global_canon(over_creative, active_profile="creative")
    assert meta["over_limit"] is True
    assert meta["effective_tokens"] > GLOBAL_CANON_MAX_INJECT_TOKENS
    assert estimate_tokens(meta["effective_text"]) <= GLOBAL_CANON_MAX_INJECT_TOKENS


def test_global_canon_handoff_precedence_reminders_sentinels_and_zero_noise():
    empty = render_handoff_context(
        project_slug="fresh", git_branch="main", current_harness="codex"
    )
    assert empty.inject_text == ""

    from episodic_ctx.storage.global_hub import GlobalTask

    rem = GlobalTask(id="r1", text="Book flight before Friday", priority="P0", scope="all", remind=True)
    pkt = render_handoff_context(
        project_slug="demo",
        git_branch="main",
        current_harness="antigravity",
        pinned_canon="- Project invariant: use English replies in this repo",
        global_canon="- Global preference: reply in Chinese\n- Keep answers concise",
        global_reminders=[rem],
        branch_head_state="Working on Global Hub",
    )
    assert "## Pinned Canon" in pkt.inject_text
    assert GLOBAL_CANON_HEADING in pkt.inject_text
    assert "## Global Reminders" in pkt.inject_text
    assert "- [ ] [P0|all] Book flight before Friday" in pkt.inject_text
    assert pkt.inject_text.index("## Pinned Canon") < pkt.inject_text.index(GLOBAL_CANON_HEADING)
    assert pkt.inject_text.index(GLOBAL_CANON_HEADING) < pkt.inject_text.index("## HEAD State")
    assert pkt.inject_text.index("## HEAD State") < pkt.inject_text.index("## Global Reminders")
    assert strip_memcard_context(pkt.inject_text) == ""

    huge_global = "\n".join(f"- Global preference line {i}: keep style consistent" for i in range(80))
    tight = render_handoff_context(
        project_slug="demo",
        git_branch="main",
        current_harness="claude_code",
        pinned_canon="- Must keep 6 compatibility gates",
        global_canon=huge_global,
        max_tokens=160,
    )
    assert "Must keep 6 compatibility gates" in tight.inject_text
    assert tight.estimated_tokens <= 160

    # Large active Global Canon with expand_budget_for_global=True injects in FULL without starving project HEAD/Tasks
    from episodic_ctx.models import PendingTask

    big_global = "\n".join(
        f"- Global engineering rule {i:03d}: keep deterministic reproducible verification steps" for i in range(260)
    )
    assert estimate_tokens(big_global) > 2500
    many_rems = [
        GlobalTask(id=f"r{i}", text=f"Global reminder #{i:02d}", priority="P0", scope="all", remind=True)
        for i in range(1, 23)
    ]
    expanded = render_handoff_context(
        project_slug="demo",
        git_branch="main",
        current_harness="antigravity",
        pinned_canon="- Project redline stays intact",
        global_canon=big_global,
        global_reminders=many_rems,
        branch_head_state="Working on high-capacity Global Hub",
        open_tasks=[PendingTask(id="t1", text="Ship v0.4.0 milestone", priority="P0")],
        max_tokens=2200,
        expand_budget_for_global=True,
    )
    assert "Global engineering rule 000:" in expanded.inject_text
    assert "Global engineering rule 259:" in expanded.inject_text
    assert "Working on high-capacity Global Hub" in expanded.inject_text
    assert "Ship v0.4.0 milestone" in expanded.inject_text
    assert "Global reminder #20" in expanded.inject_text
    assert "Global reminder #21" not in expanded.inject_text


@pytest.mark.asyncio
async def test_global_canon_api_csrf_cas_409_limits_422_app_bridge_and_state_version(global_canon_env):
    engine, manager, client, work_code, _, _, _, home = global_canon_env
    s_code = manager.init_project(work_code)

    init = (await client.get("/api/v1/global-canon?profile=engineering")).raise_for_status().json()
    assert init["text"] == ""
    assert init["max_chars"] == GLOBAL_CANON_MAX_CHARS
    assert init["max_inject_tokens"] == GLOBAL_CANON_MAX_INJECT_TOKENS
    assert (await client.get("/api/v1/global-canon?profile=invalid")).status_code == 422

    assert (
        await client.put(
            "/api/v1/global-canon",
            json={"text": "- rule"},
            headers={"X-MemCard-Token": "wrong"},
        )
    ).status_code == 403
    assert (await client.put("/api/v1/global-canon", json={"text": 123})).status_code == 422

    ov_before = overview(engine, manager, s_code)
    sample = "## all\n- Reply concisely\n\n## work\n- Run pytest before finishing"
    saved = (
        await client.put(
            "/api/v1/global-canon",
            json={"text": sample, "expected_sha256": init["sha256"], "profile": "engineering"},
        )
    ).raise_for_status().json()
    assert saved["text"] == sample
    assert (home / GLOBAL_CANON_FILENAME).read_text(encoding="utf-8").strip() == sample

    ov_after = overview(engine, manager, s_code)
    assert ov_after["state_version"] != ov_before["state_version"]
    assert ov_after["global_canon"] == sample
    assert ov_after["global_canon_sha256"] == saved["sha256"]

    assert (
        await client.put(
            "/api/v1/global-canon",
            json={"text": "- stale overwrite", "expected_sha256": init["sha256"]},
        )
    ).status_code == 409
    assert (
        await client.put(
            "/api/v1/global-canon",
            json={"text": "x" * (GLOBAL_CANON_MAX_CHARS + 10), "expected_sha256": saved["sha256"]},
        )
    ).status_code == 422
    assert manager.load_global_canon() == sample

    bridged = await dispatch_app_api(
        "PUT",
        "/api/v1/global-canon",
        {"text": "## all\n- Bridged rule", "expected_sha256": saved["sha256"], "profile": "creative"},
        daemon_url=None,
        memcard_home=str(home),
    )
    assert bridged["text"] == "## all\n- Bridged rule"
    assert manager.load_global_canon() == "## all\n- Bridged rule"


@pytest.mark.asyncio
async def test_global_hub_tasks_reminders_cold_cards_rest_and_zero_cold_prompt_bloat(global_canon_env):
    engine, manager, client, work_code, _, work_novel, _, home = global_canon_env
    s_code = manager.init_project(work_code)
    s_novel = manager.init_project(work_novel)
    manager.set_project_profile(s_novel, "creative")

    # 1. Create global tasks: one P0 (auto-remind), one P1 quiet, one chat-scoped remind
    t_all = (
        await client.post("/api/v1/global/tasks", json={"text": "Renew passport", "priority": "P0", "scope": "all"})
    ).raise_for_status().json()["task"]
    assert t_all["remind"] is True
    t_quiet = (
        await client.post("/api/v1/global/tasks", json={"text": "Organize bookmarks", "priority": "P1", "scope": "work"})
    ).raise_for_status().json()["task"]
    assert t_quiet["remind"] is False
    t_chat = (
        await client.post(
            "/api/v1/global/tasks",
            json={"text": "Outline Chapter 12 twist", "priority": "P1", "scope": "chat", "remind": True},
        )
    ).raise_for_status().json()["task"]

    # 2. Create a large Global 4-Slot Cold Memory Card (verify white-box JSON + MD persisted)
    c1 = (
        await client.post(
            "/api/v1/global/cards",
            json={
                "scope": "work",
                "topic": "Windows PortableGit and Python 3.14 workstation notes",
                "confirmed": ["PortableGit lives at D:\\PortableGit\\cmd"],
                "constraints": ["Never invoke bash-only && in Windows PowerShell 5.1"],
                "rejected": ["Avoid global pip pollution outside .venv"],
                "open_questions": [],
                "entities": ["PortableGit", "PowerShell"],
            },
        )
    ).raise_for_status().json()["card"]
    assert c1["card_id"] == "gc_001"
    assert (home / "global" / "cards" / "gc_001.json").exists()
    assert (home / "global" / "cards" / "gc_001.md").exists()

    # Revision optimistic lock (409 on stale revision, 200 on fresh revision)
    assert (
        await client.put(
            "/api/v1/global/cards/gc_001",
            json={"topic": "Updated", "expected_revision": 99},
        )
    ).status_code == 409
    c1_v2 = (
        await client.put(
            "/api/v1/global/cards/gc_001",
            json={"topic": "Windows PortableGit workstation", "expected_revision": 1},
        )
    ).raise_for_status().json()["card"]
    assert c1_v2["revision"] == 2

    # 3. SessionStart injects ONLY matching `remind=True` global tasks, and ZERO cold global cards!
    code_start = (
        await client.post(
            "/internal/hook/session-start",
            json=dict(cwd=str(work_code), harness="codex", external_session_id="gh-code-1"),
        )
    ).raise_for_status().json()["inject_text"]
    assert "Renew passport" in code_start
    assert "Organize bookmarks" not in code_start  # quiet global task not injected!
    assert "Outline Chapter 12 twist" not in code_start  # chat-scoped reminder isolated from work project!
    assert "PortableGit lives at" not in code_start  # cold global card = 0 default prompt token overhead!

    novel_start = (
        await client.post(
            "/internal/hook/pre-invocation",
            json=dict(cwd=str(work_novel), harness="antigravity", external_session_id="gh-novel-1"),
        )
    ).raise_for_status().json()["inject_text"]
    assert "Renew passport" in novel_start
    assert "Outline Chapter 12 twist" in novel_start
    assert "Organize bookmarks" not in novel_start

    # 4. Overview & /global/overview reflect counts accurately (and advertise 1000 open task / 20 reminder capacity)
    gh_ov = (await client.get("/api/v1/global/overview?profile=engineering")).raise_for_status().json()
    assert gh_ov["open_tasks_count"] == 3
    assert gh_ov["max_open_tasks"] == GLOBAL_MAX_OPEN_TASKS
    assert gh_ov["active_reminders_count"] == 2
    assert gh_ov["max_reminders_inject"] == GLOBAL_REMINDER_INJECT_LIMIT
    assert gh_ov["cards_count"] == 1

    # 4b. Large Global Canon (>3000 tokens) injects IN FULL via live SessionStart hook without starving project HEAD
    big_canon = "## all\n" + "\n".join(
        f"- 跨项目规范第{i:03d}条：回复先给结论再给可执行验证步骤并保留上下文边界" for i in range(180)
    )
    manager.save_global_canon(big_canon)
    manager.save_branch_state(s_code, head_text="Active project HEAD survives large global canon", tasks=["Keep project task visible"])
    big_start = (
        await client.post(
            "/internal/hook/session-start",
            json=dict(cwd=str(work_code), harness="codex", external_session_id="gh-big-canon"),
        )
    ).raise_for_status().json()["inject_text"]
    assert "跨项目规范第000条" in big_start
    assert "跨项目规范第179条" in big_start
    assert "Active project HEAD survives large global canon" in big_start
    assert "Keep project task visible" in big_start
    manager.save_global_canon("")

    # 4c. Global open tasks exceed single-branch 300 cap cleanly (up to 1000)
    from episodic_ctx.storage.global_hub import GlobalTask

    with engine.repo.fold_transaction():
        bulk_tasks = [GlobalTask(id=f"bulk{i:04d}", text=f"Global backlog item {i}", priority="P2", scope="all") for i in range(305)]
        manager.global_hub._write_tasks_unlocked(bulk_tasks)
    assert len(manager.global_hub.list_tasks(include_done=False)) == 305
    with engine.repo.fold_transaction():
        manager.global_hub._write_tasks_unlocked([
            GlobalTask(id=t_all["id"], text=t_all["text"], priority="P0", scope="all", remind=True),
            GlobalTask(id=t_quiet["id"], text=t_quiet["text"], priority="P1", scope="work", remind=False),
            GlobalTask(id=t_chat["id"], text=t_chat["text"], priority="P1", scope="chat", remind=True),
        ])

    # 5. Toggle task done & delete global card via REST
    await client.put(f"/api/v1/global/tasks/{t_all['id']}", json={"status": "done"})
    assert (await client.delete(f"/api/v1/global/tasks/{t_quiet['id']}")).json()["removed"] is True
    assert (await client.delete("/api/v1/global/cards/gc_001")).json()["removed"] is True
    assert not (home / "global" / "cards" / "gc_001.json").exists()


@pytest.mark.asyncio
async def test_cross_project_auto_promotion_and_erase_dismiss_blacklist(global_canon_env):
    engine, manager, client, work_code, work_code_b, work_novel, _, _ = global_canon_env
    s_a = manager.init_project(work_code)
    s_b = manager.init_project(work_code_b)
    s_n = manager.init_project(work_novel)
    manager.set_project_profile(s_n, "creative")

    # 1. Project-specific paths, code identifiers, topic nouns ("全局偏好"/"跨项目"), and attached JSON payloads
    #    NEVER create proposals or touch global_canon.md!
    polluted_turn = (
        "<USER_REQUEST>\nAttached context: @[MCP App: memcard_panel]\n试试！\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\n"
        "handoff_renderer.py 新增 expand_budget_for_global=True（routes_hooks.py 启用），活跃全局偏好按需增配 2,200 tok 预算。\n"
        "\"面板 rhythm_fold_recommended 与 Hook 催封统一遵守 >= 2 轮防打扰下限，且大全局偏好采用 expand_budget_for_global=True 动态增配\"\n"
        "</ADDITIONAL_METADATA>"
    )
    for sc in (s_a, s_b):
        assert manager.global_hub.observe_turn_for_global_promotion(
            project_id=sc.project_id,
            project_profile="engineering",
            user_content="不要改 src/episodic_ctx/hook_entry.py 里的顶层导入",
        ) == []
        assert manager.global_hub.observe_turn_for_global_promotion(
            project_id=sc.project_id,
            project_profile="engineering",
            user_content=polluted_turn,
        ) == []
        assert manager.global_hub.observe_turn_for_global_promotion(
            project_id=sc.project_id,
            project_profile="engineering",
            user_content="全局记住不要在 expand_budget_for_global 里改 2,200 tok 预算",
        ) == []
    assert manager.load_global_canon() == ""
    assert manager.global_hub.list_active_auto_events() == []

    # 2. Non-standard user preference seen in ONLY 1 project stays local (not yet proposed)
    ev1 = manager.global_hub.observe_turn_for_global_promotion(
        project_id=s_a.project_id,
        project_profile="engineering",
        user_content="回复不要用任何 emoji，保持纯文本。",
    )
    assert ev1 == []
    assert "emoji" not in manager.load_global_canon()

    # 3. Same universal preference repeated in a 2nd engineering project -> creates PENDING proposal (NEVER silently writes!)
    ev2 = manager.global_hub.observe_turn_for_global_promotion(
        project_id=s_b.project_id,
        project_profile="engineering",
        user_content="不要用 emoji，保持纯文本！",
    )
    assert len(ev2) == 1
    assert ev2[0].scope == "engineering"
    assert ev2[0].project_count == 2
    assert "emoji" not in manager.load_global_canon()  # Proposal-only! Not yet written!

    # 3b. Approving (/ack) writes the proposal into global_canon.md under ## engineering!
    acked = (
        await client.post(f"/api/v1/global/auto-events/{ev2[0].id}/ack", json={})
    ).raise_for_status().json()["event"]
    assert acked["status"] == "acked"
    assert "emoji" in manager.load_global_canon()
    assert "emoji" in manager.load_effective_global_canon("engineering")
    assert "emoji" not in manager.load_effective_global_canon("creative")

    # 4. Dismiss/undo via REST erases the rule AND permanently blacklists it from re-proposal!
    undone = (
        await client.post(f"/api/v1/global/auto-events/{ev2[0].id}/undo", json={})
    ).raise_for_status().json()["event"]
    assert undone["status"] == "undone"
    assert manager.load_global_canon() == ""

    ev3 = manager.global_hub.observe_turn_for_global_promotion(
        project_id=s_n.project_id,
        project_profile="creative",
        user_content="不要用 emoji，保持纯文本",
    )
    assert ev3 == []
    assert "emoji" not in manager.load_global_canon()

    # 5. Explicit imperative global directive ("以后所有项目都...") creates a pending proposal (still requires approval!)
    ev_explicit = manager.global_hub.observe_turn_for_global_promotion(
        project_id=s_a.project_id,
        project_profile="engineering",
        user_content="以后所有项目都先给三行结论再展开细节。",
    )
    assert len(ev_explicit) == 1 and ev_explicit[0].scope == "all"
    assert "先给三行结论" not in manager.load_global_canon()
    await client.post(f"/api/v1/global/auto-events/{ev_explicit[0].id}/ack", json={})
    assert "先给三行结论" in manager.load_effective_global_canon("creative")


@pytest.mark.asyncio
async def test_conversational_ai_write_erase_and_recall_via_locked_mcp_tools(global_canon_env):
    engine, manager, _, work_code, _, _, _, _ = global_canon_env
    manager.init_project(work_code)
    cwd = str(work_code)

    # 1. AI writes & erases Global Canon rule via memcard_pin(scope="global") (work shortcut alias -> engineering)
    added = await dispatch(
        engine, manager, "memcard_pin",
        dict(cwd=cwd, scope="global", action="add", category="work", rule="Always explain trade-offs before large refactors"),
    )
    assert added["scope"] == "global" and added["category"] == "engineering"
    assert "Always explain trade-offs" in manager.load_effective_global_canon("engineering")

    erased = await dispatch(
        engine, manager, "memcard_pin",
        dict(cwd=cwd, scope="global", action="remove", rule="trade-offs"),
    )
    assert len(erased["removed"]) == 1
    assert "trade-offs" not in manager.load_global_canon()

    # 2. AI writes, completes, and erases Global Tasks via memcard_tasks(scope="global")
    t_add = await dispatch(
        engine, manager, "memcard_tasks",
        dict(cwd=cwd, scope="global", action="add", category="all", priority="P0", text="Submit travel reimbursement"),
    )
    tid = t_add["task"].id
    assert t_add["task"].remind is True
    t_done = await dispatch(
        engine, manager, "memcard_tasks",
        dict(cwd=cwd, scope="global", action="done", text="travel reimbursement"),
    )
    assert next(x for x in t_done["tasks"] if x.id == tid).status == "done"
    t_rm = await dispatch(
        engine, manager, "memcard_tasks",
        dict(cwd=cwd, scope="global", action="remove", task_id=tid),
    )
    assert t_rm["removed"] is True and t_rm["tasks"] == []

    # 3. AI creates, updates, lists, recalls, and erases Global 4-Slot Cards via existing tools
    c_new = await commit_card_direct(
        engine, manager,
        dict(
            cwd=cwd, scope="global", category="chat",
            topic="Sci-fi trilogy universe bible",
            confirmed=["Protagonist Aria speaks in terse maritime metaphors"],
            constraints=["Never introduce FTL travel before Book 3"],
            entities=["Aria", "trilogy"],
        ),
    )
    cid = c_new["card"].card_id
    assert cid == "gc_001"

    c_upd = await commit_card_direct(
        engine, manager,
        dict(cwd=cwd, scope="global", card_id=cid, topic="Sci-fi trilogy universe bible v2"),
    )
    assert c_upd["card"].revision == 2
    assert c_upd["card"].confirmed == ["Protagonist Aria speaks in terse maritime metaphors"]

    listed = await dispatch(engine, manager, "memcard_list_cards", dict(cwd=cwd, scope="global", category="chat"))
    assert len(listed["cards"]) == 1 and listed["cards"][0].card_id == cid

    recalled = await dispatch(engine, manager, "memcard_recall", dict(cwd=cwd, query="maritime metaphors Aria"))
    assert len(recalled["global_cards"]) == 1 and recalled["global_cards"][0].card_id == cid

    c_del = await commit_card_direct(engine, manager, dict(cwd=cwd, scope="global", card_id=cid, delete=True))
    assert c_del["deleted"] is True
    assert manager.global_hub.list_cards() == []


@pytest.mark.asyncio
async def test_distill_project_card_to_global_three_compliant_tiers(global_canon_env, monkeypatch: pytest.MonkeyPatch):
    from episodic_ctx.llm.backends.base import BackendJSONResult, BackendProbeResult
    from episodic_ctx.models import EpisodeCard

    engine, manager, client, work_code, _, _, _, _ = global_canon_env
    s_code = manager.init_project(work_code)
    sess = engine.repo.find_or_create_harness_session(s_code.project_id, s_code.git_branch, "codex", "distill-s1")
    t1 = engine.repo.append_turn(sess.session_id, "fix lock", "done")
    card = EpisodeCard(
        session_id=sess.session_id,
        episode_id="ep_001",
        turn_range=(1, 1),
        topic='[T1] "fix lock" Avoid await inside SQLite transactions',
        confirmed=[
            '[T1] "fix lock" Fixed bug in src/episodic_ctx/storage/scope.py line 220',
            "Always keep SQLite write transactions synchronous without awaiting I/O",
        ],
        constraints=["Never run network or LLM calls inside a database transaction lock"],
        rejected=["Do not use async awaits inside SQLite BEGIN IMMEDIATE blocks"],
        open_questions=[],
        entities=["SQLite", "src/episodic_ctx/storage/scope.py"],
        raw_pointer="archive/ep_001_raw.jsonl",
        token_estimate=120,
        consolidator_model="mock",
        source_harness="codex",
        project_id=s_code.project_id,
        git_branch=s_code.git_branch,
    )
    manager.get_session_ledger(s_code).save_episode(card, [t1])
    distill_url = f"/api/v1/projects/{s_code.project_id}/cards/{sess.session_id}/ep_001/distill-global"

    # Tier 1a: Same-host LLM determines card is NOT universal enough -> skipped cleanly (zero Global Cards created!)
    class _RejectingBackend:
        name = "codex_cli"

        async def probe(self):
            return BackendProbeResult(backend_name=self.name, available=True, detail="ok")

        async def complete_json(self, messages, tier, **kwargs):
            assert "worth_promoting" in kwargs.get("json_schema", {}).get("properties", {})
            return BackendJSONResult(
                {
                    "worth_promoting": False,
                    "skip_reason": "Single-repo bugfix log with no universal cross-project rules.",
                    "topic": "",
                    "scope": "engineering",
                    "confirmed": [],
                    "constraints": [],
                    "rejected": [],
                    "open_questions": [],
                    "entities": [],
                },
                self.name,
                "mock-pro",
            )

    engine.backend = _RejectingBackend()
    engine._custom_backend = True
    r_skip = (await client.post(distill_url, json={"can_attach": True})).raise_for_status().json()
    assert r_skip["mode"] == "skipped" and "Single-repo" in r_skip["reason"]
    assert manager.global_hub.list_cards() == []

    # Tier 1b: Same-host compliant LLM available & card passes universality gate -> distills & post-filters leaked paths
    class _FakeSameHostBackend:
        name = "codex_cli"

        async def probe(self):
            return BackendProbeResult(backend_name=self.name, available=True, detail="ok")

        async def complete_json(self, messages, tier, **kwargs):
            assert tier == "primary" and kwargs.get("json_schema")
            return BackendJSONResult(
                {
                    "worth_promoting": True,
                    "skip_reason": "",
                    "topic": "SQLite transaction concurrency discipline",
                    "scope": "engineering",
                    "confirmed": [
                        "Keep SQLite write transactions strictly synchronous",
                        "Fixed bug in src/episodic_ctx/storage/scope.py line 220",
                    ],
                    "constraints": ["Never await network or LLM I/O inside a DB lock"],
                    "rejected": ["Async awaits inside BEGIN IMMEDIATE transactions"],
                    "open_questions": [],
                    "entities": ["SQLite"],
                },
                self.name,
                "mock-pro",
            )

    engine.backend = _FakeSameHostBackend()
    r1 = (await client.post(distill_url, json={"can_attach": True})).raise_for_status().json()
    assert r1["mode"] == "llm" and r1["backend"] == "codex_cli"
    assert r1["card"]["source"] == "distilled"
    assert r1["card"]["topic"] == "SQLite transaction concurrency discipline"
    assert "scope.py" not in json.dumps(r1["card"])

    # Tier 2: Zero-key native MCP App host (no external LLM available, can_attach=True) -> returns strict gate prompt
    class _UnavailableBackend:
        name = "antigravity"

        async def probe(self):
            return BackendProbeResult(backend_name=self.name, available=False, detail="native only")

        async def aclose(self):
            return None

    engine.backend = _UnavailableBackend()
    r2 = (await client.post(distill_url, json={"can_attach": True})).raise_for_status().json()
    assert r2["mode"] == "native_attach"
    assert "6-Month Unrelated-Project Test" in r2["attach_prompt"]
    assert "DO NOT call `memcard_commit_card`" in r2["attach_prompt"]
    assert 'memcard_commit_card(scope="global"' in r2["attach_prompt"]
    assert "ep_001" in r2["attach_label"]

    # Tier 3a: Browser offline fallback on a card WITH transferable invariants -> distills cleanly
    r3 = (await client.post(distill_url, json={"can_attach": False})).raise_for_status().json()
    assert r3["mode"] == "local_rules"
    assert r3["card"]["source"] == "distilled"
    assert "[T1]" not in r3["card"]["topic"]
    assert "src/episodic_ctx/storage/scope.py" not in r3["card"]["entities"]
    assert any("SQLite" in x for x in r3["card"]["confirmed"])

    # Tier 3b: Browser offline fallback on a purely project-specific UI/code card -> SKIPPED (no fallback[:4] leak!)
    t2 = engine.repo.append_turn(sess.session_id, "css tweak", "done")
    narrow_card = EpisodeCard(
        session_id=sess.session_id,
        episode_id="ep_002",
        turn_range=(2, 2),
        topic='[T2] "css tweak" Updated #global-hub-bar in panel.html',
        confirmed=["Adjusted expand_budget_for_global=True in handoff_renderer.py (580/580 passed)"],
        constraints=["Keep rhythm_fold_recommended >= 2 turns in server.py"],
        rejected=["Removed old work/chat labels from #gh-scope-filters"],
        open_questions=[],
        entities=["panel.html", "handoff_renderer.py"],
        raw_pointer="archive/ep_002_raw.jsonl",
        token_estimate=90,
        consolidator_model="mock",
        source_harness="codex",
        project_id=s_code.project_id,
        git_branch=s_code.git_branch,
    )
    manager.get_session_ledger(s_code).save_episode(narrow_card, [t2])
    narrow_url = f"/api/v1/projects/{s_code.project_id}/cards/{sess.session_id}/ep_002/distill-global"
    r_narrow = (await client.post(narrow_url, json={"can_attach": False})).raise_for_status().json()
    assert r_narrow["mode"] == "skipped"


def test_panel_html_global_hub_full_page_dual_tab_409_undo_and_search_via_node():
    html = UI_PANEL_PATH.read_text(encoding="utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html
    assert html.count("setInterval(") == 1
    # Locked bilingual layout structure: #global-hub-bar uses strict 2-row flex-column & cards use .panel-title-stack
    assert "#global-hub-bar { grid-column:1 / -1; display:flex; flex-direction:column;" in html
    assert 'class="gh-bar-head"' in html
    assert 'class="gh-bar-controls"' in html
    assert 'class="panel-title-stack"' in html
    assert 'class="gh-composer-input-row"' in html

    run_panel(r"""
    snapshot.project_profile = 'engineering';
    snapshot.global_canon = '## all\n- Stay concise\n\n## work\n- Write tests\n\n## chat\n- Rich imagery';
    snapshot.global_canon_sha256 = 'GC1';
    snapshot.global_canon_meta = {max_chars: 100000, max_inject_tokens: 32000};
    snapshot.global_hub = {open_tasks_count: 1, active_reminders_count: 1, cards_count: 1, auto_events_count: 1};

    const hubState = {
      canon: {text: snapshot.global_canon, sha256: 'GC1', char_count: snapshot.global_canon.length, max_chars: 100000, max_inject_tokens: 32000},
      tasks: [{id: 'gt1', text: 'Renew license', priority: 'P0', scope: 'all', remind: true, status: 'open', source: 'manual'}],
      cards: [{card_id: 'gc_001', scope: 'work', topic: 'Local workflow', confirmed: ['Use venv'], constraints: [], rejected: [], open_questions: [], entities: [], source: 'ai', revision: 1}],
      auto_events: [{id: 'ev1', rule_text: 'No emojis', scope: 'work', project_count: 2, status: 'active'}],
      open_tasks_count: 1, max_open_tasks: 1000, active_reminders_count: 1, max_reminders_inject: 20, cards_count: 1,
    };

    let gcConflict = true;
    const gcWrites = [], hubCalls = [];
    const origReq = window.MEMCARD_BRIDGE.request;
    window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
      if (path.startsWith('/api/v1/global/overview')) return structuredClone(hubState);
      if (path === '/api/v1/global/tasks' && opt.method === 'POST') {
        const body = JSON.parse(opt.body);
        hubCalls.push({path, body});
        hubState.tasks.push({id: 'gt2', ...body, status: 'open'});
        return {task: hubState.tasks.at(-1), tasks: hubState.tasks};
      }
      if (path === '/api/v1/global/cards' && opt.method === 'POST') {
        const body = JSON.parse(opt.body);
        hubCalls.push({path, body});
        const card = {card_id: 'gc_002', revision: 1, ...body};
        hubState.cards.push(card);
        return {card};
      }
      if (path === '/api/v1/global/auto-events/ev1/undo' && opt.method === 'POST') {
        hubCalls.push({path});
        hubState.auto_events = [];
        return {event: {id: 'ev1', status: 'undone'}};
      }
      if (path === '/api/v1/global-canon' && opt.method === 'PUT') {
        const body = JSON.parse(opt.body);
        gcWrites.push(body);
        if (gcConflict) {
          gcConflict = false;
          snapshot.global_canon = '## all\n- Incoming global rule';
          snapshot.global_canon_sha256 = 'GC2';
          hubState.canon.text = snapshot.global_canon;
          hubState.canon.sha256 = 'GC2';
          throw Error('HTTP 409');
        }
        snapshot.global_canon = body.text;
        snapshot.global_canon_sha256 = 'GC' + (gcWrites.length + 2);
        hubState.canon.text = body.text;
        hubState.canon.sha256 = snapshot.global_canon_sha256;
        return {text: body.text, sha256: snapshot.global_canon_sha256};
      }
      return origReq(path, opt);
    };

    renderOverview(snapshot);
    // Single top workspace nav defaults to Project view & hides Global Hub; project header controls visible
    assert.equal($('project-view').hidden, false);
    assert.equal($('global-hub-view').hidden, true);
    assert.equal($('project-header-controls').hidden, undefined);
    assert.match($('view-tab-global').textContent, /Global Hub · 2/);
    assert.match($('open-global-hub-btn').textContent, /Global: 2 active/);

    // Clicking "Global: 2 active ->" in Pinned Canon jumps straight to Global Hub (no nested tabs!)
    $('open-global-hub-btn').onclick();
    await loadGlobalHub();
    assert.equal($('project-view').hidden, true);
    assert.equal($('global-hub-view').hidden, false);
    assert.equal($('project-header-controls').hidden, true);
    assert.equal($('global-auto-banner').hidden, false);
    assert.match(content($('global-auto-list')), /No emojis/);
    assert.match(content($('gh-open-tasks-list')), /Renew license/);
    assert.match(content($('gh-cards-list')), /gc_001/);

    // Effective preview & scope chip synergy inside Global Hub (aligned 1:1 with project profiles + work/chat aliases)
    assert.equal($('gh-scope-engineering').className, 'scope-chip scope-chip-active');
    assert.match($('gh-effective-preview').textContent, /Write tests/);
    assert.doesNotMatch($('gh-effective-preview').textContent, /Rich imagery/);
    syncProfileSelect('creative');
    snapshot.project_profile = 'creative';
    updateGlobalCanonDisplay();
    assert.equal($('gh-scope-creative').className, 'scope-chip scope-chip-active');
    assert.match($('gh-effective-preview').textContent, /Rich imagery/);
    snapshot.project_profile = 'engineering';
    syncProfileSelect('engineering');

    // Add a Global Task & a Global 4-Slot Card directly in Global Hub
    $('gh-new-task').value = 'Read architecture paper';
    $('gh-task-scope').value = 'engineering';
    $('gh-task-priority').value = 'P0';
    $('gh-task-priority').onchange();
    assert.equal($('gh-task-remind').checked, true);
    await ghAddTaskBtn.onclick();
    assert.equal(hubCalls[0].path, '/api/v1/global/tasks');
    assert.equal(hubCalls[0].body.remind, true);

    $('gh-new-card-toggle').onclick();
    assert.equal($('gh-card-composer').hidden, false);
    $('gh-card-scope').value = 'creative';
    $('gh-card-topic').value = 'Worldbuilding rules';
    $('gh-card-confirmed').value = 'Magic requires memory';
    await ghCreateCardBtn.onclick();
    assert.equal(hubCalls[1].path, '/api/v1/global/cards');
    assert.equal(hubCalls[1].body.scope, 'creative');

    // Frontend token estimator matches backend (0.75 CJK / 0.25 ASCII) & spacious capacity allows large canon
    assert.equal(estimateLocalTokens('中'.repeat(100) + 'abcd'), 76);
    assert.equal($('gh-task-count').textContent, '2 / 1000');
    $('gh-canon-editor').value = 'x'.repeat(50000);
    $('gh-canon-editor').oninput();
    assert.equal(ghSaveCanonBtn.disabled, false);

    // Over-limit disables save button (100000 chars cap)
    $('gh-canon-editor').value = 'x'.repeat(100050);
    $('gh-canon-editor').oninput();
    assert.equal(ghSaveCanonBtn.disabled, true);

    // Distill-to-Global button uses non-destructive btn-accent (never red btn-ghost!)
    const distillBtn = $('cards-list').children[0].children
      .flatMap(n => n.children || [])
      .flatMap(n => n.children || [])
      .find(n => n.tag === 'button' && /Distill to Global/.test(n.textContent));
    assert.ok(distillBtn);
    assert.equal(distillBtn.className, 'btn-sm btn-accent');

    // 409 conflict preservation + auto-view restore back to Global Hub + force save + undo
    $('gh-canon-editor').value = '## all\n- My global draft';
    $('gh-canon-editor').oninput();
    await ghSaveCanonBtn.onclick();
    assert.equal(gcWrites[0].expected_sha256, 'GC1');
    $('view-tab-project').onclick();
    assert.equal($('global-hub-view').hidden, true);
    assert.equal($('project-header-controls').hidden, false);
    await click('restore');
    assert.equal($('global-hub-view').hidden, false);
    await click('force');
    assert.equal(gcWrites[1].expected_sha256, 'GC2');
    await undoLastAction();
    assert.equal(gcWrites[2].text, '## all\n- Incoming global rule');

    // Bilingual switch updates workspace nav & Global Hub labels cleanly
    $('lang-toggle').onclick();
    assert.match($('view-tab-project').textContent, /项目记忆/);
    assert.match($('view-tab-global').textContent, /全局空间/);
    assert.equal($('gh-filter-engineering').textContent, '工程');
    assert.equal($('gh-filter-creative').textContent, '创作');
    """)


@pytest.mark.asyncio
async def test_direction2_all_six_locked_compatibility_gates_and_build_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert __version__ == "0.4.1"

    # Gate 1: MCP tool counts strictly locked at 8 / 11
    s8 = create_mcp_server(enable_mcp_app=False)
    s11 = create_mcp_server(enable_mcp_app=True)
    assert tuple(t.name for t in await s8.list_tools()) == MCP_TOOL_NAMES
    assert len(await s11.list_tools()) == 11
    assert set(t.name for t in await s11.list_tools()) == set(MCP_TOOL_NAMES) | set(MCP_APP_TOOL_NAMES)

    # Gate 2: doctor --json strictly 6 keys
    monkeypatch.setenv("MEMCARD_HOME", str(tmp_path / "doc_home"))
    doc_res = await asyncio.to_thread(CliRunner().invoke, cli_app, ["doctor", "--json", "--cwd", str(tmp_path)])
    assert doc_res.exit_code == 0, doc_res.output
    checks = json.loads(doc_res.stdout)["checks"]
    assert set(checks) == {"daemon", "clis", "hooks", "recursion_breaker", "backend", "ledger"}

    # Gate 3: panel.html zero banned strings & single setInterval
    html = UI_PANEL_PATH.read_text(encoding="utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html
    assert html.count("setInterval(") == 1

    # Gate 4: hook_entry.py top-level pure stdlib
    src_root = Path(__file__).resolve().parents[1] / "src" / "episodic_ctx"
    hook_tree = ast.parse((src_root / "hook_entry.py").read_text(encoding="utf-8"))
    top_imports: set[str] = set()
    for node in hook_tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module)
    assert top_imports <= {"__future__", "os", "sys"}

    # Gate 5: AST zero await inside fold_transaction() / .transaction() blocks
    violations: list[str] = []
    for py in src_root.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                has_tx = any(
                    isinstance(item.context_expr, ast.Call)
                    and ast.unparse(item.context_expr.func).split(".")[-1]
                    in ("fold_transaction", "transaction")
                    for item in node.items
                )
                if has_tx:
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Await):
                            violations.append(f"{py.name}:{sub.lineno}")
    assert violations == []

    # Gate 6: CODEX_HOOK_COMMANDS immutable (4 fixed commands since v0.4.0 Plan 1)
    assert CODEX_HOOK_COMMANDS == {
        "SessionStart": "memcard hook codex session-start",
        "UserPromptSubmit": "memcard hook codex user-prompt-submit",
        "PreCompact": "memcard hook codex pre-compact",
        "Stop": "memcard hook codex stop",
    }

    lifecycle_src = (src_root / "daemon" / "lifecycle.py").read_text(encoding="utf-8")
    assert len(compute_code_build_id()) == 12
    assert "storage/global_canon.py" in lifecycle_src
    assert "storage/global_hub.py" in lifecycle_src


@pytest.mark.asyncio
async def test_live_fix_context_meter_stays_on_current_session_after_fold_and_app_defaults_to_active_project(
    global_canon_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    engine, manager, client, work_code, _, work_novel, _, home = global_canon_env
    s_code = manager.init_project(work_code)
    s_novel = manager.init_project(work_novel)
    # Editing novel profile makes novel's projects.updated_at newer than code's
    manager.set_project_profile(s_novel, "creative")

    # 1. Old dead session in code repo (2 hours ago) still has 1 leftover unfolded turn & 452.7k context
    old_sid = engine.repo.find_or_create_harness_session(
        s_code.project_id, s_code.git_branch, "antigravity", "old-dead-chat"
    ).session_id
    engine.repo.append_turn(old_sid, "old work", "old reply", prose_token_estimate=1033, io_token_estimate=3475)
    engine.repo.update_session_host_tokens(old_sid, context_tokens=452_652, host_model="gemini-4-neon-xhigh")
    with engine.repo._connect() as conn:
        old_ts = "2026-12-25T15:31:02+00:00"
        conn.execute("UPDATE turns SET created_at=? WHERE session_id=?", (old_ts, old_sid))
        conn.execute("UPDATE sessions SET updated_at=? WHERE session_id=?", (old_ts, old_sid))

    # 2. Current live conversation appends turns, hits 297.7k context, and freezes ep_001 (active_turns -> 0!)
    live_sid = engine.repo.find_or_create_harness_session(
        s_code.project_id, s_code.git_branch, "antigravity", "current-live-chat"
    ).session_id
    engine.repo.append_turn(live_sid, "lock layout", "done", prose_token_estimate=600, io_token_estimate=4000)
    await commit_card_direct(
        engine, manager, dict(cwd=str(work_code), source_harness="antigravity", session_id=live_sid, topic="Locked layout")
    )
    engine.repo.update_session_host_tokens(live_sid, context_tokens=297_732, host_model="gemini-4-neon-xhigh")

    # Context meter MUST stay on current-live-chat (297.7k, 0 active turns), NEVER jump back to old-dead-chat (452.7k)!
    bc = overview(engine, manager, s_code)["branch_context"]
    assert bc["current_session_id"] == live_sid
    assert bc["current_context_tokens"] == 297_732
    assert bc["current_active_turns"] == 0

    # 3. /api/v1/projects puts latest active project (work_code) first, and MCP App sidebar launch (cwd=None from unrelated dir)
    #    defaults to work_code instead of yesterday's work_novel!
    proj_list = (await client.get("/api/v1/projects")).raise_for_status().json()
    assert proj_list["latest_active"]["project_id"] == s_code.project_id
    assert proj_list["projects"][0]["project_id"] == s_code.project_id

    unrelated = tmp_path / "antigravity_install_dir"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    mcp_srv = create_mcp_server(enable_mcp_app=True, memcard_home=str(home))
    panel_res = (await mcp_srv.call_tool("memcard_panel", {})).structuredContent
    assert panel_res["active_project_id"] == s_code.project_id
    assert panel_res["active_branch"] == s_code.git_branch
    _, app_projs = await mcp_srv.call_tool("memcard_app_api", {"method": "GET", "path": "/api/v1/projects"})
    assert app_projs["latest_active"]["project_id"] == s_code.project_id
    assert app_projs["projects"][0]["project_id"] == s_code.project_id
