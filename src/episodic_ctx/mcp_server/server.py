"""Unified 8-tool stdio MCP Server built on the official `mcp` Python SDK.

Locked tool catalog (keep lean to avoid tool-schema token bloat across hosts):
1. `memcard_status`     — Project/branch overview, handoff provenance, rhythm & quota ledger
2. `memcard_list_cards` — Frozen cards timeline with `[Claude Code]`/`[Codex]` badges
3. `memcard_recall`     — BM25 + Git-diff-aware cold card & rejected tombstone search
4. `memcard_unfold`     — Lossless archived turns (`ep_XXX`) or tool output blobs (`blob_XXXX`)
5. `memcard_pin`        — View / add / remove Project Scope `pinned_canon.md` rules
6. `memcard_tasks`      — Manage Branch HEAD open tasks
7. `memcard_fold`       — Trigger manual consolidation of current active buffer
8. `memcard_refold`     — Rebuild an episode card from lossless raw archive via primary model
"""

from __future__ import annotations

from episodic_ctx.storage.sqlite_repo import resolve_project_display_names

from typing import Any, Literal
import asyncio
import hashlib
import httpx
import json
import re
import uuid
from pathlib import Path

from episodic_ctx.models import PendingTask, GateDecision, HarnessKind
from episodic_ctx.storage.file_ledger import DEFAULT_MAX_OPEN_TASKS
from episodic_ctx.builder.recall import recall_cold_cards
from episodic_ctx.harnesses.git_context import get_git_dirty_files
from episodic_ctx.storage.scope import text_sha256, resolve_task_track
from episodic_ctx.storage.pin_proposals import PinProposalDetector
from episodic_ctx.daemon.routes_hooks import scoped_engine,fold_branch

MCP_TOOL_NAMES: tuple[str, ...] = (
    "memcard_status",
    "memcard_list_cards",
    "memcard_recall",
    "memcard_unfold",
    "memcard_pin",
    "memcard_tasks",
    "memcard_fold",
    "memcard_refold",
)


def create_mcp_server(*, daemon_url: str | None = None, memcard_home: str | None = None,
                      enable_mcp_app: bool = False, default_harness: HarnessKind = "antigravity") -> Any:
    """Create and configure the `FastMCP('memcard')` server instance with all 8 tools.

    Behavior:
    - Instantiate `mcp.server.fastmcp.FastMCP("memcard")`.
    - Register all 8 tools in `MCP_TOOL_NAMES`, delegating to the local Daemon HTTP API
      (reading `daemon.json` when `daemon_url` is omitted) with resilient direct local
      `ScopeManager` fallback if Daemon is offline.
    """
    from mcp.server.fastmcp import FastMCP
    try:
        server = FastMCP("memcard", log_level="WARNING")
    except TypeError as exc:
        if "log_level" not in str(exc):
            raise
        server = FastMCP("memcard")

    @server.tool()
    async def memcard_status(cwd: str | None = None) -> dict:
        return await call_tool("memcard_status",locals(),daemon_url=daemon_url,memcard_home=memcard_home)

    @server.tool()
    async def memcard_list_cards(cwd: str | None = None, branch: str | None = None, limit: int = 20) -> dict:
        return await call_tool("memcard_list_cards",locals(),daemon_url=daemon_url,memcard_home=memcard_home)

    @server.tool()
    async def memcard_recall(query: str, cwd: str | None = None, include_git_diff: bool = True,
                             limit: int = 3, branch: str | None = None) -> dict:
        return await call_tool("memcard_recall",locals(),daemon_url=daemon_url,memcard_home=memcard_home)

    @server.tool()
    async def memcard_unfold(episode_id: str, session_id: str | None = None, cwd: str | None = None,
                             harness: HarnessKind | None = None) -> dict:
        return await call_tool("memcard_unfold",locals(),daemon_url=daemon_url,memcard_home=memcard_home)

    @server.tool()
    async def memcard_pin(action: Literal["show", "add", "remove"] = "show", rule: str | None = None, index: int | None = None, cwd: str | None = None) -> dict:
        return await call_tool("memcard_pin",locals(),daemon_url=daemon_url,memcard_home=memcard_home)

    @server.tool()
    async def memcard_tasks(action: Literal["list", "add", "done", "remove"] = "list", text: str | None = None, task_id: str | None = None, priority: Literal["P0", "P1", "P2"] = "P1", cwd: str | None = None) -> dict:
        return await call_tool("memcard_tasks",locals(),daemon_url=daemon_url,memcard_home=memcard_home)

    @server.tool()
    async def memcard_fold(topic_hint: str | None = None, cwd: str | None = None,
                             session_id: str | None = None, harness: HarnessKind | None = None) -> dict:
        return await call_tool("memcard_fold",locals(),daemon_url=daemon_url,memcard_home=memcard_home)

    @server.tool()
    async def memcard_refold(episode_id: str, hint: str | None = None, session_id: str | None = None, cwd: str | None = None,
                             harness: HarnessKind | None = None) -> dict:
        return await call_tool("memcard_refold",locals(),daemon_url=daemon_url,memcard_home=memcard_home)

    if enable_mcp_app:
        from .app_bridge import register_mcp_app
        register_mcp_app(server, daemon_url=daemon_url, memcard_home=memcard_home,
                         default_harness=default_harness)
    return server


async def live_ui_url(home):
    from episodic_ctx.daemon.lifecycle import live_state
    state = await asyncio.to_thread(live_state, home)
    return f"{state.base_url}/ui" if state else None


def infer_model_context_window(model: str, *, harness: str | None = None) -> int:
    name = model.lower()
    if "gemini" in name:
        if harness == "antigravity" and "1m" not in name:
            return 512_000
        return 1_000_000
    if "claude" in name and "1m" in name:
        return 1_000_000
    if "claude" in name or name.startswith(("o1", "o3", "o4")):
        return 200_000
    if any(token in name for token in ("gpt-5", "gpt-6", "codex")):
        return 272_000
    return 0


def overview(engine, m, s, *, include_cards=False):
    from episodic_ctx.daemon.lifecycle import PROCESS_BUILD_ID
    cfg = engine.config.orchestration
    backend = getattr(engine, "backend", None)
    info = dict(provider=engine.config.backend.provider, active_backend=getattr(backend, "name", "unknown"))
    if hasattr(backend, "tier_summary"):
        info.update(backend.tier_summary())
    else:
        for tier in ("primary", "lightweight"):
            info[tier + "_model"] = info[tier + "_effort"] = "unknown"

    name = next((r["display_name"] for r in resolve_project_display_names(m.repo.list_projects())
                 if r["project_id"] == s.project_id), s.repo_slug)
    with m.repo.fold_transaction():
        head, tasks = m.load_branch_state(s)
        pinned = m.load_project_pinned_canon(s)
        handoff = m.load_handoff_meta(s)
        cards = m.list_project_cards(s, branch=s.git_branch)
        # Host telemetry can precede the first complete turn. Preserve billed usage
        # without advertising those rows as sessions or fold candidates.
        telemetry = m.repo.branch_session_stats(s.project_id, s.git_branch)
        sessions = [r for r in telemetry if r["active_turns"] or r["folded_cards"]]
        for row in sessions:
            sid = row["session_id"]
            row["in_flight"] = (sid in getattr(engine, "_in_flight_folds", ())
                                or sid in getattr(engine, "_rescue_tasks", {}))
        busy = [row["session_id"] for row in sessions if row["in_flight"]]
        active = next((r for r in sessions if r["active_turns"]), sessions[0] if sessions else {})
        meter = active or next((r for r in telemetry if r["host_context_tokens"]), None) or next(
            (r for r in telemetry if r["host_model"] or r["host_context_window"]), {})
        current = meter.get("current_context_tokens", 0)
        model = meter.get("host_model", "")
        captured = meter.get("host_context_window", 0)
        inferred = infer_model_context_window(model, harness=meter.get("source_harness"))
        window = captured or inferred or cfg.context_window_tokens
        source = "captured" if captured else "model_inferred" if inferred else "config"
        context = dict(current_context_tokens=current,
                       context_usage_pct=round(min(999.9, 100.0 * current / max(1, window)), 1),
                       active_sessions=sessions, context_window_tokens=window,
                       context_window_source=source, host_model=model,
                       current_session_id=active.get("session_id"),
                       current_active_turns=active.get("active_turns", 0),
                       current_active_prose_tokens=active.get("active_prose_tokens", 0),
                       current_active_io_tokens=active.get("active_io_tokens", 0),
                       total_main_tokens=sum(row["total_tokens"] for row in telemetry))
        for key in ("active_turns", "active_prose_tokens", "active_io_tokens"):
            context["total_" + key] = sum(row[key] for row in sessions)
        data = dict(ui_url=getattr(engine, "ui_url", None), daemon_build_id=PROCESS_BUILD_ID,
                    project_id=s.project_id, display_name=name, canonical_root=str(s.canonical_root),
                    git_branch=s.git_branch, branch_dir=s.branch_dir_name,
                    pinned_canon=pinned, pinned_sha256=text_sha256(pinned), head_sha256=text_sha256(head),
                    head_text=head, tasks=tasks, handoff=handoff, branch_context=context,
                    in_flight_folds=busy, card_language=cfg.card_language, backend_info=info,
                    native_commit_count=sum(c.consolidator_model.endswith("-native") for c in cards),
                    proposals=PinProposalDetector(m.repo).list_pending(s.project_id),
                    quota=m.repo.get_quota_summary(project_id=s.project_id), budget_tier=cfg.budget_tier,
                    rhythm=[engine.rhythm_estimator.get_baseline(k) for k in ("engineering","general","creative")])
    rhythm = data["rhythm"][0]
    turns = context["current_active_turns"]
    prose = context["current_active_prose_tokens"]
    folded = active.get("folded_cards", 0)
    from episodic_ctx.rhythm.estimator import fold_pressure
    context["rhythm_fold_recommended"] = turns > 0 and bool(
        fold_pressure(turns, prose, current, folded, rhythm))
    version = (window, source, model, data["pinned_sha256"], data["head_sha256"],
               [(t.id, t.status, t.priority, t.text) for t in tasks],
               [(c.session_id, c.episode_id, c.revision) for c in cards],
               current, turns, context["total_active_turns"], context["total_main_tokens"], busy, data["card_language"])
    data["state_version"] = hashlib.sha256(json.dumps(version).encode()).hexdigest()[:16]
    if include_cards:
        data["cards"] = cards
    return data


def change_tasks(m,s,args):
    with m.repo.fold_transaction():
        tasks = m.load_branch_state(s)[1]
        action,key = args.get("action"),args.get("task_id") or args.get("id")
        if action=="add":
            tasks.append(PendingTask(id=uuid.uuid4().hex[:10],text=args["text"],priority=args.get("priority","P1")))
        elif action=="remove":
            tasks = [t for t in tasks if t.id!=key]
        elif action in ("done","update"):
            for i,t in enumerate(tasks):
                if t.id==key:
                    update = {k:args[k] for k in ("text","status","priority") if args.get(k)}
                    if action=="done":
                        update = {"status":"done"}
                    tasks[i] = PendingTask.model_validate({**t.model_dump(),**update})
        else:
            return tasks
        if sum(t.status == "open" for t in tasks) > DEFAULT_MAX_OPEN_TASKS:
            raise ValueError(f"Open task limit ({DEFAULT_MAX_OPEN_TASKS}) reached; close a task before adding more")
        return m.save_branch_state(s,tasks=tasks)[1]


async def dispatch(engine,m,name,args, *, selected_scope=None):
    if name not in MCP_TOOL_NAMES:
        raise ValueError("Unknown tool")
    cwd = args.get("cwd") or str(Path.cwd())
    s = selected_scope or await asyncio.to_thread(m.init_project, cwd, task_track=args.get("task_track"))
    action = args.get("action")
    if name=="memcard_status":
        result = overview(engine,m,s)
        if not result["ui_url"]:
            result["ui_url"] = await live_ui_url(m.memcard_home)
        return result
    if name=="memcard_pin":
        text = m.load_project_pinned_canon(s)
        if action=="add" and args.get("rule"):
            text = m.add_pinned_rule(s,args["rule"])
        elif action=="remove":
            text = m.remove_pinned_rule(s, index=args.get("index"), rule=args.get("rule"))
        return {"text":text}
    if name=="memcard_tasks":
        return {"tasks":change_tasks(m,s,args)}
    if name in ("memcard_recall","memcard_list_cards"):
        branch = args.get("branch")
        if s.task_track:
            if branch and branch not in (s.git_branch, s.git_branch.rsplit("@", 1)[0]):
                return {"cards": []}
            branch = s.git_branch
        cards = m.list_project_cards(s, branch=branch)
        if name=="memcard_recall":
            files = await asyncio.to_thread(get_git_dirty_files, cwd) if args.get("include_git_diff",True) else []
            return {"cards":recall_cold_cards(args["query"],cards,dirty_files=files,explicit_query=True,max_results=args.get("limit",3))}
        return {"cards":cards[-max(1,args.get("limit",20)):]}
    sessions = [x for x in m.repo.list_sessions() if x.project_id==s.project_id and x.git_branch==s.git_branch]
    if name == "memcard_fold" and not args.get("session_id"):
        active = [r["session_id"] for r in m.repo.branch_session_stats(s.project_id, s.git_branch)
                  if r["active_turns"] and (not args.get("harness") or args["harness"] == r["source_harness"])]
        if len(active) > 1:
            raise ValueError(f"Ambiguous fold, specify session_id: {active}")
        sessions = [x for x in sessions if x.session_id in active]
    eid = args.get("episode_id","")
    if eid and not re.fullmatch(r"ep_\d{3,}|blob_[0-9a-f]{6,16}",eid):
        raise ValueError("Invalid archive id")
    matches = []
    raced = False
    ledger = m.get_session_ledger(s)
    for meta in sessions:
        if args.get("harness") and args["harness"] != meta.source_harness:
            continue
        sid = meta.session_id
        if args.get("session_id") and args["session_id"]!=sid:
            continue
        if name=="memcard_fold":
            turns = m.repo.get_active_turns(sid)
            if turns:
                decision = GateDecision(should_fold=True,is_close=True,topic_shift=False,complexity="high",
                                        trigger_source="manual_cmd",reason="manual fold")
                view = scoped_engine(engine, m, s, harness=meta.source_harness)
                try:
                    card = await fold_branch(view, m, s, sid, decision, turns, args.get("topic_hint"))
                except (RuntimeError, TimeoutError, httpx.TimeoutException) as exc:
                    exc.fold_sid = sid
                    raise
                if card:
                    return {"card": card}
                raced = True
        elif eid.startswith("blob_") and name == "memcard_unfold":
            blob = ledger.load_blob(sid, eid)
            if blob is not None:
                matches.append((meta, eid, blob))
        elif eid.startswith("ep_"):
            card = ledger.load_card(sid, eid)
            if card:
                matches.append((meta, card.topic, None))
    if raced:
        return {"card": None, "concurrently_folded": True}
    if matches:
        meta, _, blob = matches[0]
        sid = meta.session_id
        candidates = [dict(session_id=x.session_id, source_harness=x.source_harness, topic=topic)
                      for x, topic, _ in matches]
        if name == "memcard_refold" and len(matches) > 1:
            raise ValueError(f"Ambiguous {eid}, specify session_id or harness: {candidates}")
        view = scoped_engine(engine, m, s, harness=meta.source_harness)
        if name == "memcard_refold":
            try:
                return {"card": await view.refold_episode(sid, eid, args.get("hint"))}
            except (RuntimeError, TimeoutError, httpx.TimeoutException) as exc:
                exc.fold_sid = sid
                raise
        if blob is not None:
            result = {"blob": blob}
        else:
            turns = ledger.load_raw_archive(sid, eid)
            view.record_unfold(sid, turns)
            result = {"turns": turns}
        if len(matches) > 1:
            result.update(session_id=sid, source_harness=meta.source_harness,
                          ambiguous=True, matched_sessions=candidates)
        return result
    return {"found":False}


def _is_mutating_mcp_tool(name: str, args: dict[str, Any]) -> bool:
    if name in ("memcard_fold", "memcard_refold", "memcard_commit_card"):
        return True
    if name == "memcard_pin":
        return args.get("action") in ("add", "remove")
    return name == "memcard_tasks" and args.get("action") in ("add", "done", "remove", "update")


def tool_response_json(response: httpx.Response) -> Any:
    if response.status_code in (422, 502, 504):
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            pass
        else:
            raise httpx.HTTPStatusError(f"HTTP {response.status_code}: {detail}",
                                        request=response.request, response=response)
    return response.raise_for_status().json()


async def call_tool(name,args,*,daemon_url=None,memcard_home=None):
    from fastapi.encoders import jsonable_encoder
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.daemon.lifecycle import read_daemon_state,companion_config,fold_request_timeout
    home = Path(memcard_home) if memcard_home else get_memcard_home()
    state = read_daemon_state(memcard_home=home)
    url = daemon_url or (state.base_url if state else None)
    args = {k:v for k,v in args.items() if k not in ("daemon_url","memcard_home")}
    args["task_track"] = resolve_task_track()
    args["cwd"] = str(Path(args.get("cwd") or ".").resolve())
    if url:
        headers = {"X-MemCard-Token":state.token} if state and state.base_url==url else {}
        try:
            write = _is_mutating_mcp_tool(name, args)
            timeout = 65.0 if name in ("memcard_fold", "memcard_refold") else (15.0 if write else 5.0)
            async with httpx.AsyncClient(trust_env=False,timeout=timeout) as client:
                options = {}
                if name in ("memcard_fold", "memcard_refold"):
                    options["timeout"] = fold_request_timeout(home)
                response = await client.post(url+"/api/v1/tools/"+name,json=args,headers=headers,**options)
                result = tool_response_json(response)
                if name == "memcard_status":
                    result["ui_url"] = await live_ui_url(home)
                return result
        except httpx.ConnectError:
            pass
        except httpx.TimeoutException:
            if write:
                raise
    # A live daemon request does not require loading the local fallback engine.
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.storage.scope import ScopeManager
    engine = EpisodicEngine(companion_config(home))
    try:
        manager = ScopeManager(engine.repo,memcard_home=home)
        return jsonable_encoder(await dispatch(engine,manager,name,args))
    finally:
        await engine.aclose()
