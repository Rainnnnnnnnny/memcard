"""Antigravity native MCP App resource, app-only API bridge, and native-runtime card commit (Stage 2, SEP-1865).

Exposes the exact same single-file `src/episodic_ctx/ui/panel.html` as `ui://memcard/panel.html`
with `aux_pane` and `global` entrypoints, plus:
1. `memcard_panel`: UI entrypoint tool (all-optional args for `{}` sidebar launch).
2. `memcard_app_api`: App-only bridge tool (`visibility: ["app"]`, invisible to the LLM model)
   mirroring `/api/v1/*` with zero code duplication.
3. `memcard_commit_card`: Native-runtime zero-key consolidation tool allowing Antigravity's
   unmodified agent to freeze a validated 4-slot EpisodeCard + Branch HEAD + pending tasks
   directly into the shared ledger without exporting any credentials or calling external proxies.

LOCKED COMPATIBILITY INVARIANT:
- `create_mcp_server()` MUST keep `enable_mcp_app=False` by default so Stage 1 Claude Code /
  Codex servers and `test_mcp_server_all_eight_tools` remain strictly 8 tools.
- Antigravity's plugin `mcp_config.json` launches `memcard mcp --app`, which sets
  `enable_mcp_app=True` and calls `register_mcp_app(server, ...)`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlencode, urlsplit

import httpx
from mcp.types import CallToolResult, TextContent

from episodic_ctx.consolidator.validator import IntegrityValidator
from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH
from episodic_ctx.mcp_server.server import tool_response_json
from episodic_ctx.models import (
    EpisodeCard,
    EpisodeSlots,
    GateDecision,
    HarnessKind,
    estimate_tokens,
)

MEMCARD_APP_URI = "ui://memcard/panel.html"
MEMCARD_APP_MIME = "text/html;profile=mcp-app"

MCP_APP_TOOL_NAMES: tuple[str, ...] = (
    "memcard_panel",
    "memcard_app_api",
    "memcard_commit_card",
)

PANEL_TOOL_META: dict[str, Any] = {
    "ui": {"resourceUri": MEMCARD_APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "MemCard"},
            {"type": "global", "title": "MemCard"},
        ]
    },
}

APP_ONLY_TOOL_META: dict[str, Any] = {
    "ui": {"visibility": ["app"]},
}

APP_RESOURCE_META: dict[str, Any] = {
    "ui": {"prefersBorder": False},
}


def render_mcp_app_html() -> str:
    """Render `ui/panel.html` for sandboxed MCP App iframe mode (no token, `data-memcard-mode="mcp-app"`)."""
    html = UI_PANEL_PATH.read_text("utf8").replace("__MEMCARD_TOKEN__", "")
    return html.replace("__MEMCARD_DISK_BUILD_ID__", "").replace("<html ", '<html data-memcard-mode="mcp-app" ', 1)


async def commit_card_direct(engine: Any, manager: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Validate and freeze a 4-slot EpisodeCard committed natively by an unmodified host agent."""
    slots = EpisodeSlots(
        topic=str(args["topic"]),
        confirmed=list(args.get("confirmed") or []),
        constraints=list(args.get("constraints") or []),
        rejected=list(args.get("rejected") or []),
        open_questions=list(args.get("open_questions") or []),
        entities=list(args.get("entities") or []),
    )
    cwd = args.get("cwd") or str(Path.cwd())
    scope = await asyncio.to_thread(manager.init_project, cwd, task_track=args.get("task_track"))
    source_harness: HarnessKind = args.get("source_harness") or "antigravity"
    repo = manager.repo
    ledger = manager.get_session_ledger(scope)
    with ledger.transaction():
        req_sid = args.get("session_id")
        if req_sid:
            meta = repo.get_session(req_sid)
            if not meta or meta.project_id != scope.project_id or meta.git_branch != scope.git_branch:
                raise ValueError("Session does not belong to active project branch")
            if meta.source_harness != source_harness:
                raise ValueError("Session does not belong to the requested harness")
            sid = meta.session_id
        else:
            branch_sessions = [
                s
                for s in repo.list_sessions()
                if s.project_id == scope.project_id
                and s.git_branch == scope.git_branch
                and s.source_harness == source_harness
            ]
            candidates = [s for s in branch_sessions if repo.get_active_turns(s.session_id)]
            if len(candidates) > 1:
                raise ValueError(f"Ambiguous native commit, specify session_id: {[s.session_id for s in candidates]}")
            chosen = candidates[0] if candidates else None
            if chosen is None:
                chosen = repo.find_or_create_harness_session(
                    scope.project_id, scope.git_branch, source_harness, "native"
                )
            sid = chosen.session_id

        snapshot = str(args.get("state_snapshot") or "").strip()
        turns = repo.get_active_turns(sid)
        synthetic_marker = not turns
        if not turns:
            marker = repo.append_turn(sid, f"[native_commit] {slots.topic}", snapshot or slots.topic)
            turns = [marker]

        decision = GateDecision(
            should_fold=True,
            is_close=True,
            topic_shift=False,
            complexity="low",
            trigger_source="manual_cmd",
            reason="native_commit",
        )
        report = IntegrityValidator().validate(slots, turns, decision)
        token_est = estimate_tokens(json.dumps(slots.model_dump(), ensure_ascii=False))
        prose_est = sum(t.prose_token_estimate for t in turns)
        turn_ids = [t.turn_id for t in turns]
        if not repo.are_turns_active(sid, turn_ids):
            raise ValueError("Active turns changed concurrently")
        ep_id = repo.next_episode_id(sid)
        card = EpisodeCard(
            episode_id=ep_id,
            session_id=sid,
            turn_range=(turns[0].turn_id, turns[-1].turn_id),
            topic=slots.topic,
            confirmed=slots.confirmed,
            constraints=slots.constraints,
            rejected=slots.rejected,
            open_questions=slots.open_questions,
            entities=slots.entities,
            prose_token_estimate=prose_est,
            raw_pointer=f"archive/{ep_id}_raw.jsonl",
            token_estimate=token_est,
            consolidator_model=f"{source_harness}-native",
            frozen=True,
            user_verified=False,
            source_harness=source_harness,
            project_id=scope.project_id,
            git_branch=scope.git_branch,
        )
        trigger = "manual_fold"
        if not synthetic_marker and source_harness == "antigravity":
            state = repo.load_antigravity_hook_state(sid) or {}
            events = repo.list_audit_events(sid, event_type="native_nudge", limit=1)
            last = events[0]["payload"] if events else {}
            cycle = [state.get("compact_epoch"), repo.get_session(sid).episode_count]
            if (last.get("cycle") == cycle and last.get("turn_ids") == turn_ids
                    and last.get("first_created") == turns[0].created_at
                    and last.get("last_created") == turns[-1].created_at):
                trigger = last["trigger_kind"]
        saved = ledger.save_episode(card, turns)
        if not repo.cas_mark_turns_folded(sid, turn_ids, ep_id):
            raise ValueError("Active turns changed concurrently")
        if not synthetic_marker and engine and getattr(engine.config.orchestration, "rhythm_enabled", True):
            session_meta = repo.get_session(sid)
            engine.rhythm_estimator.record_natural_closure(
                task_type=(session_meta.profile if session_meta and session_meta.profile else "engineering"),
                project_id=scope.project_id,
                session_id=sid,
                turns_count=len(turns),
                prose_tokens=saved.prose_token_estimate,
                trigger_kind=trigger,
            )

        repo.record_audit_event(sid, "native_commit", dict(
            episode_id=ep_id, trigger_kind="synthetic" if synthetic_marker else trigger))
        pending_raw = args.get("pending_tasks")
        head_text = snapshot or slots.topic
        replace = bool(args.get("replace_tasks"))
        if pending_raw or (replace and pending_raw is not None):
            head, tasks = manager.save_branch_state(
                scope, head_text=head_text, tasks=list(pending_raw), merge_tasks=not replace)
        else:
            head, tasks = manager.save_branch_state(scope, head_text=head_text)
        manager.update_handoff_meta(scope, last_harness=source_harness, last_session_id=sid)
    return {
        "card": saved,
        "integrity_passed": report.passed,
        "integrity_issues": report.issues,
        "head_text": head,
        "tasks": tasks,
    }


async def commit_native_card(
    args: dict[str, Any],
    *,
    daemon_url: str | None = None,
    memcard_home: str | None = None,
) -> dict[str, Any]:
    """Route `memcard_commit_card` through live Daemon or direct local `ScopeManager` fallback."""
    from fastapi.encoders import jsonable_encoder
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.daemon.lifecycle import companion_config, read_daemon_state
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.storage.scope import ScopeManager, resolve_task_track

    home = Path(memcard_home) if memcard_home else get_memcard_home()
    state = read_daemon_state(memcard_home=home)
    url = daemon_url or (state.base_url if state else None)
    payload = {k: v for k, v in args.items() if k not in ("daemon_url", "memcard_home")}
    payload["task_track"] = resolve_task_track()
    payload["cwd"] = str(Path(payload.get("cwd") or ".").resolve())
    if url:
        headers = {"X-MemCard-Token": state.token} if state and state.base_url == url else {}
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=15.0) as client:
                resp = await client.post(url + "/api/v1/tools/memcard_commit_card", json=payload, headers=headers)
                return tool_response_json(resp)
        except httpx.ConnectError:
            pass
    engine = EpisodicEngine(companion_config(home))
    try:
        manager = ScopeManager(engine.repo, memcard_home=home)
        return jsonable_encoder(await commit_card_direct(engine, manager, payload))
    finally:
        await engine.aclose()


async def dispatch_app_api(
    method: Literal["GET", "POST", "PUT", "DELETE"],
    path: str,
    body: dict[str, Any] | None = None,
    *,
    daemon_url: str | None = None,
    memcard_home: str | None = None,
) -> dict[str, Any]:
    """Safely route an app-only `/api/v1/*` request to the live Daemon or in-process ASGI fallback."""
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.daemon.lifecycle import read_daemon_state, companion_config
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.proxy.server import create_app
    from episodic_ctx.storage.scope import ScopeManager, resolve_task_track

    route = unquote(path.partition("?")[0])
    if (method not in {"GET","POST","PUT","DELETE"} or not path.startswith("/api/v1/")
            or any(x in route for x in ("..", "\\", "//", ":", "%", "#", "?"))
            or any(ord(x)<32 for x in path)):
        raise ValueError("Invalid App API request")
    home = Path(memcard_home) if memcard_home else get_memcard_home()
    state = read_daemon_state(memcard_home=home)
    url = daemon_url or (state.base_url if state else None)
    args = {} if method=="GET" or body is None else {"json":body}
    headers = {"X-MemCard-Task-Track": resolve_task_track()}
    if url:
        dest = urlsplit(url)
        if dest.scheme!="http" or dest.hostname not in ("127.0.0.1","localhost","::1") or dest.username:
            raise ValueError("Expected local daemon")
        if state and state.base_url == url:
            headers["X-MemCard-Token"] = state.token
        try:
            from episodic_ctx.daemon.lifecycle import fold_request_timeout
            folding = route.rstrip("/").endswith(("/refold", "/tools/memcard_fold", "/tools/memcard_refold"))
            timeout = 5.0 if method == "GET" else (65.0 if folding else 15.0)
            if method == "POST" and folding:
                args["timeout"] = fold_request_timeout(home)
            async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=timeout) as client:
                return tool_response_json(await client.request(method,path,headers=headers,**args))
        except httpx.ConnectError:
            pass
        except httpx.TimeoutException:
            if method != "GET":
                raise

    if route.rstrip("/") in ("/api/v1/diagnostics", "/api/v1/diagnostics/fix"):
        # A broken config or missing database must not block diagnostics. Never
        # initialize the business engine for offline checks or previews.
        from fastapi import FastAPI
        from episodic_ctx.daemon.routes_ui import OfflineDiagnosticIndex, create_ui_router
        manager = ScopeManager(OfflineDiagnosticIndex(home), memcard_home=home)
        app = FastAPI()
        app.include_router(create_ui_router(engine=None, scope_manager=manager, diagnostics_only=True))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1",
                                     trust_env=False) as client:
            response = await client.request(method, path, headers={"X-MemCard-Task-Track": resolve_task_track()}, **args)
            return tool_response_json(response)

    engine = EpisodicEngine(companion_config(home))
    try:
        manager = ScopeManager(engine.repo,memcard_home=home)
        app = create_app(engine=engine,scope_manager=manager)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://127.0.0.1",
                                     trust_env=False) as client:
            response = await client.request(method,path,headers={"X-MemCard-Task-Track": resolve_task_track()},**args)
            return tool_response_json(response)
    finally:
        await engine.aclose()


def register_mcp_app(
    server: Any,
    *,
    default_harness: HarnessKind = "antigravity",
    daemon_url: str | None = None,
    memcard_home: str | None = None,
) -> None:
    """Mount `ui://memcard/panel.html`, `memcard_panel`, `memcard_app_api`, and `memcard_commit_card` onto FastMCP."""
    server.resource(MEMCARD_APP_URI, name="MemCard White-Box Panel", mime_type=MEMCARD_APP_MIME,
                    meta=APP_RESOURCE_META)(render_mcp_app_html)

    @server.tool(name="memcard_app_api", title="MemCard App API", meta=APP_ONLY_TOOL_META)
    async def api(method: Literal["GET","POST","PUT","DELETE"], path: str,
                  body: dict[str,Any] | None = None) -> dict[str,Any]:
        result = await dispatch_app_api(method,path,body,daemon_url=daemon_url,memcard_home=memcard_home)
        # Auto-follow is browser-only. Preserve the App's project list contract.
        if method == "GET" and path.partition("?")[0] == "/api/v1/projects":
            result.pop("latest_active", None)
        return result

    @server.tool(name="memcard_panel", title="MemCard", meta=PANEL_TOOL_META)
    async def panel(cwd: str | None = None, branch: str | None = None) -> CallToolResult:
        projects = (await api("GET","/api/v1/projects"))["projects"]
        data = dict(projects=projects, active_project_id=None, active_branch=None, overview=None)
        if projects:
            work = Path(cwd or ".").resolve()
            from episodic_ctx.storage.scope import resolve_task_track
            from episodic_ctx.harnesses.git_context import detect_git_context
            track = resolve_task_track()
            git = await asyncio.to_thread(detect_git_context, work) if track else None
            root = Path(git.canonical_root) if git else work
            matches = [p for p in projects if root.is_relative_to(Path(p["canonical_root"]))]
            if track and not matches:
                data["projects"] = []
                return CallToolResult(content=[TextContent(type="text",text="MemCard · 0 projects")],
                                      structuredContent=data)
            project = max(matches,key=lambda p:len(p["canonical_root"]),default=projects[0])
            pid = project["project_id"]
            if git:
                if not branch or branch == git.git_branch:
                    branch = git.git_branch + "@" + track
                if branch not in project["branches"]:
                    data["projects"] = []
                    return CallToolResult(content=[TextContent(type="text",text="MemCard · 0 projects")],
                                          structuredContent=data)
            active = branch if branch in project["branches"] else project["branches"][0]
            overview = await api("GET",f"/api/v1/projects/{pid}/overview?"+urlencode({"branch":active}))
            data.update(active_project_id=pid,active_branch=active,overview=overview)
            if len(json.dumps(data).encode())>900_000:
                data["overview"] = None
        summary = f"MemCard · {len(projects)} projects"
        return CallToolResult(content=[TextContent(type="text",text=summary)], structuredContent=data)

    @server.tool(
        name="memcard_commit_card",
        title="Commit Frozen 4-Slot Memory Card",
        description=(
            "Freeze a validated 4-slot episodic memory card (confirmed / constraints / rejected / "
            "open_questions) and update Branch HEAD + pending tasks natively inside the active host agent "
            "without any external API key or proxy. Write slot text in the user's conversation "
            "language while keeping code identifiers and verbatim [T#] quote anchors untranslated."
        ),
    )
    async def memcard_commit_card(
        topic: str,
        confirmed: list[str] | None = None,
        constraints: list[str] | None = None,
        rejected: list[str] | None = None,
        open_questions: list[str] | None = None,
        entities: list[str] | None = None,
        state_snapshot: str = "",
        pending_tasks: list[str] | None = None,
        cwd: str | None = None,
        session_id: str | None = None,
        replace_tasks: bool | None = None,
    ) -> dict[str, Any]:
        return await commit_native_card(
            dict(
                topic=topic,
                confirmed=confirmed or [],
                constraints=constraints or [],
                rejected=rejected or [],
                open_questions=open_questions or [],
                entities=entities or [],
                state_snapshot=state_snapshot,
                pending_tasks=pending_tasks,
                replace_tasks=replace_tasks,
                cwd=cwd,
                session_id=session_id,
                source_harness=default_harness,
            ),
            daemon_url=daemon_url,
            memcard_home=memcard_home,
        )
