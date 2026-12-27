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
import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlencode, urlsplit

import httpx
from mcp.server.fastmcp import Context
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
    from episodic_ctx.storage.rollover import reject_write_credentials
    reject_write_credentials(args, allow_lease=True)
    if args.get("scope") == "global":
        cid = args.get("card_id")
        if args.get("delete"):
            if not cid:
                raise ValueError("card_id is required to delete a global card")
            return {"scope": "global", "deleted": manager.global_hub.delete_card(str(cid), expected_revision=args.get("expected_revision"), expected_instance_id=args.get("expected_instance_id")), "card_id": str(cid)}
        if cid:
            updated = manager.global_hub.update_card(
                str(cid),
                {
                    "scope": args.get("category"),
                    "topic": args.get("topic") or None,
                    "confirmed": args.get("confirmed"),
                    "constraints": args.get("constraints"),
                    "rejected": args.get("rejected"),
                    "open_questions": args.get("open_questions"),
                    "entities": args.get("entities"),
                }, expected_revision=args.get("expected_revision"), expected_instance_id=args.get("expected_instance_id"),
            )
            return {"scope": "global", "card": updated}
        created = manager.global_hub.create_card(
            topic=str(args["topic"]),
            scope=str(args.get("category") or "all"),
            confirmed=list(args.get("confirmed") or []),
            constraints=list(args.get("constraints") or []),
            rejected=list(args.get("rejected") or []),
            open_questions=list(args.get("open_questions") or []),
            entities=list(args.get("entities") or []),
            source="ai",
        )
        return {"scope": "global", "card": created}
    from episodic_ctx.storage.file_ledger import capped_tasks
    from episodic_ctx.storage.prefix_commit import (
        PrefixSnapshot,
        capture_prefix_snapshot,
        compute_tasks_digest,
        compute_turns_digest,
    )
    from episodic_ctx.storage.scope import BranchHandoffMeta

    slots = EpisodeSlots(
        topic=str(args["topic"]),
        confirmed=list(args.get("confirmed") or []),
        constraints=list(args.get("constraints") or []),
        rejected=list(args.get("rejected") or []),
        open_questions=list(args.get("open_questions") or []),
        entities=list(args.get("entities") or []),
    )
    cwd = args.get("cwd")
    if not cwd:
        from episodic_ctx.storage.scope import is_non_project_dir
        default_cwd = str(Path.cwd())
        if is_non_project_dir(default_cwd, memcard_home=manager.memcard_home):
            latest = manager.repo.latest_active_workspace(task_track=args.get("task_track"))
            if latest:
                cwd = latest["canonical_root"]
            else:
                raise ValueError("Specify cwd for your project workspace (current directory is a MemCard internal/plugin folder)")
        else:
            cwd = default_cwd
    lease = args.get("lease")
    resolve = manager.resolve_scope if lease else manager.init_project
    scope = await asyncio.to_thread(resolve, cwd, task_track=args.get("task_track"))
    source_harness: HarnessKind = args.get("source_harness") or "antigravity"
    repo = manager.repo
    ledger = manager.get_session_ledger(scope)
    if lease:
        from episodic_ctx.storage.fold_lease import commit_lease

        def freeze(snapshot, harness):
            return _freeze_native(engine, manager, scope, ledger, slots, args, snapshot, harness,
                                  lease=lease, allow_head_publish=False, allow_replace_tasks=False,
                                  enforce_safe_prefix=True)

        return commit_lease(manager, scope, args, slots, freeze)

    up_to_turn_id = args.get("up_to_turn_id")
    allow_head_publish = bool(args.get("allow_head_publish", True))
    allow_replace_tasks = bool(args.get("allow_replace_tasks", True))
    enforce_safe_prefix = bool(args.get("enforce_safe_prefix", False))
    supplied_snapshot = args.get("prefix_snapshot")

    with ledger.transaction():
        req_sid = args.get("session_id") or (supplied_snapshot.session_id if isinstance(supplied_snapshot, PrefixSnapshot) else None)
        if req_sid:
            meta = repo.get_session(req_sid)
            if not meta or meta.project_id != scope.project_id or meta.git_branch != scope.git_branch:
                raise ValueError("Session does not belong to active project branch")
            if meta.is_internal_worker:
                raise ValueError("Internal worker session cannot commit cards directly")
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

        snapshot_text = str(args.get("state_snapshot") or "").strip()
        active_turns = repo.get_active_turns(sid)
        synthetic_marker = False
        prefix_snap: PrefixSnapshot

        if isinstance(supplied_snapshot, PrefixSnapshot):
            if supplied_snapshot.session_id != sid:
                raise ValueError("Prefix snapshot session_id mismatch")
            prefix_snap = supplied_snapshot
        else:
            explicit_archive_ids = args.get("archive_turn_ids")
            explicit_dep_ids = args.get("dependency_turn_ids")
            expected_dep_digest = args.get("expected_dependency_digest")
            expected_arch_digest = args.get("expected_archive_digest")
            has_serialized_snapshot = any(
                x is not None
                for x in (explicit_archive_ids, explicit_dep_ids, expected_dep_digest, expected_arch_digest)
            )
            if has_serialized_snapshot or up_to_turn_id is not None:
                if explicit_archive_ids is not None:
                    arch_ids = tuple(int(i) for i in explicit_archive_ids)
                    archive_turns = [t for t in active_turns if t.turn_id in set(arch_ids)]
                elif up_to_turn_id is not None:
                    limit_id = int(up_to_turn_id)
                    archive_turns = [t for t in active_turns if t.turn_id <= limit_id]
                    arch_ids = tuple(t.turn_id for t in archive_turns)
                else:
                    archive_turns = list(active_turns)
                    arch_ids = tuple(t.turn_id for t in archive_turns)

                if explicit_dep_ids is not None:
                    dep_ids = tuple(int(i) for i in explicit_dep_ids)
                    dep_turns = [t for t in active_turns if t.turn_id in set(dep_ids)]
                else:
                    dep_ids = arch_ids
                    dep_turns = list(archive_turns)

                if not arch_ids:
                    cur_head, cur_tasks = manager.load_branch_state(scope)
                    cur_owner = manager.load_handoff_meta(scope)
                    return {
                        "status": "stale_snapshot",
                        "card": None,
                        "head_published": False,
                        "has_newer_unarchived_turns": bool(active_turns),
                        "reason": "no_matching_prefix_turns",
                        "integrity_passed": False,
                        "integrity_issues": ["stale_snapshot"],
                        "head_text": cur_head,
                        "tasks": cur_tasks,
                        "head_synced_up_to_episode": cur_owner.head_synced_up_to_episode if cur_owner else "",
                    }

                curr_head, curr_tasks = manager.load_branch_state(scope)
                curr_owner = manager.load_handoff_meta(scope)
                if args.get("baseline_tasks") is not None:
                    base_tasks = tuple(capped_tasks(list(args["baseline_tasks"]), max_open=max(300, len(args["baseline_tasks"]) + 1)))
                else:
                    base_tasks = tuple(curr_tasks)
                base_tasks_sha = (
                    str(args["expected_tasks_sha256"])
                    if args.get("expected_tasks_sha256") is not None
                    else compute_tasks_digest(base_tasks)
                )
                base_head_sha = (
                    str(args["expected_head_sha256"])
                    if args.get("expected_head_sha256") is not None
                    else capture_prefix_snapshot(
                        repo, sid, archive_turns=archive_turns[:1] if archive_turns else (),
                        manager=manager, scope=scope,
                    ).baseline_head_sha256
                )
                raw_owner = args.get("baseline_handoff_meta")
                if "baseline_handoff_meta" in args:
                    base_owner = BranchHandoffMeta(**raw_owner) if isinstance(raw_owner, dict) else None
                else:
                    base_owner = curr_owner

                prefix_snap = PrefixSnapshot(
                    session_id=sid,
                    archive_turns=tuple(archive_turns),
                    dependency_turns=tuple(dep_turns),
                    archive_turn_ids=arch_ids,
                    dependency_turn_ids=dep_ids,
                    archive_digest=str(expected_arch_digest) if expected_arch_digest is not None else compute_turns_digest(archive_turns),
                    dependency_digest=str(expected_dep_digest) if expected_dep_digest is not None else compute_turns_digest(dep_turns),
                    target_turn_ids=tuple(int(i) for i in (args.get("target_turn_ids") or ())),
                    baseline_history_epoch=args.get("baseline_history_epoch"),
                    baseline_correction_seq=int(args.get("baseline_correction_seq",0)),
                    baseline_head_text=curr_head,
                    baseline_head_sha256=base_head_sha,
                    baseline_tasks=base_tasks,
                    baseline_tasks_sha256=base_tasks_sha,
                    baseline_handoff_meta=base_owner,
                )
            else:
                turns = list(active_turns)
                synthetic_marker = not turns
                if not turns:
                    marker = repo.append_turn(sid, f"[native_commit] {slots.topic}", snapshot_text or slots.topic)
                    turns = [marker]
                prefix_snap = capture_prefix_snapshot(
                    repo,
                    sid,
                    archive_turns=turns,
                    dependency_turns=turns,
                    manager=manager,
                    scope=scope,
                )
                if args.get("expected_head_sha256") is not None or args.get("baseline_tasks") is not None or args.get("expected_tasks_sha256") is not None or "baseline_handoff_meta" in args:
                    base_tasks = (
                        tuple(capped_tasks(list(args["baseline_tasks"]), max_open=max(300, len(args["baseline_tasks"]) + 1)))
                        if args.get("baseline_tasks") is not None
                        else prefix_snap.baseline_tasks
                    )
                    base_tasks_sha = (
                        str(args["expected_tasks_sha256"])
                        if args.get("expected_tasks_sha256") is not None
                        else compute_tasks_digest(base_tasks)
                    )
                    raw_owner = args.get("baseline_handoff_meta")
                    base_owner = (
                        (BranchHandoffMeta(**raw_owner) if isinstance(raw_owner, dict) else None)
                        if "baseline_handoff_meta" in args
                        else prefix_snap.baseline_handoff_meta
                    )
                    prefix_snap = PrefixSnapshot(
                        session_id=prefix_snap.session_id,
                        archive_turns=prefix_snap.archive_turns,
                        dependency_turns=prefix_snap.dependency_turns,
                        archive_turn_ids=prefix_snap.archive_turn_ids,
                        dependency_turn_ids=prefix_snap.dependency_turn_ids,
                        archive_digest=prefix_snap.archive_digest,
                        dependency_digest=prefix_snap.dependency_digest,
                        target_turn_ids=prefix_snap.target_turn_ids,
                        baseline_history_epoch=prefix_snap.baseline_history_epoch,
                        baseline_correction_seq=int(args.get("baseline_correction_seq",prefix_snap.baseline_correction_seq)),
                        baseline_head_text=prefix_snap.baseline_head_text,
                        baseline_head_sha256=str(args["expected_head_sha256"]) if args.get("expected_head_sha256") is not None else prefix_snap.baseline_head_sha256,
                        baseline_tasks=base_tasks,
                        baseline_tasks_sha256=base_tasks_sha,
                        baseline_handoff_meta=base_owner,
                    )

        return _freeze_native(engine, manager, scope, ledger, slots, args, prefix_snap, source_harness,
                              synthetic_marker=synthetic_marker, allow_head_publish=allow_head_publish,
                              allow_replace_tasks=allow_replace_tasks, enforce_safe_prefix=enforce_safe_prefix)


def _freeze_native(engine, manager, scope, ledger, slots, args, prefix_snap, source_harness, *,
                   allow_head_publish, allow_replace_tasks, enforce_safe_prefix,
                   synthetic_marker=False, lease=None):
    from episodic_ctx.storage.prefix_commit import commit_folded_prefix

    repo = manager.repo
    sid = prefix_snap.session_id
    snapshot_text = "" if lease else str(args.get("state_snapshot") or "").strip()
    decision = GateDecision(
        should_fold=True,
        is_close=True,
        topic_shift=False,
        complexity="low",
        trigger_source="manual_cmd",
        reason="native_commit",
    )
    validate_turns = list(prefix_snap.archive_turns) or [t for t in repo.get_active_turns(sid) if t.turn_id in set(prefix_snap.archive_turn_ids)]
    report = IntegrityValidator().validate(slots, validate_turns, decision)
    token_est = estimate_tokens(json.dumps(slots.model_dump(), ensure_ascii=False))

    def _build_card(ep_id: str, current_archive: list[Any]) -> EpisodeCard:
        prose_est = sum(t.prose_token_estimate for t in current_archive)
        return EpisodeCard(
            episode_id=ep_id,
            session_id=sid,
            turn_range=(current_archive[0].turn_id, current_archive[-1].turn_id),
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

    trigger = "lease_fold" if lease else "manual_fold"
    if not lease and not synthetic_marker and source_harness == "antigravity" and validate_turns:
        state = repo.load_antigravity_hook_state(sid) or {}
        events = repo.list_audit_events(sid, event_type="native_nudge", limit=1)
        last = events[0]["payload"] if events else {}
        sess_now = repo.get_session(sid)
        cycle = [state.get("compact_epoch"), sess_now.episode_count if sess_now else 0]
        turn_ids_val = [t.turn_id for t in validate_turns]
        if (last.get("cycle") == cycle and last.get("turn_ids") == turn_ids_val
                and last.get("first_created") == validate_turns[0].created_at
                and last.get("last_created") == validate_turns[-1].created_at):
            trigger = last["trigger_kind"]

    def _post_archive(saved: EpisodeCard, current_archive: list[Any], head_published: bool) -> None:
        normal_count = sum(t.source_kind != "late_continuation" for t in current_archive)
        kind = "lease_fold" if lease else ("synthetic" if synthetic_marker else ("single_turn_milestone" if normal_count <= 1 else trigger))
        if not lease and normal_count >= 2 and engine and getattr(engine.config.orchestration, "rhythm_enabled", True):
            session_meta = repo.get_session(sid)
            engine.rhythm_estimator.record_natural_closure(
                task_type=(session_meta.profile if session_meta and session_meta.profile else "engineering"),
                project_id=scope.project_id,
                session_id=sid,
                turns_count=normal_count,
                prose_tokens=saved.prose_token_estimate,
                trigger_kind=trigger,
            )
        if not lease:
            repo.record_audit_event(
                sid,
                "native_commit",
                dict(
                    episode_id=saved.episode_id,
                    trigger_kind=kind,
                    synthetic=synthetic_marker,
                    archived_turn_ids=[t.turn_id for t in current_archive],
                    head_published=head_published,
                ),
            )

    pending_raw = None if lease else args.get("pending_tasks")
    replace = bool(args.get("replace_tasks"))
    proposed_tasks = list(pending_raw) if (pending_raw is not None and (pending_raw or replace)) else None

    result = commit_folded_prefix(
        repo=repo,
        ledger=ledger,
        snapshot=prefix_snap, corrections=args.get("corrections"), integrity_issues=report.issues,
        correction_kind="enhanced_fold" if lease else "native_commit",
        card_builder=_build_card,
        manager=manager,
        scope=scope,
        allow_head_publish=allow_head_publish,
        allow_replace_tasks=allow_replace_tasks,
        replace_tasks=replace,
        allow_model_pruning=False,
        proposed_head_text=snapshot_text or slots.topic,
        proposed_tasks=proposed_tasks,
        post_archive_hook=_post_archive,
        enforce_safe_prefix=enforce_safe_prefix,
        harness=source_harness,
        active_lease_id=lease,
    )

    out: dict[str, Any] = {
        "status": result.status, "reason":result.reason,
        "card": result.card,
        "head_published": result.head_published,
        "has_newer_unarchived_turns": result.has_newer_unarchived_turns,
        "head_synced_up_to_episode": result.head_synced_up_to_episode,
        "integrity_passed": report.passed,
        "integrity_issues": report.issues,
        "head_text": result.head_text,
        "tasks": result.tasks,
    }
    if result.reason:
        out["reason"] = result.reason
    return out


async def commit_native_card(
    args: dict[str, Any],
    *,
    daemon_url: str | None = None,
    memcard_home: str | None = None,
) -> dict[str, Any]:
    """Route `memcard_commit_card` through live Daemon or direct local `ScopeManager` fallback."""
    from fastapi.encoders import jsonable_encoder
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.daemon.lifecycle import MCP_BUILD_HEADER, PROCESS_BUILD_ID, companion_config, read_daemon_state
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.storage.prefix_commit import PrefixSnapshot
    from episodic_ctx.storage.scope import ScopeManager, resolve_task_track

    home = Path(memcard_home) if memcard_home else get_memcard_home()
    state = read_daemon_state(memcard_home=home)
    url = daemon_url or (state.base_url if state else None)
    payload = {k: v for k, v in args.items() if k not in ("daemon_url", "memcard_home")}
    snap = payload.pop("prefix_snapshot", None)
    if isinstance(snap, PrefixSnapshot):
        for k, v in snap.to_payload().items():
            payload.setdefault(k, v)
    payload["task_track"] = resolve_task_track()
    raw_cwd = payload.get("cwd")
    if raw_cwd:
        payload["cwd"] = str(Path(raw_cwd).resolve())
    else:
        from episodic_ctx.storage.scope import is_non_project_dir
        proc_cwd = Path(".").resolve()
        if not is_non_project_dir(proc_cwd, memcard_home=home):
            payload["cwd"] = str(proc_cwd)
    if url:
        headers = {MCP_BUILD_HEADER: PROCESS_BUILD_ID}
        if state and state.base_url == url:
            headers["X-MemCard-Token"] = state.token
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
    app_harness: str | None = None,
) -> dict[str, Any]:
    """Safely route an app-only `/api/v1/*` request to the live Daemon or in-process ASGI fallback."""
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.daemon.lifecycle import MCP_BUILD_HEADER, PROCESS_BUILD_ID, read_daemon_state, companion_config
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
    headers = {"X-MemCard-Task-Track": resolve_task_track(), MCP_BUILD_HEADER: PROCESS_BUILD_ID}
    if app_harness:
        headers["X-MemCard-Harness"] = app_harness
    if url:
        dest = urlsplit(url)
        if dest.scheme!="http" or dest.hostname not in ("127.0.0.1","localhost","::1") or dest.username:
            raise ValueError("Expected local daemon")
        if state and state.base_url == url:
            headers["X-MemCard-Token"] = state.token
        try:
            from episodic_ctx.daemon.lifecycle import fold_request_timeout
            folding = route.rstrip("/").endswith(("/refold", "/distill-global", "/tools/memcard_fold", "/tools/memcard_refold"))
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
            response = await client.request(method, path, headers=headers, **args)
            return tool_response_json(response)

    engine = EpisodicEngine(companion_config(home))
    try:
        manager = ScopeManager(engine.repo,memcard_home=home)
        app = create_app(engine=engine,scope_manager=manager)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://127.0.0.1",
                                     trust_env=False) as client:
            response = await client.request(method,path,headers=headers,**args)
            return tool_response_json(response)
    finally:
        await engine.aclose()


async def _resolve_mcp_root_paths(ctx: Any) -> list[Path]:
    """Query standard MCP `roots/list` (if client supports it) to detect the host's open workspace folder(s)."""
    if ctx is None:
        return []
    try:
        sess = ctx.session
    except (ValueError, AttributeError, RuntimeError):
        return []
    if sess is None or not hasattr(sess, "list_roots"):
        return []
    try:
        result = await asyncio.wait_for(sess.list_roots(), timeout=0.5)
    except Exception:
        return []
    roots: list[Path] = []
    for item in getattr(result, "roots", None) or ():
        uri = str(getattr(item, "uri", "") or "")
        if not uri.lower().startswith("file://"):
            continue
        parsed = urlsplit(uri)
        raw_path = unquote(parsed.path or "")
        if os.name == "nt" and len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
            raw_path = raw_path[1:]
        if raw_path:
            try:
                roots.append(Path(raw_path).resolve())
            except OSError:
                pass
    return roots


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
        result = await dispatch_app_api(method,path,body,daemon_url=daemon_url,memcard_home=memcard_home,
                                        app_harness=default_harness)
        # Keep empty-ledger App contract `{"projects": []}` while exposing real latest_active for default selection.
        if method == "GET" and path.partition("?")[0] == "/api/v1/projects" and result.get("latest_active") is None:
            result.pop("latest_active", None)
        return result

    @server.tool(name="memcard_panel", title="MemCard", meta=PANEL_TOOL_META)
    async def panel(cwd: str | None = None, branch: str | None = None, ctx: Context | None = None) -> CallToolResult:
        proj_payload = await dispatch_app_api("GET", "/api/v1/projects", daemon_url=daemon_url, memcard_home=memcard_home)
        projects = proj_payload["projects"]
        latest_active = proj_payload.get("latest_active")
        data = dict(projects=projects, active_project_id=None, active_branch=None, overview=None)
        if projects:
            from episodic_ctx.config import get_memcard_home
            from episodic_ctx.storage.scope import is_non_project_dir, resolve_task_track
            from episodic_ctx.harnesses.git_context import detect_git_context

            home_dir = Path(memcard_home) if memcard_home else get_memcard_home()
            track = resolve_task_track()
            latest_proj = (
                next((p for p in projects if p["project_id"] == latest_active.get("project_id")), None)
                if isinstance(latest_active, dict)
                else None
            )

            async def _match_path(candidate: Path):
                git_ctx = await asyncio.to_thread(detect_git_context, candidate) if track else None
                root = Path(os.path.normcase(str((Path(git_ctx.canonical_root) if git_ctx else candidate).resolve())))
                matched = [
                    p for p in projects
                    if root.is_relative_to(Path(os.path.normcase(str(Path(p["canonical_root"]).resolve()))))
                ]
                return matched, git_ctx

            matches: list[dict[str, Any]] = []
            git = None
            project = None

            if cwd is not None:
                matches, git = await _match_path(Path(cwd).resolve())
                if track and not matches:
                    data["projects"] = []
                    return CallToolResult(content=[TextContent(type="text", text="MemCard · 0 projects")],
                                          structuredContent=data)
                project = max(matches, key=lambda p: len(p["canonical_root"]), default=latest_proj or projects[0])
            else:
                # Sidebar launch (`cwd=None`): prefer host MCP Roots -> Daemon latest_active -> process cwd (if valid).
                root_matches: list[tuple[dict[str, Any], Any]] = []
                for root_path in await _resolve_mcp_root_paths(ctx):
                    if is_non_project_dir(root_path, memcard_home=home_dir):
                        continue
                    matched, git_ctx = await _match_path(root_path)
                    if matched:
                        best = max(matched, key=lambda p: len(p["canonical_root"]))
                        root_matches.append((best, git_ctx))
                if root_matches:
                    preferred = next(
                        ((p, g) for p, g in root_matches if latest_proj and p["project_id"] == latest_proj["project_id"]),
                        root_matches[0],
                    )
                    project, git = preferred
                elif latest_proj is not None:
                    project = latest_proj
                else:
                    proc_cwd = Path(".").resolve()
                    if not is_non_project_dir(proc_cwd, memcard_home=home_dir):
                        matches, git = await _match_path(proc_cwd)
                    if track and not matches:
                        data["projects"] = []
                        return CallToolResult(content=[TextContent(type="text", text="MemCard · 0 projects")],
                                              structuredContent=data)
                    project = max(matches, key=lambda p: len(p["canonical_root"]), default=projects[0])

            pid = project["project_id"]
            if git:
                if not branch or branch == git.git_branch:
                    branch = git.git_branch + "@" + track
                if branch not in project["branches"]:
                    data["projects"] = []
                    return CallToolResult(content=[TextContent(type="text",text="MemCard · 0 projects")],
                                          structuredContent=data)
            latest_branch = (
                latest_active.get("git_branch")
                if isinstance(latest_active, dict) and latest_active.get("project_id") == pid
                else None
            )
            active = (
                branch if branch in project["branches"]
                else latest_branch if latest_branch in project["branches"]
                else project["branches"][0]
            )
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
        topic: str = "",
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
        scope: Literal["project", "global"] = "project",
        category: Literal["all", "engineering", "creative", "general", "work", "chat"] | None = None,
        expected_revision: int | None = None,
        expected_instance_id: str | None = None,
        corrections: list[dict] | None = None,
        card_id: str | None = None,
        delete: bool = False,
        lease: str | None = None,
    ) -> dict[str, Any]:
        return await commit_native_card(
            dict(
                topic=topic,
                confirmed=confirmed if (scope == "global" and card_id) else (confirmed or []),
                constraints=constraints if (scope == "global" and card_id) else (constraints or []),
                rejected=rejected if (scope == "global" and card_id) else (rejected or []),
                open_questions=open_questions if (scope == "global" and card_id) else (open_questions or []),
                entities=entities if (scope == "global" and card_id) else (entities or []),
                state_snapshot=state_snapshot,
                pending_tasks=pending_tasks,
                replace_tasks=replace_tasks,
                cwd=cwd,
                session_id=session_id,
                source_harness=default_harness,
                scope=scope,
                corrections=corrections, category=category, expected_revision=expected_revision, expected_instance_id=expected_instance_id,
                card_id=card_id,
                delete=delete,
                lease=lease,
            ),
            daemon_url=daemon_url,
            memcard_home=memcard_home,
        )
