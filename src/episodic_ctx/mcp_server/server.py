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

from episodic_ctx.storage.sqlite_repo import clean_preview, resolve_project_display_names

from typing import Any, Literal
import asyncio
import hashlib
import httpx
import json
import re
import uuid
import time
import os
from pathlib import Path

from episodic_ctx.models import PendingTask, GateDecision, HarnessKind
from episodic_ctx.storage.file_ledger import DEFAULT_MAX_OPEN_TASKS
from episodic_ctx.builder.recall import recall_cold_cards
from episodic_ctx.harnesses.base import infer_model_context_window, resolve_context_window
from episodic_ctx.harnesses.git_context import get_git_dirty_files
from episodic_ctx.storage import rollover, corrections
from episodic_ctx.storage.scope import is_non_project_dir, text_sha256, resolve_task_track
from episodic_ctx.storage.global_canon import describe_global_canon, normalize_global_scope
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

    class MemCardServer(FastMCP):
        async def call_tool(self, name, arguments):
            # FastMCP otherwise silently drops unknown arguments before invoking a tool.
            if _is_mutating_mcp_tool(name, arguments):
                rollover.reject_write_credentials(arguments, allow_lease=name == "memcard_commit_card")
            elif name != "memcard_unfold" and "lease" in arguments:
                raise ValueError("Fold lease is not valid for this tool")
            return await super().call_tool(name, arguments)

    try:
        server = MemCardServer("memcard", log_level="WARNING")
    except TypeError as exc:
        if "log_level" not in str(exc):
            raise
        server = MemCardServer("memcard")

    @server.tool()
    async def memcard_status(cwd: str | None = None, session_id: str | None = None,
                             since: str | None = None) -> dict:
        """Pass your own MemCard session_id and the previous cross_host_delta.cursor for unread updates."""
        return await call_tool("memcard_status",locals(),daemon_url=daemon_url,memcard_home=memcard_home,client_host=default_harness if enable_mcp_app else None)

    @server.tool()
    async def memcard_list_cards(
        cwd: str | None = None,
        branch: str | None = None,
        limit: int = 20,
        scope: Literal["project", "global"] = "project",
        category: Literal["all", "engineering", "creative", "general", "work", "chat"] | None = None,
    ) -> dict:
        return await call_tool("memcard_list_cards",locals(),daemon_url=daemon_url,memcard_home=memcard_home,client_host=default_harness if enable_mcp_app else None)

    @server.tool()
    async def memcard_recall(
        query: str,
        cwd: str | None = None,
        include_git_diff: bool = True,
        limit: int = 3,
        branch: str | None = None,
        include_global: bool = True,
        session_id: str | None = None,
    ) -> dict:
        return await call_tool("memcard_recall",locals(),daemon_url=daemon_url,memcard_home=memcard_home,client_host=default_harness if enable_mcp_app else None)

    @server.tool()
    async def memcard_unfold(episode_id: str, session_id: str | None = None, cwd: str | None = None,
                             harness: HarnessKind | None = None, recovery_token: str | None = None,
                             lease: str | None = None) -> dict:
        """Unfold an episode/blob, or read an active tail using a recovery_token or a fold lease."""
        return await call_tool("memcard_unfold",locals(),daemon_url=daemon_url,memcard_home=memcard_home,client_host=default_harness if enable_mcp_app else None)

    @server.tool()
    async def memcard_pin(
        action: Literal["show", "add", "remove"] = "show",
        rule: str | None = None,
        index: int | None = None,
        cwd: str | None = None,
        scope: Literal["project", "global"] = "project",
        category: Literal["all", "engineering", "creative", "general", "work", "chat"] | None = None,
    ) -> dict:
        return await call_tool("memcard_pin",locals(),daemon_url=daemon_url,memcard_home=memcard_home,client_host=default_harness if enable_mcp_app else None)

    @server.tool()
    async def memcard_tasks(
        action: Literal["list", "add", "done", "remove"] = "list",
        text: str | None = None,
        task_id: str | None = None,
        priority: Literal["P0", "P1", "P2"] = "P1",
        cwd: str | None = None,
        scope: Literal["project", "global"] = "project",
        category: Literal["all", "engineering", "creative", "general", "work", "chat"] = "all",
        remind: bool | None = None,
    ) -> dict:
        return await call_tool("memcard_tasks",locals(),daemon_url=daemon_url,memcard_home=memcard_home,client_host=default_harness if enable_mcp_app else None)

    @server.tool()
    async def memcard_fold(topic_hint: str | None = None, cwd: str | None = None,
                             session_id: str | None = None, harness: HarnessKind | None = None) -> dict:
        return await call_tool("memcard_fold",locals(),daemon_url=daemon_url,memcard_home=memcard_home,client_host=default_harness if enable_mcp_app else None)

    @server.tool()
    async def memcard_refold(episode_id: str, hint: str | None = None, session_id: str | None = None, cwd: str | None = None,
                             harness: HarnessKind | None = None) -> dict:
        return await call_tool("memcard_refold",locals(),daemon_url=daemon_url,memcard_home=memcard_home,client_host=default_harness if enable_mcp_app else None)

    if enable_mcp_app:
        from .app_bridge import register_mcp_app
        register_mcp_app(server, daemon_url=daemon_url, memcard_home=memcard_home,
                         default_harness=default_harness)
    return server


async def live_ui_url(home):
    from episodic_ctx.daemon.lifecycle import live_state
    state = await asyncio.to_thread(live_state, home)
    return f"{state.base_url}/ui" if state else None


_WHITEBOX_ACTIVITY_TYPES: tuple[str, ...] = (
    "silent_fold_gate",
    "silent_fold_skipped",
    "silent_fold_error",
    "consolidation",
    "native_nudge",
    "native_commit",
    "lease_committed",
    "lease_validation_rejected",
    "auto_relay_autofold",
    "sweeper_lease_issued",
    "cross_host_delta_injected",
    "canon_synced",
    "head_auto_synced",
    "head_manual_synced",
    "rollover_hint",
    "fold_failed",
)


def _summarize_activity_event(row: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact sanitized white-box activity summary (strictly structural metadata, never raw text)."""
    ev = str(row.get("event_type") or "")
    p = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    status = "ok"
    detail = ""
    if ev == "silent_fold_gate":
        if p.get("milestone_prefix"):
            detail = "milestone_prefix"
        elif p.get("should_fold"):
            detail = "fold"
        else:
            status = "skip"
            detail = "hold"
            if (p.get("hold_reason") == "below_min_turns"
                    and isinstance(p.get("safe_turn_count"), int) and isinstance(p.get("min_turns"), int)):
                detail = f"below_min_turns {p['safe_turn_count']}/{p['min_turns']}"
    elif ev == "silent_fold_skipped":
        status = "skip"
        detail = str(p.get("reason") or "skipped")
    elif ev in ("silent_fold_error", "fold_failed"):
        status = "error"
        detail = str(p.get("type") or p.get("error_type") or p.get("stage") or "error")
    elif ev in ("consolidation", "native_commit", "lease_committed"):
        ep = str(p.get("episode_id") or "")
        tier = str(p.get("tier") or "")
        extra = "milestone" if p.get("milestone_prefix") else (tier or str(p.get("trigger_kind") or ""))
        detail = " · ".join(x for x in (ep, extra) if x) or "committed"
    elif ev == "lease_validation_rejected":
        status = "warn"
        issues = p.get("issues") or []
        detail = ",".join(str(i) for i in issues[:3]) or "integrity_rejected"
    elif ev == "native_nudge":
        detail = str(p.get("trigger_kind") or p.get("mode") or "nudge")
    elif ev == "auto_relay_autofold":
        detail = f"{int(p.get('safe_turns') or 0)}t"
    elif ev == "sweeper_lease_issued":
        detail = "sweeper"
    elif ev == "cross_host_delta_injected":
        mode = str(p.get("mode") or "single")
        src = str(p.get("source_harness") or "")
        detail = f"{mode}:{src}" if src else mode
    elif ev == "canon_synced":
        detail = "canon"
    elif ev in ("head_auto_synced", "head_manual_synced"):
        ep = str(p.get("episode_id") or "")
        cnt = int(p.get("synced_count") or 0)
        detail = f"{ep} (+{cnt})" if ep and cnt > 1 else (ep or "head")
    elif ev == "rollover_hint":
        thr = int(p.get("threshold") or 120_000)
        detail = f"{thr // 1000}k"
    return dict(
        event_type=ev,
        session_id=str(row.get("session_id") or ""),
        source_harness=str(row.get("source_harness") or ""),
        created_at=str(row.get("created_at") or ""),
        status=status,
        detail=detail[:80],
    )


def observed_build(engine, project, host=None, build=None):
    """Remember the latest report per project and harness for 15 minutes."""
    from episodic_ctx.daemon.lifecycle import PROCESS_BUILD_ID

    now = time.monotonic()
    reports = getattr(engine, "_mcp_build_reports", {})
    for key, (_, seen) in list(reports.items()):
        if now - seen >= 900:
            reports.pop(key, None)
    if build:
        reports[project, host or "unknown"] = (build, now)
        engine._mcp_build_reports = reports
        return build
    # The browser should surface any outstanding mismatch, even if another host is current.
    entries = (entry for (pid, _), entry in reports.items() if pid == project)
    return max(entries, key=lambda r: (r[0] != PROCESS_BUILD_ID, r[1]), default=("", 0))[0]


def _current_meter(telemetry, sessions, host, session_id):
    """Resolve within the requested branch, never borrowing another host's meter."""
    all_rows = [r for r in telemetry if not host or r["source_harness"] == host]
    if session_id:
        explicit = next((r for r in all_rows if r["session_id"] == session_id), None)
        if explicit:
            return explicit
    rows = [r for r in all_rows if not r.get("transcript_deleted")]
    # Codex background shells emit both SessionStart and UserPromptSubmit.
    # A path or event alone cannot displace an observed session. Keep their
    # timestamps so a real window becomes eligible when its first data arrives.
    eligible = (r for r in rows if r["source_harness"] != "codex"
                or r["active_turns"] or r["folded_cards"] or r["host_context_tokens"])
    focused = max(eligible, key=lambda r: r["hook_focused_at"], default=None)
    if focused and focused["hook_focused_at"]:
        return focused
    # Pre-upgrade history has no foreground timestamps.
    visible = (r for r in sessions if (not host or r["source_harness"] == host) and not r.get("transcript_deleted"))
    return (max(visible, key=lambda r: (r["last_turn_at"] or r["last_activity_at"], bool(r["active_turns"]),
                                        r["updated_at"], r["session_id"]), default=None)
            or next((r for r in rows if r["host_context_tokens"]), None)
            or next((r for r in rows if r["host_model"] or r["host_context_window"]), None)
            or max((r for r in rows if r["hook_focused_at"]), key=lambda r: r["hook_focused_at"], default={}))


def overview(engine, m, s, *, include_cards=False, available=None, host=None, mcp_build_id=None,
             report_host=None, session_id=None):
    from episodic_ctx.daemon.lifecycle import PROCESS_BUILD_ID
    from episodic_ctx.modes import HOSTS
    host = host if host in HOSTS else None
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
        project_profile = m.repo.get_project_profile(s.project_id)
        global_info = describe_global_canon(m.load_global_canon(), active_profile=project_profile)
        global_tasks_all = m.global_hub.list_tasks()
        global_open_tasks = [t for t in global_tasks_all if t.status == "open"]
        global_reminders_active = [t for t in global_open_tasks if t.remind]
        global_cards_all = m.global_hub.list_cards()
        global_auto_active = m.global_hub.list_active_auto_events()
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
        meter = _current_meter(telemetry, sessions, host, session_id)
        active = meter if meter.get("active_turns") or meter.get("folded_cards") else {}
        current_host = host or meter.get("source_harness")
        current = meter.get("current_context_tokens", 0)
        model = meter.get("host_model", "")
        window, source = resolve_context_window(meter, cfg.context_window_tokens)
        context = dict(current_context_tokens=current,
                       context_usage_pct=round(min(999.9, 100.0 * current / max(1, window)), 1),
                       active_sessions=sessions, context_window_tokens=window,
                       context_window_source=source, host_model=model,
                       current_session_id=active.get("session_id"),
                       current_harness=current_host,
                       pending_session=bool(meter and not active and meter.get("hook_focused_at")),
                       current_active_turns=active.get("active_turns", 0),
                       current_active_prose_tokens=active.get("active_prose_tokens", 0),
                       current_active_io_tokens=active.get("active_io_tokens", 0),
                       total_main_tokens=sum(row["total_tokens"] for row in telemetry))
        for key in ("active_turns", "active_prose_tokens", "active_io_tokens"):
            context["total_" + key] = sum(row[key] for row in sessions)
        stale_cards = (
            rollover.unsynced_cards(
                cards,
                handoff.head_synced_session_id,
                handoff.head_synced_up_to_episode,
                head_updated_at=handoff.updated_at,
            )
            if handoff else cards
        )
        stale_head_preview = [
            dict(
                session_id=c.session_id,
                episode_id=c.episode_id,
                source_harness=c.source_harness,
                topic=c.topic,
                revision=c.revision,
                confirmed=list(c.confirmed[:2] or c.constraints[:2]),
                created_at=c.created_at,
            )
            for c in reversed(stale_cards[-3:])
        ]
        raw_activity = m.repo.list_branch_audit_events(
            s.project_id, s.git_branch, event_types=_WHITEBOX_ACTIVITY_TYPES, limit=3
        )
        recent_activity = [_summarize_activity_event(r) for r in raw_activity]
        eff_mcp_build = observed_build(engine, s.project_id, report_host or host, mcp_build_id)
        mcp_drift = bool(eff_mcp_build and eff_mcp_build != PROCESS_BUILD_ID)
        from episodic_ctx.storage.prefix_commit import compute_tasks_digest
        data = dict(tasks_sha256=compute_tasks_digest(tasks),ui_url=getattr(engine, "ui_url", None), daemon_build_id=PROCESS_BUILD_ID,
                    daemon_pid=os.getpid(), mcp_build_id=eff_mcp_build, mcp_build_drift=mcp_drift,
                    head_cards_version=rollover.head_cards_version(cards, handoff),
                    stale_head_summary=rollover.synthesize_head_from_cards(
                        stale_cards, max_chars=cfg.state_snapshot_max_chars),
                    stale_head_count=len(stale_cards), stale_head_cards=stale_head_preview, recent_activity=recent_activity,
                    project_id=s.project_id, display_name=name, project_profile=project_profile,
                    canonical_root=str(s.canonical_root),
                    git_branch=s.git_branch, branch_dir=s.branch_dir_name,
                    pinned_canon=pinned, pinned_sha256=text_sha256(pinned), head_sha256=text_sha256(head),
                    global_canon=global_info["text"], global_canon_sha256=global_info["sha256"],
                    global_canon_effective=global_info["effective_text"],
                    global_canon_meta={
                        k: global_info[k]
                        for k in ("char_count", "max_chars", "max_inject_tokens", "effective_profile",
                                  "effective_scope", "effective_tokens", "profile_tokens", "over_limit")
                    },
                    global_hub=dict(
                        open_tasks_count=len(global_open_tasks),
                        active_reminders_count=len(global_reminders_active),
                        cards_count=len(global_cards_all),
                        auto_events_count=len(global_auto_active),
                    ),
                    head_text=head, tasks=tasks, handoff=handoff, branch_context=context,
                    in_flight_folds=busy, card_language=cfg.card_language, backend_info=info,
                    native_commit_count=sum(c.consolidator_model.endswith("-native") for c in cards),
                    proposals=PinProposalDetector(m.repo).list_pending(s.project_id),
                    quota=m.repo.get_quota_summary(project_id=s.project_id), budget_tier=cfg.budget_tier,
                    rhythm=[engine.rhythm_estimator.get_baseline(k) for k in ("engineering","general","creative")])
    project_profile = data["project_profile"]
    rhythm = next((r for r in data["rhythm"] if r.task_type == project_profile), data["rhythm"][0])
    turns = context["current_active_turns"]
    prose = context["current_active_prose_tokens"]
    folded = active.get("folded_cards", 0)
    from episodic_ctx.rhythm.estimator import fold_pressure
    context["rhythm_fold_recommended"] = turns >= 2 and bool(
        fold_pressure(turns, prose, current, folded, rhythm))
    active_host = active.get("source_harness") or meter.get("source_harness") or ""
    usage_pct = context["context_usage_pct"]
    rollover_rec = bool(
        active_host in ("codex", "claude_code")
        and (current >= 120_000 or (usage_pct >= 65.0 and (source != "config" or usage_pct <= 100.0)))
    )
    context["rollover_recommended"] = rollover_rec
    context["rollover_recommended_harness"] = active_host if rollover_rec else ""
    data["rollover_tickets"] = rollover.tickets(m.repo, s)
    data["rollover_deliveries"] = rollover.recent_deliveries(m.repo, s)
    ticket_state = [(t["ticket_id"], t["status"], t["target_sid"]) for t in data["rollover_tickets"]]
    from episodic_ctx.modes import mode_state
    data["mode_state"] = mode_state(engine, s.project_id, current_host, available)
    if current_host in HOSTS:
        from episodic_ctx.daemon.routes_hooks import bind_engine_harness
        scoped = bind_engine_harness(engine, current_host).backend
        info.update(scoped_harness=current_host, active_backend=getattr(scoped, "name", "unknown"))
        if hasattr(scoped, "tier_summary"):
            info.update(scoped.tier_summary())
        elif scoped is not backend:
            for tier in ("primary", "lightweight"):
                info[tier + "_model"] = info[tier + "_effort"] = "unknown"
    view = corrections.state(m,s,session_id)
    data.update({k:v for k,v in view.items() if k.endswith("_count") or k in ("canon_sync_proposals","correction_seq")})
    version = (view["correction_seq"],view["pending_inputs_count"],meter.get("session_id"), context["pending_session"], data["mode_state"], ticket_state, data["rollover_deliveries"], window, source, model, project_profile, data["pinned_sha256"], data["global_canon_sha256"],
               data["global_hub"]["active_reminders_count"], data["global_hub"]["cards_count"],
               data["global_hub"]["auto_events_count"], data["head_sha256"],
               data["mcp_build_id"], data["mcp_build_drift"], data["head_cards_version"], data["stale_head_count"], rollover_rec,
               [(a["event_type"], a["created_at"], a["detail"]) for a in data["recent_activity"]],
               [(t.id, t.status, t.priority, t.text) for t in tasks],
               [(c.session_id, c.episode_id, c.revision) for c in cards],
               current, turns, context["total_active_turns"], context["total_main_tokens"],
               sum(bool(r.get("transcript_deleted")) for r in telemetry), busy, data["card_language"])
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


def build_cross_host_delta(m, s, *, minutes: int = 30, session_id=None, since=None) -> dict[str, Any]:
    """Structured cross-host progress payload for existing Codex/Claude windows via `memcard_status`."""
    from datetime import datetime, timedelta, timezone

    with m.repo.fold_transaction():
        now = datetime.now(timezone.utc)
        cutoff = (now - timedelta(minutes=minutes)).isoformat()
        if since:
            if not isinstance(since, str) or datetime.fromisoformat(since).tzinfo is None:
                raise ValueError("Expected a timezone-aware delta cursor")
            cutoff = max(cutoff, datetime.fromisoformat(since).astimezone(timezone.utc).isoformat())
        decisions = corrections.state(m,s,session_id)
        reserved = {t["mother_sid"] for t in rollover.tickets(m.repo, s)}
        head, tasks = m.load_branch_state(s)
        cards = m.list_project_cards(s, branch=s.git_branch)
        sessions = m.repo.branch_session_stats(s.project_id, s.git_branch, include_empty=False)
        cards_by_sid: dict[str, list[Any]] = {}
        for c in cards:
            if (c.updated_at or c.created_at) > cutoff:
                cards_by_sid.setdefault(c.session_id, []).append(c)

        ordered = sorted(
            sessions,
            key=lambda r: (r.get("last_activity_at") or "", r.get("updated_at") or "", r["session_id"]),
            reverse=True,
        )
        entries: list[dict[str, Any]] = []
        for row in ordered:
            sid = row["session_id"]
            if sid == session_id or sid in reserved or (sid not in cards_by_sid and (row.get("last_activity_at") or "") <= cutoff):
                continue
            sess_cards = cards_by_sid.get(sid, [])[-2:]
            active_turns = [] if row.get("transcript_deleted") else m.repo.get_active_turns(sid)
            updated = rollover.tail_updates(m.repo, sid, cutoff) if active_turns else set()
            recent_tail = [t for t in active_turns if t.turn_id in updated]
            tail_preview = [
                dict(
                    turn_id=t.turn_id,
                    user_preview=clean_preview(t.user_content, 160),
                    assistant_preview=clean_preview(t.assistant_content, 180),
                    created_at=t.created_at,
                )
                for t in recent_tail[-2:]
            ]
            rtok = None
            if recent_tail:
                epoch = m.repo.history_epoch(sid)
                rtok = rollover.reusable_read_token(
                    m.repo, s, sid, "", active_turns[-1].turn_id, epoch, first=active_turns[0].turn_id)
            if not sess_cards and not tail_preview:
                continue
            entries.append(
                dict(
                    session_id=sid,
                    source_harness=row["source_harness"],
                    display_label=row["display_label"],
                    last_activity_at=row.get("last_activity_at") or "",
                    recent_cards=[
                        dict(
                            episode_id=c.episode_id,
                            topic=c.topic,
                            confirmed=c.confirmed[:3],
                            constraints=c.constraints[:3],
                            rejected=c.rejected[:3],
                            created_at=c.created_at, updated_at=c.updated_at, revision=c.revision,
                        )
                        for c in sess_cards
                    ],
                    active_tail_preview=tail_preview,
                    recovery_token=rtok,
                )
            )
    return dict(
        cursor=now.isoformat(),
        correction_seq=decisions["correction_seq"], active_corrections=decisions["active"],
        has_updates=bool(entries) or any(r["updated_at"]>cutoff for r in decisions["history"]),
        head_text=head,
        open_tasks_count=sum(1 for t in tasks if t.status == "open"),
        source_sessions=entries,
    )


async def dispatch(engine,m,name,args, *, selected_scope=None, mcp_build_id=None, client_host=None):
    if name not in MCP_TOOL_NAMES:
        raise ValueError("Unknown tool")
    recovery = name == "memcard_unfold" and args.get("episode_id") == "active"
    if _is_mutating_mcp_tool(name, args):
        rollover.reject_write_credentials(args, allow_lease=name == "memcard_commit_card")
    elif args.get("lease") is not None and (not recovery or args.get("recovery_token") is not None):
        raise ValueError("Fold lease requires active and excludes recovery_token")
    elif args.get("recovery_token") is not None and not recovery:
        raise ValueError("recovery_token only supports active recovery")
    raw_cwd = args.get("cwd")
    if selected_scope is not None:
        cwd = raw_cwd or selected_scope.canonical_root
        s = selected_scope
    else:
        cwd = raw_cwd or str(Path.cwd())
        if not raw_cwd and is_non_project_dir(cwd, memcard_home=m.memcard_home):
            latest = m.repo.latest_active_workspace(task_track=args.get("task_track"))
            if latest:
                cwd = latest["canonical_root"]
            else:
                raise ValueError("Specify cwd for your project workspace (current directory is a MemCard internal/plugin folder)")
        resolve = m.resolve_scope if recovery else m.init_project
        s = await asyncio.to_thread(resolve, cwd, task_track=args.get("task_track"))
    if mcp_build_id and name != "memcard_status":
        observed_build(engine, s.project_id, client_host, mcp_build_id)
    if recovery:
        if args.get("lease") is not None:
            from episodic_ctx.storage.fold_lease import claim_lease
            from episodic_ctx.models import Turn
            result = claim_lease(m.repo, s, args["lease"], session_id=args.get("session_id"),
                               ledger=m.get_session_ledger(s))
            evidence = corrections.context(m,s,[Turn(session_id=result["session_id"],turn_id=t["turn_id"],
                user_content=t["user_content"],assistant_content=t["assistant_content"]) for t in result["turns"]])
            if evidence:
                result["existing_active_claims"] = evidence
        else:
            result = rollover.recover(m.repo, s, args.get("recovery_token"), args.get("session_id"))
        sid = result["session_id"]
        notes = corrections.annotations(corrections.state(m,s,sid),sid,result["turns"])
        if notes:
            result["correction_annotations"] = notes
        return result
    action = args.get("action")
    if name=="memcard_status":
        from episodic_ctx.modes import capabilities
        result = overview(
            engine, m, s,
            available=await capabilities(engine, s.project_id),
            mcp_build_id=mcp_build_id, report_host=client_host,
            host=client_host, session_id=args.get("session_id"),
        )
        result["cross_host_delta"] = build_cross_host_delta(
            m, s, session_id=args.get("session_id"), since=args.get("since"))
        if result.get("mcp_build_drift"):
            result["mcp_build_warning"] = (
                f"MCP server build ({result['mcp_build_id']}) differs from Daemon "
                f"({result['daemon_build_id']}); reload the host plugin/window."
            )
        if not result["ui_url"]:
            result["ui_url"] = await live_ui_url(m.memcard_home)
        return result
    if name=="memcard_pin":
        if args.get("scope") == "global":
            cat = args.get("category")
            if action == "add" and args.get("rule"):
                target_cat = normalize_global_scope(cat, default="all")
                text = m.add_global_rule(args["rule"], category=target_cat)
                return {"scope": "global", "category": target_cat, "text": text}
            if action == "remove":
                text, removed = m.remove_global_rule(rule=args.get("rule"), index=args.get("index"), category=cat)
                return {"scope": "global", "text": text, "removed": removed}
            return {
                "scope": "global",
                **describe_global_canon(m.load_global_canon(), active_profile=m.repo.get_project_profile(s.project_id)),
            }
        text = m.load_project_pinned_canon(s)
        if action=="add" and args.get("rule"):
            text = m.add_pinned_rule(s,args["rule"])
        elif action=="remove":
            text = m.remove_pinned_rule(s, index=args.get("index"), rule=args.get("rule"))
        return {"text":text}
    if name=="memcard_tasks":
        if args.get("scope") == "global":
            cat = args.get("category") or "all"
            if action == "add":
                item, tasks_list = m.global_hub.add_task(
                    str(args.get("text") or ""),
                    priority=args.get("priority", "P1"),
                    scope=cat,
                    remind=args.get("remind"),
                    source="ai",
                )
                return {"scope": "global", "task": item, "tasks": tasks_list}
            if action == "done":
                tasks_list = m.global_hub.update_task(
                    args.get("task_id"), match_text=args.get("text"), status="done"
                )
                return {"scope": "global", "tasks": tasks_list}
            if action == "remove":
                removed, tasks_list = m.global_hub.remove_task(args.get("task_id"), match_text=args.get("text"))
                return {"scope": "global", "removed": removed, "tasks": tasks_list}
            return {
                "scope": "global",
                "tasks": m.global_hub.list_tasks(scope=cat if cat != "all" else None),
            }
        return {"tasks":change_tasks(m,s,args)}
    if name in ("memcard_recall","memcard_list_cards"):
        if name == "memcard_list_cards" and args.get("scope") == "global":
            return {
                "scope": "global",
                "cards": m.global_hub.list_cards(
                    scope=args.get("category"), limit=max(1, args.get("limit", 20))
                ),
            }
        branch = args.get("branch")
        if s.task_track:
            if branch and branch not in (s.git_branch, s.git_branch.rsplit("@", 1)[0]):
                return {"cards": []}
            branch = s.git_branch
        cards = m.list_project_cards(s, branch=branch)
        if name=="memcard_recall":
            files = await asyncio.to_thread(get_git_dirty_files, cwd) if args.get("include_git_diff",True) else []
            from episodic_ctx.builder.recall import corrected_recall
            if branch and branch != s.git_branch:
                if not cards:
                    return {"cards":[]}
                from dataclasses import replace
                from episodic_ctx.storage.scope import compute_branch_dir_name
                s = replace(s,git_branch=branch,branch_dir_name=compute_branch_dir_name(branch))
            result = corrected_recall(m,s,args["query"],cards,limit=args.get("limit",3),files=files,sid=args.get("session_id"))
            if args.get("include_global", True):
                g_cards = m.global_hub.recall_cards(
                    args["query"],
                    profile=m.repo.get_project_profile(s.project_id),
                    limit=args.get("limit", 3),
                )
                if g_cards:
                    result["global_cards"] = g_cards
            return result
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
            notes = corrections.annotations(corrections.state(m,s,sid),sid,turns)
            if notes:
                result["correction_annotations"] = notes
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


async def call_tool(name,args,*,daemon_url=None,memcard_home=None,client_host=None):
    from fastapi.encoders import jsonable_encoder
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.daemon.lifecycle import (
        MCP_BUILD_HEADER, PROCESS_BUILD_ID, read_daemon_state, companion_config, fold_request_timeout,
    )
    home = Path(memcard_home) if memcard_home else get_memcard_home()
    state = read_daemon_state(memcard_home=home)
    url = daemon_url or (state.base_url if state else None)
    args = {k:v for k,v in args.items() if k not in ("daemon_url","memcard_home","default_harness","enable_mcp_app")}
    args["task_track"] = resolve_task_track()
    raw_cwd = args.get("cwd")
    if raw_cwd:
        args["cwd"] = str(Path(raw_cwd).resolve())
    else:
        proc_cwd = Path(".").resolve()
        if not is_non_project_dir(proc_cwd, memcard_home=home):
            args["cwd"] = str(proc_cwd)
        else:
            args["cwd"] = None
    if url:
        headers = {MCP_BUILD_HEADER: PROCESS_BUILD_ID}
        if client_host:
            headers["X-MemCard-Harness"] = client_host
        else:
            # Standard installations have no --harness. Never label them all Antigravity.
            headers["X-MemCard-Mcp-Pid"] = str(os.getpid())
        if state and state.base_url == url:
            headers["X-MemCard-Token"] = state.token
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
                    result["mcp_build_id"] = PROCESS_BUILD_ID
                    drift = bool(result.get("daemon_build_id") and result["daemon_build_id"] != PROCESS_BUILD_ID)
                    result["mcp_build_drift"] = drift
                    if drift:
                        result["mcp_build_warning"] = (
                            f"MCP server build ({PROCESS_BUILD_ID}) differs from Daemon "
                            f"({result['daemon_build_id']}); reload the host plugin/window."
                        )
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
        return jsonable_encoder(await dispatch(engine,manager,name,args,mcp_build_id=PROCESS_BUILD_ID, client_host=client_host))
    finally:
        await engine.aclose()
