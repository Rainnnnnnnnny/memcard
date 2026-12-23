"""White-Box Single-File `/ui` and `/api/v1/*` REST API router."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from episodic_ctx.builder.handoff_renderer import render_handoff_context
from episodic_ctx.builder.recall import recall_cold_cards
from episodic_ctx.consolidator.consolidator import ConsolidationSchemaError
from episodic_ctx.daemon.routes_hooks import bind_engine_harness, scoped_engine
from episodic_ctx.llm.client import UpstreamLLMError
from episodic_ctx.harnesses.git_context import get_git_dirty_files
from episodic_ctx.models import EpisodeCard, PendingTask, TaskType
from episodic_ctx.onboarding.bootstrap import HistoryChanged, discover_project_transcripts, apply_bootstrap
from episodic_ctx.storage.file_ledger import (
    DEFAULT_MAX_OPEN_TASKS, CardReloadError, ConcurrencyConflictError, FileLedger, parse_structured_snapshot, sync_snapshot,
)
from episodic_ctx.storage.pin_proposals import PinProposalDetector
from episodic_ctx.storage.scope import ProjectScope, compute_branch_dir_name, resolve_task_track, text_sha256
from episodic_ctx.storage.sqlite_repo import clean_preview, resolve_project_display_names



class DiagnosticsFixRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actions: list[str] | None = None
    dry_run: StrictBool = False
    project_id: str | None = None
    branch: str | None = None


class BootstrapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fingerprints: dict[str, str] | None = None
    preview_imported: dict[str, StrictBool] | None = None
    transcript_paths: list[str] = Field(min_length=1, max_length=20)
    calibrate_rhythm: StrictBool = True
    import_latest_active: StrictBool = True
    fold_cards: StrictBool = False
    max_fold_sessions: int = Field(default=1, ge=1, le=3)
    branch: str | None = None


UI_PANEL_PATH = Path(__file__).resolve().parent.parent / "ui" / "panel.html"


class OfflineDiagnosticIndex:
    """Resolve App scopes without booting the engine, initializing or migrating a ledger."""
    def __init__(self, home):
        self.home = home

    @contextmanager
    def _connect(self):
        path = self.home / "index.db"
        if not path.is_file():
            raise HTTPException(404)
        uri = path.resolve().as_uri() + "?mode=ro"
        if not (self.home / "index.db-wal").exists():
            uri += "&immutable=1"
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=.5)) as db:
                db.row_factory = sqlite3.Row
                yield db
        except sqlite3.Error:
            raise HTTPException(404, "Project scope unavailable") from None

    def tracked_branches(self, project_id):
        with self._connect() as db:
            return [row[0] for row in db.execute(
                "SELECT git_branch FROM task_tracks WHERE project_id=? ORDER BY git_branch", (project_id,))]


def create_ui_router(
    *,
    engine: Any,
    scope_manager: Any,
    local_token: str | None = None,
    diagnostics_only: bool = False,
) -> APIRouter:
    """Create `/ui` and `/api/v1/*` routes for the zero-build white-box panel.

    Behavior:
    - `GET /ui`: inject same-origin runtime token into `panel.html` (`__MEMCARD_TOKEN__`).
    - Enforce `X-MemCard-Token` on all mutating `/api/v1/*` routes when `local_token` is set.
    - Implement:
      * `GET /api/v1/projects`
      * `GET /api/v1/projects/{project_id}/overview?branch=...`
      * `PUT /api/v1/projects/{project_id}/pinned`
      * `PUT /api/v1/projects/{project_id}/branches/{branch_dir}/snapshot`
      * `POST/PUT/DELETE /api/v1/projects/{project_id}/branches/{branch_dir}/tasks`
      * `PUT /api/v1/projects/{project_id}/cards/{session_id}/{episode_id}` (atomic JSON+MD edit + user_verified=True)
      * `GET /api/v1/projects/{project_id}/cards/{session_id}/{episode_id}/archive`
      * `POST /api/v1/projects/{project_id}/cards/{session_id}/{episode_id}/refold`
      * `POST /api/v1/projects/{project_id}/proposals/{proposal_id}/accept|dismiss`
      * `POST /api/v1/rhythm/{task_type}/lock|unlock|reset`
      * `GET /api/v1/projects/{project_id}/recall?q=...`
    """
    router = APIRouter(tags=["memcard-ui"])

    @router.get("/ui", response_class=HTMLResponse)
    async def get_ui() -> HTMLResponse:
        html = UI_PANEL_PATH.read_text(encoding="utf-8")
        from episodic_ctx.daemon.lifecycle import compute_code_build_id
        html = html.replace("__MEMCARD_DISK_BUILD_ID__", compute_code_build_id())
        rendered = html.replace("__MEMCARD_TOKEN__", local_token or "")
        return HTMLResponse(content=rendered,headers={"Cache-Control":"no-store","X-Frame-Options":"DENY"})

    from episodic_ctx.mcp_server.server import overview,change_tasks,dispatch,live_ui_url
    m = scope_manager
    pins = PinProposalDetector(m.repo)

    # Browser /ui is an explicit project-wide inspector. App calls carry the
    # invoking MCP process's lane, including an explicit empty untracked lane.
    app_track = ContextVar("app_track", default=None)

    async def check(request:Request):
        if request.method!="GET" and local_token is not None and request.headers.get("X-MemCard-Token")!=local_token:
            raise HTTPException(403)
        track = request.headers.get("X-MemCard-Task-Track")
        token = app_track.set(resolve_task_track(track) if track is not None else None)
        try:
            yield
        finally:
            app_track.reset(token)

    api = APIRouter(prefix="/api/v1",dependencies=[Depends(check)])
    base = "/projects/{project_id}"
    branch_path = base+"/branches/{branch_dir}"
    card_path = base+"/cards/{session_id}/{episode_id}"

    def projects(project_id=None, *, preview=False):
        if project_id is None:
            raw = m.repo.list_projects()
            rows = resolve_project_display_names([dict(r, display_alias=r.get("display_name") or "") for r in raw])
        else:
            with m.repo._connect() as c:
                rows = [dict(r) for r in c.execute("SELECT * FROM projects WHERE project_id=?", (project_id,))]
        track = app_track.get()
        for row in rows:
            pid = row["project_id"]
            with m.repo._connect() as c:
                branches = [r[0] for r in c.execute("SELECT git_branch FROM branch_handoffs WHERE project_id=?",(pid,))]
                branches += [r[0] for r in c.execute(
                    "SELECT git_branch FROM branch_claims WHERE project_id=? ORDER BY git_branch", (pid,))]
                branches += [r[0] for r in c.execute(
                    "SELECT DISTINCT git_branch FROM sessions WHERE project_id=? ORDER BY git_branch", (pid,))]
            tracks = m.repo.tracked_branches(pid)
            if not branches and not tracks:
                if preview:
                    from episodic_ctx.harnesses.git_context import _detect_git_fallback
                    try:
                        branches.append(_detect_git_fallback(Path(row["canonical_root"])).git_branch)
                    except (OSError, ValueError, RuntimeError):
                        branches.append("default")
                else:
                    branches.append(m.resolve_scope(row["canonical_root"], task_track="").git_branch)
            branches = list(dict.fromkeys(branches + tracks))
            if track:
                branches = [b for b in tracks if b.endswith("@" + track)]
            elif track == "":
                branches = [b for b in branches if b not in tracks]
            row["branches"] = branches
        return [row for row in rows if row["branches"]]

    def scope(project_id,branch=None,directory=None,*,require_known=False,preview=False):
        for row in projects(project_id, preview=preview):
            if directory:
                branch = next((b for b in row["branches"] if compute_branch_dir_name(b)==directory),None)
                if not branch:
                    raise HTTPException(404)
            if (require_known or app_track.get() is not None) and branch and branch not in row["branches"]:
                raise HTTPException(404)
            branch = branch or row["branches"][0]
            lane = branch.rsplit("@", 1)[-1] if branch in m.repo.tracked_branches(project_id) else ""
            return ProjectScope(project_id,row["repo_slug"],row["canonical_root"],branch,
                compute_branch_dir_name(branch),row["storage_mode"],Path(row["ledger_dir"]),task_track=lane)
        raise HTTPException(404)

    def diagnostics_response(project_id, branch, body=None):
        from episodic_ctx.diagnostics.repair import SAFE_FIX_ACTIONS, apply_repairs
        from episodic_ctx.diagnostics.self_check import (
            DiagnosticItem, DiagnosticReport, build_redacted_bundle, run_diagnostics,
        )

        if branch is not None and project_id is None:
            raise HTTPException(422, "Branch requires project_id")
        root = None
        if project_id is not None:
            root = Path(scope(project_id, branch, require_known=True,
                              preview=bool(body and body.dry_run)).canonical_root)
        if body is None:
            report = run_diagnostics(memcard_home=m.memcard_home, cwd=root)
            result = {"report": asdict(report)}
        else:
            if set(body.actions or []) - SAFE_FIX_ACTIONS:
                raise HTTPException(422, "Unknown repair action")
            result = apply_repairs(memcard_home=m.memcard_home, cwd=root, allow_cli_actions=False,
                                   requested_actions=body.actions, dry_run=body.dry_run)
            data = result["report"]
            report = DiagnosticReport(**{**data, "items": [DiagnosticItem(**i) for i in data["items"]]})
        # Keep the report schema while withholding local paths and user-defined
        # model/endpoint settings from browser and embedded App clients.
        checks = result["report"]["legacy_checks"]
        for key in ("claude", "codex"):
            if checks["clis"][key]:
                checks["clis"][key] = "<installed>"
        for probe in (checks["clis"]["antigravity"], checks["backend"]):
            probe.update(binary_path=None, detail="available" if probe["available"] else "unavailable", extra={})
        result["redacted_bundle"] = build_redacted_bundle(
            report, memcard_home=m.memcard_home, project_root=root)
        return result

    @api.get("/diagnostics")
    async def diagnostics(request: Request, project_id: str | None = None, branch: str | None = None):
        if set(request.query_params) - {"project_id", "branch"}:
            raise HTTPException(422)
        return await asyncio.to_thread(diagnostics_response, project_id, branch)

    @api.post("/diagnostics/fix")
    async def fix_diagnostics(request: Request, body: DiagnosticsFixRequest):
        if request.query_params:
            raise HTTPException(422)
        return await asyncio.to_thread(diagnostics_response, body.project_id, body.branch, body)

    if diagnostics_only:
        return api

    @api.get(base+"/bootstrap/discover")
    async def discover_history(project_id: str, branch: str | None = None):
        s = scope(project_id, branch, require_known=True)
        return {"items": await asyncio.to_thread(discover_project_transcripts, m.repo, s)}

    @api.post(base+"/bootstrap/apply")
    async def apply_history(project_id: str, body: BootstrapRequest, branch: str | None = None):
        if branch and body.branch and branch != body.branch:
            raise HTTPException(422)
        s = scope(project_id, branch or body.branch, require_known=True)
        candidates = await asyncio.to_thread(discover_project_transcripts, m.repo, s)
        # Never stat, resolve or open an untrusted request path, including UNC paths.
        requested = {os.path.normcase(path) for path in body.transcript_paths}
        selected = [i for i in candidates if os.path.normcase(i.transcript_path) in requested]
        if len(selected) != len(requested):
            raise HTTPException(403, "Outside discovered project history")
        if body.fingerprints is not None and any(
                body.fingerprints.get(i.transcript_path) != i.content_sha256 for i in selected):
            raise HTTPException(409, "History changed. Discover again.")
        if body.preview_imported is not None and any(
                body.preview_imported.get(i.transcript_path) != i.already_imported for i in selected):
            raise HTTPException(409, "Import state changed. Discover again.")
        try:
            return await apply_bootstrap(engine, m, s, selected,
                **body.model_dump(exclude={"branch", "transcript_paths", "fingerprints", "preview_imported"}))
        except HistoryChanged:
            raise HTTPException(409, "History changed. Discover again.") from None

    @api.put("/settings/card-language")
    async def card_language(body: dict):
        value = body.get("card_language")
        if value not in ("auto", "zh", "en"):
            raise HTTPException(422, "Expected auto, zh or en")
        engine.config.orchestration.card_language = value
        engine.router.orchestration.card_language = value
        return {"card_language": value}

    @api.get("/projects")
    async def list_projects():
        rows = projects()
        allowed = {(row["project_id"], b) for row in rows for b in row["branches"]}
        with m.repo._connect() as conn:
            activity = conn.execute("""
                SELECT project_id, git_branch, MAX(updated_at) AS updated_at, MAX(has_data) AS has_data FROM (
                    SELECT project_id, git_branch, updated_at,
                           (turn_count > 0 OR episode_count > 0) AS has_data
                    FROM sessions WHERE turn_count > 0 OR episode_count > 0 OR ?
                    UNION ALL
                    SELECT project_id, git_branch, updated_at, 1 AS has_data FROM branch_handoffs
                ) GROUP BY project_id, git_branch ORDER BY has_data DESC, updated_at DESC, project_id, git_branch
            """, (bool(app_track.get()),))
            latest = next(
                ({k: r[k] for k in ("project_id", "git_branch", "updated_at")} for r in activity if (r[0], r[1]) in allowed),
                None,
            )
        return {"projects": rows, "latest_active": latest}

    @api.put(base+"/display-name")
    async def rename_project(project_id: str, body: dict):
        scope(project_id)
        name = body.get("display_name")
        if not isinstance(name, str):
            raise HTTPException(422, "Expected a project name")
        try:
            with m.repo.fold_transaction():
                if "expected_alias" in body:
                    current = next(r for r in m.repo.list_projects() if r["project_id"] == project_id)
                    if (current.get("display_name") or "") != body["expected_alias"]:
                        raise HTTPException(409, "Project alias changed")
                return dict(project_id=project_id, display_name=m.repo.set_project_display_name(project_id, name),
                            display_alias=" ".join(name.split()))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.get(base+"/overview")
    async def get_overview(project_id:str,branch:str|None=None):
        s = scope(project_id,branch)
        from episodic_ctx.daemon.lifecycle import compute_code_build_id
        data = overview(engine, m, s, include_cards=True)
        data["disk_build_id"] = compute_code_build_id()
        sessions = data["branch_context"]["active_sessions"]
        # A pending first turn may identify a backend, but is never a fold target.
        data.update(await fold_status(sessions or m.repo.branch_session_stats(s.project_id, s.git_branch)))
        if not data["ui_url"]:
            data["ui_url"] = await live_ui_url(m.memcard_home)
        return data

    async def fold_status(sessions):
        candidates = [r for r in sessions if r["active_turns"]]
        target = candidates[0] if len(candidates) == 1 else None
        active = candidates[0] if candidates else next(
            (r for r in sessions if r.get("host_context_tokens")), sessions[0] if sessions else {})
        host = active.get("source_harness")
        backend = bind_engine_harness(engine, host).backend

        async def can_fold(driver):
            try:
                return (await driver.probe()).available if hasattr(driver, "probe") else False
            except (OSError, RuntimeError, ValueError):
                return False

        available = await can_fold(backend)
        by_host = {host: available}
        for row in candidates:
            harness = row["source_harness"]
            if harness not in by_host:
                by_host[harness] = await can_fold(bind_engine_harness(engine, harness).backend)
        hint = "" if available else (
            "Desktop Antigravity folds natively in chat via memcard_commit_card (zero key), "
            if host == "antigravity" or getattr(backend, "name", "") == "antigravity"
            else "Fold natively in chat via memcard_commit_card, "
        ) + "or configure BYOK/Ollama for background auto-fold."
        info = dict(provider=engine.config.backend.provider, scoped_harness=host, available=available)
        if getattr(engine, "_auto_backend", False) and not available:
            info.update(active_backend="native_mcp", primary_model="host_native",
                        primary_effort="follows_conversation", lightweight_model="none", lightweight_effort="none")
        else:
            info.update(active_backend=getattr(backend, "name", "unknown"),
                        primary_model="unknown", primary_effort="unknown",
                        lightweight_model="unknown", lightweight_effort="unknown")
            if hasattr(backend, "tier_summary"):
                info.update(backend.tier_summary())
        return dict(can_auto_fold=available, fold_hint=hint, backend_info=info,
                    fold_session_id=target["session_id"] if target else None,
                    fold_candidates=[r["session_id"] for r in candidates if by_host[r["source_harness"]]])

    # Private read-only views never participate in normal ledger publication.
    preview_lock = threading.Lock()
    preview_views = {}

    @api.get(base+"/active-preview")
    async def active_preview(project_id: str, branch: str | None = None, harness: str | None = None):
        s = await asyncio.to_thread(scope, project_id, branch, require_known=True)
        if harness and harness not in ("codex", "claude_code", "antigravity", "proxy"):
            raise HTTPException(422, "Unknown harness")
        files = await asyncio.to_thread(get_git_dirty_files, s.canonical_root)
        result, sessions = await asyncio.to_thread(read_preview, s, harness, files)
        result.update(await fold_status(sessions))
        return result

    def read_preview(s, harness, files):
        # Never hold a SQLite writer reservation over file I/O. Reject a
        # mixed snapshot if publication raced the scan, even across processes.
        with preview_lock:
            for _ in range(2):
                version = m.repo.preview_version()
                try:
                    result = preview_snapshot(s, harness, files)
                except (OSError, ValueError, KeyError, CardReloadError):
                    if version != m.repo.preview_version():
                        continue
                    raise HTTPException(409, "Ledger unavailable during preview") from None
                if version == m.repo.preview_version() and not (s.ledger_dir / "sessions/.ledger-pending.json").exists():
                    return result
        raise HTTPException(409, "Ledger changed during preview. Retry.")

    def preview_snapshot(s, harness, files):
        project_id = s.project_id
        sessions = m.repo.branch_session_stats(project_id, s.git_branch, include_empty=False)
        labels = {row["session_id"]: row["display_label"] for row in sessions}
        turns = m.repo.recent_active_turns(project_id, s.git_branch)
        for row in turns:
            row["display_label"] = labels[row["session_id"]]
            row["user_preview"] = clean_preview(row.pop("user_content"))
            row["assistant_preview"] = clean_preview(row.pop("assistant_content"))
        ledger = FileLedger(s.ledger_dir / "sessions", repo=m.repo, preview=True)
        history, cards = [], []
        with m.repo._connect() as conn:
            ids = [r[0] for r in conn.execute(
                "SELECT session_id FROM sessions WHERE project_id=? ORDER BY updated_at DESC", (project_id,))]
        for sid in ids:
            # Only rejected tombstones are shared across lanes.
            try:
                batch = ledger.preview_cards(sid, views=preview_views)
            except (CardReloadError, OSError):
                if sid in labels:
                    raise
                continue
            history.extend((c.created_at, c.rejected) for c in batch if c.rejected)
            if sid in labels:
                cards.extend(batch)
        cards.sort(key=lambda card: card.created_at)
        history.sort(key=lambda item: item[0], reverse=True)
        directory = m.branch_dir(s)
        snapshot, tasks = sync_snapshot(directory, lambda *_: None)
        pinned = s.ledger_dir / "pinned_canon.md"
        meta = m.repo.get_branch_handoff(project_id, s.git_branch)
        if not meta and (directory / "handoff_meta.json").exists():
            meta = json.loads((directory / "handoff_meta.json").read_text("utf8"))
        previous = meta["last_harness"] if meta else None
        current = harness or (sessions[0]["source_harness"] if sessions else previous or "proxy")
        packet = render_handoff_context(
            project_slug=s.repo_slug, git_branch=s.git_branch,
            current_harness=current, previous_harness=previous,
            pinned_canon=pinned.read_text("utf8").strip() if pinned.exists() else "",
            branch_head_state=parse_structured_snapshot(snapshot)[0], open_tasks=tasks,
            hot_cards=cards[-5:], recalled_cold_cards=recall_cold_cards("", cards[:-5], dirty_files=files),
            rejected_tombstones=list(dict.fromkeys(t for _, rejected in history for t in rejected))[:20],
            pending_pin_proposals_count=len(pins.list_pending(project_id)),
            max_tokens=engine.config.orchestration.handoff_max_tokens)
        rhythm = engine.rhythm_estimator.get_baseline("engineering")
        count = sum(r["active_turns"] for r in sessions)
        prose = sum(r["active_prose_tokens"] for r in sessions)
        return dict(active_turns=turns, handoff_preview=packet,
                    rhythm_progress=dict(active_turns=count, active_prose_tokens=prose,
                                         t_hat=rhythm.t_hat, k_hat=rhythm.k_hat,
                                         turns_ratio=count / rhythm.t_hat, prose_ratio=prose / rhythm.k_hat)), sessions

    @api.put(base+"/pinned")
    async def pinned(project_id:str,body:dict):
        try:
            saved = m.save_project_pinned_canon(scope(project_id), body["text"],
                                                expected_sha256=body.get("expected_sha256"))
        except ConcurrencyConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"text": saved, "sha256": text_sha256(saved)}

    @api.put(branch_path+"/snapshot")
    async def snapshot(project_id:str,branch_dir:str,body:dict):
        s = scope(project_id,directory=branch_dir)
        try:
            head, tasks = m.save_branch_state(
                s, head_text=body.get("head_text", body.get("text")), tasks=body.get("tasks"),
                expected_head_sha256=body.get("expected_sha256"))
        except ConcurrencyConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        return dict(head_text=head, tasks=tasks, head_sha256=text_sha256(head))

    @api.api_route(branch_path+"/tasks",methods=["POST","PUT","DELETE"])
    @api.api_route(branch_path+"/tasks/{task_id}",methods=["PUT","DELETE"])
    async def tasks(request:Request,project_id:str,branch_dir:str,task_id:str|None=None,body:dict|None=None):
        args = dict(body or {})
        if task_id:
            args["task_id"] = task_id
        args["action"] = {"POST":"add","PUT":"update","DELETE":"remove"}[request.method]
        try:
            s = scope(project_id, directory=branch_dir)
            with m.repo.fold_transaction():
                if "expected_task" in args or "restore_id" in args:
                    current = m.load_pending_tasks(s)
                    if "expected_task" in args:
                        task = next((t for t in current if t.id == task_id), None)
                        if not task or task.model_dump() != args["expected_task"]:
                            raise HTTPException(409, "Task changed")
                    if "restore_id" in args:
                        key = args["restore_id"]
                        if request.method != "POST" or not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", key):
                            raise HTTPException(422, "Invalid task restoration")
                        if any(t.id == key for t in current):
                            raise HTTPException(409, "Task already restored")
                        if sum(t.status == "open" for t in current) >= DEFAULT_MAX_OPEN_TASKS:
                            raise HTTPException(422, "Open task limit reached")
                        restored = PendingTask(id=key, text=args["text"], priority=args["priority"],
                                               source_turn=args.get("source_turn"))
                        pos = args.get("position")
                        index = len(current) if pos is None else int(pos)
                        current.insert(max(0, index), restored)
                        return {"tasks": m.save_branch_state(s, tasks=current)[1]}
                return {"tasks":change_tasks(m,s,args)}
        except (KeyError,ValueError,TypeError) as exc:
            raise HTTPException(422,str(exc))

    def lookup(project_id,sid,eid):
        session = m.repo.get_session(sid)
        if not session or session.project_id!=project_id or not re.fullmatch(r"ep_\d{3,}",eid):
            raise HTTPException(404)
        view = scoped_engine(engine,m,scope(project_id,session.git_branch),harness=session.source_harness)
        old = view.ledger.load_card(sid,eid)
        if not old:
            raise HTTPException(404)
        return view,old

    @api.put(card_path)
    async def edit(project_id:str,session_id:str,episode_id:str,body:dict):
        view,old = lookup(project_id,session_id,episode_id)
        changes = {k:body[k] for k in ("topic","confirmed","constraints","rejected","open_questions","entities") if k in body}
        try:
            with view.ledger.transaction():
                old = view.ledger.load_card(session_id, episode_id)
                if old is None:
                    raise HTTPException(404)
                expected = body.get("expected_revision")
                if expected is not None and int(expected) != old.revision:
                    raise HTTPException(409, f"Card revision conflict: expected v{expected}, current is v{old.revision}")
                updated = EpisodeCard.model_validate({**old.model_dump(), **changes, "user_verified": True})
                return {"card": view.ledger.replace_episode_via_refold(updated, old_card=old)}
        except (TypeError, ValueError) as exc:
            stale = isinstance(exc, ConcurrencyConflictError) or str(exc) == "Missing or stale refold revision"
            raise HTTPException(409 if stale else 422, str(exc)) from exc

    @api.get(card_path+"/archive")
    async def archive(project_id:str,session_id:str,episode_id:str):
        view,_ = lookup(project_id,session_id,episode_id)
        return {"turns":view.ledger.load_raw_archive(session_id,episode_id)}

    def fold_failure(exc, name, sid, started):
        # CLI stderr and validation exceptions may echo prompts, tokens or entire cards.
        cause = exc.__cause__
        timeout = any(isinstance(err, (TimeoutError, httpx.TimeoutException)) for err in (exc, cause))
        code = "upstream_failure"
        if timeout:
            code = "backend_timeout"
        elif isinstance(exc, ConsolidationSchemaError):
            code = "invalid_card_schema"
        elif "not found" in str(exc).lower() or isinstance(cause, FileNotFoundError):
            code = "backend_unavailable"
        elif "json" in str(exc).lower():
            code = "invalid_backend_json"
        meta = m.repo.get_session(sid) if sid else None
        detail = dict(code=code, error=type(exc).__name__, tool=name,
                      harness=meta.source_harness if meta else None,
                      elapsed_ms=round((time.monotonic()-started)*1000),
                      upstream_status=getattr(exc, "status_code", None))
        if timeout:
            detail["primary_timeout_seconds"] = engine.config.backend.timeout_primary_seconds
        detail["audit_id"] = m.repo.record_audit_event(sid or "daemon", "fold_failed", detail)
        return HTTPException(504 if timeout else 502, detail)

    @api.post(card_path+"/refold")
    async def refold(project_id:str,session_id:str,episode_id:str,body:dict|None=None):
        view,_ = lookup(project_id,session_id,episode_id)
        started = time.monotonic()
        try:
            return {"card": await view.refold_episode(session_id, episode_id, (body or {}).get("hint"))}
        except ConcurrencyConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        except (UpstreamLLMError, TimeoutError, httpx.TimeoutException, ConsolidationSchemaError) as exc:
            raise fold_failure(exc, "memcard_refold", session_id, started) from exc

    @api.post(base+"/proposals/{pid}/{action}")
    async def proposal(project_id:str,pid:int,action:str):
        s = scope(project_id)
        if pid not in [p.id for p in pins.list_pending(project_id)]:
            raise HTTPException(404)
        if action=="accept":
            return pins.accept_proposal(pid,lambda rule:m.add_pinned_rule(s,rule))
        if action=="dismiss":
            return pins.dismiss_proposal(pid)
        raise HTTPException(404)

    @api.post("/rhythm/{task_type}/{action}")
    async def rhythm(task_type:TaskType,action:str,body:dict|None=None):
        r = engine.rhythm_estimator
        if action=="lock" and body:
            return r.lock(task_type,t_hat=float(body["t_hat"]),k_hat=float(body["k_hat"]))
        if action in ("unlock","reset"):
            return getattr(r,action)(task_type)
        raise HTTPException(422)

    @api.get(base+"/search")
    def search(project_id: str, q: str = "", branch: str | None = None, limit: int = 30):
        s = scope(project_id, branch, require_known=True)
        query = q.strip()
        if not query:
            return dict(query="", hits=[], total=0)
        with preview_lock:
            version = m.repo.preview_version()
            try:
                hits, total = search_snapshot(s, query, max(1, min(limit, 100)))
            except (OSError, ValueError, CardReloadError) as exc:
                raise HTTPException(409, "Ledger unavailable during search") from exc
            if version != m.repo.preview_version() or (s.ledger_dir / "sessions/.ledger-pending.json").exists():
                raise HTTPException(409, "Ledger changed during search. Retry.")
        return dict(query=query, hits=hits, total=total)

    def search_snapshot(s, query, limit):
        # Stable order within each score. Bound snippet allocations even for
        # single-character queries on large ledgers, while counting every hit.
        buckets = {score: [] for score in (11, 10, 2, 1)}
        total = 0
        exact = re.compile(re.escape(query), re.I)
        words = [re.compile(re.escape(w), re.I) for w in query.split()]

        def scan(kind, title, text, **location):
            nonlocal total
            match = exact.search(text)
            score = 10 if match else 1
            if not match:
                if len(words) < 2 or not all(word.search(text) for word in words):
                    return
                match = words[0].search(text)
            score += kind == "pinned_canon"
            total += 1
            if len(buckets[score]) >= limit:
                return
            left = max(0, match.start() - 48)
            right = min(len(text), match.end() + 72)
            prefix = "…" if left else ""
            start = len(prefix) + match.start() - left
            hit = dict(kind=kind, title=title, match_text=match.group(), match_start=start,
                       match_end=start + len(match.group()), session_id=None, episode_id=None,
                       slot=None, task_id=None, turn_id=None, score=score,
                       snippet=prefix + text[left:right] + ("…" if right < len(text) else ""))
            buckets[score].append({**hit, **location})

        pinned = s.ledger_dir / "pinned_canon.md"
        if pinned.exists():
            scan("pinned_canon", "Pinned Canon", pinned.read_text("utf8"))
        snapshot, tasks = sync_snapshot(m.branch_dir(s), lambda *_: None)
        scan("head", "HEAD", parse_structured_snapshot(snapshot)[0])
        for task in tasks:
            scan("task", f"{task.priority} · {task.status}", task.text,
                 task_id=task.id, priority=task.priority, status=task.status)
        sessions = m.repo.branch_session_stats(s.project_id, s.git_branch)
        labels = {row["session_id"]: row["display_label"] for row in sessions}
        ledger = FileLedger(s.ledger_dir / "sessions", repo=m.repo, preview=True)
        cards = [card for sid in labels for card in ledger.preview_cards(sid, views=preview_views)]
        for card in sorted(cards, key=lambda c: c.created_at, reverse=True):
            for slot in ("topic", "confirmed", "constraints", "rejected", "open_questions", "entities"):
                value = getattr(card, slot)
                scan("card", f"{card.episode_id} · {slot.replace('_', ' ').title()}",
                     value if slot == "topic" else "\n".join(value),
                     session_id=card.session_id, episode_id=card.episode_id, slot=slot)
        for row in m.repo.recent_active_turns(s.project_id, s.git_branch, limit=-1):
            sid, tid = row["session_id"], row["turn_id"]
            label = labels.get(sid, sid)
            for field in ("user", "assistant"):
                scan("active_turn", f"{label} · #{tid} · {field}",
                     clean_preview(row[field + "_content"], None), session_id=sid,
                     turn_id=tid, display_label=label, field=field)
        return [hit for group in buckets.values() for hit in group][:limit], total

    @api.get(base+"/recall")
    async def recall(project_id:str,q:str,branch:str|None=None,limit:int=10):
        s = scope(project_id,branch)
        if app_track.get() is not None:
            branch = s.git_branch
        return {"cards":recall_cold_cards(q,m.list_project_cards(s, branch=branch),
                                          explicit_query=True,max_results=max(1,min(limit,100)))}

    @api.post("/tools/{name}")
    async def tools(name:str,body:dict):
        started = time.monotonic()
        if app_track.get() is not None:
            body["task_track"] = app_track.get()
        try:
            if name == "memcard_commit_card":
                from episodic_ctx.mcp_server.app_bridge import commit_card_direct
                return await commit_card_direct(engine,m,body)
            if name == "memcard_fold" and body.get("project_id"):
                selected = scope(body["project_id"], body.get("branch"), require_known=True)
                return await dispatch(engine, m, name, body, selected_scope=selected)
            return await dispatch(engine,m,name,body)
        except (UpstreamLLMError, TimeoutError, httpx.TimeoutException, ConsolidationSchemaError) as exc:
            raise fold_failure(exc, name, getattr(exc, "fold_sid", body.get("session_id")), started) from exc
        except (KeyError,ValueError) as exc:
            raise HTTPException(422,str(exc))

    router.include_router(api)
    return router
