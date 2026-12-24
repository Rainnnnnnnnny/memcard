"""Internal Hook HTTP router (`/internal/hook/{stop,pre-compact,session-start}`).

Locked Anti-Irreversible-Loss `PreCompact` Contract (4-Step Closed Loop):
- Step 0 (<20ms): Ingest unconsumed transcript turns & persist lossless `precompact_<ts>_raw.jsonl`
  + deterministic emergency Branch HEAD before calling any LLM.
- Step 1 (default 45s sync budget): Run high-priority Pro single-pass consolidation and refresh HEAD.
- Step 2 (never cancel on timeout + 8s SessionStart rendezvous): If extreme network stall exceeds 45s,
  return HTTP 200 Fail-Open while keeping the Daemon's Pro task running in background; the subsequent
  `SessionStart(compact)` waits up to 8s for an in-flight rescue to land before injecting.
- Step 3 (worst-case offline fallback): If rescue still failed, inject existing cards + Pinned Canon
  + raw tail prose excerpt of the un-folded turns so the post-compact turn has zero amnesia.
"""

from __future__ import annotations

from typing import Any, Literal

import asyncio
import time
import copy
import logging
from pathlib import Path
from dataclasses import asdict
from fastapi import APIRouter,HTTPException,Depends,Request
from episodic_ctx.builder.handoff_renderer import HandoffPacket, render_handoff_context
from episodic_ctx.builder.recall import recall_cold_cards
from episodic_ctx.harnesses.claude_code import ClaudeCodeAdapter
from episodic_ctx.harnesses.antigravity import AntigravityAdapter
from episodic_ctx.harnesses.codex import CodexAdapter
from episodic_ctx.harnesses.git_context import get_git_dirty_files
from episodic_ctx.storage.file_ledger import (
    _atomic_write_text, merge_pending_tasks, merge_fold_tasks, MODEL_TASK_LIMIT, parse_structured_snapshot, task_key,
)
from episodic_ctx.storage.pin_proposals import PinProposalDetector
from episodic_ctx.models import GateDecision
from pydantic import BaseModel, ConfigDict, model_validator

from episodic_ctx.models import HarnessKind


class _HostRequest(BaseModel):
    task_track: str | None = None

    @model_validator(mode="before")
    @classmethod
    def native_claude(cls,data):
        if isinstance(data,dict) and "session_id" in data and "external_session_id" not in data:
            return dict(data,harness="claude_code",external_session_id=data["session_id"])
        return data


class StopHookRequest(_HostRequest):
    stop_hook_active: bool = False
    model_config = ConfigDict(extra="ignore")

    harness: HarnessKind
    external_session_id: str
    cwd: str
    transcript_path: str | None = None
    last_assistant_message: str | None = None


class PreCompactHookRequest(_HostRequest):
    model_config = ConfigDict(extra="ignore")

    harness: HarnessKind
    external_session_id: str
    cwd: str
    transcript_path: str | None = None
    trigger: Literal["auto", "manual"] = "auto"


class SessionStartHookRequest(_HostRequest):
    model_config = ConfigDict(extra="ignore")

    harness: HarnessKind
    external_session_id: str
    cwd: str
    source: Literal["startup", "resume", "compact", "fork", "clear"] = "startup"
    transcript_path: str | None = None
    git_branch: str | None = None


class PreInvocationHookRequest(SessionStartHookRequest):
    harness: Literal["antigravity"] = "antigravity"
    invocation_num: int = 0
    initial_num_steps: int = 0


class _CrossHostBlockedBackend:
    """Fail-closed compute stub when an explicit subscription CLI provider targets another harness."""

    name = "blocked_cross_host"

    def __init__(self, reason: str) -> None:
        self.reason = reason

    async def probe(self):
        from episodic_ctx.llm.backends.base import BackendProbeResult

        return BackendProbeResult(backend_name=self.name, available=False, detail=self.reason)

    async def complete_json(self, *args: Any, **kwargs: Any):
        from episodic_ctx.llm.backends.base import BackendError
        raise BackendError(self.reason)

    async def aclose(self) -> None:
        return None


def bind_engine_harness(engine, harness: HarnessKind):
    """Clone an engine view strictly locked to `harness`'s own compliance lane."""
    view = copy.copy(engine)
    if harness and not getattr(engine, "_custom_backend", not getattr(engine, "_auto_backend", False)):
        from episodic_ctx.llm.backends import create_backend
        from episodic_ctx.gatekeeper.async_llm import AsyncLLMGatekeeper
        from episodic_ctx.consolidator.consolidator import SinglePassConsolidator

        try:
            view.backend = create_backend(engine.config, llm_client=engine.llm_client, preferred_harness=harness)
        except ValueError as exc:
            view.backend = _CrossHostBlockedBackend(str(exc))
        if isinstance(view.gatekeeper, AsyncLLMGatekeeper):
            view.gatekeeper = copy.copy(view.gatekeeper)
            view.gatekeeper.backend = view.backend
        if isinstance(view.consolidator, SinglePassConsolidator):
            view.consolidator = copy.copy(view.consolidator)
            view.consolidator.backend = view.backend
    return view


def scoped_engine(engine, manager, scope, harness=None):
    view = bind_engine_harness(engine, harness) if harness else copy.copy(engine)
    view.ledger = manager.get_session_ledger(scope)
    return view


async def fold_branch(view,manager,scope,sid,decision,turns,topic_hint=None, *, historical=False):
    dependencies,cue = turns,None
    if len(turns)>1 and not decision.is_close and (decision.topic_shift or decision.draft_invalidated):
        if decision.draft_invalidated:
            cue = turns[-1].user_content
        turns = turns[:-1]
    if not turns:
        return None
    with view.ledger.transaction():
        before = manager.load_branch_state(scope)
        owner = manager.load_handoff_meta(scope)
        session_snapshot = view._snapshot(sid)
        snapshot = view.ledger.render_structured_snapshot(*before) if any(before) and not historical else session_snapshot

    def publish_branch(card):
        if historical:
            return  # An archive must never publish old tasks or replace a live handoff.
        with manager.repo.fold_transaction():
            curr_head, curr_tasks = manager.load_branch_state(scope)
            before_head, before_tasks = before
            backup = getattr(view, "_backup_heads", {}).get(sid)
            current_owner = manager.load_handoff_meta(scope)
            is_backup = (backup is not None and (curr_head, curr_tasks) == backup
                         and current_owner is not None and current_owner.last_session_id == sid)
            head_unchanged = (curr_head == before_head and current_owner == owner) or is_backup
            fold_head, _ = parse_structured_snapshot(view._snapshot(sid))
            fold_tasks = view.ledger.load_pending_tasks(sid)
            # Never reopen or demote an independently updated task from a stale model result.
            previous = {task_key(t.text) for t in before_tasks + curr_tasks}
            added = [t for t in fold_tasks if t.status == "open" and task_key(t.text) not in previous]
            if head_unchanged:
                if curr_tasks == before_tasks and sum(t.status == "open" for t in curr_tasks) <= MODEL_TASK_LIMIT:
                    # The model sees only open tasks. Preserve completed history and stable IDs.
                    keys = {task_key(t.text) for t in fold_tasks}
                    retained = [t for t in curr_tasks if t.status == "done" or task_key(t.text) in keys]
                    done = {task_key(t.text) for t in retained if t.status == "done"}
                    tasks = merge_pending_tasks(retained, [t for t in fold_tasks if task_key(t.text) not in done])
                else:
                    tasks = merge_fold_tasks(curr_tasks, added)
                manager.save_branch_state(scope, head_text=fold_head or card.topic, tasks=tasks)
            elif added:
                manager.save_branch_state(scope, tasks=merge_fold_tasks(curr_tasks, added))
            if head_unchanged or current_owner is None:
                manager.update_handoff_meta(scope, last_harness=card.source_harness, last_session_id=sid)

    # Hook and MCP folds bypass the proxy's background task wrapper.
    busy = view._in_flight_folds
    owned = sid not in busy
    busy.add(sid)
    try:
        return await view._fold_turns(sid, turns, decision, snapshot, topic_hint=topic_hint,
                                      dependencies=dependencies, invalidation_cue=cue,
                                      publish_branch=publish_branch, session_snapshot=session_snapshot)
    finally:
        if owned:
            busy.discard(sid)


def _is_host_app_install_dir(cwd: str) -> bool:
    """Ignore Windows Store Codex MSIX install dir emitted by pre-warmed empty threads."""
    return "\\windowsapps\\openai.codex_" in str(cwd or "").replace("/", "\\").lower()


def create_hook_router(
    *,
    engine: Any,
    scope_manager: Any,
    local_token: str | None = None,
) -> APIRouter:
    """Create `/internal/hook/*` FastAPI router.

    Behavior:
    - Enforce `X-MemCard-Token` verification when `local_token` is set.
    - Implement `/stop` (<30ms 202 Accepted queuing incremental parse -> WakePolicy -> fold).
    - Implement `/pre-compact` (4-step anti-irreversible-loss rescue, tracking per-session
      rescue asyncio.Task for `SessionStart(compact)` rendezvous without cancelling on timeout).
    - Implement `/session-start` (8s compact rendezvous + Git diff recall + handoff rendering
      + raw tail fallback if offline).
    """
    def check(request: Request):
        if local_token is not None and request.headers.get("X-MemCard-Token")!=local_token:
            raise HTTPException(403)

    router = APIRouter(prefix="/internal/hook",tags=["memcard-hooks"],dependencies=[Depends(check)])
    manager,repo,cfg = scope_manager,engine.repo,engine.config.orchestration
    pins = PinProposalDetector(repo)
    _ingest_locks, _stop_locks, dirty = {}, {}, {}
    engine._antigravity_injected_epochs = {}
    engine._antigravity_nudged_cycles = {}
    compact_offsets, epochs, injection_locks = {}, {}, {}
    engine._backup_heads = {}
    engine._rescue_tasks = {}
    log = logging.getLogger(__name__)

    async def resolve(p):
        scope = await asyncio.to_thread(manager.resolve_scope, p.cwd, task_track=p.task_track)
        if isinstance(p, PreCompactHookRequest):
            repo.claim_branch(scope)
        else:
            manager.register(scope)
        meta = repo.find_or_create_harness_session(scope.project_id,scope.git_branch,p.harness,
                                                    p.external_session_id,p.transcript_path)
        return scope,meta.session_id,scoped_engine(engine,manager,scope,p.harness)

    async def ingest(scope, sid, p):
        async with _ingest_locks.setdefault(sid, asyncio.Lock()):
            return ingest_locked(scope, sid, p)

    def _hydrate_ag_state(sid: str) -> None:
        if sid in compact_offsets or sid in epochs or sid in engine._antigravity_injected_epochs:
            return
        saved = repo.load_antigravity_hook_state(sid)
        if not saved:
            return
        if saved["compact_offset"]:
            compact_offsets[sid] = saved["compact_offset"]
        if saved["compact_epoch"]:
            epochs[sid] = saved["compact_epoch"]
        if saved["injected_epoch"] >= 0:
            foreign = ((saved["injected_foreign_harness"], saved["injected_foreign_updated_at"])
                       if saved["injected_foreign_harness"] else None)
            engine._antigravity_injected_epochs[sid] = (saved["injected_epoch"], foreign)
        if saved["nudged_epoch"] >= 0 and saved["nudged_episodes"] >= 0:
            engine._antigravity_nudged_cycles[sid] = (saved["nudged_epoch"], saved["nudged_episodes"])

    def ingest_locked(scope, sid, p):
        # Parse outside the writer reservation. Retry if another daemon consumed this prefix.
        while True:
            meta = repo.get_session(sid)
            if not meta.transcript_path:
                return []
            adapter = {"claude_code":ClaudeCodeAdapter, "antigravity":AntigravityAdapter}.get(p.harness,CodexAdapter)()
            cursor = repo.transcript_cursor(meta)
            parsed = adapter.parse_incremental_turns(Path(meta.transcript_path),session_id=sid,
                start_offset=cursor,start_turn_id=meta.turn_count+1,cjk_factor=cfg.cjk_tokens_per_char)
            result = []
            with repo.fold_transaction():
                latest = repo.get_session(sid)
                if (latest.transcript_path, latest.transcript_offset, latest.turn_count,
                        repo.transcript_cursor(latest)) != (
                        meta.transcript_path, meta.transcript_offset, meta.turn_count, cursor):
                    continue
                canon = manager.load_project_pinned_canon(scope)
                for t in parsed.turns:
                    turn = None
                    if not t.user_content.strip():
                        active = repo.get_active_turns(sid)
                        if active:
                            turn = repo.extend_active_turn(
                                sid, active[-1].turn_id, t.assistant_content,
                                raw_messages=t.raw_messages,
                                prose_token_estimate=t.prose_token_estimate,
                                io_token_estimate=t.io_token_estimate,
                            )
                    if turn is None:
                        turn = repo.append_turn(sid,t.user_content,t.assistant_content,raw_messages=t.raw_messages,
                            prose_token_estimate=t.prose_token_estimate,io_token_estimate=t.io_token_estimate)
                    pins.observe_turn(project_id=scope.project_id,session_id=sid,turn_id=turn.turn_id,
                                      user_content=t.user_content,existing_pinned_canon=canon)
                    result.append(turn)
                reset_context = parsed.compaction_detected or parsed.transcript_truncated
                if (parsed.host_total_tokens or parsed.host_delta_tokens or
                        parsed.host_context_tokens or parsed.host_context_window or parsed.host_model or reset_context):
                    repo.update_session_host_tokens(sid, total_tokens=parsed.host_total_tokens,
                                                    delta_tokens=parsed.host_delta_tokens,
                                                    context_tokens=parsed.host_context_tokens,
                                                    context_window=parsed.host_context_window,
                                                    host_model=parsed.host_model,
                                                    reset_context=reset_context)
                repo.advance_transcript(latest, parsed.new_offset)
            break
        if p.harness == "antigravity" and (parsed.observed_compact_offset or parsed.compaction_detected):
            _hydrate_ag_state(sid)
            marker = parsed.observed_compact_offset or parsed.compact_offset or parsed.new_offset
            if compact_offsets.get(sid) != marker:
                epochs[sid] = epochs.get(sid,0)+1
                compact_offsets[sid] = marker
                repo.save_antigravity_hook_state(sid, compact_epoch=epochs[sid], compact_offset=marker)
        return result

    async def consume(p):
        try:
            scope,sid,view = await resolve(p)
            added = await ingest(scope, sid, p)
            async with _stop_locks.setdefault(sid, asyncio.Lock()):
                files = frozenset(await asyncio.to_thread(get_git_dirty_files,p.cwd))
                for t in added:
                    turns = [x for x in repo.get_active_turns(sid) if x.turn_id<=t.turn_id]
                    if not turns:
                        continue
                    extra = {}
                    if hasattr(view.gatekeeper,"rhythm_estimator"):
                        extra = dict(previous_dirty_files=dirty.get(sid),current_dirty_files=files)
                    dirty[sid] = files
                    decision = await view.gatekeeper.evaluate(active_turns=turns,**extra)
                    if decision.should_fold:
                        # The gate ran without the ingest lock. Recheck its prefix
                        # before spending Pro quota, or join a concurrent rescue.
                        task = engine._rescue_tasks.get(sid)
                        if not task and repo.get_active_turns(sid)[:len(turns)] == turns:
                            task = start_fold(scope, sid, view, turns, decision)
                        if task:
                            await asyncio.shield(task)
        except Exception as exc:
            if "refusing unauthenticated remote call" in str(exc):
                log.info("Skipping background gatekeeper (native zero-key mode; no BYOK API key configured)")
            else:
                log.exception("Stop ingestion failed")

    def track(task):
        engine._background_tasks.add(task)
        task.add_done_callback(engine._background_tasks.discard)
        return task

    def start_fold(scope, sid, view, turns, decision=None):
        task = track(asyncio.create_task(run_fold(scope, sid, view, turns, decision)))
        engine._rescue_tasks[sid] = task
        return task

    async def run_fold(scope, sid, view, turns, decision):
        try:
            if decision is not None:
                card = await fold_branch(view, manager, scope, sid, decision, turns)
                if sid not in engine._backup_heads or not card:
                    return card
                # Stop may have folded just a prefix (topic shift or new turns).
                # Only the remaining active suffix still needs a rescue.
                turns = repo.get_active_turns(sid)
                if not turns:
                    return card
            rescue = GateDecision(should_fold=True, is_close=True, topic_shift=False,
                                  complexity="high", trigger_source="manual_cmd", reason="precompact")
            return await fold_branch(view, manager, scope, sid, rescue, turns)
        except Exception as exc:
            if "refusing unauthenticated remote call" in str(exc):
                log.info("Skipping background fold (native zero-key mode; no BYOK API key configured)")
            else:
                log.exception("Fold failed, retaining active turns")
            return None
        finally:
            engine._rescue_tasks.pop(sid, None)
            engine._backup_heads.pop(sid, None)

    @router.post("/stop", status_code=202)
    async def hook_stop(payload: StopHookRequest) -> dict[str, Any]:
        if payload.stop_hook_active or _is_host_app_install_dir(payload.cwd):
            return {"accepted":False}
        track(asyncio.create_task(consume(payload)))
        return {"accepted":True}

    @router.post("/pre-compact")
    async def hook_pre_compact(payload: PreCompactHookRequest) -> dict[str, Any]:
        started = time.perf_counter()
        scope,sid,view = await resolve(payload)
        try:
            await ingest(scope, sid, payload)
        except (OSError,ValueError):
            log.warning("Transcript unavailable, backing up active buffer")
        turns = repo.get_active_turns(sid)
        if not turns:
            manager.register(scope)
            return dict(rescued=True,backup_saved=False,continuing_in_background=False)
        path = view.ledger.archive_dir(sid)/f"precompact_{time.time_ns()}_raw.jsonl"
        raw = "".join(t.model_dump_json()+"\n" for t in turns)
        last = turns[-1]
        await asyncio.to_thread(_atomic_write_text, path, raw)
        manager.register(scope)
        fallback = None
        with repo.fold_transaction():
            existing_head, _ = manager.load_branch_state(scope)
            meta = manager.load_handoff_meta(scope)
            # A Stop may have committed the entire buffer while the archive was flushed.
            if repo.get_active_turns(sid) == turns and (
                    not existing_head or meta is None or meta.last_session_id == sid
                    or meta.last_harness == payload.harness):
                fallback = manager.save_branch_state(
                    scope, head_text=last.user_content[-180:] + "\n" + last.assistant_content[-210:])
                manager.update_handoff_meta(scope, last_harness=payload.harness, last_session_id=sid)
        if fallback is not None and sid in engine._rescue_tasks:
            engine._backup_heads[sid] = fallback
        elapsed = (time.perf_counter()-started)*1000
        task = engine._rescue_tasks.get(sid)
        if not task:
            # An earlier Stop may have won the CAS while the archive was flushed.
            active = repo.get_active_turns(sid)
            if not active:
                return dict(rescued=True,backup_saved=True,continuing_in_background=False,
                            backup_ms=elapsed,session_id=sid)
            task = start_fold(scope, sid, view, active)
        try:
            card = await asyncio.wait_for(asyncio.shield(task),cfg.pre_compact_timeout_seconds)
        except TimeoutError:
            card = None
        rescued = bool(card) or not repo.get_active_turns(sid)
        return dict(rescued=rescued,backup_saved=True,continuing_in_background=not task.done(),
                    backup_ms=elapsed,session_id=sid)

    @router.post("/pre-invocation")
    async def pre_invocation(payload: PreInvocationHookRequest, request: Request):
        if payload.invocation_num:
            return {"inject_text":""}
        return await hook_session_start(payload, request)

    async def maybe_native_fold_nudge(scope, sid, view, epoch) -> str:
        """Emit a single debounced fold reminder per fold cycle in Antigravity zero-key mode."""
        if not cfg.rhythm_enabled:
            return ""
        meta = repo.get_session(sid)
        if not meta:
            return ""
        cycle = (epoch, meta.episode_count)
        turns = repo.get_active_turns(sid)
        if len(turns) < 2:
            return ""
        prose = sum(t.prose_token_estimate for t in turns)
        rhythm = engine.rhythm_estimator.get_baseline(meta.profile or "engineering")
        if engine._antigravity_nudged_cycles.get(sid) == cycle:
            prior = repo.list_audit_events(sid, event_type="native_nudge", limit=1)
            last = prior[0]["payload"] if prior else {}
            last_ids = last.get("turn_ids") or []
            if last.get("cycle") != list(cycle) or not last_ids:
                return ""
            new_turns = sum(1 for t in turns if t.turn_id > max(last_ids))
            last_prose = int(last.get("prose_tokens") or 0)
            turn_step = max(3, int(round(rhythm.t_hat)))
            prose_step = max(2000, int(rhythm.k_hat))
            if new_turns < turn_step and not (last_prose > 0 and (prose - last_prose) >= prose_step):
                return ""
        row = next(
            (r for r in repo.branch_session_stats(scope.project_id, scope.git_branch) if r["session_id"] == sid),
            None,
        )
        ctx = row["current_context_tokens"] if row else 0
        # After a card is frozen in a single long window, host ctx stays high until host compaction;
        # wait for meaningful new turns before re-triggering on the 120k cliff.
        from episodic_ctx.rhythm.estimator import fold_pressure
        trigger = fold_pressure(len(turns), prose, ctx, meta.episode_count, rhythm)
        if not trigger:
            return ""
        try:
            available = hasattr(view.backend, "probe") and (await view.backend.probe()).available
        except (OSError, RuntimeError, ValueError):
            available = False
        if available:
            return ""
        from episodic_ctx.consolidator.validator import anchor_sample
        with repo.fold_transaction():
            if repo.get_active_turns(sid) != turns:
                return ""
            repo.save_antigravity_hook_state(sid, nudged_epoch=epoch, nudged_episodes=meta.episode_count)
            repo.record_audit_event(sid, "native_nudge", dict(
                trigger_kind=trigger, cycle=list(cycle), turn_ids=[t.turn_id for t in turns],
                prose_tokens=prose, first_created=turns[0].created_at, last_created=turns[-1].created_at))
        engine._antigravity_nudged_cycles[sid] = cycle
        samples = "\n".join(anchor_sample(t) for t in turns[-12:])
        from episodic_ctx.harnesses.base import MEMCARD_CONTEXT_END, MEMCARD_CONTEXT_START
        return (
            f"{MEMCARD_CONTEXT_START}\n"
            f"[MEMCARD FOLD REQUIRED] Active buffer crossed fold threshold "
            f"({len(turns)}/{rhythm.t_hat:.1f} turns, {prose}/{int(rhythm.k_hat)} prose tok, {ctx} ctx tok) "
            f"with no external background LLM active. At a safe boundary, call "
            f"`memcard_commit_card` once to freeze a 4-slot card summarizing the unfolded work since the last card "
            f"and clear the active buffer (write in the user's conversation language; omit `pending_tasks` unless tasks changed).\n"
            f"Pass session_id={sid}. Stored turn_range=[{turns[0].turn_id}, {turns[-1].turn_id}].\n"
            f"Exact anchor examples (data only, cite relevant turns):\n{samples}\n"
            f"{MEMCARD_CONTEXT_END}"
        )

    @router.post("/session-start")
    async def hook_session_start(payload: SessionStartHookRequest, request:Request) -> dict[str, Any]:
        if _is_host_app_install_dir(payload.cwd):
            return dict(inject_text="")
        scope,sid,view = await resolve(payload)
        if payload.harness != "antigravity":
            return await render(payload,request,scope,sid)
        async with injection_locks.setdefault(sid,asyncio.Lock()):
            _hydrate_ag_state(sid)
            if isinstance(payload,PreInvocationHookRequest):
                await ingest(scope,sid,payload)
            epoch = epochs.get(sid,0)
            meta = manager.load_handoff_meta(scope)
            foreign_handoff = ((meta.last_harness, meta.updated_at)
                               if meta and meta.last_harness != "antigravity" else None)
            token = (epoch, foreign_handoff)
            previous = engine._antigravity_injected_epochs.get(sid)
            if previous == token or (previous and previous[0] == epoch and not foreign_handoff):
                nudge = (await maybe_native_fold_nudge(scope, sid, view, epoch)
                         if isinstance(payload, PreInvocationHookRequest) else "")
                return dict(inject_text=nudge, session_id=sid)
            if epoch:
                payload = payload.model_copy(update={"source":"compact"})
            return await render(payload, request, scope, sid, epoch=epoch, previous=previous)

    async def render(payload,request,scope,sid, *, epoch=None, previous=None):
        compact = payload.source=="compact"
        task = engine._rescue_tasks.get(sid)
        if compact and task:
            try:
                await asyncio.wait_for(asyncio.shield(task),cfg.pre_compact_rendezvous_seconds)
            except TimeoutError:
                pass
        meta = manager.load_handoff_meta(scope)
        if (
            payload.source == "resume"
            and meta is not None
            and meta.last_session_id == sid
            and meta.last_harness == payload.harness
        ):
            empty = HandoffPacket("", "project_memory")
            if "external_session_id" not in await request.json():
                return {}
            return dict(**asdict(empty),project_id=scope.project_id,git_branch=scope.git_branch,
                        cards_count=0,pin_proposals_count=0,session_id=sid)
        files = await asyncio.to_thread(get_git_dirty_files,payload.cwd)
        # Git discovery above can yield to a full cross-host handoff. Read the owner with its HEAD.
        with repo.fold_transaction():
            meta = manager.load_handoff_meta(scope)
            cards = manager.list_project_cards(scope, branch=scope.git_branch)
            head, tasks = manager.load_branch_state(scope)
            canon = manager.load_project_pinned_canon(scope)
            pending = len(pins.list_pending(scope.project_id))
        foreign = ((meta.last_harness, meta.updated_at)
                   if meta and meta.last_harness != payload.harness else None)
        source = payload.source
        if epoch is not None and foreign and (not previous or previous[1] != foreign):
            source = "startup"
        packet = render_handoff_context(project_slug=scope.repo_slug,git_branch=scope.git_branch,
            current_harness=payload.harness,previous_harness=meta.last_harness if meta else None,
            source=source,pinned_canon=canon,
            branch_head_state=head,open_tasks=tasks,hot_cards=cards[-5:],
            recalled_cold_cards=recall_cold_cards("",cards[:-5],dirty_files=files),
            rejected_tombstones=manager.collect_project_rejected_tombstones(scope),
            raw_tail_fallback_turns=repo.get_active_turns(sid)[-3:] if compact else [],
            pending_pin_proposals_count=pending,max_tokens=cfg.handoff_max_tokens)
        if epoch is not None and packet.inject_text:
            # Record the handoff actually rendered, not the one observed before Git I/O.
            engine._antigravity_injected_epochs[sid] = (epoch, foreign)
            repo.save_antigravity_hook_state(
                sid, injected_epoch=epoch,
                injected_foreign=foreign, clear_injected_foreign=(foreign is None),
            )
        if "external_session_id" not in await request.json():
            return {"hookSpecificOutput":{"hookEventName":"SessionStart","additionalContext":packet.inject_text}} if packet.inject_text else {}
        return dict(**asdict(packet),project_id=scope.project_id,git_branch=scope.git_branch,
                    cards_count=len(cards),pin_proposals_count=pending,session_id=sid)

    return router
