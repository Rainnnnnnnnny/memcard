"""Unified single-transaction prefix archive & decoupled branch-state commit kernel (v0.4.0 M1).

Locked Invariants:
- `commit_folded_prefix()` is strictly synchronous and executes inside a single
  `ledger.transaction()` / `repo.fold_transaction()` with ZERO `await`.
- Content-level CAS verifies ALL `dependency_turns` (including unarchived decision/cue suffix
  turns such as T6 invalidating T1-T5) before allocating an episode ID or writing any file.
- Archiving an immutable `EpisodeCard` is strictly decoupled from publishing shared Branch HEAD,
  `handoff_meta` ownership, `head_synced_up_to_episode` cursor, and `PendingTask` mutations.
- Task merges enforce R10: never reopen completed (`done`) tasks, never recreate deleted tasks
  (including rephrased duplicates), and hard-forbid whole-table replacement when
  `allow_replace_tasks=False`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Sequence

from episodic_ctx.harnesses.base import is_turn_closed, select_safe_prefix
from episodic_ctx.models import EpisodeCard, PendingTask, Turn
from episodic_ctx.storage.file_ledger import (
    DEFAULT_MAX_OPEN_TASKS,
    MODEL_TASK_LIMIT,
    FileLedger,
    capped_tasks,
    merge_pending_tasks,
    task_key,
)
from episodic_ctx.storage.scope import BranchHandoffMeta, ProjectScope, ScopeManager, text_sha256
from episodic_ctx.storage.sqlite_repo import SQLiteRepository

__all__ = [
    "PrefixSnapshot",
    "PrefixCommitResult",
    "capture_prefix_snapshot",
    "commit_folded_prefix",
    "compute_tasks_digest",
    "compute_turn_digest",
    "compute_turns_digest",
    "is_turn_closed",
    "merge_tasks_r10_safe",
    "select_safe_prefix",
]

_STOP_TOKENS = frozenset({
    "the", "a", "an", "to", "for", "of", "and", "in", "on", "with", "by", "at", "from",
    "is", "are", "be", "this", "that", "please", "task", "todo", "issue", "problem", "bug",
    "请", "需要", "任务", "待办", "问题", "一下", "进行", "继续",
})


def compute_turn_digest(turn: Turn) -> str:
    """Compute a deterministic content digest covering turn identity, text, raw_messages, and active state."""
    payload = {
        "turn_id": int(turn.turn_id),
        "session_id": turn.session_id,
        "user_content": turn.user_content,
        "assistant_content": turn.assistant_content,
        "raw_messages": turn.raw_messages,
        "source_kind": turn.source_kind,
        "continued_from_episode": turn.continued_from_episode,
        "episode_id": turn.episode_id,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_turns_digest(turns: Sequence[Turn]) -> str:
    """Compute a stable order-sensitive content digest over a sequence of turns."""
    digests = [compute_turn_digest(t) for t in turns]
    encoded = json.dumps(digests, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_tasks_digest(tasks: Sequence[PendingTask]) -> str:
    """Compute a stable digest over the full pending/done task list."""
    rows = [
        [t.id, t.text, t.priority, t.status, t.source_turn]
        for t in tasks
    ]
    encoded = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class PrefixSnapshot:
    """Immutable pre-commit snapshot pinning archive scope, decision dependencies, and branch baseline."""

    session_id: str
    archive_turns: tuple[Turn, ...]
    dependency_turns: tuple[Turn, ...]
    archive_turn_ids: tuple[int, ...]
    dependency_turn_ids: tuple[int, ...]
    archive_digest: str
    dependency_digest: str
    target_turn_ids: tuple[int, ...] = ()
    baseline_history_epoch: int | None = None
    baseline_correction_seq: int = 0
    baseline_head_text: str = ""
    baseline_head_sha256: str = ""
    baseline_tasks: tuple[PendingTask, ...] = ()
    baseline_tasks_sha256: str = ""
    baseline_handoff_meta: BranchHandoffMeta | None = None
    baseline_session_snapshot: str = ""

    def to_payload(self) -> dict[str, Any]:
        """Serialize snapshot constraints for HTTP / offline-fallback bridge calls."""
        return {
            "session_id": self.session_id,
            "up_to_turn_id": self.archive_turn_ids[-1] if self.archive_turn_ids else None,
            "archive_turn_ids": list(self.archive_turn_ids),
            "dependency_turn_ids": list(self.dependency_turn_ids),
            "expected_archive_digest": self.archive_digest,
            "expected_dependency_digest": self.dependency_digest,
            "target_turn_ids": list(self.target_turn_ids),
            "baseline_correction_seq": self.baseline_correction_seq,
            "baseline_history_epoch": self.baseline_history_epoch,
            "expected_head_sha256": self.baseline_head_sha256,
            "expected_tasks_sha256": self.baseline_tasks_sha256,
            "baseline_tasks": [t.model_dump(mode="json") for t in self.baseline_tasks],
            "baseline_handoff_meta": asdict(self.baseline_handoff_meta) if self.baseline_handoff_meta else None,
        }


@dataclass(frozen=True)
class PrefixCommitResult:
    """Structured outcome of `commit_folded_prefix()`."""

    status: Literal["committed", "stale_snapshot", "conflict", "empty"]
    card: EpisodeCard | None = None
    head_published: bool = False
    tasks_updated: bool = False
    head_text: str = ""
    tasks: list[PendingTask] = field(default_factory=list)
    has_newer_unarchived_turns: bool = False
    reason: str = ""
    head_synced_up_to_episode: str = ""


def capture_prefix_snapshot(
    repo: SQLiteRepository,
    session_id: str,
    *,
    archive_turns: Sequence[Turn],
    dependency_turns: Sequence[Turn] | None = None,
    target_turn_ids: Sequence[int] | None = None,
    manager: ScopeManager | None = None,
    scope: ProjectScope | None = None,
    session_snapshot: str = "",
) -> PrefixSnapshot:
    """Capture content-level turn digests and branch baseline state prior to consolidation."""
    arch = tuple(archive_turns)
    deps = tuple(dependency_turns) if dependency_turns is not None else arch
    if len(deps) < len(arch) or tuple(t.turn_id for t in deps[:len(arch)]) != tuple(t.turn_id for t in arch):
        raise ValueError("archive_turns must be a contiguous prefix of dependency_turns")

    correction_seq = 0
    head_text = ""
    head_sha = text_sha256("")
    tasks: tuple[PendingTask, ...] = ()
    tasks_sha = compute_tasks_digest(())
    handoff_meta: BranchHandoffMeta | None = None
    if manager is not None and scope is not None:
        with repo.fold_transaction():
            from .corrections import sequence
            correction_seq = sequence(repo,scope,session_id)
            head_text, loaded_tasks = manager.load_branch_state(scope)
            head_sha = text_sha256(head_text)
            tasks = tuple(loaded_tasks)
            tasks_sha = compute_tasks_digest(tasks)
            handoff_meta = manager.load_handoff_meta(scope)

    return PrefixSnapshot(
        session_id=session_id,
        archive_turns=arch,
        dependency_turns=deps,
        archive_turn_ids=tuple(t.turn_id for t in arch),
        dependency_turn_ids=tuple(t.turn_id for t in deps),
        archive_digest=compute_turns_digest(arch),
        dependency_digest=compute_turns_digest(deps),
        target_turn_ids=tuple(int(tid) for tid in target_turn_ids) if target_turn_ids is not None else (),
        baseline_history_epoch=repo.history_epoch(session_id),
        baseline_correction_seq=correction_seq,
        baseline_head_text=head_text,
        baseline_head_sha256=head_sha,
        baseline_tasks=tasks,
        baseline_tasks_sha256=tasks_sha,
        baseline_handoff_meta=handoff_meta,
        baseline_session_snapshot=session_snapshot,
    )


def _task_similarity_tokens(text: str) -> set[str]:
    """Extract normalized word & CJK tokens for rephrased deleted/done task matching."""
    low = text.lower()
    ascii_words = [w for w in re.findall(r"[a-z0-9_]+", low) if len(w) >= 2 and w not in _STOP_TOKENS]
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", low)
    tokens: set[str] = set(ascii_words)
    for run in cjk_runs:
        cleaned = run
        for stop in ("请", "需要", "任务", "待办", "问题", "一下", "进行", "继续", "处理", "修复"):
            if len(cleaned) > len(stop) + 1:
                cleaned = cleaned.replace(stop, "")
        if len(cleaned) <= 2:
            if cleaned:
                tokens.add(cleaned)
        else:
            for i in range(len(cleaned) - 1):
                tokens.add(cleaned[i:i + 2])
    return tokens


def _matches_protected_task(candidate_text: str, protected_tasks: Sequence[PendingTask]) -> bool:
    """Return True if `candidate_text` duplicates or rephrases any protected (deleted/done) task."""
    cand_key = task_key(candidate_text)
    if not cand_key:
        return True
    cand_tokens = _task_similarity_tokens(candidate_text)
    for protected in protected_tasks:
        prot_key = task_key(protected.text)
        if not prot_key:
            continue
        if cand_key == prot_key:
            return True
        if len(cand_key) >= 4 and len(prot_key) >= 4 and (cand_key in prot_key or prot_key in cand_key):
            return True
        prot_tokens = _task_similarity_tokens(protected.text)
        if not cand_tokens or not prot_tokens:
            continue
        overlap = len(cand_tokens & prot_tokens)
        union = len(cand_tokens | prot_tokens)
        min_len = min(len(cand_tokens), len(prot_tokens))
        if overlap >= 2 and (overlap / union >= 0.45 or overlap / min_len >= 0.65):
            return True
    return False


def merge_tasks_r10_safe(
    *,
    baseline_tasks: Sequence[PendingTask],
    current_tasks: Sequence[PendingTask],
    incoming: Sequence[PendingTask | str | dict[str, Any]],
    replace_requested: bool = False,
    allow_replace_tasks: bool = True,
    allow_model_pruning: bool = False,
    cap_silently: bool = False,
    baseline_tasks_sha256: str | None = None,
) -> list[PendingTask]:
    """Merge incoming tasks under strict R10 protection.

    Invariants:
    - Never reopen a task already marked `done` in `current_tasks`.
    - Never recreate a task deleted between `baseline_tasks` and `current_tasks` (exact or rephrased).
    - Hard-forbid whole-table replacement when `allow_replace_tasks=False` or when tasks changed
      concurrently since snapshot time.
    """
    curr_list = list(current_tasks)
    base_list = list(baseline_tasks)
    parsed_incoming = capped_tasks(list(incoming), max_open=max(DEFAULT_MAX_OPEN_TASKS, len(incoming) + 1))

    expected_sha = baseline_tasks_sha256 if baseline_tasks_sha256 is not None else compute_tasks_digest(base_list)
    tasks_unchanged = compute_tasks_digest(curr_list) == expected_sha

    if replace_requested and allow_replace_tasks and tasks_unchanged:
        result = capped_tasks(parsed_incoming, max_open=DEFAULT_MAX_OPEN_TASKS + len(parsed_incoming))
        if sum(t.status == "open" for t in result) > DEFAULT_MAX_OPEN_TASKS:
            raise ValueError(f"Open task limit ({DEFAULT_MAX_OPEN_TASKS}) reached")
        return result

    curr_by_key = {task_key(t.text): t for t in curr_list}
    done_tasks = [t for t in curr_list if t.status == "done"]
    done_keys = {task_key(t.text) for t in done_tasks}

    if (
        allow_model_pruning
        and allow_replace_tasks
        and tasks_unchanged
        and sum(t.status == "open" for t in curr_list) <= MODEL_TASK_LIMIT
    ):
        inc_keys = {task_key(t.text) for t in parsed_incoming}
        retained = [t for t in curr_list if t.status == "done" or task_key(t.text) in inc_keys]
        additions = [
            t for t in parsed_incoming
            if t.status == "open"
            and task_key(t.text) not in done_keys
            and not _matches_protected_task(t.text, done_tasks)
        ]
        merged = merge_pending_tasks(retained, additions, max_open=len(retained) + len(additions))
        if sum(t.status == "open" for t in merged) > DEFAULT_MAX_OPEN_TASKS:
            raise ValueError(f"Open task limit ({DEFAULT_MAX_OPEN_TASKS}) reached")
        return merged

    base_by_key = {task_key(t.text): t for t in base_list}
    deleted_tasks = [t for t in base_list if task_key(t.text) not in curr_by_key]
    protected = [*deleted_tasks, *done_tasks]
    known_keys = set(curr_by_key.keys()) | set(base_by_key.keys())

    additions: list[PendingTask] = []
    seen_additions: set[str] = set()
    room = (
        max(0, DEFAULT_MAX_OPEN_TASKS - sum(t.status == "open" for t in curr_list))
        if cap_silently
        else None
    )
    for task in parsed_incoming:
        if task.status != "open":
            continue
        if room is not None and room <= 0:
            break
        key = task_key(task.text)
        if not key or key in known_keys or key in seen_additions:
            continue
        if _matches_protected_task(task.text, protected):
            continue
        seen_additions.add(key)
        additions.append(task)
        if room is not None:
            room -= 1

    if not additions:
        return curr_list

    merged = merge_pending_tasks(curr_list, additions, max_open=len(curr_list) + len(additions))
    if sum(t.status == "open" for t in merged) > DEFAULT_MAX_OPEN_TASKS:
        raise ValueError(f"Open task limit ({DEFAULT_MAX_OPEN_TASKS}) reached")
    return merged


def commit_folded_prefix(
    *,
    repo: SQLiteRepository,
    ledger: FileLedger,
    snapshot: PrefixSnapshot,
    card_builder: Callable[[str, list[Turn]], EpisodeCard],
    manager: ScopeManager | None = None,
    scope: ProjectScope | None = None,
    boundary_damping_next: bool = False,
    allow_head_publish: bool = True,
    allow_replace_tasks: bool = True,
    replace_tasks: bool = False,
    allow_model_pruning: bool = False,
    proposed_head_text: str | None = None,
    proposed_tasks: Sequence[PendingTask | str | dict[str, Any]] | None = None,
    session_head_updater: Callable[[EpisodeCard, list[Turn], bool], None] | None = None,
    post_archive_hook: Callable[[EpisodeCard, list[Turn], bool], None] | None = None,
    backup_head_state: tuple[str, list[PendingTask]] | None = None,
    active_lease_id: str | None = None,
    enforce_safe_prefix: bool = False,
    harness: str | None = None,
    corrections=None, correction_kind="enhanced_fold", integrity_issues=(),
    pre_commit_check: Callable[[list[Turn]], str | None] | None = None,
) -> PrefixCommitResult:
    """Atomically verify dependency content CAS, freeze card + raw archive, and conditionally publish HEAD/Tasks.

    Runs entirely synchronously inside a single `ledger.transaction()` (0 `await`).
    """
    if not snapshot.archive_turn_ids:
        return PrefixCommitResult(status="empty", reason="empty_archive_turns")

    sid = snapshot.session_id
    archive_ids = list(snapshot.archive_turn_ids)
    dep_ids = list(snapshot.dependency_turn_ids)

    with ledger.transaction():
        meta = repo.get_session(sid)
        if meta is None:
            return PrefixCommitResult(status="stale_snapshot", reason="missing_session")
        if meta.is_internal_worker:
            raise ValueError("Internal worker session cannot commit cards directly")

        # Step 1: Dependency content-level CAS verification (R01, R02, R03, R04, R24)
        current_active = repo.get_active_turns(sid)

        def _stale(reason: str) -> PrefixCommitResult:
            repo.record_audit_event(
                sid,
                "cas_discarded",
                {"turn_ids": archive_ids, "dependencies": dep_ids, "reason": reason},
            )
            cur_head = snapshot.baseline_head_text
            cur_tasks = list(snapshot.baseline_tasks)
            cur_synced = snapshot.baseline_handoff_meta.head_synced_up_to_episode if snapshot.baseline_handoff_meta else ""
            if manager is not None and scope is not None:
                cur_head, cur_tasks = manager.load_branch_state(scope)
                cur_meta = manager.load_handoff_meta(scope)
                cur_synced = cur_meta.head_synced_up_to_episode if cur_meta else ""
            return PrefixCommitResult(
                status="stale_snapshot",
                card=None,
                head_published=False,
                tasks_updated=False,
                head_text=cur_head,
                tasks=list(cur_tasks),
                reason=reason,
                head_synced_up_to_episode=cur_synced,
            )

        if len(current_active) < len(dep_ids):
            return _stale("active_turns_changed")

        current_dep = current_active[:len(dep_ids)]
        current_archive = current_active[:len(archive_ids)]

        if [t.turn_id for t in current_dep] != dep_ids or [t.turn_id for t in current_archive] != archive_ids:
            return _stale("turn_sequence_mismatch")

        if compute_turns_digest(current_dep) != snapshot.dependency_digest:
            return _stale("dependency_digest_mismatch")

        if compute_turns_digest(current_archive) != snapshot.archive_digest:
            return _stale("archive_digest_mismatch")

        # Preserve the established cause for changed evidence. Equal-content
        # replacements still invalidate an in-flight snapshot across rollback.
        if snapshot.baseline_history_epoch is not None and repo.history_epoch(sid) != snapshot.baseline_history_epoch:
            return _stale("history_epoch_changed")

        if enforce_safe_prefix:
            effective_harness = harness or meta.source_harness
            if len(select_safe_prefix(current_archive, harness=effective_harness)) != len(current_archive):
                return _stale("unsafe_unclosed_prefix")

        if pre_commit_check is not None:
            blocked_reason = pre_commit_check(current_archive)
            if blocked_reason:
                return _stale(blocked_reason)

        # Step 2: Atomic episode archive + CAS mark folded (file undo journal active on any exception)
        ep_id = repo.next_episode_id(sid)
        card = card_builder(ep_id, current_archive)
        saved = ledger.save_episode(card, current_archive)
        cas_ok = (
            repo.cas_mark_turns_folded(sid, archive_ids, ep_id, boundary_damping_next=True)
            if boundary_damping_next
            else repo.cas_mark_turns_folded(sid, archive_ids, ep_id)
        )
        if not cas_ok:
            raise RuntimeError("Turn conflict inside reserved fold transaction")

        from .fold_lease import supersede_overlapping_leases
        supersede_overlapping_leases(repo, sid, archive_ids, exclude_lease_id=active_lease_id)

        # Determine whether newer unincluded normal user turns remain active after archiving
        remaining_active = repo.get_active_turns(sid)
        dep_id_set = set(dep_ids)
        has_newer_unarchived_turns = any(
            t.turn_id not in dep_id_set and t.source_kind != "late_continuation"
            for t in remaining_active
        )

        from episodic_ctx.consolidator.validator import HARD_INTEGRITY_ISSUES
        reason = "integrity_failed" if HARD_INTEGRITY_ISSUES.intersection(integrity_issues) else ""
        if manager is not None and scope is not None:
            from .corrections import affected, extract, state
            if proposed_tasks:
                capped_tasks(proposed_tasks,max_open=len(proposed_tasks))
            newer_turns = [
                t for t in remaining_active
                if t.turn_id not in dep_id_set and t.source_kind != "late_continuation"
            ]
            created_ids = set(
                extract(
                    manager,
                    scope,
                    current_archive,
                    corrections,
                    kind=correction_kind,
                    base=snapshot.baseline_correction_seq,
                    newer_turns=newer_turns,
                )
                or ()
            )
            decisions = state(manager,scope,sid)
            concurrent_active = [
                r for r in decisions["active"]
                if r["seq"] > snapshot.baseline_correction_seq and r["correction_id"] not in created_ids
            ]
            proposed = [*saved.confirmed,proposed_head_text or saved.topic,
                        *(str(getattr(t,"text",t)) for t in proposed_tasks or [])]
            if concurrent_active and any(affected(concurrent_active,text) for text in proposed):
                reason = "superseded_by_correction"
                repo.record_audit_event(sid,"stale_publish_blocked",dict(
                    baseline=snapshot.baseline_correction_seq,current=decisions["correction_seq"],episode_id=ep_id))
        if reason:
            allow_head_publish = False
        if not reason and session_head_updater is not None:
            session_head_updater(saved, current_archive, has_newer_unarchived_turns)

        # Step 3 & Step 4: Decoupled Branch HEAD / Tasks / Owner / head_synced_up_to_episode cursor (R09, R10)
        head_published = False
        tasks_updated = False
        final_head = snapshot.baseline_head_text
        final_tasks = list(snapshot.baseline_tasks)
        synced_ep = ""

        if manager is not None and scope is not None:
            curr_head, curr_tasks = manager.load_branch_state(scope)
            current_owner = manager.load_handoff_meta(scope)
            final_head = curr_head
            final_tasks = list(curr_tasks)
            synced_ep = current_owner.head_synced_up_to_episode if current_owner else ""

            if allow_head_publish:
                is_backup = (
                    backup_head_state is not None
                    and (curr_head, curr_tasks) == backup_head_state
                    and current_owner is not None
                    and current_owner.last_session_id == sid
                )
                head_unchanged = (
                    (
                        text_sha256(curr_head) == snapshot.baseline_head_sha256
                        and current_owner == snapshot.baseline_handoff_meta
                    )
                    or is_backup
                )
                can_publish_head = (not has_newer_unarchived_turns) and head_unchanged

                if can_publish_head:
                    new_head = (proposed_head_text or "").strip() or saved.topic
                    if proposed_tasks is not None:
                        if len(proposed_tasks) == 0 and not replace_tasks and not allow_model_pruning:
                            merged_tasks = list(curr_tasks)
                        else:
                            merged_tasks = merge_tasks_r10_safe(
                                baseline_tasks=snapshot.baseline_tasks,
                                current_tasks=curr_tasks,
                                incoming=proposed_tasks,
                                replace_requested=replace_tasks,
                                allow_replace_tasks=allow_replace_tasks,
                                allow_model_pruning=allow_model_pruning,
                                cap_silently=allow_model_pruning,
                                baseline_tasks_sha256=snapshot.baseline_tasks_sha256 if not is_backup else compute_tasks_digest(curr_tasks),
                            )
                        tasks_updated = merged_tasks != curr_tasks
                        final_head, final_tasks = manager.save_branch_state(
                            scope,
                            head_text=new_head,
                            tasks=merged_tasks,
                        )
                    else:
                        final_head, final_tasks = manager.save_branch_state(
                            scope,
                            head_text=new_head,
                        )
                    updated_owner = manager.update_handoff_meta(
                        scope,
                        last_harness=saved.source_harness,
                        last_session_id=sid,
                        head_synced_up_to_episode=ep_id,
                        head_synced_session_id=sid,
                    )
                    head_published = True
                    synced_ep = updated_owner.head_synced_up_to_episode
                elif not has_newer_unarchived_turns and proposed_tasks:
                    # Archive-only HEAD (another harness/user updated HEAD concurrently):
                    # only merge genuinely new open tasks that pass strict R10 protection; never overwrite HEAD or owner.
                    merged_tasks = merge_tasks_r10_safe(
                        baseline_tasks=snapshot.baseline_tasks,
                        current_tasks=curr_tasks,
                        incoming=proposed_tasks,
                        replace_requested=False,
                        allow_replace_tasks=False,
                        allow_model_pruning=False,
                        cap_silently=allow_model_pruning,
                        baseline_tasks_sha256=snapshot.baseline_tasks_sha256,
                    )
                    if merged_tasks != curr_tasks:
                        final_head, final_tasks = manager.save_branch_state(
                            scope,
                            tasks=merged_tasks,
                        )
                        tasks_updated = True

            # Record the original verdict in the index, outside editable card files.
            # A later hook may publish only an intentionally deferred, valid lease.
            from .rollover import head_baseline
            eligibility = "published" if head_published else "manual"
            if HARD_INTEGRITY_ISSUES.intersection(integrity_issues):
                eligibility = "integrity_failed"
            elif reason:
                eligibility = reason
            elif active_lease_id and not has_newer_unarchived_turns and snapshot.baseline_head_sha256:
                eligibility = "deferred"
            with repo._connect() as db:
                db.execute("""UPDATE episodes SET head_eligibility=?,head_baseline=?,head_source_revision=?
                    WHERE session_id=? AND episode_id=?""",
                    (eligibility, head_baseline(snapshot.baseline_head_sha256, snapshot.baseline_handoff_meta),
                     saved.revision, sid, ep_id))

        if post_archive_hook is not None:
            post_archive_hook(saved, current_archive, head_published)

        return PrefixCommitResult(
            status="committed", reason=reason,
            card=saved,
            head_published=head_published,
            tasks_updated=tasks_updated,
            head_text=final_head,
            tasks=list(final_tasks),
            has_newer_unarchived_turns=has_newer_unarchived_turns,
            head_synced_up_to_episode=synced_ep,
        )
