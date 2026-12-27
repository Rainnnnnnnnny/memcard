"""Durable bounded capabilities for archive-only folds. No process-local authority."""
from datetime import datetime, timedelta, timezone
from dataclasses import asdict
import hashlib
import json
import secrets

from episodic_ctx.models import GateDecision, utc_now_iso
from .rollover import _scope, _session

MAX_LEASE_VALIDATION_ATTEMPTS = 2


class LeaseValidationError(ValueError):
    """Structured 422 error raised when a lease commit violates severe integrity rules."""

    def __init__(self, detail: dict) -> None:
        self.detail = detail
        super().__init__(json.dumps(detail, ensure_ascii=False))


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS fold_leases(
        lease_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, git_branch TEXT NOT NULL,
        task_track TEXT NOT NULL DEFAULT '', source_harness TEXT NOT NULL,
        mother_sid TEXT NOT NULL, worker_sid TEXT NOT NULL DEFAULT '',
        archive_turn_ids_json TEXT NOT NULL, dependency_turn_ids_json TEXT NOT NULL,
        archive_digest TEXT NOT NULL, dependency_digest TEXT NOT NULL,
        baseline_head_sha256 TEXT NOT NULL DEFAULT '', baseline_tasks_sha256 TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'ISSUED', created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
        claimed_at TEXT NOT NULL DEFAULT '', completed_at TEXT NOT NULL DEFAULT '',
        committed_episode_id TEXT NOT NULL DEFAULT '', result_payload_hash TEXT NOT NULL DEFAULT '',
        result_summary_json TEXT NOT NULL DEFAULT '', failure_reason TEXT NOT NULL DEFAULT '',
        history_epoch INTEGER NOT NULL DEFAULT 0, episode_count INTEGER NOT NULL DEFAULT 0,
        retry_nudged INTEGER NOT NULL DEFAULT 0,
        claim_deadline_at TEXT NOT NULL DEFAULT '',
        validation_attempts INTEGER NOT NULL DEFAULT 0)""")
    existing_cols = {row[1] for row in db.execute("PRAGMA table_info(fold_leases)")}
    for col_def in (
        "dispatch_sid TEXT NOT NULL DEFAULT ''",
        "claim_deadline_at TEXT NOT NULL DEFAULT ''",
        "baseline_correction_seq INTEGER NOT NULL DEFAULT 0",
        "baseline_owner_json TEXT NOT NULL DEFAULT ''",
        "validation_attempts INTEGER NOT NULL DEFAULT 0",
    ):
        if col_def.split()[0] not in existing_cols:
            db.execute(f"ALTER TABLE fold_leases ADD COLUMN {col_def}")
    db.execute("""CREATE INDEX IF NOT EXISTS lease_scope
        ON fold_leases(project_id,git_branch,status,expires_at)""")
    db.execute("""CREATE INDEX IF NOT EXISTS lease_mother
        ON fold_leases(mother_sid,status,expires_at)""")
    expire(db, utc_now_iso())


def _normalize_utc(now=None):
    dt = now or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def expire(db, now, *, exclude=None):
    # Stage 1: unclaimed ISSUED leases past mother Stop + 10s close cleanly as SKIPPED (no backoff penalty).
    db.execute("""UPDATE fold_leases SET status='SKIPPED', completed_at=claim_deadline_at,
        failure_reason='unclaimed_after_stop'
        WHERE status='ISSUED' AND claim_deadline_at<>'' AND claim_deadline_at<=?
        AND lease_id<>?""", (now, exclude or ""))
    # Stage 2: overall TTL expiration for ISSUED / CLAIMED leases.
    db.execute("""UPDATE fold_leases SET status='EXPIRED', completed_at=expires_at,
        failure_reason='timeout' WHERE status IN ('ISSUED','CLAIMED') AND expires_at<=?
        AND lease_id<>?""", (now, exclude or ""))


def mark_mother_stopped(repo, sid, *, grace_seconds=60, now=None):
    """Arm Stage-1 fast-close deadline (Stop + grace_seconds) on any unclaimed ISSUED lease."""
    now_dt = _normalize_utc(now)
    deadline = (now_dt + timedelta(seconds=max(0, grace_seconds))).isoformat()
    with repo.fold_transaction(), repo._connect() as db:
        expire(db, now_dt.isoformat())
        db.execute("""UPDATE fold_leases SET claim_deadline_at=?
            WHERE COALESCE(NULLIF(dispatch_sid,''),mother_sid)=? AND status='ISSUED' AND claim_deadline_at=''""",
            (deadline, sid))


def supersede_stale_history(db, sid, current_epoch):
    db.execute("""UPDATE fold_leases SET status='SUPERSEDED', completed_at=?, failure_reason='history_changed'
        WHERE mother_sid=? AND status IN ('ISSUED','CLAIMED') AND history_epoch<>?""",
        (utc_now_iso(), sid, current_epoch))


def active_id(repo, sid, *, claimed_only=False):
    epoch = repo.history_epoch(sid)
    now = utc_now_iso()
    with repo._connect() as db:
        if claimed_only:
            row = db.execute("""SELECT lease_id FROM fold_leases WHERE mother_sid=?
                AND status='CLAIMED' AND expires_at>? AND history_epoch=?""",
                (sid, now, epoch)).fetchone()
        else:
            row = db.execute("""SELECT lease_id FROM fold_leases WHERE mother_sid=?
                AND status IN ('ISSUED','CLAIMED') AND expires_at>? AND history_epoch=?
                AND NOT (status='ISSUED' AND claim_deadline_at<>'' AND claim_deadline_at<=?)""",
                (sid, now, epoch, now)).fetchone()
        return row[0] if row else ""


def retry_state(db, meta, now, *, base_backoff=60, max_backoff=300, max_retries=3):
    """Return (blocked reason, one-shot reminder id). Caller holds the writer."""
    if max_retries < 1:
        raise ValueError("max_retries must be positive")
    now = _normalize_utc(now)
    expire(db, now.isoformat())
    epoch = db.execute("SELECT rewrite_epoch+(SELECT COUNT(*) FROM turns WHERE session_id=s.session_id AND rolled_back=1) FROM sessions s WHERE session_id=?",
                       (meta.session_id,)).fetchone()[0]
    supersede_stale_history(db, meta.session_id, epoch)
    rows = db.execute("""SELECT status,completed_at,episode_count,retry_nudged,lease_id
        FROM fold_leases WHERE mother_sid=? AND history_epoch=? AND status<>'SKIPPED' ORDER BY rowid DESC LIMIT ?""",
        (meta.session_id, epoch, max_retries)).fetchall()
    failures = 0
    for row in rows:
        if row["status"] in ("ISSUED", "CLAIMED"):
            return "mother_busy", ""
        if row["episode_count"] != meta.episode_count or row["status"] not in ("EXPIRED", "FAILED"):
            break
        failures += 1
    if not failures:
        return "", ""
    if failures >= max_retries:
        return "retry_limit", ""
    delay = min(max_backoff, base_backoff * 2 ** (failures - 1))
    completed = _normalize_utc(datetime.fromisoformat(rows[0]["completed_at"]))
    if (now - completed).total_seconds() < delay:
        return "backoff", ""
    return "", "" if rows[0]["retry_nudged"] else rows[0]["lease_id"]


def issue_lease(manager, scope, mother_sid, *, ttl_seconds=300, max_global_active=2, dispatch_sid="",
                now=None, base_backoff=60, max_backoff=300, max_retries=3):
    from .prefix_commit import capture_prefix_snapshot, select_safe_prefix

    repo = manager.repo
    with repo.fold_transaction(), repo._connect() as db:
        now = _normalize_utc(now)
        meta = _session(repo, scope, mother_sid)
        reason, _ = retry_state(db, meta, now, base_backoff=base_backoff,
                                max_backoff=max_backoff, max_retries=max_retries)
        if reason:
            return dict(status="refused", reason=reason)
        count = db.execute("SELECT COUNT(*) FROM fold_leases WHERE status IN ('ISSUED','CLAIMED')").fetchone()[0]
        if count >= min(2, max_global_active):
            return dict(status="refused", reason="global_limit")
        prefix = select_safe_prefix(repo.get_active_turns(mother_sid), harness=meta.source_harness)
        if not prefix:
            return dict(status="refused", reason="no_safe_prefix")
        snap = capture_prefix_snapshot(repo, mother_sid, archive_turns=prefix, manager=manager, scope=scope)
        key = "fls_" + secrets.token_hex(12)
        db.execute("""INSERT INTO fold_leases(lease_id,project_id,git_branch,task_track,source_harness,
            mother_sid,archive_turn_ids_json,dependency_turn_ids_json,archive_digest,dependency_digest,
            baseline_head_sha256,baseline_tasks_sha256,created_at,expires_at,history_epoch,episode_count,dispatch_sid,baseline_correction_seq,baseline_owner_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (key, *_scope(scope), meta.source_harness, mother_sid, json.dumps(snap.archive_turn_ids),
             json.dumps(snap.dependency_turn_ids), snap.archive_digest, snap.dependency_digest,
             snap.baseline_head_sha256, snap.baseline_tasks_sha256, now.isoformat(),
             (now + timedelta(seconds=ttl_seconds)).isoformat(), repo.history_epoch(mother_sid), meta.episode_count, dispatch_sid, snap.baseline_correction_seq,
             json.dumps(asdict(snap.baseline_handoff_meta) if snap.baseline_handoff_meta else None)))
        return dict(db.execute("SELECT * FROM fold_leases WHERE lease_id=?", (key,)).fetchone())


def _finish(db, key, status, reason):
    db.execute("""UPDATE fold_leases SET status=?,completed_at=?,failure_reason=?
        WHERE lease_id=? AND status IN ('ISSUED','CLAIMED')""", (status, utc_now_iso(), reason, key))


def supersede_overlapping_leases(repo, sid, archived_turn_ids, *, exclude_lease_id=None):
    with repo.fold_transaction(), repo._connect() as db:
        expire(db, utc_now_iso(), exclude=exclude_lease_id)
        for key, ids in db.execute("""SELECT lease_id,archive_turn_ids_json FROM fold_leases
                WHERE mother_sid=? AND status IN ('ISSUED','CLAIMED')""", (sid,)):
            if key != exclude_lease_id and set(archived_turn_ids).intersection(json.loads(ids)):
                _finish(db, key, "SUPERSEDED", "prefix_archived")


def _lookup(repo, db, scope, key, sid=None, *, replay=False):
    expire(db, utc_now_iso())
    if not isinstance(key, str) or not key.startswith("fls_"):
        raise ValueError("Invalid fold lease")
    row = db.execute("""SELECT * FROM fold_leases WHERE lease_id=? AND project_id=?
        AND git_branch=? AND task_track=?""", (key, *_scope(scope))).fetchone()
    if not row or (sid is not None and sid != row["mother_sid"]):
        raise ValueError("Invalid or out-of-scope fold lease")
    meta = _session(repo, scope, row["mother_sid"])
    if meta.source_harness != row["source_harness"]:
        raise ValueError("Fold lease harness mismatch")
    if replay and row["status"] == "COMMITTED":
        return row, ""
    if row["status"] not in ("ISSUED", "CLAIMED"):
        reason = f" ({row['failure_reason']})" if row["failure_reason"] else ""
        return row, f"Fold lease {row['status']}{reason}"
    if repo.history_epoch(row["mother_sid"]) != row["history_epoch"]:
        _finish(db, key, "SUPERSEDED", "history_changed")
        return row, "Fold lease SUPERSEDED (history_changed)"
    return row, ""


def fail_lease(repo, scope, lease_id, reason):
    with repo.fold_transaction(), repo._connect() as db:
        _, error = _lookup(repo, db, scope, lease_id)
        if not error:
            _finish(db, lease_id, "FAILED", reason)
    if error:
        raise ValueError(error)


def _snapshot(repo, row):
    from .prefix_commit import PrefixSnapshot

    from .scope import BranchHandoffMeta

    sid = row["mother_sid"]
    owner = json.loads(row["baseline_owner_json"] or "null")
    turns = repo.get_active_turns(sid)
    archive = tuple(json.loads(row["archive_turn_ids_json"]))
    deps = tuple(json.loads(row["dependency_turn_ids_json"]))
    return PrefixSnapshot(session_id=sid, archive_turn_ids=archive, dependency_turn_ids=deps,
        archive_turns=tuple(turns[:len(archive)]), dependency_turns=tuple(turns[:len(deps)]),
        archive_digest=row["archive_digest"], dependency_digest=row["dependency_digest"],
        baseline_history_epoch=row["history_epoch"], baseline_correction_seq=row["baseline_correction_seq"],
        baseline_handoff_meta=BranchHandoffMeta(**owner) if owner else None,
        # A pre-upgrade lease cannot establish the original owner's identity.
        baseline_head_sha256=row["baseline_head_sha256"] if row["baseline_owner_json"] else "",
        baseline_tasks_sha256=row["baseline_tasks_sha256"])


def claim_lease(repo, scope, lease_id, *, worker_sid="", session_id=None, ledger=None):
    from .prefix_commit import compute_turns_digest
    from episodic_ctx.consolidator.validator import anchor_sample
    from episodic_ctx.consolidator.error_stub import REJECTION_RULE, tool_events

    with repo.fold_transaction(), repo._connect() as db:
        row, error = _lookup(repo, db, scope, lease_id, session_id)
        if not error:
            if worker_sid and row["worker_sid"] and worker_sid != row["worker_sid"]:
                raise ValueError("Fold lease already claimed by another worker")
            snap = _snapshot(repo, row)
            for turns, ids, digest in ((snap.archive_turns, snap.archive_turn_ids, snap.archive_digest),
                                       (snap.dependency_turns, snap.dependency_turn_ids, snap.dependency_digest)):
                if tuple(t.turn_id for t in turns) != ids or compute_turns_digest(turns) != digest:
                    error = "stale_snapshot"
                    _finish(db, lease_id, "SUPERSEDED", error)
                    break
            if not error:
                now_dt = datetime.now(timezone.utc)
                claimed_expiry = (now_dt + timedelta(seconds=300)).isoformat()
                db.execute("""UPDATE fold_leases
                    SET status='CLAIMED',
                        claimed_at=CASE WHEN claimed_at='' THEN ? ELSE claimed_at END,
                        worker_sid=CASE WHEN worker_sid='' THEN ? ELSE worker_sid END,
                        claim_deadline_at='',
                        expires_at=CASE WHEN status='ISSUED' AND expires_at<? THEN ? ELSE expires_at END
                    WHERE lease_id=? AND status IN ('ISSUED','CLAIMED')""",
                    (now_dt.isoformat(), worker_sid, claimed_expiry, claimed_expiry, lease_id))
    # Raise after committing terminal state. Format the immutable copy outside the writer lock.
    if error:
        raise ValueError(error)
    return dict(lease_id=lease_id, session_id=snap.session_id,
        archive_turn_ids=list(snap.archive_turn_ids), dependency_turn_ids=list(snap.dependency_turn_ids),
        turn_range=[snap.archive_turn_ids[0], snap.archive_turn_ids[-1]],
        anchor_samples=[anchor_sample(t) for t in snap.archive_turns],
        turns=[dict(turn_id=t.turn_id, user_content=t.user_content, assistant_content=t.assistant_content,
                    source_kind=t.source_kind, tool_events=tool_events(t, ledger)) for t in snap.archive_turns],
        instructions="仅依据锁定轮次，引用 [T#] 原文，提取 confirmed、constraints、rejected、open_questions，"
                     "用相同 lease 提交 memcard_commit_card。" + REJECTION_RULE)


def commit_lease(manager, scope, args, slots, freeze):
    from fastapi.encoders import jsonable_encoder
    from episodic_ctx.consolidator.validator import HARD_INTEGRITY_ISSUES, IntegrityValidator, anchor_sample
    from .prefix_commit import compute_turns_digest

    repo = manager.repo
    key = args["lease"]
    canonical = json.dumps(slots.model_dump(), sort_keys=True, separators=(",", ":"))
    if args.get("corrections"):
        canonical += json.dumps(args["corrections"],sort_keys=True)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    validation_error = None
    with repo.fold_transaction(), repo._connect() as db:
        row, error = _lookup(repo, db, scope, key, args.get("session_id"), replay=True)
        if not error:
            if row["status"] == "COMMITTED":
                if row["result_payload_hash"] != digest:
                    raise ValueError("Fold lease already committed with different content")
                return dict(json.loads(row["result_summary_json"]), idempotent_replay=True)
            snap = _snapshot(repo, row)
            stale_snap = any(
                tuple(t.turn_id for t in turns) != ids or compute_turns_digest(turns) != expected_digest
                for turns, ids, expected_digest in (
                    (snap.archive_turns, snap.archive_turn_ids, snap.archive_digest),
                    (snap.dependency_turns, snap.dependency_turn_ids, snap.dependency_digest),
                )
            )
            if not stale_snap:
                decision = GateDecision(
                    should_fold=True, is_close=True, topic_shift=False,
                    complexity="high", trigger_source="manual_cmd", reason="lease_commit",
                )
                report = IntegrityValidator().validate(slots, list(snap.archive_turns), decision)
                blocking = [i for i in report.issues if i in HARD_INTEGRITY_ISSUES]
                if blocking:
                    attempts = int(row["validation_attempts"] or 0) + 1
                    now_iso = utc_now_iso()
                    if attempts >= MAX_LEASE_VALIDATION_ATTEMPTS:
                        lease_status = "FAILED"
                        db.execute("""UPDATE fold_leases
                            SET status='FAILED', completed_at=?, failure_reason='integrity_validation_limit',
                                validation_attempts=?
                            WHERE lease_id=?""", (now_iso, attempts, key))
                    else:
                        lease_status = "CLAIMED"
                        db.execute("""UPDATE fold_leases
                            SET status='CLAIMED',
                                claimed_at=CASE WHEN claimed_at='' THEN ? ELSE claimed_at END,
                                claim_deadline_at='',
                                validation_attempts=?
                            WHERE lease_id=?""", (now_iso, attempts, key))
                    repo.record_audit_event(
                        row["mother_sid"],
                        "lease_validation_rejected",
                        dict(
                            lease_id=key,
                            issues=blocking,
                            validation_attempts=attempts,
                            lease_status=lease_status,
                        ),
                    )
                    validation_error = dict(
                        code="lease_integrity_rejected",
                        lease_id=key,
                        lease_status=lease_status,
                        issues=blocking,
                        all_issues=report.issues,
                        validation_attempts=attempts,
                        max_validation_attempts=MAX_LEASE_VALIDATION_ATTEMPTS,
                        remaining_attempts=max(0, MAX_LEASE_VALIDATION_ATTEMPTS - attempts),
                        anchor_samples=[anchor_sample(t) for t in snap.archive_turns[-12:]],
                        message=(
                            f"Card rejected due to severe integrity errors ({', '.join(blocking)}). "
                            + ("Fix using exact anchor_samples and resubmit with the same lease."
                               if lease_status == "CLAIMED" else "Attempt limit reached. Do not retry this lease.")
                        ),
                    )
            if validation_error is None:
                result = jsonable_encoder(freeze(snap, row["source_harness"]))
                if result["status"] == "committed":
                    ep = result["card"]["episode_id"]
                    db.execute("""UPDATE fold_leases SET status='COMMITTED',completed_at=?,committed_episode_id=?,
                        result_payload_hash=?,result_summary_json=? WHERE lease_id=?""",
                        (utc_now_iso(), ep, digest, json.dumps(result), key))
                    repo.record_audit_event(row["mother_sid"], "lease_committed", dict(episode_id=ep, lease_id=key))
                else:
                    _finish(db, key, "SUPERSEDED", result["reason"])
                return result
    if validation_error is not None:
        raise LeaseValidationError(validation_error)
    raise ValueError(error)
