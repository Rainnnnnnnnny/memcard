"""Scoped, append-only correction decisions. Call writers under fold_transaction."""

from __future__ import annotations

import json
import re
import uuid
from typing import TypedDict
from datetime import datetime, timezone, timedelta

from episodic_ctx.consolidator.router import ConsolidationRouter, user_statements
from episodic_ctx.models import utc_now_iso, estimate_tokens


class CorrectionRecord(TypedDict):
    correction_id: str
    seq: int
    project_id: str
    git_branch: str
    task_track: str
    scope: str
    action: str
    status: str
    invalidated_claim: str
    replacement_claim: str | None
    target_refs_json: str
    supersedes_id: str | None
    base_seq: int
    source_kind: str
    source_session_id: str | None
    source_turn_id: int | None
    source_history_epoch: int | None
    verbatim_quote: str
    canon_conflict: int
    created_at: str
    updated_at: str


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS correction_records(
        correction_id TEXT PRIMARY KEY, seq INTEGER NOT NULL, project_id TEXT NOT NULL,
        git_branch TEXT NOT NULL, task_track TEXT NOT NULL, scope TEXT NOT NULL,
        action TEXT NOT NULL, status TEXT NOT NULL, invalidated_claim TEXT NOT NULL,
        replacement_claim TEXT, target_refs_json TEXT NOT NULL DEFAULT '[]',
        supersedes_id TEXT, base_seq INTEGER NOT NULL DEFAULT 0, source_kind TEXT NOT NULL,
        source_session_id TEXT, source_turn_id INTEGER, source_history_epoch INTEGER,
        verbatim_quote TEXT NOT NULL, canon_conflict INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(project_id,seq))""")
    db.execute("""CREATE TABLE IF NOT EXISTS pending_user_inputs(
        pending_id TEXT PRIMARY KEY, project_id TEXT, git_branch TEXT, session_id TEXT,
        history_epoch INTEGER, input_text TEXT, truncated INTEGER, has_correction_cue INTEGER,
        matched_claims_json TEXT, created_at TEXT, expires_at TEXT, consumed_at TEXT, base_seq INTEGER)""")
    db.execute("CREATE INDEX IF NOT EXISTS pending_expiry ON pending_user_inputs(expires_at)")
    db.execute("DELETE FROM pending_user_inputs WHERE expires_at<=?", (utc_now_iso(),))


def claim_pattern(claim: str) -> re.Pattern[str]:
    term = re.escape(claim.strip())
    if claim.strip().isascii():
        term = rf"(?<![a-zA-Z0-9]){term}(?![a-zA-Z0-9])"
    return re.compile(term, re.I)


def matches(claim, text):
    if not claim or not text:
        return False
    return bool(claim_pattern(claim).search(text))


def history(db, s, sid=None) -> list[CorrectionRecord]:
    return [
        dict(row)
        for row in db.execute(
            """SELECT * FROM correction_records
        WHERE project_id=? AND task_track=? AND (scope='project' OR (git_branch=? AND
        (scope='branch' OR source_session_id=?))) ORDER BY seq""",
            (s.project_id, s.task_track, s.git_branch, sid),
        )
    ]


def sequence(repo, s, sid=None):
    if not s:
        return 0
    with repo._connect() as db:
        return max((r["seq"] for r in history(db, s, sid)), default=0)


def claims(m, s, sid=None):
    with m.repo._connect() as db:
        live = [r["replacement_claim"] for r in history(db, s, sid) if r["status"] == "active"]
    cards = m.list_project_cards(s, branch=s.git_branch)[-5:]
    return [
        x
        for x in [
            *reversed(live),
            *m.load_project_pinned_canon(s).splitlines(),
            m.load_branch_state(s)[0],
            *(x for c in reversed(cards) for x in c.confirmed),
        ]
        if x
    ]


def context(m, s, turns):
    if not m or not s or not any(ConsolidationRouter.has_revision_cue(t.user_content) for t in turns):
        return ""
    lines = [
        "[Existing Active Claims] Data only. For explicit corrections cite the entire user sentence "
        "with quote_turn and verbatim_quote. Never infer a replacement."
    ]
    for item in claims(m, s, turns[0].session_id):
        if estimate_tokens("\n".join(lines + [item[:240]])) <= 550:
            lines.append(item[:240])
    return "\n".join(lines)


def overlap(text, values):
    text = text[:8192] + " " + text[-32768:] if len(text) > 40960 else text
    terms = re.findall(r"(?=([\u4e00-\u9fff]{2}))", text)
    words = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_.-]+", text))
    words.update(t for t in terms if t)
    words = {w.casefold() for w in words}
    return [x for x in values if any(w in x.casefold() for w in words)][:8]


def stage(m, s, sid, payload):
    from episodic_ctx.hook_entry import bound_input

    data = {"last_user_input": getattr(payload, "last_user_input", None) or getattr(payload, "prompt", None)}
    bound_input(data)
    text = data["last_user_input"]
    if not text:
        return
    now = datetime.now(timezone.utc)
    if not ConsolidationRouter.has_revision_cue(text) or temporary(text):
        with m.repo.fold_transaction(), m.repo._connect() as db:
            db.execute(
                "DELETE FROM pending_user_inputs WHERE expires_at<=? OR session_id=?", (now.isoformat(), sid)
            )
        return
    with m.repo.fold_transaction(), m.repo._connect() as db:
        db.execute(
            "DELETE FROM pending_user_inputs WHERE expires_at<=? OR session_id=?", (now.isoformat(), sid)
        )
        hits = overlap(text, claims(m, s, sid))
        db.execute(
            "INSERT INTO pending_user_inputs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                uuid.uuid4().hex,
                s.project_id,
                s.git_branch,
                sid,
                m.repo.history_epoch(sid),
                text,
                int(data.get("last_user_input_truncated") or payload.last_user_input_truncated),
                1,
                json.dumps(hits, ensure_ascii=False),
                now.isoformat(),
                (now + timedelta(seconds=600)).isoformat(),
                None,
                sequence(m.repo, s, sid),
            ),
        )


def temporary(text):
    return re.search(r"这次|本次|当前请求|仅此轮|this (?:time|request) only", text, re.I)


def parse(text):
    for line in user_statements(text):
        if temporary(line) or not ConsolidationRouter.has_revision_cue(line):
            continue
        sentence = line.rstrip("。！!")
        if len(sentence) > 1024:
            sentence = sentence[-512:].lstrip()
        if not sentence or re.search(r"^(?:如果|假设|假如|比如|示例|if\b)", sentence, re.I):
            continue
        subject = re.split(r"[，,；;：:]", sentence)[0].strip()
        subject = re.sub(r"^(?:整个项目|之前的?|原来|我说的)\s*", "", subject)
        hit = re.fullmatch(
            r"(.{1,160}?)\s*(?:是错的|不对|有误|不成立|is wrong|is incorrect|记反了)", subject, re.I
        )
        # In a denial the replacement, if present, must follow the denial.
        # Never treat the first character of “选项 A 是错的” as an instruction.
        new = None
        if hit:
            old = hit[1].strip()
            parts = re.split(r"[，,；;：:]", sentence, maxsplit=1)
            if len(parts) == 2:
                replace = re.fullmatch(
                    r"\s*(?:改为|改成|应该使用|应该用|应该|应当|应|换成|选择|选|用)\s*([^，,；;]+)", parts[1]
                )
                if replace:
                    new = replace[1].strip() or None
        else:
            replace = re.fullmatch(r"(.{1,160}?)(?:改为|改成|换成)([^，,；;]+)", subject)
            if replace:
                old, new = replace[1].strip(), replace[2].strip()
            else:
                hit = re.fullmatch(r"(?:不要用|别用|禁止使用|do not use)\s*(.{1,160})", subject, re.I)
                if not hit:
                    continue
                old = hit[1].strip()
        if old and old not in ("我", "你", "这", "那", "这个", "那个") and len(old) <= 160 and old != new:
            yield dict(
                action="replace" if new else "invalidate",
                invalidated_claim=old,
                replacement_claim=new,
                verbatim_quote=line,
            )


def state(m, s, sid=None):
    with m.repo._connect() as db:
        if db.execute(
            "SELECT 1 FROM pending_user_inputs WHERE expires_at<=? LIMIT 1", (utc_now_iso(),)
        ).fetchone():
            db.execute("DELETE FROM pending_user_inputs WHERE expires_at<=?", (utc_now_iso(),))
        rows = history(db, s, sid)
        pending = [
            dict(r)
            for r in db.execute(
                """SELECT * FROM pending_user_inputs
            WHERE project_id=? AND git_branch=? AND expires_at>? AND consumed_at IS NULL ORDER BY created_at DESC""",
                (s.project_id, s.git_branch, utc_now_iso()),
            )
        ]
        blocked = db.execute(
            """SELECT COUNT(*) FROM audit_events a JOIN sessions s USING(session_id)
            WHERE s.project_id=? AND s.git_branch=? AND a.event_type='stale_publish_blocked'""",
            (s.project_id, s.git_branch),
        ).fetchone()[0]
    active = [dict(r) for r in rows if r["status"] in ("active", "conflicted", "pending_confirm")]
    by_id = {r["correction_id"]: r for r in rows}
    canon = m.load_project_pinned_canon(s) if active else ""
    proposals = []
    for r in active:
        invalid = []
        cur = r
        while cur:
            if cur["status"] != "reverted" and cur["invalidated_claim"] != r["replacement_claim"]:
                invalid.append(cur["invalidated_claim"])
            cur = by_id.get(cur["supersedes_id"])
        r["invalidated_claims"] = list(dict.fromkeys(invalid))
        conflict = next((v for v in r["invalidated_claims"] if matches(v, canon)), None)
        r["canon_conflict"] = int(bool(conflict))
        if conflict and r["status"] == "active":
            from .scope import text_sha256

            proposals.append(
                dict(
                    correction_id=r["correction_id"],
                    old=conflict,
                    new=r["replacement_claim"],
                    expected_sha256=text_sha256(canon),
                    base_seq=rows[-1]["seq"],
                )
            )
    conflicts = [r for r in active if r["canon_conflict"]]
    return dict(
        active=active,
        history=rows,
        pending_inputs=pending,
        canon_conflicts=conflicts,
        canon_sync_proposals=proposals,
        correction_seq=rows[-1]["seq"] if rows else 0,
        active_corrections_count=sum(r["status"] == "active" for r in active),
        conflicted_corrections_count=sum(r["status"] == "conflicted" for r in active),
        canon_conflicts_count=len(conflicts),
        pending_inputs_count=len(pending),
        stale_publish_blocked_count=blocked,
    )


def affected(records, text):
    return next(
        (r for r in reversed(records) if any(matches(x, text) for x in r["invalidated_claims"])), None
    )


def insert_record(db, record):
    fields = list(CorrectionRecord.__annotations__)
    db.execute(
        f"INSERT INTO correction_records ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
        [record[field] for field in fields],
    )


def append(m, s, data, *, kind="user_panel", sid=None, turn=None, status="active"):
    from episodic_ctx.auditor.drift_auditor import DriftAuditor

    repo = m.repo
    action = data.get("action", "invalidate")
    old = data.get("invalidated_claim")
    new = data.get("replacement_claim") if action not in ("invalidate", "retract") else None
    if action == "restore" and not new:
        new = old
    scope = data.get("scope", "branch")
    if action not in ("replace", "restore", "invalidate", "retract") or scope not in (
        "session",
        "branch",
        "project",
    ):
        raise ValueError("Invalid action or scope")
    if (
        not isinstance(old, str)
        or not old.strip()
        or (action in ("replace", "restore") and (not isinstance(new, str) or not new.strip()))
    ):
        raise ValueError("Expected nonempty claim")
    if sid:
        meta = repo.get_session(sid)
        if not meta or (meta.project_id, meta.git_branch) != (s.project_id, s.git_branch):
            raise ValueError("Unknown scope session")
    elif scope == "session":
        raise ValueError("Session scope requires session_id")
    now = utc_now_iso()
    old = old.strip()
    quote = data.get("verbatim_quote") or f"{action} {old} {new or ''}".strip()
    refs = data.get("target_refs", [])
    if not isinstance(quote, str) or not isinstance(refs, list) or not all(isinstance(x, str) for x in refs):
        raise ValueError("Invalid quote or refs")
    with repo.fold_transaction(), repo._connect() as db:
        rows = history(db, s, sid)
        seq = db.execute(
            "SELECT COALESCE(MAX(seq),0)+1 FROM correction_records WHERE project_id=?", (s.project_id,)
        ).fetchone()[0]
        base = int(data.get("base_seq", rows[-1]["seq"] if rows else 0))
        if base < 0 or base >= seq:
            raise ValueError("Invalid correction baseline")
        by_id = {r["correction_id"]: r for r in rows}

        def related(r):
            while r:
                if old in (r["invalidated_claim"], r["replacement_claim"]):
                    return True
                r = by_id.get(r["supersedes_id"])
            return False

        peers = [
            r
            for r in rows
            if r["scope"] == scope
            and r["status"] in ("active", "conflicted", "pending_confirm")
            and related(r)
        ]
        prev = peers[-1] if peers else None
        if action == "restore" and old == new and prev and prev["replacement_claim"]:
            old = prev["replacement_claim"]
        if action == "retract":
            prev = by_id[data["supersedes_id"]]
            status = "reverted"
            revert(db, prev, now)
        elif prev and status == "active":
            if base < prev["seq"] and prev["replacement_claim"] != new:
                status = "conflicted"
            for r in peers:
                db.execute(
                    "UPDATE correction_records SET status=?,updated_at=? WHERE correction_id=?",
                    ("conflicted" if status == "conflicted" else "superseded", now, r["correction_id"]),
                )
        cid = "corr_" + uuid.uuid4().hex[:16]
        canon = m.load_project_pinned_canon(s)
        conflict = matches(old, canon) and old != new
        if conflict and "pinned_canon" not in refs:
            refs = [*refs, "pinned_canon"]
        record = CorrectionRecord(
            correction_id=cid,
            seq=seq,
            project_id=s.project_id,
            git_branch=s.git_branch,
            task_track=s.task_track,
            scope=scope,
            action=action,
            status=status,
            invalidated_claim=old,
            replacement_claim=new,
            target_refs_json=json.dumps(refs),
            supersedes_id=prev["correction_id"] if prev else None,
            base_seq=base,
            source_kind=kind,
            source_session_id=sid,
            source_turn_id=turn.turn_id if turn else None,
            source_history_epoch=repo.history_epoch(sid) if sid else None,
            verbatim_quote=quote,
            canon_conflict=int(conflict),
            created_at=now,
            updated_at=now,
        )
        insert_record(db, record)
        if turn:
            DriftAuditor(repo).record_correction_anchor(sid, turn.turn_id, f"{cid} {action} {status}")
        else:
            repo.record_audit_event(
                sid or s.project_id, "correction_anchor", {"correction_id": cid, "action": action}
            )
        return record


def _chain_claims(row, by_id):
    out = set()
    cur = row
    seen = set()
    while cur and cur["correction_id"] not in seen:
        seen.add(cur["correction_id"])
        if cur["invalidated_claim"]:
            out.add(cur["invalidated_claim"].strip().casefold())
        if cur["replacement_claim"]:
            out.add(cur["replacement_claim"].strip().casefold())
        cur = by_id.get(cur["supersedes_id"])
    return out


def revert(db, row, now):
    fresh = db.execute(
        "SELECT * FROM correction_records WHERE correction_id=?", (row["correction_id"],)
    ).fetchone()
    if not fresh or fresh["status"] == "reverted":
        return
    prev_status = fresh["status"]
    db.execute(
        "UPDATE correction_records SET status='reverted',updated_at=? WHERE correction_id=?",
        (now, fresh["correction_id"]),
    )
    if prev_status not in ("active", "conflicted"):
        return
    if prev_status == "conflicted":
        peers = [
            dict(r)
            for r in db.execute(
                """SELECT * FROM correction_records
                WHERE project_id=? AND task_track=? AND scope=? AND (scope='project' OR git_branch=?)
                ORDER BY seq""",
                (fresh["project_id"], fresh["task_track"], fresh["scope"], fresh["git_branch"]),
            ).fetchall()
        ]
        by_id = {r["correction_id"]: r for r in peers}
        target_claims = _chain_claims(fresh, by_id)
        remaining = [
            r
            for r in peers
            if r["status"] == "conflicted"
            and r["correction_id"] != fresh["correction_id"]
            and (_chain_claims(r, by_id) & target_claims)
        ]
        if len(remaining) == 1:
            db.execute(
                "UPDATE correction_records SET status='active',updated_at=? WHERE correction_id=?",
                (now, remaining[0]["correction_id"]),
            )
            return
        if len(remaining) > 1:
            return
    cur = fresh
    while cur["supersedes_id"]:
        cur = db.execute(
            "SELECT * FROM correction_records WHERE correction_id=?", (cur["supersedes_id"],)
        ).fetchone()
        if not cur:
            break
        if cur["status"] != "reverted":
            db.execute(
                "UPDATE correction_records SET status='active',updated_at=? WHERE correction_id=?",
                (now, cur["correction_id"]),
            )
            break


def rollback(db, sid, after):
    db.execute("DELETE FROM pending_user_inputs WHERE session_id=?", (sid,))
    rows = db.execute(
        """SELECT * FROM correction_records WHERE source_session_id=? AND source_turn_id>?
                         AND status!='reverted' ORDER BY seq DESC""",
        (sid, after),
    ).fetchall()
    for r in rows:
        revert(db, r, utc_now_iso())
        seq = db.execute(
            "SELECT MAX(seq)+1 FROM correction_records WHERE project_id=?", (r["project_id"],)
        ).fetchone()[0]
        # Preserve the original sequence and evidence. A compensation advances the watermark.
        now = utc_now_iso()
        record = dict(
            r,
            correction_id="corr_" + uuid.uuid4().hex[:16],
            seq=seq,
            action="retract",
            supersedes_id=r["correction_id"],
            base_seq=seq - 1,
            status="reverted",
            replacement_claim=None,
            canon_conflict=0,
            created_at=now,
            updated_at=now,
        )
        insert_record(db, record)


def extract(m, s, turns, candidates=(), *, kind="enhanced_fold", base=None, late=False, newer_turns=()):
    repo = m.repo
    created_ids: list[str] = []
    for t in turns:
        text = t.user_content
        if not text or text.startswith("[native_commit]"):
            continue
        sid = t.session_id
        with repo.fold_transaction(), repo._connect() as db:
            pending = db.execute(
                "SELECT base_seq,input_text FROM pending_user_inputs WHERE session_id=? AND expires_at>?",
                (sid, utc_now_iso()),
            ).fetchone()
            if pending and pending["input_text"].strip() != text.strip():
                pending = None
            if kind == "user_explicit_chat":
                db.execute("DELETE FROM pending_user_inputs WHERE session_id=?", (sid,))
            if not ConsolidationRouter.has_revision_cue(text) or temporary(text):
                continue
            statements = list(user_statements(text))
            direct = list(parse(text))
            proposed = [
                item
                for item in candidates or []
                if isinstance(item, dict)
                and type(item.get("quote_turn")) is int
                and item["quote_turn"] == t.turn_id
            ]
            for item in [*direct, *proposed]:
                quote = item.get("verbatim_quote")
                old = item.get("invalidated_claim")
                new = item.get("replacement_claim")
                if (
                    item.get("quote_turn", t.turn_id) != t.turn_id
                    or not isinstance(quote, str)
                    or quote not in text
                    or quote not in statements
                    or temporary(quote)
                    or not ConsolidationRouter.has_revision_cue(quote)
                    or not isinstance(old, str)
                    or not old.strip()
                    or old not in quote
                    or item.get("action") not in ("invalidate", "replace", "restore")
                    or (
                        item["action"] != "invalidate"
                        and (not isinstance(new, str) or not new.strip() or new not in quote)
                    )
                ):
                    continue
                rows = history(db, s, sid)
                if any(
                    r["source_session_id"] == sid
                    and r["source_turn_id"] == t.turn_id
                    and r["invalidated_claim"] == old
                    and (r["status"] != "reverted" or r["source_history_epoch"] == repo.history_epoch(sid))
                    for r in rows
                ):
                    continue
                if item in proposed and any(d["verbatim_quote"] == quote for d in direct):
                    continue
                baseline = pending[0] if pending else base
                if baseline is None:
                    baseline = max((r["seq"] for r in rows if r["created_at"] <= t.created_at), default=0)
                by_id = {r["correction_id"]: r for r in rows}
                target_terms = {old.strip().casefold()}
                if isinstance(new, str) and new.strip():
                    target_terms.add(new.strip().casefold())
                newer_turn_supersedes = any(
                    ConsolidationRouter.has_revision_cue(nt.user_content)
                    and not temporary(nt.user_content)
                    and (matches(old, nt.user_content) or (isinstance(new, str) and new.strip() and matches(new, nt.user_content)))
                    for nt in newer_turns or ()
                )
                stale = late or newer_turn_supersedes or any(
                    r["status"] in ("active", "conflicted")
                    and (
                        r["seq"] > baseline
                        or (
                            r["created_at"] > t.created_at
                            and (r["source_session_id"] != sid or r["source_turn_id"] is None)
                        )
                    )
                    and (kind != "user_explicit_chat" or not pending)
                    and bool(_chain_claims(r, by_id) & target_terms)
                    for r in rows
                )
                data = dict(
                    action=item["action"],
                    invalidated_claim=old,
                    replacement_claim=new,
                    verbatim_quote=quote,
                    scope="project" if "整个项目" in quote else "branch",
                    base_seq=baseline,
                )
                rec = append(m, s, data, kind=kind, sid=sid, turn=t, status="superseded" if stale else "active")
                created_ids.append(rec["correction_id"])
    return created_ids


def describe(r):
    if r["status"] == "conflicted":
        return "待用户裁决，暂停依赖该旧事实：" + r["verbatim_quote"]
    if r["status"] == "pending_confirm":
        return "待确认：" + r["verbatim_quote"]
    value = r["replacement_claim"] or "已否决（替代值尚未确认，禁止自行推断）"
    return f"{r['invalidated_claim']} → {value} [{r['correction_id']}]"


def annotations(view, sid, turns):
    result = []
    for t in turns:
        row = t if isinstance(t, dict) else t.model_dump()
        for r in view["active"]:
            if (r["source_session_id"] == sid and r["source_turn_id"] == row["turn_id"]) or affected(
                [r], row["user_content"] + " " + row["assistant_content"]
            ):
                result.append(dict(turn_id=row["turn_id"], correction_id=r["correction_id"]))
    return result
