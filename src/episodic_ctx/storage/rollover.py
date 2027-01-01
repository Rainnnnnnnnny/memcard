"""Explicit session transfers and independent short-lived read capabilities."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
import secrets
import subprocess

from episodic_ctx.harnesses.git_context import _git, detect_git_context
from episodic_ctx.models import utc_now_iso


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS rollover_tickets(
        ticket_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, git_branch TEXT NOT NULL,
        task_track TEXT NOT NULL DEFAULT '', source_harness TEXT NOT NULL,
        target_harness TEXT NOT NULL DEFAULT 'any', mother_sid TEXT NOT NULL,
        target_sid TEXT NOT NULL DEFAULT '', target_turn_id INTEGER NOT NULL DEFAULT 0,
        last_archived_episode_id TEXT NOT NULL DEFAULT '', active_lease_id TEXT NOT NULL DEFAULT '',
        hot_working_set_json TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL DEFAULT 'READY',
        created_at TEXT NOT NULL, expires_at TEXT NOT NULL, claimed_at TEXT NOT NULL DEFAULT '',
        delivered_at TEXT NOT NULL DEFAULT '')""")
    db.execute("""CREATE INDEX IF NOT EXISTS rollover_scope
        ON rollover_tickets(project_id,git_branch,status,expires_at)""")
    db.execute("""CREATE TABLE IF NOT EXISTS recovery_tokens(
        token_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, git_branch TEXT NOT NULL,
        task_track TEXT NOT NULL DEFAULT '', mother_sid TEXT NOT NULL, target_sid TEXT NOT NULL DEFAULT '',
        max_turn_id INTEGER NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
        history_epoch INTEGER NOT NULL DEFAULT 0)""")
    if "history_epoch" not in {row[1] for row in db.execute("PRAGMA table_info(recovery_tokens)")}:
        db.execute("ALTER TABLE recovery_tokens ADD COLUMN history_epoch INTEGER NOT NULL DEFAULT 0")
    for table, definition in (
        ("rollover_tickets", "history_epoch INTEGER NOT NULL DEFAULT -1"),
        ("rollover_tickets", "source_mode TEXT NOT NULL DEFAULT ''"),
        ("rollover_tickets", "rendered_at TEXT NOT NULL DEFAULT ''"),
        ("recovery_tokens", "first_turn_id INTEGER NOT NULL DEFAULT 0"),
    ):
        if definition.split()[0] not in {r[1] for r in db.execute(f"PRAGMA table_info({table})")}:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {definition}")
    # One actual incoming handoff per destination, bounded by what it received.
    db.execute("""CREATE TABLE IF NOT EXISTS relay_links(
        project_id TEXT NOT NULL, git_branch TEXT NOT NULL, task_track TEXT NOT NULL,
        target_sid TEXT PRIMARY KEY, mother_sid TEXT NOT NULL, ticket_id TEXT NOT NULL,
        max_turn_id INTEGER NOT NULL, history_epoch INTEGER NOT NULL, rendered_at TEXT NOT NULL)""")
    db.execute("""CREATE INDEX IF NOT EXISTS recovery_claim
        ON recovery_tokens(project_id,git_branch,mother_sid,target_sid,created_at)""")


def _scope(s):
    return s.project_id, s.git_branch, s.task_track


def _session(repo, s, sid):
    meta = repo.get_session(sid)
    if not meta or meta.is_internal_worker or (meta.project_id, meta.git_branch) != _scope(s)[:2]:
        raise ValueError("Invalid rollover session for this project and branch")
    return meta


def _expiry():
    return (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat()


# Separate path filtering from text credential redaction so real source paths
# (e.g. src/episodic_ctx/storage/rollover.py) and long snake_case identifiers are never dropped.
_sensitive_path = re.compile(
    r"(?:^|[/\\])(?:\.env(?:\.[^/\\]+)?|id_(?:rsa|ed25519|ecdsa|dsa)|"
    r"\.(?:npmrc|pypirc|netrc|htpasswd)|(?:credentials|secrets?)(?:\.[^/\\]+)?)$|"
    r"\.(?:pem|key|p12|pfx|jks|kdbx|ppk)$|(?<![a-z0-9])(?:sk-[a-z0-9_-]{8,}|rtok_[0-9a-f]+|gh[pousr]_[a-z0-9_]+)|://\S+@",
    re.I,
)
_sensitive_text = re.compile(
    r"(?<![a-z0-9])(?:sk-[a-z0-9_-]{8,}|rtok_[0-9a-f]+|gh[pousr]_[a-z0-9_]+|aiza[0-9a-z_-]{20,}|"
    r"akia[0-9a-z]{16}|eyj[a-z0-9_-]{10,}\.[a-z0-9_-]{10,})|"
    r"://\S+@|-----begin [a-z ]*private key-----|(?<![\w/\\])\.env(?:\.[\w.-]+)?\b|"
    r"\bauthorization\s*:\s*\S+|\bbearer\s+[a-z0-9._+/=-]{8,}|"
    r"\b(?:api[-_ ]?key|secret|password|passwd|private[-_ ]?key|credential|cookie)\s*[:=]\s*\S+|"
    r"\b[a-z0-9_-]*token\s*[:=]\s*[\"']?(?!none\b|null\b|true\b|false\b|str\b|\d+\b)[a-z0-9._+/=-]{6,}|"
    r"(?:密码|密钥|凭据)\s*[:：=]\s*\S+",
    re.I,
)
_opaque_blob = re.compile(r"(?<![A-Za-z0-9_/\\.-])[A-Za-z0-9+/=_-]{32,}(?![A-Za-z0-9_/\\.-])")
_ident = re.compile(r"[a-z]+(?:[_-][a-z0-9]+)+|[A-Z]+(?:[_-][A-Z0-9]+)+")
_hex_secret = re.compile(r"[0-9a-f]{40,}", re.I)
_file = re.compile(r"(?<![\w:/\\.-])(?:[\w.-]+[/\\])*[\w.-]+\.[a-zA-Z][a-zA-Z0-9]{0,9}\b|\b\w+(?=\()")
_error = re.compile(r"error|exception|failed|traceback|报错|错误|失败", re.I)


def _is_sensitive_path(path: str) -> bool:
    return bool(_sensitive_path.search(path))


def _is_sensitive_line(text: str) -> bool:
    if _sensitive_text.search(text):
        return True
    for match in _opaque_blob.finditer(text):
        tok = match.group(0)
        if tok.startswith(("mc_", "rtk_")) or _ident.fullmatch(tok):
            continue
        if "/" in tok and "+" not in tok and not tok.endswith("="):
            continue
        if _hex_secret.fullmatch(tok):
            return True
        classes = (
            any(c.islower() for c in tok)
            + any(c.isupper() for c in tok)
            + any(c.isdigit() for c in tok)
        )
        if classes >= 2 and (any(c.isdigit() for c in tok) or "+" in tok or "=" in tok):
            return True
    return False


def git_snapshot(s):
    git = detect_git_context(s.canonical_root)
    branch = s.git_branch.removesuffix("@" + s.task_track) if s.task_track else s.git_branch
    if not git.is_git_repo or git.git_branch != branch:
        return [], ""
    try:
        records = iter(_git(s.canonical_root, 1, "status", "--porcelain=v1", "-z", "-uall").split("\0"))
        paths = []
        for record in records:
            if "R" in record[:2] or "C" in record[:2]:
                next(records, None)  # -z reports destination first, then the old path
            path = record[3:]
            if path and not path.startswith(".memcard/") and not _is_sensitive_path(path) and path.isprintable():
                paths.append(path)
            if len(paths) == 20:
                break
        return paths, git.head_commit_sha
    except (OSError, subprocess.SubprocessError):
        return [], git.head_commit_sha


def working_set(head, tasks, turns, git):
    def clean(text):
        return " ".join(x.strip() for x in text.splitlines() if not _is_sensitive_line(x))[:300]

    files, errors = {}, {}
    for t in reversed(turns[-6:]):
        for line in (t.user_content + "\n" + t.assistant_content).splitlines():
            if _is_sensitive_line(line):
                continue
            for path in _file.findall(line[:2000]):
                if ".." not in path and not _is_sensitive_path(path):
                    files[path] = None
            if not line.lstrip().startswith(("#","|")) and _error.search(line):
                errors[line.strip()[:180]] = None
    pending = sorted((t for t in tasks if t.status == "open"), key=lambda t: t.priority)
    return dict(goal=clean(head), next_step=clean(pending[0].text) if pending else "",
                changed_files=git[0], head_commit_sha=git[1],
                recent_files=list(files)[:12], recent_errors=list(errors)[:4])


def new_token():
    return "rtok_" + secrets.token_hex(16)


def issue(repo, s, mother, target, maximum, *, token=None, epoch=None, first=0):
    with repo.fold_transaction(), repo._connect() as db:
        _session(repo, s, mother)
        current = repo.history_epoch(mother)
        if epoch is not None and epoch != current:
            raise ValueError("History changed while rendering recovery")
        token = token or new_token()
        db.execute("""INSERT INTO recovery_tokens(token_id,project_id,git_branch,task_track,
            mother_sid,target_sid,max_turn_id,created_at,expires_at,history_epoch,first_turn_id)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)""", (token, *_scope(s), mother, target, maximum,
                                             utc_now_iso(), _expiry(), current, first))
        return token


def retry_token(repo, s, ticket, maximum, epoch, first):
    """Reuse a still-valid capability for the same claim and unchanged tail boundary."""
    if not ticket:
        return None
    with repo._connect() as db:
        row = db.execute("""SELECT token_id FROM recovery_tokens
            WHERE project_id=? AND git_branch=? AND task_track=? AND mother_sid=? AND target_sid=?
            AND max_turn_id=? AND history_epoch=? AND first_turn_id=? AND created_at>=? AND expires_at>?
            ORDER BY created_at DESC LIMIT 1""",
            (*_scope(s), ticket["mother_sid"], ticket["target_sid"], maximum, epoch, first,
             ticket["claimed_at"], utc_now_iso())).fetchone()
        return row[0] if row else None


def recover(repo, s, token, sid):
    if not isinstance(token, str) or not token.startswith("rtok_"):
        raise ValueError("active requires a valid recovery_token")
    with repo.fold_transaction(), repo._connect() as db:
        row = db.execute("""SELECT * FROM recovery_tokens WHERE token_id=? AND project_id=?
            AND git_branch=? AND task_track=? AND expires_at>?""", (token, *_scope(s), utc_now_iso())).fetchone()
        if not row or (sid is not None and sid != row["mother_sid"]):
            raise ValueError("Invalid, expired or out-of-scope recovery_token")
        mother = row["mother_sid"]
        _session(repo, s, mother)
        if row["target_sid"] and repo.is_session_internal_worker(row["target_sid"]):
            raise ValueError("Internal worker cannot receive recovery")
        if repo.history_epoch(mother) != row["history_epoch"]:
            raise ValueError("Recovery history was replaced")
        # R27 never authorizes archived prose. If a worker won the race, identify
        # the covering archives for a separate, ordinary episode lookup.
        bounds = (mother, row["first_turn_id"], row["max_turn_id"])
        turns = db.execute("""SELECT turn_id,user_content,assistant_content,source_kind FROM turns
            WHERE session_id=? AND turn_id BETWEEN ? AND ? AND episode_id IS NULL
              AND rolled_back=0 ORDER BY turn_id""", bounds)
        result = dict(read_only=True, recovery_mode="active_tail", session_id=mother,
                      turns=[dict(t) for t in turns])
        if row["first_turn_id"]:
            archives = db.execute("""SELECT episode_id, MIN(turn_id) AS first_turn, MAX(turn_id) AS last_turn
                FROM turns WHERE session_id=? AND turn_id BETWEEN ? AND ?
                  AND episode_id IS NOT NULL AND rolled_back=0 GROUP BY episode_id ORDER BY first_turn""", bounds)
            refs = [dict(session_id=mother, **dict(r)) for r in archives]
            if refs:
                result["archived_ranges"] = refs
                result["instructions"] = "Use memcard_unfold with each session_id and episode_id, without recovery_token."
        return result


def reject_write_credentials(args, *, allow_lease=False):
    lease = args.get("lease")
    invalid = ("lease" in args and not allow_lease) or (
        lease is not None and (not isinstance(lease, str) or not lease.startswith("fls_")
                               or args.get("scope") == "global"))
    if ("recovery_token" in args or invalid or
            str(args.get("session_id", "")).startswith("rtok_")):
        raise ValueError("Recovery credentials cannot authorize writes")


def tickets(repo, s):
    with repo.fold_transaction(), repo._connect() as db:
        db.execute("""UPDATE rollover_tickets SET status='EXPIRED' WHERE project_id=? AND git_branch=?
            AND task_track=? AND status IN ('READY','CLAIMED') AND expires_at<=?""", (*_scope(s), utc_now_iso()))
        rows = db.execute("""SELECT * FROM rollover_tickets WHERE project_id=? AND git_branch=?
            AND task_track=? AND status IN ('READY','CLAIMED') ORDER BY created_at""", _scope(s))
        result = []
        for row in rows:
            item = dict(row)
            item["hot_working_set"] = json.loads(item.pop("hot_working_set_json"))
            result.append(item)
        return result


def recent_deliveries(repo, s):
    """Read receipts only. Never expose archived working sets or make tickets claimable."""
    with repo._connect() as db:
        rows = db.execute("""SELECT ticket_id, source_harness, mother_sid, target_sid,
            COALESCE((SELECT source_harness FROM sessions WHERE session_id=target_sid),
                     target_harness) AS target_harness, delivered_at FROM rollover_tickets
            WHERE project_id=? AND git_branch=? AND task_track=? AND status='DELIVERED'
            ORDER BY delivered_at DESC, ticket_id DESC LIMIT 10""", _scope(s))
        return [dict(row) for row in rows]


def prepare(manager, s, mother, harness, target, *, source_mode=""):
    repo = manager.repo
    _session(repo, s, mother)
    if target == mother or harness not in ("any", "codex", "claude_code", "antigravity"):
        raise ValueError("Invalid rollover target")
    git = git_snapshot(s)
    with repo.fold_transaction(), repo._connect() as db:
        meta = _session(repo, s, mother)
        if target and repo.get_session(target):
            dst = _session(repo, s, target)
            if harness not in ("any", dst.source_harness):
                raise ValueError("Target harness mismatch")
        turns = repo.get_active_turns(mother)
        hot = working_set(*manager.load_branch_state(s), turns, git)
        from .fold_lease import active_id
        key = "rtk_" + secrets.token_hex(12)
        db.execute("""INSERT INTO rollover_tickets(ticket_id,project_id,git_branch,task_track,
            source_harness,target_harness,mother_sid,target_sid,target_turn_id,last_archived_episode_id,
            hot_working_set_json,created_at,expires_at,active_lease_id,history_epoch,source_mode) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (key, *_scope(s), meta.source_harness, harness, mother, target, meta.turn_count,
             repo.latest_episode_id(mother) or "", json.dumps(hot), utc_now_iso(), _expiry(), active_id(repo, mother),
             repo.history_epoch(mother), source_mode))
        token = issue(repo, s, mother, target, turns[-1].turn_id, first=turns[0].turn_id) if turns else None
        items = tickets(repo, s)
        return dict(ticket=next(t for t in items if t["ticket_id"] == key), tickets=items, recovery_token=token)


def cancel(repo, s, key):
    with repo.fold_transaction(), repo._connect() as db:
        tickets(repo, s)
        changed = db.execute("""UPDATE rollover_tickets SET status='CANCELLED' WHERE ticket_id=?
            AND project_id=? AND git_branch=? AND task_track=? AND status IN ('READY','CLAIMED')""",
            (key, *_scope(s)))
        return bool(changed.rowcount)


def history_valid(repo, ticket):
    # Pre-migration tickets have no verifiable baseline. Require a fresh ticket.
    return ticket["history_epoch"] == repo.history_epoch(ticket["mother_sid"])


def claim(repo, s, sid, harness, *, bound_only=False, allow_reclaim=True, required_mode=None):
    """Return (ticket, ambiguous). Reserve the SQLite writer across selection and CAS."""
    with repo.fold_transaction(), repo._connect() as db:
        if repo.is_session_internal_worker(sid) or _session(repo, s, sid).source_harness != harness:
            return None, False
        matches = []
        for t in tickets(repo, s):
            if (t["mother_sid"] == sid or t["target_harness"] not in ("any", harness)
                    or t["target_sid"] not in ("", sid) or repo.is_session_internal_worker(t["mother_sid"])):
                continue
            if required_mode is not None and t["source_mode"] != required_mode:
                continue
            if t["status"] == "CLAIMED" and t["target_sid"] == sid:
                if allow_reclaim:
                    if not history_valid(repo, t):
                        cancel(repo, s, t["ticket_id"])
                        return None, True
                    return t, False
                return None, True  # A render/receipt is already pending for this destination.
            if t["status"] == "READY":
                if bound_only and t["target_sid"] != sid:
                    continue
                matches.append(t)
        exact = [t for t in matches if t["target_sid"] == sid]
        if exact:
            matches = exact
        if len(matches) != 1:
            return None, bool(matches)
        ticket = matches[0]
        if not history_valid(repo, ticket):
            cancel(repo, s, ticket["ticket_id"])
            return None, True
        now = utc_now_iso()
        changed = db.execute("""UPDATE rollover_tickets SET status='CLAIMED',target_sid=?,claimed_at=?
            WHERE ticket_id=? AND status='READY' AND expires_at>?""", (sid, now, ticket["ticket_id"], now))
        if not changed.rowcount:
            return None, False
        ticket.update(status="CLAIMED", target_sid=sid, claimed_at=now)
        return ticket, False


def delivered(repo, s, sid, activity_started):
    with repo.fold_transaction(), repo._connect() as db:
        now = utc_now_iso()
        db.execute("""UPDATE rollover_tickets SET status='DELIVERED', delivered_at=?
            WHERE project_id=? AND git_branch=? AND task_track=? AND target_sid=?
            AND status='CLAIMED' AND rendered_at<>'' AND rendered_at<? AND expires_at>?
            AND ticket_id=(SELECT ticket_id FROM relay_links WHERE target_sid=rollover_tickets.target_sid)""",
            (now, *_scope(s), sid, activity_started, now))


def unsynced_cards(cards, session_id, episode_id, *, head_updated_at: str = ""):
    # Episode numbers are local to a session. Fall back to HEAD timestamp for legacy v0.3 rows.
    if session_id and episode_id:
        for i, card in enumerate(cards):
            if (card.session_id, card.episode_id) == (session_id, episode_id):
                return cards[i + 1:]
        return cards
    if head_updated_at:
        return [c for c in cards if c.created_at > head_updated_at]
    return cards


def record_render(repo, s, target, mother, ticket, maximum, epoch):
    """Called under the final render transaction, after all asynchronous waits."""
    now = utc_now_iso()
    key = ticket["ticket_id"] if ticket else ""
    with repo._connect() as db:
        if key:
            db.execute("""UPDATE rollover_tickets SET rendered_at=?
                WHERE ticket_id=? AND target_sid=? AND status='CLAIMED' AND rendered_at=''""",
                (now, key, target))
        db.execute("""INSERT OR REPLACE INTO relay_links
            (project_id,git_branch,task_track,target_sid,mother_sid,ticket_id,max_turn_id,history_epoch,rendered_at)
            VALUES(?,?,?,?,?,?,?,?,?)""", (*_scope(s), target, mother, key, maximum, epoch, now))


def ancestors(repo, s, mother, *, max_hops=16):
    """Only follow rendered, scoped links. A cancelled transfer conveys no ancestry."""
    seen = {mother}
    with repo._connect() as db:
        for _ in range(max_hops):
            link = db.execute("""SELECT l.* FROM relay_links l
                LEFT JOIN rollover_tickets t ON t.ticket_id=l.ticket_id
                WHERE l.project_id=? AND l.git_branch=? AND l.task_track=? AND l.target_sid=?
                  AND (l.ticket_id='' OR t.status IN ('CLAIMED','DELIVERED'))""",
                (*_scope(s), mother)).fetchone()
            if not link:
                return
            mother = link["mother_sid"]
            if (mother in seen or repo.is_session_internal_worker(mother)
                    or repo.history_epoch(mother) != link["history_epoch"]):
                return
            seen.add(mother)
            yield link


def lineage_sids(repo, s, mother_sid, *, max_hops=16):
    chain = [mother_sid] + [r["mother_sid"] for r in ancestors(repo, s, mother_sid, max_hops=max_hops)]
    # Pre-upgrade receipts lack a verified turn boundary. They can rank shared
    # frozen cards, but must never authorize access to an ancestor's raw tail.
    with repo._connect() as db:
        while len(chain) <= max_hops:
            row = db.execute("""SELECT mother_sid FROM rollover_tickets
                WHERE project_id=? AND git_branch=? AND task_track=? AND target_sid=?
                  AND status='DELIVERED' AND rendered_at=''
                ORDER BY delivered_at DESC LIMIT 1""", (*_scope(s), chain[-1])).fetchone()
            if not row or row[0] in chain or repo.is_session_internal_worker(row[0]):
                break
            chain.append(row[0])
    return chain


def independent_sources(repo, s, candidates):
    # A parent that continued working independently must still cause ambiguity.
    sources = set(candidates)
    parents = set()
    with repo._connect() as db:
        for child in sources:
            for link in ancestors(repo, s, child):
                parent = link["mother_sid"]
                if parent not in sources:
                    continue
                if not db.execute("""SELECT 1 FROM turns WHERE session_id=? AND rolled_back=0
                    AND (turn_id>? OR extended_at>?) LIMIT 1""",
                    (parent, link["max_turn_id"], link["rendered_at"])).fetchone():
                    parents.add(parent)
    return sources - parents or sources


def multiple_sources(repo, s, sid, stale):
    recent = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
    candidates = {c.session_id for c in stale if c.created_at >= recent and c.session_id != sid}
    candidates.update(recent_active_sources(repo, s, sid))
    return len(independent_sources(repo, s, candidates)) >= 2


def recent_active_sources(repo, s, exclude_sid: str, *, minutes: int = 30) -> list[str]:
    """Return non-worker sessions on this branch with active unfolded turns within `minutes`."""
    from episodic_ctx.storage.sqlite_repo import is_transcript_deleted

    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
    with repo._connect() as db:
        rows = db.execute("""
            SELECT s.session_id, s.transcript_path, s.cursor_hash,
                   MAX(MAX(t.created_at,t.extended_at)) AS latest_turn_at
            FROM sessions s JOIN turns t ON t.session_id=s.session_id
            WHERE s.project_id=? AND s.git_branch=? AND s.is_internal_worker=0
              AND s.session_id<>? AND t.rolled_back=0 AND t.episode_id IS NULL
              AND MAX(t.created_at,t.extended_at)>=?
            GROUP BY s.session_id
            ORDER BY latest_turn_at DESC, s.session_id
        """, (*_scope(s)[:2], exclude_sid, cutoff)).fetchall()
    live_ids = [
        row["session_id"] for row in rows
        if not is_transcript_deleted(row["transcript_path"], row["cursor_hash"])
    ]
    independent = independent_sources(repo, s, live_ids)
    return [sid for sid in live_ids if sid in independent]


def tail_updates(repo, sid, after):
    with repo._connect() as db:
        return {r[0] for r in db.execute("""SELECT turn_id FROM turns WHERE session_id=?
            AND rolled_back=0 AND episode_id IS NULL AND MAX(created_at,extended_at)>?""", (sid, after))}


def has_prior_delivery(repo, s, mother_sid: str, target_sid: str) -> bool:
    """Return True if an explicit rollover from `mother_sid` to `target_sid` already finished or was cancelled."""
    with repo._connect() as db:
        row = db.execute("""SELECT 1 FROM rollover_tickets
            WHERE project_id=? AND git_branch=? AND task_track=? AND mother_sid=? AND target_sid=?
              AND status IN ('DELIVERED','CANCELLED')
            LIMIT 1""", (*_scope(s), mother_sid, target_sid)).fetchone()
        return row is not None


def reusable_read_token(repo, s, mother_sid: str, target_sid: str, maximum: int, epoch: int, *, first: int = 0) -> str:
    """Reuse an unexpired read-only recovery_token for the same tail boundary, or issue one."""
    with repo.fold_transaction(), repo._connect() as db:
        row = db.execute("""SELECT token_id FROM recovery_tokens
            WHERE project_id=? AND git_branch=? AND task_track=? AND mother_sid=? AND target_sid=?
              AND max_turn_id=? AND history_epoch=? AND first_turn_id=? AND expires_at>?
            ORDER BY created_at DESC LIMIT 1""",
            (*_scope(s), mother_sid, target_sid, maximum, epoch, first, utc_now_iso())).fetchone()
        if row:
            return row[0]
        return issue(repo, s, mother_sid, target_sid, maximum, epoch=epoch, first=first)


_HEAD_ANCHOR_RE = re.compile(r"\[T\d+\]\s*(?:[\"“][^\"”]{0,80}[\"”]\s*[：:\-]?\s*)?")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _clean_head_bullet(text: str) -> str:
    cleaned = _HEAD_ANCHOR_RE.sub("", (text or "").strip())
    return " ".join(cleaned.split()).strip(" ·,;，；:-")


def head_baseline(head_sha: str, owner) -> str:
    payload = [head_sha, asdict(owner) if owner else None]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def head_cards_version(cards, owner) -> str:
    """Bind the displayed decision to its cursor, owner and ordered card revisions."""
    rows = [(c.session_id, c.episode_id, c.revision) for c in cards]
    payload = [asdict(owner) if owner else None, rows]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _head_parts(card):
    topic = " ".join(card.topic.split())
    bullets = []
    for raw in card.confirmed or card.constraints:
        item = _clean_head_bullet(raw)
        if item and item.casefold() != topic.casefold():
            bullets.append(item)
        if len(bullets) == 2:
            break
    return topic, bullets


def synthesize_head_from_cards(stale_cards: list, *, max_chars: int = 400) -> str:
    """Give every acknowledged card a share of the actual on-disk HEAD budget."""
    if not stale_cards:
        return ""
    cap = min(400, max_chars)
    if cap < 48:
        return ""
    parts = [_head_parts(c) for c in reversed(stale_cards)]
    if any(not topic and not bullets for topic, bullets in parts):
        return ""

    def clip(text, budget):
        return text if len(text) <= budget else text[:budget-1].rstrip(" ;；,，:：-") + "…"

    def render(topic, bullets, budget):
        cjk = bool(_CJK_RE.search(topic + "".join(bullets)))
        detail = ("；" if cjk else "; ").join(bullets)
        if topic and detail:
            sep = "：" if cjk else ": "
            if len(topic) + len(sep) + len(detail) > budget:
                topic = clip(topic, max(budget // 3, budget - len(sep) - len(detail)))
            return topic + sep + clip(detail, budget - len(topic) - len(sep))
        return clip(topic or detail, budget)

    lines = [render(*pair, cap) for pair in parts]
    if len("\n".join(lines)) <= cap:
        return "\n".join(lines)
    share = (cap + 1) // len(parts) - 1
    if share < 48:  # Do not silently acknowledge an unrepresentable backlog.
        return ""
    return "\n".join(render(*pair, share) for pair in parts)


def _auto_sync_veto(repo, s, sid, stale, owner, busy, latest_user_input):
    from episodic_ctx.consolidator.router import ConsolidationRouter
    from .fold_lease import active_id

    if not sid:
        return "missing_session"
    links = ancestors(repo, s, sid)
    lineage = {sid}
    with repo._connect() as db:
        for link in links:
            parent = link["mother_sid"]
            # A handoff covers only the prefix actually delivered. The parent
            # can resume independently even when its new turns are now frozen.
            if db.execute("""SELECT 1 FROM turns WHERE session_id=? AND rolled_back=0
                    AND (turn_id>? OR extended_at>?) LIMIT 1""",
                    (parent, link["max_turn_id"], link["rendered_at"])).fetchone():
                return "multiple_sources"
            lineage.add(parent)
        candidates = {r[0] for r in db.execute("""SELECT mother_sid FROM fold_leases
            WHERE project_id=? AND git_branch=? AND task_track=? AND status IN ('ISSUED','CLAIMED')""",
            _scope(s))}
    if any(active_id(repo, other) for other in candidates):
        return "in_flight"
    for other in busy:
        meta = repo.get_session(other)
        if other in lineage or (meta and (meta.project_id, meta.git_branch) == _scope(s)[:2]):
            return "in_flight"
    if any(c.session_id not in lineage for c in stale):
        return "foreign_card"
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
    if any(other not in lineage for other in recent_active_sources(repo, s, sid)):
        return "multiple_sources"
    if owner and owner.last_session_id and owner.last_session_id not in lineage and owner.updated_at >= cutoff:
        return "multiple_sources"
    if owner and owner.updated_at > stale[-1].created_at:
        return "head_newer_than_card"
    if latest_user_input and ConsolidationRouter.has_revision_cue(latest_user_input):
        return "pending_revision"
    if any(ConsolidationRouter.has_revision_cue(t.user_content)
           for source in lineage for t in repo.get_active_turns(source)):
        return "pending_revision"
    return ""


def sync_stale_head_if_safe(
    manager,
    s,
    *,
    sid: str | None = None,
    harness: str | None = None,
    require_single_host: bool = True,
    expected_head_sha256: str | None = None,
    expected_cards_version: str | None = None,
    in_flight_sids: set[str] | frozenset[str] = frozenset(),
    latest_user_input: str | None = None,
    max_chars: int = 400,
) -> dict:
    """Safely advance Branch HEAD from unsynced frozen cards without mutating Open Tasks.

    Enforces strict CAS, single-host isolation (when automatic), active-lease checks,
    revision-cue veto (R09), and correction-overlay anti-revival guards. Never touches
    `pending_tasks.json` (R10). Runs strictly synchronously inside one `fold_transaction()`.
    """
    from episodic_ctx.storage import corrections
    from episodic_ctx.storage.file_ledger import ConcurrencyConflictError
    from episodic_ctx.storage.scope import text_sha256

    repo = manager.repo
    with repo.fold_transaction():
        curr_head, _ = manager.load_branch_state(s)
        curr_sha = text_sha256(curr_head)
        if not require_single_host and (not expected_head_sha256 or not expected_cards_version):
            raise ConcurrencyConflictError("Refresh HEAD and cards before syncing")
        if expected_head_sha256 is not None and curr_sha != expected_head_sha256:
            raise ConcurrencyConflictError("Branch HEAD conflict")

        handoff = manager.load_handoff_meta(s)
        cards = manager.list_project_cards(s, branch=s.git_branch)
        if expected_cards_version is not None and expected_cards_version != head_cards_version(cards, handoff):
            raise ConcurrencyConflictError("Card selection changed. Refresh before syncing")
        stale = (
            unsynced_cards(
                cards,
                handoff.head_synced_session_id,
                handoff.head_synced_up_to_episode,
                head_updated_at=handoff.updated_at,
            )
            if handoff else cards
        )
        if not stale:
            return dict(
                synced=False, reason="already_synced",
                head_text=curr_head, head_sha256=curr_sha, stale_head_count=0,
            )

        def refused(reason):
            return dict(synced=False, reason=reason, head_text=curr_head,
                        head_sha256=curr_sha, stale_head_count=len(stale))

        latest = stale[-1]
        if require_single_host:
            veto = _auto_sync_veto(repo, s, sid, stale, handoff, in_flight_sids, latest_user_input)
            if veto:
                return refused(veto)

        new_head = synthesize_head_from_cards(stale, max_chars=max_chars)
        if not new_head:
            return refused("manual_review_required")
        # Match what will actually be published, not the quoted source anchors.
        # Include untruncated conclusions so clipping cannot mask an invalidation.
        claims = [new_head]
        for card in stale:
            topic, bullets = _head_parts(card)
            claims.extend([topic, *bullets])
        sources = {c.session_id for c in stale}
        if sid:
            sources.add(sid)
        for source in sources:
            view = corrections.state(manager, s, source)
            if view["pending_inputs_count"]:
                return refused("pending_revision")
            if any(r["status"] in ("conflicted", "pending_confirm") for r in view["active"]):
                return refused("conflicted_corrections")
            if any(corrections.affected(view["active"], text) for text in claims):
                return refused("superseded_by_correction")

        baseline = head_baseline(curr_sha, handoff)
        with repo._connect() as db:
            for card in stale:
                row = db.execute("""SELECT head_eligibility,head_baseline,head_source_revision
                    FROM episodes WHERE session_id=? AND episode_id=?""",
                    (card.session_id, card.episode_id)).fetchone()
                if row and row[0] in ("integrity_failed", "superseded_by_correction"):
                    return refused(row[0])
                if require_single_host:
                    if not row or row[0] != "deferred" or row[2] != card.revision:
                        return refused("manual_review_required")
                    if row[1] != baseline:
                        return refused("head_changed")

        saved_head, _ = manager.save_branch_state(s, head_text=new_head, expected_head_sha256=curr_sha)
        owner_harness = harness or latest.source_harness
        owner_sid = sid or latest.session_id
        manager.update_handoff_meta(
            s,
            last_harness=owner_harness,
            last_session_id=owner_sid,
            head_synced_up_to_episode=latest.episode_id,
            head_synced_session_id=latest.session_id,
        )
        repo.record_audit_event(
            owner_sid,
            "head_auto_synced" if require_single_host else "head_manual_synced",
            dict(episode_id=latest.episode_id, synced_count=len(stale)),
        )
        return dict(
            synced=True,
            reason="ok",
            head_text=saved_head,
            head_sha256=text_sha256(saved_head),
            stale_head_count=0,
            stale_head_cards=[],
            synced_episode_id=latest.episode_id,
            synced_count=len(stale),
        )
