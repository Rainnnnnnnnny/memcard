"""Lightweight SQLite repository for session metadata, active/archived turns, and audit logs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections import Counter
import threading
from contextlib import contextmanager, ExitStack
from pathlib import Path
from typing import Any, Iterator

from episodic_ctx.models import EpisodeCard, SessionMeta, Turn, estimate_tokens, utc_now_iso


def clean_preview(text: str, limit: int | None = 160) -> str:
    for tag in ("send_user_message_question_reply", "SYSTEM_MESSAGE", "USER_SETTINGS_CHANGE"):
        text = re.sub(fr"<{tag}>.*?(?:</{tag}>|$)", " ", text, flags=re.S | re.I)
    text = re.sub(r"<ADDITIONAL_METADATA>.*?(?:</ADDITIONAL_METADATA>|$)", " ", text, flags=re.S | re.I)
    text = re.sub(r"</?USER_REQUEST>", " ", text, flags=re.I)
    return " ".join(text.split())[:limit]


def is_transcript_deleted(transcript_path: str | None, cursor_hash: str | None) -> bool:
    """Return True only when a previously observed on-disk host transcript is now absent."""
    if not transcript_path or not cursor_hash:
        return False
    try:
        os.stat(transcript_path)
        return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


def resolve_project_display_names(rows: list[dict]) -> list[dict]:
    result = [dict(row) for row in rows]
    auto = []
    for row in result:
        if row.get("display_name"):
            continue
        root = Path(row["canonical_root"])
        try:
            root = root.resolve(strict=True)
        except (OSError, RuntimeError):
            pass
        name = root.name or row["repo_slug"]
        auto.append((row, name, root.parent.name or root.anchor))
    names = Counter(name.casefold() for _, name, _ in auto)
    pairs = Counter((name.casefold(), parent.casefold()) for _, name, parent in auto)
    # A four-digit tail is a display hint, not a unique identifier.
    used = {r["display_name"].casefold() for r in result if r.get("display_name")}
    for row, name, parent in sorted(auto, key=lambda item: item[0]["project_id"]):
        key = name.casefold()
        label = name if names[key] == 1 else f"{name} ({parent})"
        if pairs[key, parent.casefold()] > 1 or label.casefold() in used:
            pid = row["project_id"]
            base = label
            for width in range(4, max(4, len(pid)) + 1):
                label = f"{base} · {pid[-width:]}"
                if label.casefold() not in used:
                    break
        used.add(label.casefold())
        row["display_name"] = label
    return result


class ImmutableEpisodeIndexError(RuntimeError):
    """Raised if automated code attempts to overwrite an already frozen episode index row."""


class SQLiteRepository:
    """Thread-safe SQLite store using Python stdlib sqlite3 (zero external DB dependencies)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._publications = threading.local()
        self._transaction: sqlite3.Connection | None = None
        self._connection: sqlite3.Connection | None = None
        self.init_db()
        self._upgrade_memcard()

    def _upgrade_memcard(self):
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            from .rollover import migrate
            from . import fold_lease
            migrate(conn)
            fold_lease.migrate(conn)
            from . import corrections
            corrections.migrate(conn)
            conn.execute("""CREATE TABLE IF NOT EXISTS backend_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT,
                session_id TEXT NOT NULL,
                source_harness TEXT NOT NULL DEFAULT 'proxy',
                role TEXT NOT NULL,
                tier TEXT NOT NULL,
                backend_name TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                usage_estimated INTEGER NOT NULL DEFAULT 1,
                latency_ms REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS rhythm_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT,
                session_id TEXT,
                task_type TEXT NOT NULL,
                turns_count REAL NOT NULL,
                prose_tokens REAL NOT NULL,
                trigger_kind TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                created_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS rhythm_overrides (
                task_type TEXT PRIMARY KEY,
                locked INTEGER NOT NULL DEFAULT 0,
                locked_turns REAL,
                locked_tokens REAL,
                updated_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS pin_proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL,
                normalized_key TEXT NOT NULL,
                rule_text TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 1,
                evidence_turns_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(project_id,
                normalized_key))""")
            if conn.execute("PRAGMA user_version").fetchone()[0] < 2:
                conn.execute("PRAGMA user_version=2")
            conn.execute("""CREATE TABLE IF NOT EXISTS projects (
                project_id TEXT PRIMARY KEY,
                repo_slug TEXT NOT NULL,
                canonical_root TEXT NOT NULL,
                storage_mode TEXT NOT NULL DEFAULT 'global',
                ledger_dir TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS track_log_cursors (
                project_id TEXT NOT NULL, source_harness TEXT NOT NULL,
                path_hash TEXT NOT NULL, byte_offset INTEGER NOT NULL,
                PRIMARY KEY (project_id, source_harness, path_hash))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS branch_claims (
                project_id TEXT NOT NULL, git_branch TEXT NOT NULL,
                branch_dir TEXT NOT NULL, task_track TEXT NOT NULL,
                PRIMARY KEY (project_id, git_branch), UNIQUE (project_id, branch_dir))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS task_tracks (
                project_id TEXT NOT NULL,
                git_branch TEXT NOT NULL,
                PRIMARY KEY (project_id, git_branch))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS branch_handoffs (
                project_id TEXT NOT NULL,
                git_branch TEXT NOT NULL,
                branch_slug TEXT NOT NULL,
                last_harness TEXT NOT NULL DEFAULT 'proxy',
                last_session_id TEXT,
                head_commit_sha TEXT DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (project_id,
                git_branch))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS antigravity_hook_state (
                session_id TEXT PRIMARY KEY,
                compact_epoch INTEGER NOT NULL DEFAULT 0,
                compact_offset INTEGER NOT NULL DEFAULT 0,
                injected_epoch INTEGER NOT NULL DEFAULT -1,
                injected_foreign_harness TEXT NOT NULL DEFAULT '',
                injected_foreign_updated_at TEXT NOT NULL DEFAULT '',
                nudged_epoch INTEGER NOT NULL DEFAULT -1,
                nudged_episodes INTEGER NOT NULL DEFAULT -1,
                updated_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS workspace_focus (
                project_id TEXT NOT NULL,
                git_branch TEXT NOT NULL,
                source_harness TEXT NOT NULL DEFAULT 'proxy',
                focused_at TEXT NOT NULL,
                PRIMARY KEY (project_id, git_branch))""")
            shared = ["project_id TEXT","git_branch TEXT","source_harness TEXT NOT NULL DEFAULT 'proxy'"]
            for table, columns in {
                "projects": [
                    "display_name TEXT NOT NULL DEFAULT ''",
                    "profile TEXT NOT NULL DEFAULT 'engineering'",
                ],
                "episodes": shared + [
                    "archive_turn_ids_json TEXT NOT NULL DEFAULT '[]'",
                    "native_tail_attached INTEGER NOT NULL DEFAULT 0",
                    "head_eligibility TEXT NOT NULL DEFAULT 'unknown'",
                    "head_baseline TEXT NOT NULL DEFAULT ''",
                    "head_source_revision INTEGER NOT NULL DEFAULT 0",
                ],
                "sessions": shared + [
                    "hook_focused_at TEXT NOT NULL DEFAULT ''",
                    "hook_focus_kind TEXT NOT NULL DEFAULT ''",
                    "injected_pinned_sha256 TEXT NOT NULL DEFAULT ''",
                    "external_session_id TEXT",
                    "injected_correction_seq INTEGER NOT NULL DEFAULT 0",
                    "rewrite_epoch INTEGER NOT NULL DEFAULT 0",
                    "cursor_hash TEXT NOT NULL DEFAULT ''",
                    "transcript_path TEXT", "transcript_offset INTEGER NOT NULL DEFAULT 0",
                    "host_context_tokens INTEGER NOT NULL DEFAULT 0",
                    "host_context_window INTEGER NOT NULL DEFAULT 0",
                    "host_model TEXT NOT NULL DEFAULT ''",
                    "host_total_tokens INTEGER NOT NULL DEFAULT 0",
                    "is_internal_worker INTEGER NOT NULL DEFAULT 0",
                ],
                "turns": [
                    "source_kind TEXT NOT NULL DEFAULT 'normal'",
                    "continued_from_episode TEXT DEFAULT NULL",
                    "extended_at TEXT NOT NULL DEFAULT ''",
                ],
                "branch_handoffs": [
                    "head_synced_up_to_episode TEXT NOT NULL DEFAULT ''",
                    "head_synced_session_id TEXT NOT NULL DEFAULT ''",
                ],
                "antigravity_hook_state": [
                    "last_seen_at TEXT NOT NULL DEFAULT ''",
                    "delta_cursor_json TEXT NOT NULL DEFAULT '{}'",
                ],
            }.items():
                existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                for col in columns:
                    if col.split()[0] not in existing:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_scope ON sessions(project_id,git_branch,source_harness,external_session_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_project ON episodes(project_id,git_branch,created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_session ON backend_usage(session_id,created_at)")
            if conn.execute("PRAGMA user_version").fetchone()[0] < 3:
                conn.execute("PRAGMA user_version=3")

    @contextmanager
    def fold_transaction(self) -> Iterator[None]:
        """Reserve the writer before checking turns and publishing files. Never await here."""
        with self._lock:
            if self._transaction is not None:
                try:
                    yield
                except BaseException:
                    # Nested writers share one SQLite transaction and one set of before-images.
                    self._rollback_only = True
                    raise
                return
            # File undo must outlive every nested writer, including the SQLite commit itself.
            with ExitStack() as cleanup, self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                self._transaction = conn
                self._rollback_only = False
                self._publications.cleanup = cleanup
                self._publications.journals = {}
                try:
                    yield
                    if self._rollback_only:
                        raise RuntimeError("Nested writer failed, rollback required")
                finally:
                    self._transaction = None
                    del self._publications.cleanup, self._publications.journals

    def active_publication(self, journal: Path):
        return getattr(self._publications, "journals", {}).get(journal)

    def enlist_publication(self, journal: Path, undo: dict, recover) -> None:
        self._publications.journals[journal] = undo
        self._publications.cleanup.callback(recover)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # Every use (including explicit transactions) is serialized by this RLock.
        with self._lock:
            if self._transaction is not None:
                yield self._transaction
                return
            if self._connection is None:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
                try:
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA foreign_keys=ON")
                except BaseException:
                    conn.close()
                    raise
                self._connection = conn
            with self._connection as conn:
                yield conn

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __del__(self):
        if getattr(self, "_connection", None) is not None:
            self.close()

    def init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ledger_commits (
                    token TEXT PRIMARY KEY
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    fingerprint TEXT UNIQUE,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    episode_count INTEGER NOT NULL DEFAULT 0,
                    active_start_turn INTEGER NOT NULL DEFAULT 1,
                    boundary_damping_active INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS turns (
                    session_id TEXT NOT NULL,
                    turn_id INTEGER NOT NULL,
                    user_content TEXT NOT NULL,
                    assistant_content TEXT NOT NULL,
                    episode_id TEXT,
                    char_count INTEGER NOT NULL,
                    token_estimate INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, turn_id),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_turns_active
                    ON turns (session_id, episode_id, turn_id);

                CREATE TABLE IF NOT EXISTS episodes (
                    session_id TEXT NOT NULL,
                    episode_id TEXT NOT NULL,
                    start_turn INTEGER NOT NULL,
                    end_turn INTEGER NOT NULL,
                    topic TEXT NOT NULL,
                    raw_pointer TEXT NOT NULL,
                    token_estimate INTEGER NOT NULL,
                    consolidator_model TEXT NOT NULL,
                    frozen INTEGER NOT NULL DEFAULT 1,
                    user_verified INTEGER NOT NULL DEFAULT 0,
                    json_mtime_ns INTEGER NOT NULL DEFAULT 0,
                    json_sha256 TEXT NOT NULL DEFAULT '',
                    md_mtime_ns INTEGER NOT NULL DEFAULT 0,
                    md_sha256 TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, episode_id),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS episode_sources (
                    session_id TEXT NOT NULL,
                    episode_id TEXT NOT NULL,
                    source_json TEXT NOT NULL,
                    source_sha TEXT NOT NULL,
                    PRIMARY KEY (session_id, episode_id),
                    FOREIGN KEY (session_id, episode_id) REFERENCES episodes(session_id, episode_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_id INTEGER,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audit_session_type
                    ON audit_events (session_id, event_type, id);
                """
            )

            self._migrate_schema(conn)

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        additions = {
            "sessions": ["parent_session_id TEXT", "branch_turn_id INTEGER",
                         "profile TEXT NOT NULL DEFAULT 'general'", "last_static_prefix_sha TEXT NOT NULL DEFAULT ''",
                         "is_internal_worker INTEGER NOT NULL DEFAULT 0"],
            "episodes": ["revision INTEGER NOT NULL DEFAULT 1", "entities_json TEXT NOT NULL DEFAULT '[]'"],
            "turns": ["prose_token_estimate INTEGER NOT NULL DEFAULT 0", "io_token_estimate INTEGER NOT NULL DEFAULT 0",
                      "raw_messages_json TEXT", "rolled_back INTEGER NOT NULL DEFAULT 0",
                      "source_kind TEXT NOT NULL DEFAULT 'normal'",
                      "continued_from_episode TEXT DEFAULT NULL"],
        }
        conn.execute("BEGIN IMMEDIATE")
        for table, columns in additions.items():
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for column in columns:
                if column.split()[0] not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
        # Legacy rows predate the prose/I/O split. Preserve their original count.
        if conn.execute("PRAGMA user_version").fetchone()[0] < 1:
            conn.execute("UPDATE turns SET prose_token_estimate=token_estimate "
                         "WHERE prose_token_estimate=0 AND io_token_estimate=0 AND token_estimate>0")
            conn.execute("PRAGMA user_version = 1")

    def record_publication(self, token: str) -> None:
        if self._transaction is None:
            raise RuntimeError("File publication requires a writer transaction")
        self._transaction.execute("INSERT INTO ledger_commits(token) VALUES (?)", (token,))

    def publication_committed(self, token: str) -> bool:
        with self._lock, self._connect() as conn:
            return conn.execute("SELECT 1 FROM ledger_commits WHERE token=?", (token,)).fetchone() is not None

    def forget_publication(self, token: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM ledger_commits WHERE token=?", (token,))

    def update_session_profile(self, sid: str, profile: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE sessions SET profile=?, updated_at=? WHERE session_id=?",
                         (profile, utc_now_iso(), sid))

    def update_session_prefix_sha(self, session_id: str, static_prefix_sha: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE sessions SET last_static_prefix_sha = ? WHERE session_id = ? AND last_static_prefix_sha != ?",
                         (static_prefix_sha, session_id, static_prefix_sha))

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionMeta:
        keys = row.keys()
        return SessionMeta(
            session_id=row["session_id"],
            project_id=row["project_id"],git_branch=row["git_branch"],source_harness=row["source_harness"],
            external_session_id=row["external_session_id"],transcript_path=row["transcript_path"],
            transcript_offset=row["transcript_offset"],
            is_internal_worker=bool(row["is_internal_worker"]) if "is_internal_worker" in keys else False,
            parent_session_id=row["parent_session_id"],
            branch_turn_id=row["branch_turn_id"],
            profile=row["profile"],
            last_static_prefix_sha=row["last_static_prefix_sha"],
            fingerprint=row["fingerprint"],
            turn_count=row["turn_count"],
            episode_count=row["episode_count"],
            active_start_turn=row["active_start_turn"],
            boundary_damping_active=bool(row["boundary_damping_active"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_turn(row: sqlite3.Row) -> Turn:
        keys = row.keys()
        raw = json.loads(row["raw_messages_json"] or "null")
        return Turn(
            raw_messages=raw,
            has_tool_calls=any(m.get("tool_calls") for m in raw or []),
            prose_token_estimate=row["prose_token_estimate"],
            io_token_estimate=row["io_token_estimate"],
            turn_id=row["turn_id"],
            session_id=row["session_id"],
            user_content=row["user_content"],
            assistant_content=row["assistant_content"],
            episode_id=row["episode_id"],
            char_count=row["char_count"],
            token_estimate=row["token_estimate"],
            created_at=row["created_at"],
            source_kind=row["source_kind"] if "source_kind" in keys and row["source_kind"] else "normal",
            continued_from_episode=row["continued_from_episode"] if "continued_from_episode" in keys else None,
        )

    def get_session(self, session_id: str) -> SessionMeta | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return self._row_to_session(row) if row else None

    def find_session_by_fingerprint(self, fingerprint: str) -> SessionMeta | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            return self._row_to_session(row) if row else None

    def get_or_create_session(
        self,
        session_id: str,
        *,
        fingerprint: str | None = None,
    ) -> SessionMeta:
        existing = self.get_session(session_id)
        if existing is not None and (not fingerprint or existing.fingerprint is not None):
            return existing
        # Recheck after acquiring the writer: another process can create a
        # previously absent session between the fast read and this reservation.
        with self.fold_transaction(), self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is not None:
                if fingerprint and row["fingerprint"] is None:
                    now = utc_now_iso()
                    conn.execute(
                        "UPDATE sessions SET fingerprint = ?, updated_at = ? WHERE session_id = ?",
                        (fingerprint, now, session_id),
                    )
                    row = conn.execute(
                        "SELECT * FROM sessions WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()
                return self._row_to_session(row)

            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, fingerprint, turn_count, episode_count,
                    active_start_turn, boundary_damping_active, created_at, updated_at
                )
                VALUES (?, ?, 0, 0, 1, 0, ?, ?)
                """,
                (session_id, fingerprint, now, now),
            )
            return SessionMeta(
                session_id=session_id,
                fingerprint=fingerprint,
                turn_count=0,
                episode_count=0,
                active_start_turn=1,
                boundary_damping_active=False,
                created_at=now,
                updated_at=now,
            )

    def list_sessions(self, *, include_internal_workers: bool = False) -> list[SessionMeta]:
        with self._lock, self._connect() as conn:
            if include_internal_workers:
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC, session_id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE is_internal_worker = 0 ORDER BY updated_at DESC, session_id ASC"
                ).fetchall()
            return [self._row_to_session(r) for r in rows]

    def mark_session_internal_worker(self, session_id: str) -> None:
        """Persistently mark `session_id` as an internal worker (independent of lease lifecycle)."""
        with self.fold_transaction(), self._connect() as conn:
            row = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            now = utc_now_iso()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, fingerprint, turn_count, episode_count,
                        active_start_turn, boundary_damping_active, is_internal_worker, created_at, updated_at
                    )
                    VALUES (?, NULL, 0, 0, 1, 0, 1, ?, ?)
                    """,
                    (session_id, now, now),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET is_internal_worker = 1, updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )

    def is_session_internal_worker(self, session_id: str) -> bool:
        """Return True if `session_id` is persisted as an internal worker."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT is_internal_worker FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return bool(row and row[0])

    def set_boundary_damping(self, session_id: str, active: bool) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET boundary_damping_active = ?, updated_at = ? WHERE session_id = ?",
                (1 if active else 0, utc_now_iso(), session_id),
            )

    def append_turn(
        self,
        session_id: str,
        user_content: str,
        assistant_content: str,
        *,
        cjk_factor: float = 0.75,
        prose_token_estimate: int | None = None,
        io_token_estimate: int = 0,
        raw_messages: list[dict[str, Any]] | None = None,
        source_kind: str = "normal",
        continued_from_episode: str | None = None,
    ) -> Turn:
        with self.fold_transaction(), self._connect() as conn:
            row = conn.execute(
                "SELECT turn_count FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            now = utc_now_iso()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, fingerprint, turn_count, episode_count,
                        active_start_turn, boundary_damping_active, created_at, updated_at
                    )
                    VALUES (?, NULL, 0, 0, 1, 0, ?, ?)
                    """,
                    (session_id, now, now),
                )
                next_turn_id = 1
            else:
                next_turn_id = int(row["turn_count"]) + 1

            # Preserve superseded rows outside the positive logical turn namespace.
            conn.execute("""UPDATE turns SET turn_id=(SELECT MIN(0, MIN(turn_id))-1 FROM turns WHERE session_id=?)
                            WHERE session_id=? AND turn_id=? AND rolled_back=1""",
                         (session_id, session_id, next_turn_id))
            if prose_token_estimate is None:
                prose_token_estimate = sum(estimate_tokens(s, cjk_factor=cjk_factor)
                                           for s in (user_content, assistant_content))
            turn = Turn(
                token_estimate=prose_token_estimate + io_token_estimate,
                prose_token_estimate=prose_token_estimate,
                io_token_estimate=io_token_estimate,
                raw_messages=raw_messages,
                has_tool_calls=any(m.get("tool_calls") for m in raw_messages or []),
                turn_id=next_turn_id,
                session_id=session_id,
                user_content=user_content,
                assistant_content=assistant_content,
                episode_id=None,
                created_at=now,
                source_kind=source_kind,
                continued_from_episode=continued_from_episode,
            )
            conn.execute(
                """
                INSERT INTO turns (
                    session_id, turn_id, user_content, assistant_content,
                    episode_id, char_count, token_estimate, created_at,
                    prose_token_estimate, io_token_estimate, raw_messages_json,
                    source_kind, continued_from_episode
                )
                VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn.session_id,
                    turn.turn_id,
                    turn.user_content,
                    turn.assistant_content,
                    turn.char_count,
                    turn.token_estimate,
                    turn.created_at,
                    turn.prose_token_estimate,
                    turn.io_token_estimate,
                    json.dumps(raw_messages, ensure_ascii=False) if raw_messages is not None else None,
                    turn.source_kind,
                    turn.continued_from_episode,
                ),
            )
            conn.execute(
                "UPDATE sessions SET turn_count = ?, updated_at = ? WHERE session_id = ?",
                (next_turn_id, now, session_id),
            )
            return turn

    def extend_active_turn(
        self,
        session_id: str,
        turn_id: int,
        assistant_content: str,
        *,
        prose_token_estimate: int = 0,
        io_token_estimate: int = 0,
        raw_messages: list[dict[str, Any]] | None = None,
    ) -> Turn | None:
        """Merge an assistant-only continuation (e.g. background task wakeup) into the active user turn."""
        with self.fold_transaction(), self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM turns WHERE session_id=? AND turn_id=? AND episode_id IS NULL AND rolled_back=0",
                (session_id, turn_id),
            ).fetchone()
            if row is None:
                return None
            prev = row["assistant_content"]
            merged = f"{prev}\n{assistant_content}" if prev and assistant_content else (prev or assistant_content)
            prev_raw = json.loads(row["raw_messages_json"] or "null")
            merged_raw = [*(prev_raw or []), *raw_messages] if raw_messages is not None else prev_raw
            prose = int(row["prose_token_estimate"]) + max(0, int(prose_token_estimate))
            io = int(row["io_token_estimate"]) + max(0, int(io_token_estimate))
            now = utc_now_iso()
            conn.execute(
                """
                UPDATE turns
                SET assistant_content=?, char_count=?, token_estimate=?,
                    prose_token_estimate=?, io_token_estimate=?, raw_messages_json=?, extended_at=?
                WHERE session_id=? AND turn_id=? AND rolled_back=0 AND episode_id IS NULL
                """,
                (
                    merged, len(row["user_content"]) + len(merged), prose + io, prose, io,
                    json.dumps(merged_raw, ensure_ascii=False) if merged_raw is not None else None,
                    now, session_id, turn_id,
                ),
            )
            conn.execute("UPDATE sessions SET updated_at=? WHERE session_id=?", (now, session_id))
            updated = conn.execute(
                "SELECT * FROM turns WHERE session_id=? AND turn_id=? AND rolled_back=0", (session_id, turn_id)
            ).fetchone()
            return self._row_to_turn(updated)

    def rollback_active_turns(self, sid: str, after_turn_id: int) -> list[int]:
        with self.fold_transaction(), self._connect() as conn:
            rows = conn.execute("SELECT turn_id FROM turns WHERE session_id=? AND turn_id>? "
                                "AND rolled_back=0 AND episode_id IS NULL ORDER BY turn_id",
                                (sid, after_turn_id)).fetchall()
            ids = [row[0] for row in rows]
            if ids:
                conn.execute("UPDATE turns SET rolled_back=1 WHERE session_id=? AND turn_id>? AND episode_id IS NULL",
                             (sid, after_turn_id))
                conn.execute("UPDATE sessions SET turn_count=?, updated_at=? WHERE session_id=?",
                             (after_turn_id, utc_now_iso(), sid))
                from . import corrections
                corrections.rollback(conn,sid,after_turn_id)
                self.record_audit_event(sid, "active_rollback", {"turn_ids": ids})
                if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fold_leases'").fetchone():
                    from .fold_lease import supersede_stale_history
                    epoch = conn.execute(
                        "SELECT rewrite_epoch+(SELECT COUNT(*) FROM turns WHERE session_id=s.session_id AND rolled_back=1) FROM sessions s WHERE session_id=?", (sid,)
                    ).fetchone()[0]
                    supersede_stale_history(conn, sid, epoch)
            return ids

    def fork_session(self, parent_sid: str, branch_sid: str, branch_turn_id: int) -> SessionMeta:
        with self.fold_transaction(), self._connect() as conn:
            parent = self.get_session(parent_sid)
            if not parent:
                raise LookupError(parent_sid)
            now = utc_now_iso()
            conn.execute("""INSERT INTO sessions(session_id, parent_session_id, branch_turn_id, profile,
                            created_at, updated_at) VALUES (?,?,?,?,?,?)""",
                         (branch_sid, parent_sid, branch_turn_id, parent.profile, now, now))
            return self._row_to_session(conn.execute("SELECT * FROM sessions WHERE session_id=?", (branch_sid,)).fetchone())

    def branch_session_stats(
        self,
        project_id: str,
        branch: str,
        *,
        include_empty: bool = True,
        include_internal_workers: bool = False,
    ) -> list[dict]:
        # Same active predicate as get_active_turns, without materializing transcripts.
        # Late continuations stay in the active buffer for losslessness, but never inflate user turn counts.
        with self._lock, self._connect() as conn:
            rows = conn.execute("""
                SELECT s.session_id, s.source_harness, s.external_session_id, s.updated_at, s.hook_focused_at, s.hook_focus_kind,
                       COALESCE(s.transcript_path,'') <> '' AS has_transcript,
                       s.transcript_path, s.cursor_hash,
                       (SELECT topic FROM episodes e WHERE e.session_id=s.session_id AND e.frozen=1
                        ORDER BY e.end_turn DESC, e.created_at DESC LIMIT 1) AS latest_topic,
                       (SELECT user_content FROM turns u WHERE u.session_id=s.session_id AND u.rolled_back=0
                        AND u.source_kind != 'late_continuation'
                        ORDER BY u.turn_id LIMIT 1) AS first_message,
                       s.host_context_window, s.host_model, s.host_context_tokens, s.host_total_tokens, s.episode_count AS folded_cards,
                       COUNT(t.turn_id) FILTER (WHERE t.episode_id IS NULL AND t.source_kind != 'late_continuation') AS active_turns,
                       COALESCE(SUM(t.prose_token_estimate) FILTER (WHERE t.episode_id IS NULL),0) AS active_prose_tokens,
                       COALESCE(SUM(t.io_token_estimate) FILTER (WHERE t.episode_id IS NULL),0) AS active_io_tokens,
                       CASE WHEN s.host_total_tokens > 0 THEN s.host_total_tokens
                            ELSE COALESCE(SUM(t.token_estimate),0) END AS total_tokens,
                       COALESCE(MAX(MAX(t.created_at,t.extended_at)), '') AS last_turn_at,
                       COALESCE((SELECT MAX(e2.created_at) FROM episodes e2 WHERE e2.session_id=s.session_id AND e2.frozen=1), '') AS last_episode_at
                FROM sessions s LEFT JOIN turns t ON t.session_id=s.session_id AND t.rolled_back=0
                WHERE s.project_id=? AND s.git_branch=? AND (? OR s.is_internal_worker=0)
                GROUP BY s.session_id HAVING ? OR COUNT(t.turn_id)>0 OR s.episode_count>0
                ORDER BY s.updated_at DESC, s.session_id
            """, (project_id, branch, include_internal_workers, include_empty))
            stats = [dict(row) for row in rows]
        filtered = []
        for row in stats:
            deleted = is_transcript_deleted(row.pop("transcript_path", None), row.pop("cursor_hash", None))
            row["transcript_deleted"] = deleted
            if deleted:
                row["active_turns"] = 0
                row["active_prose_tokens"] = 0
                row["active_io_tokens"] = 0
                if not include_empty and not row["folded_cards"]:
                    continue
            # A background archive is activity for delta sync, not foreground user input.
            real_at = max(row["last_turn_at"] or "", row.pop("last_episode_at") or "")
            row["last_activity_at"] = min(row["updated_at"], real_at) if (real_at and row["updated_at"]) else real_at
            # Bootstrap inserts turns now but restores the source log's mtime on the session.
            # Bound the foreground fallback too, without letting later archives advance it.
            row["last_turn_at"] = min(row["last_turn_at"], row["last_activity_at"])
            row["current_context_tokens"] = (0 if deleted else (
                row["host_context_tokens"] or row["active_prose_tokens"] + row["active_io_tokens"]
            ))
            message = clean_preview(row.pop("first_message") or "", 37)
            summary = message[:36] + ("…" if len(message) > 36 else "")
            fallback = (row["external_session_id"] or row["session_id"])[:12]
            row["display_label"] = (row.pop("latest_topic") or "").strip() or summary or fallback
            filtered.append(row)
        stats = filtered
        counts = Counter(r["display_label"] for r in stats)
        prefixes = Counter((r["display_label"], r["session_id"][:6]) for r in stats)
        for row in stats:
            if counts[row["display_label"]] > 1:
                sid = row["session_id"]
                row["display_label"] += " · " + (sid[:6] if prefixes[row["display_label"], sid[:6]] == 1 else sid)
        return stats

    def preview_version(self) -> tuple[int, int]:
        """Detect both local writes and commits from other SQLite connections."""
        with self._connect() as conn:
            return conn.total_changes, conn.execute("PRAGMA data_version").fetchone()[0]

    def recent_active_turns(
        self,
        project_id: str,
        branch: str,
        *,
        limit: int = 5,
        include_internal_workers: bool = False,
    ) -> list[dict]:
        if limit == 0:
            return []
        with self._lock, self._connect() as conn:
            rows = conn.execute("""
                SELECT t.session_id, s.source_harness, t.turn_id, t.created_at, t.user_content,
                       t.assistant_content, t.prose_token_estimate, t.io_token_estimate,
                       t.source_kind, t.continued_from_episode,
                       s.transcript_path, s.cursor_hash
                FROM sessions s JOIN turns t ON s.session_id=t.session_id
                WHERE s.project_id=? AND s.git_branch=? AND (? OR s.is_internal_worker=0)
                  AND t.episode_id IS NULL AND t.rolled_back=0
                ORDER BY s.updated_at DESC, t.created_at DESC, t.turn_id DESC
            """, (project_id, branch, include_internal_workers))
            raw = [dict(row) for row in rows]
        deleted_by_sid: dict[str, bool] = {}
        out: list[dict] = []
        for row in raw:
            tp = row.pop("transcript_path", None)
            ch = row.pop("cursor_hash", None)
            sid = row["session_id"]
            deleted = deleted_by_sid.get(sid)
            if deleted is None:
                deleted = is_transcript_deleted(tp, ch)
                deleted_by_sid[sid] = deleted
            if deleted:
                continue
            out.append(row)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def latest_episode_id(self, session_id: str) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT episode_id FROM episodes WHERE session_id = ? "
                "ORDER BY end_turn DESC, created_at DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            return str(row["episode_id"]) if row else None

    def get_turn_coverage(self, session_id: str, turn_ids: list[int]) -> tuple[list[int], list[int]]:
        """Return `(covered_turn_ids, uncovered_turn_ids)` for a fixed target turn_id set."""
        if not turn_ids:
            return [], []
        placeholders = ",".join("?" for _ in turn_ids)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT turn_id, episode_id FROM turns "
                f"WHERE session_id = ? AND turn_id IN ({placeholders}) AND rolled_back = 0",
                [session_id, *turn_ids],
            ).fetchall()
        ep_by_id = {int(r["turn_id"]): r["episode_id"] for r in rows}
        covered = [tid for tid in turn_ids if ep_by_id.get(tid) is not None]
        uncovered = [tid for tid in turn_ids if ep_by_id.get(tid) is None]
        return covered, uncovered

    def get_folded_turns(self, session_id: str) -> list[Turn]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? AND episode_id IS NOT NULL AND rolled_back = 0 "
                "ORDER BY turn_id DESC",
                (session_id,),
            ).fetchall()
            return [self._row_to_turn(r) for r in rows]

    def get_active_turns(self, session_id: str) -> list[Turn]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM turns
                WHERE session_id = ? AND episode_id IS NULL AND rolled_back = 0
                ORDER BY turn_id ASC
                """,
                (session_id,),
            ).fetchall()
            return [self._row_to_turn(r) for r in rows]

    def history_epoch(self, sid: str) -> int:
        # Superseded rows are retained, even after their logical ID is reused.
        with self._lock, self._connect() as conn:
            row = conn.execute("""SELECT rewrite_epoch+(SELECT COUNT(*) FROM turns
                WHERE session_id=s.session_id AND rolled_back=1) FROM sessions s WHERE session_id=?""",(sid,)).fetchone()
            return row[0] if row else 0

    def first_user_content(self, sid: str) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT user_content FROM turns WHERE session_id=? AND turn_id=1 AND rolled_back=0",
                               (sid,)).fetchone()
            return row[0] if row else None

    def get_all_turns(self, session_id: str) -> list[Turn]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? AND rolled_back = 0 ORDER BY turn_id ASC",
                (session_id,),
            ).fetchall()
            return [self._row_to_turn(r) for r in rows]

    def next_episode_id(self, session_id: str) -> str:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT episode_count FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            existing_rows = conn.execute(
                "SELECT episode_id FROM episodes WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            max_num = int(row["episode_count"]) if row is not None else 0
            for er in existing_rows:
                ep_id: str = er["episode_id"]
                if ep_id.startswith("ep_"):
                    try:
                        max_num = max(max_num, int(ep_id.split("_", 1)[1]))
                    except ValueError:
                        pass
            return f"ep_{max_num + 1:03d}"

    def register_episode(
        self,
        card: EpisodeCard,
        *,
        json_mtime_ns: int,
        json_sha256: str,
        md_mtime_ns: int = 0,
        md_sha256: str = "",
    ) -> None:
        """Index a newly frozen episode. Refuses to overwrite an already-frozen episode."""
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT frozen FROM episodes WHERE session_id = ? AND episode_id = ?",
                (card.session_id, card.episode_id),
            ).fetchone()
            if existing is not None:
                raise ImmutableEpisodeIndexError(
                    f"Episode {card.episode_id} in session {card.session_id} is already frozen and immutable."
                )

            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO episodes (
                    session_id, episode_id, start_turn, end_turn, topic, raw_pointer,
                    token_estimate, consolidator_model, frozen, user_verified,
                    json_mtime_ns, json_sha256, md_mtime_ns, md_sha256, created_at, updated_at, revision, entities_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    card.session_id,
                    card.episode_id,
                    card.turn_range[0],
                    card.turn_range[1],
                    card.topic,
                    card.raw_pointer,
                    card.token_estimate,
                    card.consolidator_model,
                    1 if card.frozen else 0,
                    1 if card.user_verified else 0,
                    json_mtime_ns,
                    json_sha256,
                    md_mtime_ns,
                    md_sha256,
                    card.created_at,
                    now,
                    card.revision,
                    json.dumps(card.entities, ensure_ascii=False),
                ),
            )

            conn.execute("""UPDATE episodes SET project_id=?,git_branch=?,source_harness=?
                WHERE session_id=? AND episode_id=?""",
                (card.project_id,card.git_branch,card.source_harness,card.session_id,card.episode_id))

    def mark_turns_folded(
        self,
        session_id: str,
        turn_ids: list[int],
        episode_id: str,
        *,
        boundary_damping_next: bool = False,
    ) -> None:
        self.cas_mark_turns_folded(session_id, turn_ids, episode_id, boundary_damping_next=boundary_damping_next)

    def are_turns_active(self, session_id: str, turn_ids: list[int]) -> bool:
        if not turn_ids:
            return False
        placeholders = ",".join("?" for _ in turn_ids)
        with self._lock, self._connect() as conn:
            count = conn.execute(
                f"SELECT COUNT(*) FROM turns WHERE session_id=? AND turn_id IN ({placeholders}) "
                "AND episode_id IS NULL AND rolled_back=0", [session_id, *turn_ids],
            ).fetchone()[0]
            return count == len(turn_ids)

    def cas_mark_turns_folded(self, session_id: str, turn_ids: list[int], episode_id: str,
                              *, boundary_damping_next: bool = False) -> bool:
        if not turn_ids:
            return False
        with self._lock, self._connect() as conn:
            placeholders = ",".join("?" for _ in turn_ids)
            conn.execute("SAVEPOINT mark_folded")
            cursor = conn.execute(
                f"UPDATE turns SET episode_id=? WHERE session_id=? AND turn_id IN ({placeholders}) "
                "AND episode_id IS NULL AND rolled_back=0", [episode_id, session_id, *turn_ids],
            )
            if cursor.rowcount != len(turn_ids):
                conn.execute("ROLLBACK TO mark_folded")
                conn.execute("RELEASE mark_folded")
                return False
            ep_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM episodes WHERE session_id = ?",
                (session_id,),
            ).fetchone()["cnt"]
            next_active_start = conn.execute(
                "SELECT MIN(turn_id) FROM turns WHERE session_id=? AND episode_id IS NULL AND rolled_back=0",
                (session_id,),
            ).fetchone()[0] or max(turn_ids) + 1
            conn.execute(
                """
                UPDATE sessions
                SET episode_count = ?,
                    active_start_turn = ?,
                    boundary_damping_active = ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    int(ep_count),
                    next_active_start,
                    1 if boundary_damping_next else 0,
                    utc_now_iso(),
                    session_id,
                ),
            )

            conn.execute("RELEASE mark_folded")
            return True

    def update_episode_from_refold(self, card: EpisodeCard, *, json_mtime_ns: int, json_sha256: str,
                                   md_mtime_ns: int, md_sha256: str) -> None:
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """UPDATE episodes SET topic=?, token_estimate=?, consolidator_model=?, user_verified=?,
                   revision=?, entities_json=?, json_mtime_ns=?, json_sha256=?, md_mtime_ns=?, md_sha256=?,
                   updated_at=? WHERE session_id=? AND episode_id=? AND revision=?""",
                (card.topic, card.token_estimate, card.consolidator_model, card.user_verified,
                 card.revision, json.dumps(card.entities, ensure_ascii=False), json_mtime_ns, json_sha256,
                 md_mtime_ns, md_sha256, utc_now_iso(), card.session_id, card.episode_id, card.revision - 1),
            )
            if not cursor.rowcount:
                raise ValueError("Missing or stale refold revision")

    def save_episode_source(self, sid: str, eid: str, source: dict) -> None:
        """Immutable boundary evidence, independent of editable card revisions."""
        data = json.dumps(source, sort_keys=True, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute("INSERT INTO episode_sources VALUES (?,?,?,?)",
                         (sid, eid, data, hashlib.sha256(data.encode()).hexdigest()))

    def get_episode_source(self, sid: str, eid: str) -> dict:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT source_json, source_sha FROM episode_sources "
                               "WHERE session_id=? AND episode_id=?", (sid, eid)).fetchone()
            if row is None:
                return {}
            if hashlib.sha256(row[0].encode()).hexdigest() != row[1]:
                raise ValueError("Episode evidence checksum mismatch")
            return json.loads(row[0])

    def get_episode_index(self, session_id: str) -> dict[str, dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE session_id = ? ORDER BY start_turn ASC, episode_id ASC",
                (session_id,),
            ).fetchall()
            return {row["episode_id"]: dict(row) for row in rows}

    def update_episode_from_hot_reload(
        self,
        card: EpisodeCard,
        *,
        json_mtime_ns: int,
        json_sha256: str,
        md_mtime_ns: int = 0,
        md_sha256: str = "",
    ) -> None:
        """Update indexed metadata after detecting a manual white-box edit on disk."""
        with self._lock, self._connect() as conn:
            now = utc_now_iso()
            cursor = conn.execute(
                """
                UPDATE episodes
                SET topic = ?, entities_json = ?, revision = ?, token_estimate = ?,
                    user_verified = ?,
                    json_mtime_ns = ?,
                    json_sha256 = ?,
                    md_mtime_ns = ?,
                    md_sha256 = ?,
                    updated_at = ?
                WHERE session_id = ? AND episode_id = ?
                """,
                (
                    card.topic, json.dumps(card.entities, ensure_ascii=False), card.revision, card.token_estimate,
                    1 if card.user_verified else 0,
                    json_mtime_ns,
                    json_sha256,
                    md_mtime_ns,
                    md_sha256,
                    now,
                    card.session_id,
                    card.episode_id,
                ),
            )
            if cursor.rowcount == 0:
                if self._transaction is None:
                    conn.rollback()
                self.get_or_create_session(card.session_id)
                self.register_episode(card, json_mtime_ns=json_mtime_ns, json_sha256=json_sha256,
                                      md_mtime_ns=md_mtime_ns, md_sha256=md_sha256)

    def record_audit_event(
        self,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        turn_id: int | None = None,
    ) -> int:
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO audit_events (session_id, turn_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    turn_id,
                    event_type,
                    json.dumps(payload, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def delete_synthetic_turn(self, sid: str, turn_id: int, episode_id: str) -> bool:
        """Remove a replaced `[native_commit]` placeholder turn row inside the active write transaction."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM turns WHERE session_id=? AND turn_id=? AND episode_id=? "
                "AND rolled_back=0 AND user_content LIKE '[native_commit] %'",
                (sid, turn_id, episode_id),
            )
            return bool(cursor.rowcount)

    def pending_native_commit(self, sid: str, turn_id: int) -> dict[str, Any] | None:
        """Under the ingest writer lock, require the first ordinary turn after a full commit."""
        with self._lock, self._connect() as db:
            event = db.execute("""SELECT event_type, payload_json FROM audit_events
                WHERE session_id=? AND event_type IN ('native_commit','post_commit_attached','active_rollback')
                ORDER BY id DESC LIMIT 1""", (sid,)).fetchone()
            if not event or event["event_type"] != "native_commit":
                return None
            data = json.loads(event["payload_json"])
            ids = data.get("archived_turn_ids")
            if not ids or not data.get("episode_id") or data["episode_id"] != self.latest_episode_id(sid):
                return None
            if db.execute("""SELECT 1 FROM turns WHERE session_id=? AND rolled_back=0
                    AND source_kind='normal' AND turn_id<? AND (turn_id>? OR episode_id IS NULL)
                    LIMIT 1""", (sid, turn_id, ids[-1])).fetchone():
                return None
            return data

    def list_audit_events(
        self,
        session_id: str,
        *,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if event_type:
                rows = conn.execute(
                    """
                    SELECT * FROM audit_events
                    WHERE session_id = ? AND event_type = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (session_id, event_type, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM audit_events
                    WHERE session_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                try:
                    item["payload"] = json.loads(item.pop("payload_json"))
                except json.JSONDecodeError:
                    item["payload"] = {}
                results.append(item)
            return results

    def list_branch_audit_events(
        self,
        project_id: str,
        git_branch: str,
        *,
        event_types: tuple[str, ...] | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Return latest background audit events scoped to a project branch."""
        with self._lock, self._connect() as conn:
            if event_types:
                placeholders = ",".join("?" for _ in event_types)
                rows = conn.execute(
                    f"""
                    SELECT a.id, a.session_id, a.turn_id, a.event_type, a.payload_json, a.created_at,
                           s.source_harness
                    FROM audit_events a
                    JOIN sessions s ON s.session_id = a.session_id
                    WHERE s.project_id = ? AND s.git_branch = ?
                      AND a.event_type IN ({placeholders})
                    ORDER BY a.id DESC LIMIT ?
                    """,
                    (project_id, git_branch, *event_types, max(1, min(int(limit), 20))),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT a.id, a.session_id, a.turn_id, a.event_type, a.payload_json, a.created_at,
                           s.source_harness
                    FROM audit_events a
                    JOIN sessions s ON s.session_id = a.session_id
                    WHERE s.project_id = ? AND s.git_branch = ?
                    ORDER BY a.id DESC LIMIT ?
                    """,
                    (project_id, git_branch, max(1, min(int(limit), 20))),
                ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                try:
                    item["payload"] = json.loads(item.pop("payload_json"))
                except json.JSONDecodeError:
                    item["payload"] = {}
                results.append(item)
            return results

    def record_backend_usage(self, session_id, role, tier, result, project_id=None, source_harness="proxy"):
        with self._connect() as conn:
            meta = self.get_session(session_id)
            if meta and meta.project_id:
                project_id, source_harness = meta.project_id,meta.source_harness
            conn.execute("""INSERT INTO backend_usage
                (session_id,project_id,source_harness,role,tier,backend_name,model,input_tokens,
                 output_tokens,usage_estimated,latency_ms,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (session_id, project_id, source_harness, role, tier, result.backend_name, result.model,
                 result.input_tokens, result.output_tokens, result.usage_estimated, result.latency_ms, utc_now_iso()))

    def session_context_meter(self, sid: str) -> dict:
        with self._connect() as db:
            row = db.execute("""SELECT host_context_tokens, host_context_window, host_model, source_harness
                                FROM sessions WHERE session_id=?""", (sid,)).fetchone()
            return dict(row) if row else {}

    def update_session_host_tokens(self, session_id, *, total_tokens=0, delta_tokens=0,
                                   context_tokens=0, reset_context=False, context_window=0, host_model=""):
        with self._connect() as conn:
            model = host_model.strip() if isinstance(host_model, str) else ""
            window = context_window if type(context_window) is int and 4096 <= context_window <= 10_000_000 else 0
            if window or model:
                conn.execute("""
                    UPDATE sessions SET host_context_window=CASE
                        WHEN :window > 0 THEN :window
                        WHEN :model != '' AND host_model != '' AND host_model != :model THEN 0
                        ELSE host_context_window END,
                        host_model=COALESCE(NULLIF(:model, ''), host_model), updated_at=:now
                    WHERE session_id=:sid
                """, dict(window=window, model=model, now=utc_now_iso(), sid=session_id))
            if context_tokens > 0 or reset_context:
                conn.execute("UPDATE sessions SET host_context_tokens=?, updated_at=? WHERE session_id=?",
                             (max(0, context_tokens), utc_now_iso(), session_id))
            if total_tokens > 0:
                conn.execute("UPDATE sessions SET host_total_tokens=MAX(host_total_tokens, ?) WHERE session_id=?",
                             (total_tokens, session_id))
            if delta_tokens > 0:
                conn.execute("UPDATE sessions SET host_total_tokens=host_total_tokens+? WHERE session_id=?",
                             (delta_tokens, session_id))

    def get_quota_summary(self, session_id=None, project_id=None):
        from episodic_ctx.models import QuotaSummary

        summary = QuotaSummary()
        with self._connect() as conn:
            for row in conn.execute("""SELECT tier,role,backend_name,count(*) n,sum(input_tokens) i,
                    sum(output_tokens) o,sum(usage_estimated) e FROM backend_usage
                    WHERE (? IS NULL OR session_id=?) AND (? IS NULL OR project_id=?)
                    GROUP BY tier,role,backend_name""", (session_id,session_id,project_id,project_id)):
                n, key = row["n"], row["backend_name"]
                summary.by_backend[key] = summary.by_backend.get(key, 0) + n
                if row["tier"] == "primary":
                    summary.pro_calls += n
                else:
                    summary.flash_calls += n
                if row["role"] == "refold":
                    summary.refold_calls += n
                summary.bg_input_tokens += row["i"]
                summary.bg_output_tokens += row["o"]
                summary.usage_estimated_calls += row["e"]
            summary.main_session_tokens = conn.execute("""SELECT SUM(
                CASE WHEN s.host_total_tokens > 0 THEN s.host_total_tokens
                     ELSE COALESCE((SELECT SUM(t.token_estimate) FROM turns t
                                    WHERE t.session_id=s.session_id), 0) END)
                FROM sessions s WHERE s.is_internal_worker=0
                  AND (? IS NULL OR s.session_id=?) AND (? IS NULL OR s.project_id=?)""",
                (session_id,session_id,project_id,project_id)).fetchone()[0] or 0
        if summary.main_session_tokens:
            summary.estimated_overhead_pct = round(
                100*(summary.bg_input_tokens+summary.bg_output_tokens)/summary.main_session_tokens, 2)
        return summary

    def upsert_project(self,scope):
        now = utc_now_iso()
        with self._connect() as c:
            c.execute("""INSERT INTO projects (project_id, repo_slug, canonical_root, storage_mode,
                ledger_dir, created_at, updated_at) VALUES(?,?,?,?,?,?,?) ON CONFLICT(project_id)
                DO UPDATE SET ledger_dir=excluded.ledger_dir,storage_mode=excluded.storage_mode,
                updated_at=excluded.updated_at""",(scope.project_id,scope.repo_slug,scope.canonical_root,
                scope.storage_mode,str(scope.ledger_dir),now,now))

    def claim_branch(self, scope):
        """A real Git ref can have exactly the same name as a synthetic branch."""
        key = (scope.project_id, scope.git_branch)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT task_track FROM branch_claims WHERE project_id=? AND git_branch=?", key
            ).fetchone()
            if existing and existing[0] == scope.task_track:
                return
        with self.fold_transaction(), self._connect() as conn:
            existing = conn.execute(
                "SELECT task_track,git_branch FROM branch_claims WHERE project_id=? AND (git_branch=? OR branch_dir=?)",
                (*key, scope.branch_dir_name)).fetchone()
            if existing:
                if tuple(existing) != (scope.task_track, scope.git_branch):
                    raise ValueError("Branch / task track collision")
                return
            # Respect data created before the claim index was introduced.
            tracked = scope.git_branch in self.tracked_branches(scope.project_id)
            if tracked and not scope.task_track:
                raise ValueError("Branch / task track collision")
            if scope.task_track and not tracked:
                used = conn.execute("""
                    SELECT 1 FROM sessions WHERE project_id=? AND git_branch=?
                    UNION ALL SELECT 1 FROM branch_handoffs WHERE project_id=? AND git_branch=? LIMIT 1
                """, key + key).fetchone()
                if used or (scope.ledger_dir / "branches" / scope.branch_dir_name).exists():
                    raise ValueError("Existing branch / task track collision")
                conn.execute("INSERT INTO task_tracks VALUES (?, ?)", key)
            conn.execute("INSERT INTO branch_claims VALUES (?, ?, ?, ?)",
                         (*key, scope.branch_dir_name, scope.task_track))

    @staticmethod
    def _log_key(meta):
        path = os.path.normcase(os.path.normpath(meta.transcript_path))
        return (meta.project_id, meta.source_harness, hashlib.sha256(path.encode()).hexdigest())

    def transcript_cursor(self, meta):
        """A shared log has one consumed prefix, including after truncation."""
        key = self._log_key(meta)
        with self._connect() as conn:
            row = conn.execute("""
                SELECT byte_offset FROM track_log_cursors
                WHERE project_id=? AND source_harness=? AND path_hash=?
            """, key).fetchone()
            if row:
                return row[0]
            # Seed a new track from previously consumed sessions, including
            # ordinary branches that used the same transcript before tracking.
            if meta.git_branch not in self.tracked_branches(meta.project_id):
                return meta.transcript_offset
            rows = conn.execute("""
                SELECT transcript_path, transcript_offset FROM sessions
                WHERE project_id=? AND source_harness=? AND transcript_path IS NOT NULL
            """, key[:2])
            path = os.path.normcase(os.path.normpath(meta.transcript_path))
            return max((cursor for other, cursor in rows if os.path.normcase(os.path.normpath(other)) == path),
                       default=meta.transcript_offset)

    def advance_transcript(self, meta, offset):
        # The caller rechecked transcript_cursor inside the same writer transaction.
        self.update_transcript_offset(meta.session_id, offset)
        key = self._log_key(meta)
        with self._connect() as conn:
            if meta.git_branch in self.tracked_branches(meta.project_id):
                conn.execute("INSERT OR REPLACE INTO track_log_cursors VALUES (?, ?, ?, ?)", (*key, offset))
            else:
                conn.execute("""
                    UPDATE track_log_cursors SET byte_offset=?
                    WHERE project_id=? AND source_harness=? AND path_hash=?
                """, (offset, *key))

    def tracked_branches(self, project_id):
        with self._connect() as conn:
            return [r[0] for r in conn.execute(
                "SELECT git_branch FROM task_tracks WHERE project_id=? ORDER BY git_branch", (project_id,))]

    def set_project_display_name(self, project_id: str, display_name: str) -> str:
        name = " ".join(display_name.split())
        if len(name) > 80:
            raise ValueError("Project name exceeds 80 characters")
        with self.fold_transaction(), self._connect() as conn:
            conn.execute("UPDATE projects SET display_name=? WHERE project_id=?", (name, project_id))
            rows = self.list_projects()
        return next(r["display_name"] for r in resolve_project_display_names(rows)
                    if r["project_id"] == project_id)

    def list_projects(self):
        with self._connect() as c:
            return [dict(r) for r in c.execute("SELECT * FROM projects ORDER BY updated_at DESC")]

    def get_injected_pinned_sha256(self, sid):
        with self._connect() as db:
            row = db.execute("SELECT injected_pinned_sha256 FROM sessions WHERE session_id=?", (sid,)).fetchone()
            return row[0] if row else ""

    def set_injected_pinned_sha256(self, sid, sha):
        with self._connect() as db:
            db.execute("UPDATE sessions SET injected_pinned_sha256=? WHERE session_id=?", (sha, sid))

    def record_workspace_focus(
        self,
        project_id: str,
        git_branch: str,
        source_harness: str = "proxy",
        *, session_id: str | None = None, focus_kind: str = "",
    ) -> str:
        """Record real non-worker Hook workspace focus timestamp for instant project auto-detection."""
        now = utc_now_iso()
        with self.fold_transaction(), self._connect() as conn:
            if session_id:
                conn.execute("""UPDATE sessions SET hook_focused_at=?, hook_focus_kind=?
                    WHERE project_id=? AND git_branch=? AND source_harness=? AND session_id=?
                    AND is_internal_worker=0""", (now, focus_kind, project_id, git_branch, source_harness, session_id))
            conn.execute(
                """INSERT INTO workspace_focus (project_id, git_branch, source_harness, focused_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(project_id, git_branch) DO UPDATE SET
                       source_harness=excluded.source_harness,
                       focused_at=excluded.focused_at""",
                (project_id, git_branch, source_harness, now),
            )
        return now

    def latest_active_workspace(self, *, task_track: str | None = None) -> dict[str, Any] | None:
        """Return the most recently active (project_id, git_branch, canonical_root, updated_at) tuple."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.project_id, a.git_branch, p.canonical_root,
                       MAX(a.updated_at) AS updated_at,
                       MAX(a.priority_rank) AS priority_rank
                FROM (
                    SELECT project_id, git_branch, focused_at AS updated_at, 2 AS priority_rank
                    FROM workspace_focus
                    UNION ALL
                    SELECT project_id, git_branch, updated_at,
                           CASE WHEN (turn_count > 0 OR episode_count > 0) THEN 1 ELSE 0 END AS priority_rank
                    FROM sessions
                    WHERE is_internal_worker = 0 AND (turn_count > 0 OR episode_count > 0 OR ?)
                    UNION ALL
                    SELECT project_id, git_branch, updated_at, 1 AS priority_rank
                    FROM branch_handoffs
                ) a
                JOIN projects p ON p.project_id = a.project_id
                GROUP BY a.project_id, a.git_branch
                ORDER BY
                    CASE WHEN MAX(a.priority_rank) > 0 THEN 1 ELSE 0 END DESC,
                    MAX(a.updated_at) DESC,
                    a.project_id, a.git_branch
                """,
                (bool(task_track),),
            ).fetchall()
            for r in rows:
                pid, br = r["project_id"], r["git_branch"]
                tracks = self.tracked_branches(pid)
                if task_track:
                    if not (br in tracks and br.endswith("@" + task_track)):
                        continue
                elif task_track == "":
                    if br in tracks:
                        continue
                return {
                    "project_id": pid,
                    "git_branch": br,
                    "canonical_root": r["canonical_root"],
                    "updated_at": r["updated_at"],
                }
        return None

    def delete_project(self, project_id: str) -> dict[str, Any] | None:
        """Atomically delete all SQLite rows belonging to `project_id` inside one transaction."""
        with self.fold_transaction(), self._connect() as conn:
            proj = conn.execute(
                "SELECT * FROM projects WHERE project_id=?", (project_id,)
            ).fetchone()
            if proj is None:
                return None
            session_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT session_id FROM sessions WHERE project_id=?", (project_id,)
                ).fetchall()
            ]
            if session_ids:
                placeholders = ",".join("?" for _ in session_ids)
                for table in (
                    "antigravity_hook_state",
                    "audit_events",
                    "backend_usage",
                    "rhythm_observations",
                    "turns",
                    "episodes",
                ):
                    conn.execute(
                        f"DELETE FROM {table} WHERE session_id IN ({placeholders})",
                        session_ids,
                    )
            for table in (
                "sessions",
                "episodes",
                "backend_usage",
                "rhythm_observations",
                "pin_proposals",
                "branch_handoffs",
                "branch_claims",
                "task_tracks",
                "track_log_cursors",
                "workspace_focus",
            ):
                conn.execute(f"DELETE FROM {table} WHERE project_id=?", (project_id,))
            existing_tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            conn.execute("DELETE FROM audit_events WHERE session_id=? AND event_type='correction_anchor'",(project_id,))
            for optional_table in ("correction_records","pending_user_inputs","rollover_tickets", "recovery_tokens", "fold_leases", "relay_links"):
                if optional_table in existing_tables:
                    conn.execute(f"DELETE FROM {optional_table} WHERE project_id=?", (project_id,))
            conn.execute("DELETE FROM projects WHERE project_id=?", (project_id,))
            result = dict(proj)
            result["session_ids"] = session_ids
            result["deleted_sessions"] = len(session_ids)
            return result

    def get_project_profile(self, project_id: str) -> str:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT profile FROM projects WHERE project_id=?", (project_id,)).fetchone()
            if row and row["profile"] in ("engineering", "creative", "general"):
                return str(row["profile"])
            return "engineering"

    def set_project_profile(self, project_id: str, profile: str, *, sync_sessions: bool = True) -> str:
        clean = str(profile or "").strip().lower()
        if clean not in ("engineering", "creative", "general"):
            raise ValueError("Profile must be engineering, creative, or general")
        with self.fold_transaction(), self._connect() as conn:
            row = conn.execute("SELECT project_id FROM projects WHERE project_id=?", (project_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown project: {project_id}")
            conn.execute(
                "UPDATE projects SET profile=?, updated_at=? WHERE project_id=?",
                (clean, utc_now_iso(), project_id),
            )
            if sync_sessions:
                conn.execute(
                    "UPDATE sessions SET profile=? WHERE project_id=? AND is_internal_worker=0",
                    (clean, project_id),
                )
        return clean

    def upsert_branch_handoff(
        self,
        meta,
        branch_slug: str,
        *,
        head_synced_up_to_episode: str | None = None,
        head_synced_session_id: str | None = None,
    ) -> None:
        with self._connect() as c:
            existing = c.execute(
                "SELECT head_synced_up_to_episode, head_synced_session_id "
                "FROM branch_handoffs WHERE project_id=? AND git_branch=?",
                (meta.project_id, meta.git_branch),
            ).fetchone()
            synced_ep = (
                head_synced_up_to_episode
                if head_synced_up_to_episode is not None
                else (getattr(meta, "head_synced_up_to_episode", "") or (existing["head_synced_up_to_episode"] if existing else ""))
            )
            synced_sid = (
                head_synced_session_id
                if head_synced_session_id is not None
                else (getattr(meta, "head_synced_session_id", "") or (existing["head_synced_session_id"] if existing else ""))
            )
            c.execute(
                """INSERT INTO branch_handoffs (
                       project_id, git_branch, branch_slug, last_harness,
                       last_session_id, head_commit_sha, updated_at,
                       head_synced_up_to_episode, head_synced_session_id
                   ) VALUES (?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(project_id, git_branch) DO UPDATE SET
                       branch_slug=excluded.branch_slug,
                       last_harness=excluded.last_harness,
                       last_session_id=excluded.last_session_id,
                       head_commit_sha=excluded.head_commit_sha,
                       updated_at=excluded.updated_at,
                       head_synced_up_to_episode=excluded.head_synced_up_to_episode,
                       head_synced_session_id=excluded.head_synced_session_id""",
                (
                    meta.project_id,
                    meta.git_branch,
                    branch_slug,
                    meta.last_harness,
                    meta.last_session_id,
                    meta.head_commit_sha,
                    meta.updated_at,
                    synced_ep,
                    synced_sid,
                ),
            )

    def get_branch_handoff(self, project_id, git_branch):
        with self._connect() as c:
            r = c.execute(
                """SELECT project_id, git_branch, last_harness, last_session_id,
                          head_commit_sha, updated_at,
                          head_synced_up_to_episode, head_synced_session_id
                   FROM branch_handoffs WHERE project_id=? AND git_branch=?""",
                (project_id, git_branch),
            ).fetchone()
            return dict(r) if r else None

    def bootstrap_inventory(self, project_id):
        with self._connect() as conn:
            return bootstrap_inventory(conn, project_id)

    @staticmethod
    def harness_session_id(project_id, git_branch, source_harness, external_session_id) -> str:
        key = json.dumps([project_id, git_branch, source_harness, external_session_id])
        return "mc_" + hashlib.sha256(key.encode()).hexdigest()[:32]

    def find_or_create_harness_session(self,project_id,git_branch,source_harness,external_session_id,transcript_path=None):
        sid = self.harness_session_id(project_id, git_branch, source_harness, external_session_id)
        with self.fold_transaction(),self._connect() as c:
            meta = self.get_session(sid)
            if meta and meta.is_internal_worker:
                return meta
            raw_path = str(transcript_path) if transcript_path else None
            path = raw_path.removeprefix("\\\\?\\") if raw_path else None
            prev_path = meta.transcript_path.removeprefix("\\\\?\\") if meta and meta.transcript_path else None
            if not meta:
                self.get_or_create_session(sid)
                project_profile = self.get_project_profile(project_id)
                c.execute("""UPDATE sessions SET project_id=?,git_branch=?,source_harness=?,external_session_id=?,
                    transcript_path=?,profile=? WHERE session_id=?""",
                    (project_id,git_branch,source_harness,external_session_id,path,project_profile,sid))
            elif path and (not prev_path or os.path.normcase(path)!=os.path.normcase(prev_path)):
                c.execute("UPDATE sessions SET transcript_path=?,cursor_hash='',transcript_offset=0,host_context_tokens=0,host_context_window=0,host_model='' WHERE session_id=?",(path,sid))
            else:
                return meta
            return self.get_session(sid)

    def update_transcript_offset(self,session_id,offset):
        with self._connect() as c:
            c.execute("UPDATE sessions SET transcript_offset=?,updated_at=? WHERE session_id=? AND transcript_offset<>?",
                      (offset,utc_now_iso(),session_id,offset))

    def set_session_updated_at(self, session_id: str, updated_at: str) -> None:
        with self._connect() as c:
            c.execute("UPDATE sessions SET updated_at=? WHERE session_id=?", (updated_at, session_id))

    def load_antigravity_hook_state(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as c:
            row = c.execute(
                "SELECT * FROM antigravity_hook_state WHERE session_id=?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def save_antigravity_hook_state(
        self,
        session_id: str,
        *,
        compact_epoch: int | None = None,
        compact_offset: int | None = None,
        injected_epoch: int | None = None,
        injected_foreign: tuple[str, str] | None = None,
        clear_injected_foreign: bool = False,
        nudged_epoch: int | None = None,
        nudged_episodes: int | None = None,
        last_seen_at: str | None = None,
        delta_cursor: dict[str, Any] | None = None,
    ) -> None:
        with self.fold_transaction(), self._connect() as c:
            cur = c.execute(
                "SELECT * FROM antigravity_hook_state WHERE session_id=?", (session_id,)
            ).fetchone()
            state = dict(cur) if cur else dict(
                compact_epoch=0, compact_offset=0, injected_epoch=-1,
                injected_foreign_harness="", injected_foreign_updated_at="",
                nudged_epoch=-1, nudged_episodes=-1,
                last_seen_at="", delta_cursor_json="{}",
            )
            state.setdefault("last_seen_at", "")
            state.setdefault("delta_cursor_json", "{}")
            if compact_epoch is not None:
                state["compact_epoch"] = int(compact_epoch)
            if compact_offset is not None:
                state["compact_offset"] = int(compact_offset)
            if injected_epoch is not None:
                state["injected_epoch"] = int(injected_epoch)
            if clear_injected_foreign:
                state["injected_foreign_harness"] = ""
                state["injected_foreign_updated_at"] = ""
            elif injected_foreign is not None:
                state["injected_foreign_harness"], state["injected_foreign_updated_at"] = injected_foreign
            if nudged_epoch is not None:
                state["nudged_epoch"] = int(nudged_epoch)
            if nudged_episodes is not None:
                state["nudged_episodes"] = int(nudged_episodes)
            if last_seen_at is not None:
                state["last_seen_at"] = str(last_seen_at)
            if delta_cursor is not None:
                state["delta_cursor_json"] = json.dumps(delta_cursor, ensure_ascii=False, sort_keys=True)
            c.execute(
                """INSERT OR REPLACE INTO antigravity_hook_state
                   (session_id, compact_epoch, compact_offset, injected_epoch,
                    injected_foreign_harness, injected_foreign_updated_at,
                    nudged_epoch, nudged_episodes, updated_at, last_seen_at, delta_cursor_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    session_id, state["compact_epoch"], state["compact_offset"],
                    state["injected_epoch"], state["injected_foreign_harness"],
                    state["injected_foreign_updated_at"], state["nudged_epoch"],
                    state["nudged_episodes"], utc_now_iso(),
                    state["last_seen_at"], state["delta_cursor_json"],
                ),
            )


def bootstrap_inventory(conn, project_id):
    return conn.execute("""
        SELECT source_harness, external_session_id, transcript_path, git_branch, turn_count,
            EXISTS(SELECT 1 FROM rhythm_observations o WHERE o.session_id=s.session_id
                   AND trigger_kind='bootstrap'),
            EXISTS(SELECT 1 FROM task_tracks t WHERE t.project_id=s.project_id AND t.git_branch=s.git_branch)
        FROM sessions s WHERE project_id=? AND s.is_internal_worker=0
    """, (project_id,)).fetchall()
