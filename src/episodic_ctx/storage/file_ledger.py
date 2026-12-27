"""White-box file ledger for EpisodeCard JSON/MD dual-persistence, hot-reload, and lossless JSONL archives.

Hard Invariants enforced here:
- Invariant 3 (Single-pass permanent freeze): `save_episode` refuses to overwrite an already-persisted episode.
- Invariant 6 (White-box editable + hot-reload): Detects manual edits to `ep_XXX.json` (authoritative source)
  or `ep_XXX.md` via mtime/sha256 comparison, automatically sets `user_verified=True`, re-syncs the sibling file,
  and updates SQLite metadata so edits take effect on the very next turn.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

from episodic_ctx.models import EpisodeCard, EpisodeSlots, Turn, utc_now_iso
from episodic_ctx.storage.sqlite_repo import SQLiteRepository
from episodic_ctx.storage.changes import DirectoryStamp

logger = logging.getLogger(__name__)

_EPISODE_FILE_RE = re.compile(r"^ep_(\d+)\.json$")
_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ImmutableEpisodeError(RuntimeError):
    """Raised when automated consolidation attempts to overwrite an existing frozen episode."""


class CardReloadError(RuntimeError):
    """Raised when a manually edited card file cannot be parsed or validated."""


@dataclass
class _FileFingerprint:
    json_mtime_ns: int
    json_sha256: str
    md_mtime_ns: int
    md_sha256: str
    card: EpisodeCard


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_text(target: Path, content: str) -> tuple[int, str]:
    """Atomically write UTF-8 text and return (mtime_ns, sha256)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = content.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        if target.name in ("pending_tasks.json","auto_learning.json"):
            checked = Path(tmp_name).read_bytes()
            if checked != raw:
                raise OSError(f"Temporary ledger validation failed: {target}")
            json.loads(checked)
        # Windows scanners can briefly hold the destination without delete sharing.
        for attempt in range(5):
            try:
                os.replace(tmp_name, target)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                    raise
                time.sleep(0.005 * 2**attempt)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    stat = target.stat()
    return stat.st_mtime_ns, _sha256_bytes(raw)


def _sanitize_session_id(session_id: str) -> str:
    if not session_id or session_id == "." or ".." in session_id or not _SAFE_SESSION_RE.fullmatch(session_id):
        raise ValueError(
            f"Unsafe session_id {session_id!r}: only alphanumeric, '.', '_', '-' are allowed."
        )
    return session_id


def render_card_markdown(card: EpisodeCard) -> str:
    """Render an EpisodeCard into a clean, human-readable & editable Markdown view."""

    def _bullets(items: list[str]) -> str:
        if not items:
            return "- (none)"
        return "\n".join(f"- {item}" for item in items)

    lines = [
        f"# {card.episode_id} — {card.topic}",
        "",
        f"- **Session**: `{card.session_id}`",
        f"- **Turns**: `{card.turn_range[0]} - {card.turn_range[1]}`",
        f"- **Revision**: `{card.revision}`",
        *([f"- **Entities**: `{', '.join(card.entities)}`"] if card.entities else []),
        f"- **Frozen**: `{str(card.frozen).lower()}`",
        f"- **User Verified**: `{str(card.user_verified).lower()}`",
        f"- **Consolidator Model**: `{card.consolidator_model}`",
        f"- **Token Estimate**: `{card.token_estimate}`",
        f"- **Raw Archive**: `{card.raw_pointer}`",
        f"- **Created At**: `{card.created_at}`",
        "",
        "## Confirmed",
        _bullets(card.confirmed),
        "",
        "## Constraints",
        _bullets(card.constraints),
        "",
        "## Rejected (DO NOT REVIVE)",
        _bullets(card.rejected),
        "",
        "## Open Questions",
        _bullets(card.open_questions),
        "",
    ]
    return "\n".join(lines)


def parse_card_markdown_edits(md_text: str, base_card: EpisodeCard) -> EpisodeCard:
    """Parse manual edits made to the standard Markdown card view back into an EpisodeCard."""
    lines = md_text.splitlines()
    topic = base_card.topic
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            header = stripped[2:].strip()
            for sep in (" — ", " - ", " | "):
                if sep in header:
                    _, maybe_topic = header.split(sep, 1)
                    if maybe_topic.strip():
                        topic = maybe_topic.strip()
                    break
            break

    sections: dict[str, list[str]] = {
        "confirmed": [],
        "constraints": [],
        "rejected": [],
        "open_questions": [],
    }
    current_key: str | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            heading = stripped[3:].strip().lower()
            if heading.startswith("confirmed"):
                current_key = "confirmed"
            elif heading.startswith("constraints"):
                current_key = "constraints"
            elif heading.startswith("rejected"):
                current_key = "rejected"
            elif heading.startswith("open questions"):
                current_key = "open_questions"
            else:
                current_key = None
            continue
        if current_key and stripped.startswith("- "):
            item = stripped[2:].strip()
            if item and item.lower() != "(none)":
                sections[current_key].append(item)

    validated_slots = EpisodeSlots(
        topic=topic,
        confirmed=sections["confirmed"],
        constraints=sections["constraints"],
        rejected=sections["rejected"],
        open_questions=sections["open_questions"],
    )
    return base_card.model_copy(
        update={
            "topic": validated_slots.topic,
            "confirmed": validated_slots.confirmed,
            "constraints": validated_slots.constraints,
            "rejected": validated_slots.rejected,
            "open_questions": validated_slots.open_questions,
            "frozen": True,
            "user_verified": True,
        }
    )


from episodic_ctx.models import PendingTask


class ConcurrencyConflictError(ValueError):
    """A writer supplied a stale version of shared state."""


def task_key(text: str) -> str:
    return " ".join(text.lower().split())


DEFAULT_MAX_OPEN_TASKS = 300
MODEL_TASK_LIMIT = 5
_TASK_HEADING = re.compile(r"(?m)^## Open Tasks(?: \(Max 5\))?[ \t]*\r?$")


def is_structured_snapshot(text: str) -> bool:
    return bool(_TASK_HEADING.search(text))


def model_snapshot(text: str) -> str:
    """Limit only prompt material. CAS and storage use the complete snapshot."""
    if not is_structured_snapshot(text):
        return text
    head, tasks = parse_structured_snapshot(text)
    if len(tasks) <= MODEL_TASK_LIMIT:
        return text
    return render_structured_snapshot(head, tasks[:MODEL_TASK_LIMIT])


def merge_fold_tasks(existing, incoming):
    """A bounded model reply cannot close omitted tasks or reopen completed ones."""
    known = {task_key(t.text) for t in existing}
    room = DEFAULT_MAX_OPEN_TASKS - sum(t.status == "open" for t in existing)
    additions = []
    for task in capped_tasks(incoming):
        key = task_key(task.text)
        if room > 0 and task.status == "open" and key not in known:
            known.add(key)
            additions.append(task)
            room -= 1
    return merge_pending_tasks(existing, additions)


def merge_pending_tasks(existing: list[PendingTask], incoming: list[PendingTask | str | dict],
                        *, max_open: int = DEFAULT_MAX_OPEN_TASKS) -> list[PendingTask]:
    items = list(existing)
    supplied = [v.id if isinstance(v, PendingTask) else v["id"] for v in incoming
                if isinstance(v, PendingTask) or (isinstance(v, dict) and "id" in v)]
    if len(supplied) != len(set(supplied)) or len({t.id for t in items}) != len(items):
        raise ValueError("Duplicate task id")
    positions = {task_key(t.text): i for i, t in enumerate(items)}
    ids = {t.id for t in items}
    for raw in incoming:
        task = _parse_task(raw, len(items) + 1)
        if task is None:
            continue
        key = task_key(task.text)
        if key in positions:
            i = positions[key]
            items[i] = items[i].model_copy(update={"priority": task.priority, "status": task.status})
            continue
        if task.id in ids:
            n = len(items) + 1
            while f"task_{n}" in ids:
                n += 1
            task = task.model_copy(update={"id": f"task_{n}"})
        ids.add(task.id)
        positions[key] = len(items)
        items.append(task)
    return capped_tasks(items, max_open=max_open)


def _parse_task(item, number: int) -> PendingTask | None:
    if isinstance(item, str):
        raw = item.strip()
        if not raw:
            return None
        pm = re.match(r"^\[(P[012])\]\s*(.+)$", raw)
        prio, clean_text = (pm.group(1), pm.group(2).strip()) if pm else ("P1", raw)
        return PendingTask(id=f"task_{number}", text=clean_text, priority=prio)
    if isinstance(item, dict):
        item = {"id": f"task_{number}", **item}
    return PendingTask.model_validate(item)


def capped_tasks(tasks, *, max_open: int = DEFAULT_MAX_OPEN_TASKS):
    items = [task for i, raw in enumerate(tasks, 1) if (task := _parse_task(raw, i)) is not None]
    if len({t.id for t in items}) != len(items):
        raise ValueError("Duplicate task id")
    active = sorted((t for t in items if t.status=="open"),key=lambda t:t.priority)
    return active[:max_open] + [t for t in items if t.status=="done"]


def trim_head_text(text: str, max_chars: int = 400) -> str:
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    window = stripped[:max_chars]
    for i in range(len(window) - 1, int(max_chars * 0.6) - 1, -1):
        if window[i] in "。！？；\n" or (window[i] in ".!?" and stripped[i + 1] == " "):
            return window[:i + 1].rstrip()
    return window


def render_structured_snapshot(head_text, tasks):
    lines = ["## HEAD State", trim_head_text(head_text), "", "## Open Tasks"]
    for t in capped_tasks(tasks):
        if t.status == "open":
            suffix = f" [T{t.source_turn}]" if t.source_turn else ""
            lines.append(f"- [ ] [{t.priority}] " + " ".join(t.text.splitlines()) + suffix)
    return "\n".join(lines)


def parse_structured_snapshot(md_text):
    headings = list(_TASK_HEADING.finditer(md_text))
    if not headings:
        return md_text.strip(), []
    heading = headings[-1]
    head, body = md_text[:heading.start()], md_text[heading.end():]
    tasks = []
    for line in body.split("\n"):
        m = re.fullmatch(r"- \[([ xX])\] (?:\[(P[012])\] )?(.+?)(?: \[T(\d+)\])?",line.strip())
        if m:
            tasks.append(PendingTask(id=f"task_{len(tasks)+1}",text=m[3],priority=m[2] or "P1",
                status="open" if m[1]==" " else "done",source_turn=m[4]))
    return trim_head_text(head.removeprefix("## HEAD State")), capped_tasks(tasks)


def sync_snapshot(directory, save, *, head=None, tasks=None):
    md, js = directory/"state_snapshot.md",directory/"pending_tasks.json"
    text = md.read_text(encoding="utf8") if md.exists() else ""
    old_head, parsed = parse_structured_snapshot(text)
    stored = capped_tasks(json.loads(js.read_text(encoding="utf8"))) if js.exists() else []
    explicit = tasks is not None
    if tasks is None:
        tasks = stored
        # A matching view omits IDs and done history. Only import actual Markdown edits.
        if (_TASK_HEADING.search(text)
                and (not js.exists() or md.stat().st_mtime_ns >= js.stat().st_mtime_ns)
                and _TASK_HEADING.sub("## Open Tasks", text.strip()) != render_structured_snapshot(old_head, stored)):
            # A newly inserted first line must not acquire the previous first task's ID.
            known = {}
            for task in stored:
                # Done history is absent from the editable Markdown view.
                if task.status == "open":
                    known.setdefault(task_key(task.text), []).append(task)
            tasks = []
            for task in parsed:
                matches = known.get(task_key(task.text))
                if matches:
                    old = matches.pop(0)
                    task = task.model_copy(update={"id": old.id, "updated_at": old.updated_at})
                elif stored:
                    task = task.model_copy(update={"id": uuid.uuid4().hex[:10]})
                tasks.append(task)
            tasks.extend(t for t in stored if t.status=="done" and all(x.id!=t.id for x in tasks))
    tasks = capped_tasks(tasks, max_open=max(DEFAULT_MAX_OPEN_TASKS,len(tasks)))
    count = sum(t.status=="open" for t in tasks)
    if count > DEFAULT_MAX_OPEN_TASKS:
        raise ValueError(f"Open task limit {DEFAULT_MAX_OPEN_TASKS}, received {count}")
    rendered = render_structured_snapshot(old_head if head is None else head,tasks)
    if stored != tasks or not js.exists():
        save(js,json.dumps([t.model_dump() for t in tasks],ensure_ascii=False,indent=2))
    if explicit or rendered != text.strip():
        save(md,rendered)
    return rendered,tasks


class FileLedger:
    render_structured_snapshot = staticmethod(render_structured_snapshot)
    parse_structured_snapshot = staticmethod(parse_structured_snapshot)

    def load_pending_tasks(self,sid):
        directory = self.session_dir(sid)
        if not (directory/"pending_tasks.json").exists() and not _TASK_HEADING.search(self._load_text(directory/"state_snapshot.md")):
            return []
        return sync_snapshot(directory,self._save_text)[1]

    def save_pending_tasks(self,sid,tasks):
        return sync_snapshot(self.session_dir(sid),self._save_text,tasks=tasks)[1]

    """Manages per-session white-box cards (`cards/ep_XXX.{json,md}`) and lossless archives (`archive/ep_XXX_raw.jsonl`)."""

    def __init__(self, root_dir: str | Path, repo: SQLiteRepository | None = None, *,
                 project_files: bool = False, preview: bool = False) -> None:
        self._project_files = project_files
        self.root_dir = Path(root_dir)
        self.repo = repo
        self._cache: dict[tuple[str, str], _FileFingerprint] = {}

        # Only the exact on-disk spelling owns an existing v0.2.0 directory.
        self._legacy_names = {p.name for p in self.root_dir.iterdir() if p.is_dir()} if self.root_dir.exists() else set()
        self._legacy_folded = {name.casefold() for name in self._legacy_names}
        self._text_cache: dict[Path, tuple[int, str, str]] = {}

        self._views: dict[str, tuple[DirectoryStamp, tuple[EpisodeCard, ...]]] = {}
        self._prefetched = {}
        self._local_undo = None
        self._journal = self.root_dir / ".ledger-pending.json"
        if not preview:
            self._recover_if_needed()
        elif self._journal.exists():
            raise ConcurrencyConflictError("Ledger publication pending")

    @property
    def _undo(self):
        return self.repo.active_publication(self._journal) if self.repo else self._local_undo

    def _database_id(self) -> str | None:
        return os.path.normcase(str(self.repo.db_path.resolve())) if self.repo else None

    def _recover_if_needed(self):
        if self._undo is None and self._journal.exists():
            with self.repo.fold_transaction() if self.repo else nullcontext():
                self._recover_locked()

    def _publication_path(self, key: str) -> Path:
        # Shared state uses the session journal, but never allow arbitrary parent traversal.
        root = self.root_dir
        if key.startswith("@project/"):
            if not self._project_files or not re.fullmatch(
                    r"@project/(?:pinned_canon\.md|branches/[a-z0-9_-]+/(?:state_snapshot\.md|pending_tasks\.json|handoff_meta\.json))",
                    key):
                raise CardReloadError("Invalid shared recovery path")
            root = root.parent
            key = key.removeprefix("@project/")
        target = root / key
        if not target.resolve().is_relative_to(root.resolve()):
            raise CardReloadError("Invalid recovery path")
        return target

    def _recover_locked(self):
        """Under the SQLite writer reservation, undo an interrupted publication once."""
        if not self._journal.exists():
            return
        pending = json.loads(self._journal.read_bytes())
        token = pending["token"]
        if pending["database"] != self._database_id():
            raise CardReloadError("Pending ledger recovery requires the original SQLite database")
        if not self.repo or not self.repo.publication_committed(token):
            for key, entry in reversed(list(pending["files"].items())):
                target = self._publication_path(key)
                old = entry["before"]
                current = target.read_bytes() if target.exists() else None
                if current == (old.encode() if old is not None else None):
                    continue
                deleted = current is None and entry["after_sha"] is None
                if not deleted and (current is None or _sha256_bytes(current) not in (entry["after_sha"], entry.get("previous_sha"))):
                    raise CardReloadError(f"Manual edit conflicts with recovery: {key}")
                if old is None:
                    target.unlink()
                else:
                    _atomic_write_text(target, old)
        # Only drop views touched by this transaction. The before-images are
        # indexed by physical directory, which can differ from the logical ID.
        affected = {Path(key).parts[0] for key in pending["files"]}
        for sid in set(self._views) | set(self._prefetched) | {s for s, _ in self._cache}:
            if self.session_dir(sid).name in affected:
                self._prefetched.pop(sid, None)
                view = self._views.pop(sid, None)
                if view:
                    view[0].close()
                for key in [key for key in self._cache if key[0] == sid]:
                    del self._cache[key]
        for path in [p for p in self._text_cache if p.parent.name in affected]:
            del self._text_cache[path]
        self._journal.unlink()
        if self.repo:
            self.repo.forget_publication(token)

    @contextmanager
    def transaction(self):
        """Group file changes and their index updates. No await inside this scope."""
        if self.repo:
            with self.repo.fold_transaction():
                if self._undo is None:
                    self._recover_locked()
                    undo = {"token": uuid.uuid4().hex, "database": self._database_id(), "files": {}}
                    self.repo.enlist_publication(self._journal, undo, lambda: self._recover_if_needed())
                yield
            return
        if self._undo is not None:
            yield
            return
        self._recover_locked()
        self._local_undo = {"token": uuid.uuid4().hex, "database": None, "files": {}}
        try:
            yield
        except BaseException:
            self._local_undo = None
            self._recover_if_needed()
            raise
        else:
            self._local_undo = None
            self._journal.unlink(missing_ok=True)

    def write_project_file(self, path: Path, text: str):
        key = "@project/" + path.relative_to(self.root_dir.parent).as_posix()
        if self._publication_path(key) != path:
            raise CardReloadError("Invalid shared target")
        with self.transaction():
            return self._write(path, text, project_key=key)

    def _stage_file(self, path: Path, text: str | None, *, project_key: str | None = None):
        if self._undo is not None:
            after_sha = _sha256_bytes(text.encode()) if text is not None else None
            key = project_key or path.relative_to(self.root_dir).as_posix()
            files = self._undo["files"]
            if not files and self.repo:
                self.repo.record_publication(self._undo["token"])
            if key in files:
                # A read-side reconciliation may precede a second update in the same transaction.
                files[key]["previous_sha"] = files[key]["after_sha"]
                files[key]["after_sha"] = after_sha
            else:
                files[key] = {"before": path.read_bytes().decode("utf-8") if path.exists() else None,
                              "after_sha": after_sha}
            # The durable before-image must precede every replace, including HEAD.
            _atomic_write_text(self._journal, json.dumps(self._undo, ensure_ascii=False))

    def _write(self, path: Path, text: str, *, project_key: str | None = None) -> tuple[int, str]:
        self._stage_file(path, text, project_key=project_key)
        return _atomic_write_text(path, text)

    def publish_files(self, files: dict[Path, str | None]):
        """Publish related files under one undo journal. None denotes deletion."""
        with self.transaction():
            for path, text in files.items():
                key = path.relative_to(self.root_dir).as_posix()
                if self._publication_path(key) != path:
                    raise CardReloadError("Invalid publication target")
                if text is None:
                    self._stage_file(path, None)
                    path.unlink(missing_ok=True)
                else:
                    self._write(path, text)

    def _load_text(self, path: Path) -> str:
        self._recover_if_needed()
        try:
            raw = path.read_bytes()
            stamp = path.stat().st_mtime_ns, _sha256_bytes(raw)
        except FileNotFoundError:
            self._text_cache.pop(path, None)
            return ""
        cached = self._text_cache.get(path)
        if cached is None or cached[:2] != stamp:
            self._text_cache[path] = (*stamp, raw.decode("utf-8-sig").strip())
        return self._text_cache[path][2]

    def _save_text(self, path: Path, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        self._text_cache[path] = (*self._write(path, text), text)
        return text

    def load_pinned_canon(self, sid: str) -> str:
        return self._load_text(self.session_dir(sid) / "pinned_canon.md")

    def save_pinned_canon(self, sid: str, text: str) -> str:
        return self._save_text(self.session_dir(sid) / "pinned_canon.md", text)

    def add_pinned_rule(self, sid: str, rule: str) -> tuple[str, int]:
        rule = " ".join(rule.strip().splitlines())
        if not rule:
            raise ValueError("规则不能为空")
        text = self.save_pinned_canon(sid, f"{self.load_pinned_canon(sid)}\n- {rule}")
        return text, len(text)

    def remove_pinned_rule(self, sid: str, index_1based: int) -> tuple[str, bool]:
        text = self.load_pinned_canon(sid)
        lines = text.splitlines()
        indices = [i for i, line in enumerate(lines) if line.lstrip().startswith("- ")]
        if not 1 <= index_1based <= len(indices):
            return text, False
        lines.pop(indices[index_1based - 1])
        return self.save_pinned_canon(sid, "\n".join(lines)), True

    def clear_pinned_canon(self, sid: str) -> None:
        self.save_pinned_canon(sid, "")

    def load_state_snapshot(self, sid: str) -> str:
        directory = self.session_dir(sid)
        text = self._load_text(directory/"state_snapshot.md")
        if (directory/"pending_tasks.json").exists() or _TASK_HEADING.search(text):
            return sync_snapshot(directory,self._save_text)[0]
        return text

    def save_state_snapshot(self, sid: str, text: str, *, max_chars: int = 400) -> str:
        normalized = "\n".join(line.rstrip() for line in text.strip().splitlines())
        directory = self.session_dir(sid)
        if _TASK_HEADING.search(normalized):
            head,tasks = parse_structured_snapshot(normalized)
            return sync_snapshot(directory,self._save_text,head=trim_head_text(head, max_chars),tasks=tasks)[0]
        if (directory/"pending_tasks.json").exists():
            return sync_snapshot(directory,self._save_text,head=trim_head_text(normalized, max_chars))[0]
        return self._save_text(directory/"state_snapshot.md", trim_head_text(normalized, max_chars))

    def clear_state_snapshot(self, sid: str) -> None:
        self.save_state_snapshot(sid, "")

    def session_dir(self, session_id: str) -> Path:
        safe_id = _sanitize_session_id(session_id)
        reserved = re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])", safe_id.split(".")[0])
        if safe_id in self._legacy_names and not reserved and not safe_id.endswith("."):
            return self.root_dir / safe_id
        if (safe_id != safe_id.lower() or safe_id.lower() in self._legacy_folded
                or reserved or safe_id.endswith(".") or len(safe_id) > 64):
            # @ cannot occur in a logical ID. Never alias an NTFS case variant.
            return self.root_dir / ("@" + _sha256_bytes(safe_id.encode())[:32])
        return self.root_dir / safe_id

    def cards_dir(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "cards"

    def archive_dir(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "archive"

    def card_json_path(self, session_id: str, episode_id: str) -> Path:
        return self.cards_dir(session_id) / f"{episode_id}.json"

    def card_md_path(self, session_id: str, episode_id: str) -> Path:
        return self.cards_dir(session_id) / f"{episode_id}.md"

    def save_blob(self, sid: str, payload: dict) -> str:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        blob_id = "blob_" + _sha256_bytes(text.encode("utf-8"))[:8]
        path = self.archive_dir(sid) / "blobs" / f"{blob_id}.json"
        if not path.exists():
            _atomic_write_text(path, text)
        elif path.read_bytes() != text.encode("utf-8"):
            raise ValueError("Blob ID collision")
        return blob_id

    def load_blob(self, sid: str, blob_id: str) -> dict | None:
        if not re.fullmatch(r"blob_[0-9a-f]{6,16}", blob_id):
            return None
        path = self.archive_dir(sid) / "blobs" / f"{blob_id}.json"
        return json.loads(path.read_bytes()) if path.exists() else None

    def archive_path(self, session_id: str, episode_id: str) -> Path:
        return self.archive_dir(session_id) / f"{episode_id}_raw.jsonl"

    def save_episode(self, card: EpisodeCard, turns: list[Turn]) -> EpisodeCard:
        """Persist a newly consolidated EpisodeCard (JSON + MD) and its lossless raw turns (JSONL).

        Enforces Hard Invariant 3: refuses to overwrite an already existing episode card.
        """
        with self.transaction():
            return self._save_episode(card, turns)

    def _save_episode(self, card: EpisodeCard, turns: list[Turn]) -> EpisodeCard:
        json_path = self.card_json_path(card.session_id, card.episode_id)
        md_path = self.card_md_path(card.session_id, card.episode_id)
        raw_path = self.archive_path(card.session_id, card.episode_id)

        if json_path.exists() or md_path.exists() or raw_path.exists():
            raise ImmutableEpisodeError(
                f"Episode card {json_path} already exists and is permanently frozen; "
                "automated re-summarization/overwrite is forbidden."
            )

        expected_pointer = f"archive/{card.episode_id}_raw.jsonl"
        frozen_card = card.priced().model_copy(update={"frozen": True, "raw_pointer": expected_pointer})

        # 1. Write lossless raw archive JSONL first
        raw_lines = [t.model_dump_json() for t in turns]
        self._write(raw_path, ("\n".join(raw_lines) + "\n") if raw_lines else "")

        # 2. Write authoritative JSON and human-readable Markdown view
        json_text = json.dumps(frozen_card.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
        json_mtime_ns, json_sha = self._write(json_path, json_text)

        md_text = render_card_markdown(frozen_card)
        md_mtime_ns, md_sha = self._write(md_path, md_text)

        self._cache[(frozen_card.session_id, frozen_card.episode_id)] = _FileFingerprint(
            json_mtime_ns=json_mtime_ns,
            json_sha256=json_sha,
            md_mtime_ns=md_mtime_ns,
            md_sha256=md_sha,
            card=frozen_card,
        )

        if self.repo is not None:
            self.repo.register_episode(
                frozen_card,
                json_mtime_ns=json_mtime_ns,
                json_sha256=json_sha,
                md_mtime_ns=md_mtime_ns,
                md_sha256=md_sha,
            )

        return frozen_card

    def replace_episode_via_refold(self, card: EpisodeCard, *, old_card: EpisodeCard) -> EpisodeCard:
        # Serialize CLI and proxy replacements before reading the revision to back up.
        with self.transaction():
            return self._replace_revision(card, old_card)

    def _replace_revision(self, card: EpisodeCard, old_card: EpisodeCard) -> EpisodeCard:
        sid, eid = card.session_id, card.episode_id
        if (sid, eid, card.turn_range) != (old_card.session_id, old_card.episode_id, old_card.turn_range):
            raise ValueError("Refold must preserve the original episode and turn range")
        path = self.card_json_path(sid, eid)
        md = self.card_md_path(sid, eid)
        original = path.read_bytes().decode("utf-8")
        if self.repo:
            row = self.repo.get_episode_index(sid).get(eid)
            if row and row["native_tail_attached"]:
                turns = self.load_raw_archive(sid,eid)
                if (any(t.session_id!=sid or t.episode_id not in (None,eid) for t in turns)
                        or [t.turn_id for t in turns]!=json.loads(row["archive_turn_ids_json"])):
                    raise ValueError("Attached archive identity changed")
        if EpisodeCard.model_validate_json(original) != old_card:
            raise ConcurrencyConflictError("Episode changed during refold")
        backup = path.parent / "history" / f"{eid}.v{old_card.revision}.json"
        if backup.exists() and backup.read_bytes() != original.encode("utf-8"):
            raise ConcurrencyConflictError("Revision backup already exists")
        self._write(backup, original)
        new = card.priced().model_copy(update={"created_at":old_card.created_at, "updated_at":utc_now_iso(),
                                      "frozen": True, "revision": old_card.revision + 1,
                                      "raw_pointer": old_card.raw_pointer})
        jt, js = self._write(path, new.model_dump_json(indent=2) + "\n")
        mt, ms = self._write(md, render_card_markdown(new))
        if self.repo:
            self.repo.update_episode_from_refold(new, json_mtime_ns=jt, json_sha256=js,
                                                 md_mtime_ns=mt, md_sha256=ms)
            self.repo.record_audit_event(sid, "refold", {"episode_id": eid, "revision": new.revision})
        self._cache[sid, eid] = _FileFingerprint(jt, js, mt, ms, new)
        return new

    def prefix_view(self, sid: str, max_end_turn: int) -> tuple[list[EpisodeCard], str]:
        """Never expose a later HEAD or a rejection depending on a discarded turn."""
        cards, snapshot = [], ""
        for card in self.load_cards(sid):
            if card.turn_range[1] > max_end_turn:
                break
            source = self.repo.get_episode_source(sid, card.episode_id) if self.repo else {}
            if (source.get("cue_turn_id") or 0) > max_end_turn:
                break
            cards.append(card)
            snapshot = source.get("snapshot", "")
        return cards, snapshot

    def clone_session_prefix(self, src_sid: str, dst_sid: str, *, max_end_turn: int) -> list[EpisodeCard]:
        copies = []
        with self.transaction():
            cards, snapshot = self.prefix_view(src_sid, max_end_turn)
            for card in cards:
                archive = self.load_raw_archive(src_sid, card.episode_id)
                if not archive:
                    raise CardReloadError(f"Missing archive for {card.episode_id}")
                copies.append(self.save_episode(card.model_copy(update={"session_id": dst_sid}),
                                                [t.model_copy(update={"session_id": dst_sid}) for t in archive]))
                if self.repo:
                    source = self.repo.get_episode_source(src_sid, card.episode_id)
                    if source:
                        self.repo.save_episode_source(dst_sid, card.episode_id, source)
            pinned = self.load_pinned_canon(src_sid)
            if pinned:
                self.save_pinned_canon(dst_sid, pinned)
            if snapshot:
                self.save_state_snapshot(dst_sid, snapshot, max_chars=len(snapshot))
        return copies

    def close(self):
        for stamp, _ in self._views.values():
            stamp.close()
        self._views.clear()
        self._prefetched.clear()

    @staticmethod
    def _read_directory(cdir):
        # Worker thread only reads bytes. SQLite, hot reload and publication
        # remain on the owning thread and use the normal transaction boundary.
        files = {}
        with os.scandir(cdir) as entries:
            for entry in entries:
                if entry.is_file() and re.fullmatch(r"ep_\d+\.(?:md|json)", entry.name):
                    try:
                        files[entry.name] = (entry.stat().st_mtime_ns, Path(entry.path).read_bytes())
                    except FileNotFoundError:
                        continue  # Concurrent rollback removed a newly published file.
        return files

    async def prefetch_cards(self, sid):
        cdir = self.cards_dir(sid)
        view = self._views.get(sid)
        if not cdir.exists() or (view and view[0].unchanged()):
            return
        stamp = DirectoryStamp(cdir)
        try:
            files = await asyncio.to_thread(self._read_directory, cdir)
        except FileNotFoundError:
            return
        if stamp.unchanged():
            self._prefetched[sid] = stamp, files

    def load_cards(self, session_id: str) -> list[EpisodeCard]:
        """Load all frozen EpisodeCards for a session, hot-reloading any manual edits on disk."""
        self._recover_if_needed()
        cdir = self.cards_dir(session_id)
        view = self._views.get(session_id)
        prefetched = self._prefetched.pop(session_id, None)
        if not cdir.exists():
            self._views.pop(session_id, None)
            return []
        if view and view[0].unchanged():
            return list(view[1])
        self._views.pop(session_id, None)
        if prefetched and prefetched[0].unchanged():
            stamp, files = prefetched
        else:
            stamp = DirectoryStamp(cdir)
            files = self._read_directory(cdir)
        matched = sorted((int(m[1]), name) for name in files if (m := _EPISODE_FILE_RE.match(name)))
        db_index = self.repo.get_episode_index(session_id) if self.repo else {}
        cards = []
        for _, name in matched:
            ep_id = name[:-5]
            card = self._load_or_hot_reload_single(session_id, ep_id, cdir / name, db_index.get(ep_id), files)
            if card is not None:
                cards.append(card)
        if stamp.unchanged():
            # Bound directory handles even in a proxy serving many sessions.
            if len(self._views) >= 64:
                self._views.pop(next(iter(self._views)))[0].close()
            self._views[session_id] = stamp, tuple(cards)
        return cards

    def preview_cards(self, session_id: str, *, views: dict) -> list[EpisodeCard]:
        """Parse manual edits without publishing repairs or changing the index."""
        directory = self.cards_dir(session_id)
        view = views.pop(directory, None)
        if view and directory.exists() and view[0].unchanged():
            views[directory] = view
            return list(view[1])
        if view:
            view[0].close()
        if not directory.exists():
            return []
        stamp = DirectoryStamp(directory)
        files = self._read_directory(directory)
        index = self.repo.get_episode_index(session_id) if self.repo else {}
        cards = []
        for name in sorted(files):
            if _EPISODE_FILE_RE.match(name):
                eid = name[:-5]
                card = self._load_or_hot_reload_single(session_id, eid, directory / name,
                                                        index.get(eid), files, rechecked=True, preview=True)
                if card:
                    cards.append(card)
        if stamp.unchanged():
            if len(views) >= 64:
                views.pop(next(iter(views)))[0].close()
            views[directory] = stamp, tuple(cards)
        return cards

    def _load_or_hot_reload_single(
        self,
        session_id: str,
        episode_id: str,
        json_path: Path,
        db_row: dict | None,
        files: dict,
        *, rechecked: bool = False, preview: bool = False,
    ) -> EpisodeCard | None:
        md_path = self.card_md_path(session_id, episode_id)
        cache_key = (session_id, episode_id)
        cached = self._cache.get(cache_key)
        if cached and db_row and (db_row["revision"] != cached.card.revision
                                  or db_row["json_sha256"] != cached.json_sha256
                                  or db_row["md_sha256"] != cached.md_sha256):
            cached = None

        json_mtime_ns, raw_json_bytes = files[json_path.name]
        md_exists = md_path.name in files
        md_mtime_ns, raw_md_bytes = files.get(md_path.name, (0, b""))
        baseline_json_sha = (
            cached.json_sha256 if cached is not None else (db_row["json_sha256"] if db_row else "")
        )
        baseline_md_sha = (
            cached.md_sha256 if cached is not None else (db_row["md_sha256"] if db_row else "")
        )

        json_sha = _sha256_bytes(raw_json_bytes)
        md_sha = _sha256_bytes(raw_md_bytes) if md_exists else ""
        json_modified = bool(baseline_json_sha and json_sha != baseline_json_sha)
        md_modified = bool(
            md_exists
            and baseline_md_sha
            and md_sha != baseline_md_sha
            and not json_modified
        )

        missing_index = self.repo is not None and db_row is None
        if not rechecked and (json_modified or md_modified or not md_exists or missing_index):
            # Directory scans can straddle publication. Discard both fingerprints before repairing.
            with self.transaction():
                if not json_path.exists():
                    return None  # The writer rolled back after the initial scan.
                fresh = {}
                for path in (json_path, md_path):
                    if path.exists():
                        fresh[path.name] = (path.stat().st_mtime_ns, path.read_bytes())
                row = self.repo.get_episode_index(session_id).get(episode_id) if self.repo else None
                return self._load_or_hot_reload_single(session_id, episode_id, json_path, row, fresh, rechecked=True)

        if cached is not None and md_exists and not json_modified and not md_modified and not missing_index:
            # Refresh mtimes if touched without content changes
            cached.json_mtime_ns = json_mtime_ns
            cached.md_mtime_ns = md_mtime_ns
            return cached.card

        # Parse authoritative JSON
        try:
            parsed_data = json.loads(raw_json_bytes.decode("utf-8"))
            card = EpisodeCard.model_validate(parsed_data)
            if (card.session_id, card.episode_id) != (session_id, episode_id):
                raise ValueError("Card identity does not match its session directory")
        except Exception as exc:
            if cached is not None:
                logger.warning(
                    "Failed to hot-reload edited card %s (%s); keeping last valid cached version.",
                    json_path,
                    exc,
                )
                return cached.card
            raise CardReloadError(f"Invalid episode card JSON in {json_path}: {exc}") from exc

        reloaded_from_edit = False

        if json_modified:
            reloaded_from_edit = True
            card = card.model_copy(update={"frozen": True, "user_verified": True})
        elif md_modified:
            try:
                card = parse_card_markdown_edits(raw_md_bytes.decode("utf-8"), card)
                reloaded_from_edit = True
            except Exception as exc:
                logger.warning(
                    "Ignoring unparseable manual edit in %s (%s); keeping authoritative JSON.",
                    md_path,
                    exc,
                )

        if preview:
            return card

        if reloaded_from_edit:
            # A manual edit invalidates optimistic UI clients just like an explicit refold.
            if db_row is not None:
                card = card.priced().model_copy(update={"created_at":db_row["created_at"], "updated_at":utc_now_iso(), "revision": db_row["revision"] + 1})
            # Sync both JSON (with user_verified=True) and MD view cleanly
            new_json_text = json.dumps(card.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
            json_mtime_ns, json_sha = self._write(json_path, new_json_text)
            new_md_text = render_card_markdown(card)
            md_mtime_ns, md_sha = self._write(md_path, new_md_text)

            if self.repo is not None:
                self.repo.update_episode_from_hot_reload(
                    card,
                    json_mtime_ns=json_mtime_ns,
                    json_sha256=json_sha,
                    md_mtime_ns=md_mtime_ns,
                    md_sha256=md_sha,
                )
                self.repo.record_audit_event(
                    session_id,
                    "hot_reload",
                    {
                        "episode_id": episode_id,
                        "source": "json" if json_modified else "md",
                        "user_verified": True,
                    },
                )
        elif not md_exists:
            # Backfill missing MD view if user dropped in a standalone JSON card
            new_md_text = render_card_markdown(card)
            md_mtime_ns, md_sha = self._write(md_path, new_md_text)
            if self.repo is not None:
                self.repo.update_episode_from_hot_reload(
                    card,
                    json_mtime_ns=json_mtime_ns,
                    json_sha256=json_sha,
                    md_mtime_ns=md_mtime_ns,
                    md_sha256=md_sha,
                )
        elif db_row is None and self.repo is not None:
            # Seed index for pre-existing disk card
            self.repo.update_episode_from_hot_reload(
                card,
                json_mtime_ns=json_mtime_ns,
                json_sha256=json_sha,
                md_mtime_ns=md_mtime_ns,
                md_sha256=md_sha,
            )

        self._cache[cache_key] = _FileFingerprint(
            json_mtime_ns=json_mtime_ns,
            json_sha256=json_sha,
            md_mtime_ns=md_mtime_ns,
            md_sha256=md_sha,
            card=card,
        )
        return card

    def load_card(self, session_id: str, episode_id: str) -> EpisodeCard | None:
        for card in self.load_cards(session_id):
            if card.episode_id == episode_id:
                return card
        return None

    def attach_native_tail(self, turn: Turn) -> bool:
        """Publish the raw tail and consumption marker together with the transcript cursor."""
        sid = turn.session_id
        with self.transaction():
            commit = self.repo.pending_native_commit(sid, turn.turn_id)
            if not commit:
                return False
            eid = commit["episode_id"]
            archived = self.load_raw_archive(sid, eid)
            if [t.turn_id for t in archived] != commit["archived_turn_ids"]:
                return False
            placeholder_turn_id = None
            if commit["synthetic"]:
                if len(archived) != 1 or not archived[0].user_content.startswith("[native_commit] "):
                    return False
                placeholder_turn_id = archived[0].turn_id
                archived.clear()
            if not self.repo.cas_mark_turns_folded(sid, [turn.turn_id], eid,
                    boundary_damping_next=self.repo.get_session(sid).boundary_damping_active):
                return False
            if placeholder_turn_id is not None:
                self.repo.delete_synthetic_turn(sid, placeholder_turn_id, eid)
            archived.append(turn.model_copy(update={"episode_id": eid}))
            self._write(self.archive_path(sid, eid), "".join(t.model_dump_json() + "\n" for t in archived))
            with self.repo._connect() as db:
                db.execute("""UPDATE episodes SET archive_turn_ids_json=?,native_tail_attached=1
                    WHERE session_id=? AND episode_id=?""",(json.dumps([t.turn_id for t in archived]),sid,eid))
            self.repo.record_audit_event(sid, "post_commit_attached",
                {"episode_id": eid, "synthetic": commit["synthetic"], "archived_turn_ids":[t.turn_id for t in archived]}, turn_id=turn.turn_id)
            return True

    def load_raw_archive(self, session_id: str, episode_id: str) -> list[Turn]:
        """Load 100% lossless archived turns for an episode (used by /unfold)."""
        self._recover_if_needed()
        raw_path = self.archive_path(session_id, episode_id)
        if not raw_path.exists():
            return []
        turns: list[Turn] = []
        # Strict '\n' splitting prevents Unicode line separators (U+0085/U+2028/U+2029)
        # embedded inside JSON strings from splitting a single JSONL record across lines.
        for line in raw_path.read_text(encoding="utf-8").split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            turns.append(Turn.model_validate_json(stripped))
        return turns
