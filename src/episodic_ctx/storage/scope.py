"""Three-layer memory scope resolution and `~/.memcard/projects/<slug>_<hash8>/` storage layout.

Layer 1 — Project Scope (`project_id` from git common-dir or normalized cwd):
  Shared across branches and harnesses (`pinned_canon.md`, project frozen card timeline,
  project rejected tombstones).
Layer 2 — Branch Handoff HEAD (`(project_id, git_branch)`):
  Branch-isolated mutable `state_snapshot.md` + max 300 `PendingTask`s + `handoff_meta.json`.
Layer 3 — Session Scope (`(harness, external_session_id)`):
  Thread-isolated active working buffer, lossless `archive/ep_XXX_raw.jsonl`, and transcript cursor.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict,replace
from episodic_ctx.harnesses.git_context import detect_git_context
from episodic_ctx.storage.file_ledger import (
    ConcurrencyConflictError, DEFAULT_MAX_OPEN_TASKS, _atomic_write_text, merge_pending_tasks, sync_snapshot, parse_structured_snapshot,
)
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from episodic_ctx.config import get_memcard_home
from episodic_ctx.models import EpisodeCard, HarnessKind, PendingTask, utc_now_iso
from episodic_ctx.storage.file_ledger import FileLedger
from episodic_ctx.storage.sqlite_repo import SQLiteRepository

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def text_sha256(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf8")).hexdigest()


def _rule_text(line: str) -> str:
    return " ".join(line.strip().removeprefix("- ").split())


def make_slug(name: str, *, max_len: int = 32, default: str = "project") -> str:
    cleaned = _SLUG_RE.sub("-", name.lower()).strip("-")
    return (cleaned[:max_len].strip("-")) or default


def compute_project_id(canonical_root: str, repo_name: str) -> str:
    digest = hashlib.sha256(canonical_root.encode("utf-8")).hexdigest()[:8]
    return f"{make_slug(repo_name)}_{digest}"


def resolve_task_track(override: str | None = None) -> str:
    raw = os.getenv("MEMCARD_TASK_TRACK", "") if override is None else override
    return re.sub(r"[^a-z0-9._-]+", "-", raw.lower()).strip("-.")[:32].rstrip("-.")


def compute_branch_dir_name(git_branch: str) -> str:
    digest = hashlib.sha256(git_branch.encode("utf-8")).hexdigest()[:6]
    return f"{make_slug(git_branch, max_len=24, default='branch')}_{digest}"


@dataclass(frozen=True)
class ProjectScope:
    project_id: str
    repo_slug: str
    canonical_root: str
    git_branch: str
    branch_dir_name: str
    storage_mode: Literal["global", "local"]
    ledger_dir: Path
    head_commit_sha: str = ""
    task_track: str = ""


@dataclass(frozen=True)
class BranchHandoffMeta:
    project_id: str
    git_branch: str
    last_harness: HarnessKind = "proxy"
    last_session_id: str | None = None
    head_commit_sha: str = ""
    updated_at: str = ""


class ScopeManager:
    """Coordinates Project Scope, Branch Handoff HEAD, and Session Scope on top of FileLedger + SQLite.

    Behavior:
    - `resolve_scope(cwd: Path) -> ProjectScope` (detects `.memcard/project.json` local opt-in,
      otherwise `~/.memcard/projects/<project_id>/`, using `detect_git_context`).
    - `init_project(cwd: Path, *, local: bool = False) -> ProjectScope` (writes `project.json`
      and `.memcard/.gitignore` when `local=True`).
    - Project-level `load_pinned_canon` / `save_pinned_canon` / `add_pinned_rule`.
    - Branch-level `load_branch_snapshot` / `save_branch_snapshot` / `load_pending_tasks` /
      `save_pending_tasks` (strictly capped at max 300 open tasks, synced with `state_snapshot.md`).
    - `load_handoff_meta` / `update_handoff_meta`.
    - `list_project_cards(scope, *, branch=None) -> list[EpisodeCard]` &
      `collect_project_rejected_tombstones(scope, *, limit=20) -> list[str]`.
    - `get_session_ledger(scope) -> FileLedger` anchored at `scope.ledger_dir / "sessions"`.
    """

    def __init__(
        self,
        repo: SQLiteRepository,
        *,
        memcard_home: Path | None = None,
    ) -> None:
        self._ledgers = {}
        self._git_cache = {}
        self.repo = repo
        self.memcard_home = (memcard_home or get_memcard_home()).resolve()

    def resolve_scope(self, cwd: str | Path, *, task_track: str | None = None) -> ProjectScope:
        # A Stop immediately followed by PreCompact should not spawn Git again.
        track = resolve_task_track(task_track)
        key = (Path(cwd).resolve(), track)
        cached = self._git_cache.get(key)
        if cached:
            scope,head,ref,signature = cached
            try:
                if (signature==(head.read_bytes(),ref.read_bytes()) and
                    (scope.storage_mode=="local")==bool((Path(scope.canonical_root)/".memcard/project.json").exists())):
                    return scope
            except OSError:
                pass
        git = detect_git_context(cwd)
        root = os.path.normcase(str(Path(git.canonical_root).resolve()))
        pid = compute_project_id(root,git.repo_name)
        local = Path(root)/".memcard"
        mode = "local" if (local/"project.json").is_file() else "global"
        directory = local if mode=="local" else self.memcard_home/"projects"/pid
        branch = f"{git.git_branch}@{track}" if track else git.git_branch
        scope = ProjectScope(pid,make_slug(git.repo_name),root,branch,
                            compute_branch_dir_name(branch),mode,directory,git.head_commit_sha,track)
        if git.is_git_repo:
            head = Path(git.worktree_root)/".git"/"HEAD"
            ref = head.parent/"refs"/"heads"/git.git_branch
            try:
                signature = (head.read_bytes(),ref.read_bytes())
                if (signature[0].strip()==f"ref: refs/heads/{git.git_branch}".encode() and
                        signature[1].startswith(git.head_commit_sha.encode())):
                    self._git_cache[key] = scope,head,ref,signature
            except OSError:
                pass
        return scope

    def init_project(self, cwd: str | Path, *, local: bool = False,
                     task_track: str | None = None) -> ProjectScope:
        scope = self.resolve_scope(cwd, task_track=task_track)
        if local:
            scope = replace(scope,storage_mode="local",ledger_dir=Path(scope.canonical_root)/".memcard")
            ignore = scope.ledger_dir/".gitignore"
            text = ignore.read_text(encoding="utf8") if ignore.exists() else ""
            for rule in ("index.db*","sessions/*/archive/","branches/","sessions/.transactions/",
                         "sessions/.ledger-pending.json","sessions/..ledger-pending.json.*.tmp"):
                if rule not in text.splitlines():
                    text = text.rstrip()+"\n"+rule+"\n"
            _atomic_write_text(ignore,text.lstrip())
        self.register(scope)
        if local:
            self._git_cache.clear()
        return scope

    def register(self,scope):
        path = scope.ledger_dir/"project.json"
        if not path.exists():
            data = {k:getattr(scope,k) for k in ("project_id","canonical_root","repo_slug","storage_mode")}
            _atomic_write_text(path,json.dumps(data,ensure_ascii=False,indent=2))
        if not any(p["project_id"]==scope.project_id and p["ledger_dir"]==str(scope.ledger_dir)
                   for p in self.repo.list_projects()):
            self.repo.upsert_project(scope)
        self.repo.claim_branch(scope)

    @staticmethod
    def branch_dir(scope):
        return scope.ledger_dir/"branches"/scope.branch_dir_name

    def _shared_ledger(self, scope):
        ledger = self.get_session_ledger(scope)
        ledger._recover_if_needed()
        return ledger

    def add_pinned_rule(self,scope,rule):
        with self.repo.fold_transaction():
            text = self.load_project_pinned_canon(scope)
            target = _rule_text(rule)
            if target and all(_rule_text(line) != target for line in text.splitlines()):
                return self.save_project_pinned_canon(scope, text + "\n- " + target)
            return text

    def remove_pinned_rule(self, scope, *, index: int | None = None, rule: str | None = None) -> str:
        with self.repo.fold_transaction():
            text = self.load_project_pinned_canon(scope)
            lines = text.splitlines()
            target = _rule_text(rule or "")
            if target:
                index = next((i for i, line in enumerate(lines, 1) if _rule_text(line) == target), None)
            if index and 1 <= index <= len(lines):
                lines.pop(index - 1)
                return self.save_project_pinned_canon(scope, "\n".join(lines))
            return text

    def load_project_pinned_canon(self, scope: ProjectScope) -> str:
        with self.repo.fold_transaction():
            self._shared_ledger(scope)
            path = scope.ledger_dir/"pinned_canon.md"
            return path.read_text(encoding="utf8").strip() if path.exists() else ""

    def save_project_pinned_canon(self, scope: ProjectScope, text: str, *,
                                  expected_sha256: str | None = None) -> str:
        with self.repo.fold_transaction():
            if expected_sha256 is not None and text_sha256(self.load_project_pinned_canon(scope)) != expected_sha256:
                raise ConcurrencyConflictError("Pinned canon conflict")
            self._shared_ledger(scope).write_project_file(scope.ledger_dir / "pinned_canon.md", text.strip())
            return text.strip()

    def load_branch_state(self, scope: ProjectScope) -> tuple[str, list[PendingTask]]:
        with self.repo.fold_transaction():
            self._shared_ledger(scope)
            directory = self.branch_dir(scope)
            if not any((directory/name).exists() for name in ("pending_tasks.json","state_snapshot.md")):
                return "",[]
            return self.save_branch_state(scope)

    def save_branch_state(
        self,
        scope: ProjectScope,
        *,
        head_text: str | None = None,
        tasks: list[PendingTask | str | dict] | None = None,
        merge_tasks: bool = False,
        expected_head_sha256: str | None = None,
    ) -> tuple[str, list[PendingTask]]:
        with self.repo.fold_transaction():
            if expected_head_sha256 is not None or (merge_tasks and tasks is not None):
                current, existing = self.load_branch_state(scope)
                if expected_head_sha256 is not None and text_sha256(current) != expected_head_sha256:
                    raise ConcurrencyConflictError("Branch HEAD conflict")
                if merge_tasks and tasks is not None:
                    tasks = merge_pending_tasks(existing, tasks, max_open=len(existing) + len(tasks))
                    if sum(t.status == "open" for t in tasks) > DEFAULT_MAX_OPEN_TASKS:
                        raise ValueError(f"Open task limit ({DEFAULT_MAX_OPEN_TASKS}) reached")
            ledger = self._shared_ledger(scope)
            text, items = sync_snapshot(self.branch_dir(scope), ledger.write_project_file, head=head_text, tasks=tasks)
            return parse_structured_snapshot(text)[0], items

    def load_pending_tasks(self,scope):
        return self.load_branch_state(scope)[1]

    def save_pending_tasks(self,scope,tasks):
        return self.save_branch_state(scope,tasks=tasks)[1]

    def load_handoff_meta(self, scope: ProjectScope) -> BranchHandoffMeta | None:
        with self.repo.fold_transaction():
            self._shared_ledger(scope)
            row = self.repo.get_branch_handoff(scope.project_id,scope.git_branch)
            path = self.branch_dir(scope)/"handoff_meta.json"
            if not row and path.exists():
                row = json.loads(path.read_text(encoding="utf8"))
            return BranchHandoffMeta(**row) if row else None

    def update_handoff_meta(
        self,
        scope: ProjectScope,
        *,
        last_harness: HarnessKind,
        last_session_id: str | None,
    ) -> BranchHandoffMeta:
        with self.repo.fold_transaction():
            meta = BranchHandoffMeta(scope.project_id,scope.git_branch,last_harness,last_session_id,
                                     scope.head_commit_sha,utc_now_iso())
            self.repo.upsert_branch_handoff(meta,scope.branch_dir_name)
            self._shared_ledger(scope).write_project_file(
                self.branch_dir(scope) / "handoff_meta.json", json.dumps(asdict(meta), indent=2))
            return meta

    def list_project_cards(
        self,
        scope: ProjectScope,
        *,
        branch: str | None = None,
    ) -> list[EpisodeCard]:
        if scope.task_track:
            if branch is not None and branch != scope.git_branch:
                return []
            branch = scope.git_branch
        return self._project_cards(scope, branch=branch, exclude_tracks=not scope.task_track)

    def _project_cards(self, scope, *, branch=None, exclude_tracks=False):
        ledger = self.get_session_ledger(scope)
        cards = []
        # Enumerate sessions first. A newly registered track cannot introduce
        # a session between the exclusion lookup and the timeline read.
        sessions = self.repo.list_sessions()
        excluded = set(self.repo.tracked_branches(scope.project_id)) if exclude_tracks else set()
        for session in sessions:
            if session.git_branch in excluded:
                continue
            if session.project_id==scope.project_id and (branch is None or session.git_branch==branch):
                cards.extend(c.model_copy(update={"git_branch":session.git_branch,"project_id":scope.project_id,
                    "source_harness":session.source_harness}) for c in ledger.load_cards(session.session_id))
        return sorted(cards,key=lambda c:c.created_at)

    def collect_project_rejected_tombstones(self,scope,*,limit=20):
        return list(dict.fromkeys(t for c in reversed(self._project_cards(scope)) for t in c.rejected))[:limit]

    def get_session_ledger(self, scope: ProjectScope) -> FileLedger:
        sessions_root = scope.ledger_dir / "sessions"
        sessions_root.mkdir(parents=True, exist_ok=True)
        if sessions_root not in self._ledgers:
            ledger = FileLedger(sessions_root, repo=self.repo, project_files=True)
            return self._ledgers.setdefault(sessions_root, ledger)
        return self._ledgers[sessions_root]
