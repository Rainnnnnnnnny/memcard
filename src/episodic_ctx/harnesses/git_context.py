"""Fast (<10ms) Fail-Open Git repository, branch, worktree, and dirty-file context detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re
import subprocess


def _git(cwd, timeout, *args):
    # Git status must not refresh the index during read-only previews.
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("ANTIGRAVITY_") and k.upper() != "MEMCARD_TASK_TRACK"}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return subprocess.run(["git",*args],cwd=cwd,timeout=timeout,capture_output=True,env=env,
                          stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                          encoding="utf8",errors="replace",check=True).stdout.rstrip("\n")


@dataclass(frozen=True)
class GitContext:
    is_git_repo: bool
    canonical_root: str
    repo_name: str
    git_branch: str
    head_commit_sha: str = ""
    worktree_root: str = ""


def detect_git_context(cwd: str | Path, *, timeout_seconds: float = 0.5) -> GitContext:
    """Resolve git common-dir (shared across worktrees), active branch, and HEAD sha.

    Fail-Open contract: if neither Git nor local HEAD metadata is available,
    returns `is_git_repo=False` with normalized canonical path and `git_branch="default"`.

    via `subprocess.run` (`git rev-parse --git-common-dir`,
    `--show-toplevel`, `--abbrev-ref HEAD`, `--short=7 HEAD`).
    """
    root = Path(cwd).resolve()
    repo_dir = next((p for p in (root, *root.parents) if (p / ".git").exists()), None)
    if repo_dir is None:
        return GitContext(False,str(root),root.name,"default")
    try:
        common,tree = _git(root,timeout_seconds,"rev-parse","--path-format=absolute",
                           "--git-common-dir","--show-toplevel").split("\n")
        repo = Path(common).resolve().parent
        try:
            branch = _git(root,timeout_seconds,"rev-parse","--abbrev-ref","HEAD")
            sha = _git(root,timeout_seconds,"rev-parse","--short=7","HEAD")
        except (ValueError,subprocess.CalledProcessError):
            branch = _git(root,timeout_seconds,"symbolic-ref","--short","HEAD")
            sha = ""
        return GitContext(True,str(repo),repo.name,branch if branch!="HEAD" else "detached_"+sha,sha,tree)
    except (ValueError,OSError,subprocess.SubprocessError):
        try:
            return _detect_git_fallback(repo_dir)
        except (ValueError, OSError, RuntimeError):
            return GitContext(False, str(root), root.name, "default")


def _detect_git_fallback(repo_dir: Path) -> GitContext:
    git_dir = common = repo_dir / ".git"
    if git_dir.is_file():
        key, _, target = git_dir.read_text("utf8").partition(":")
        if key != "gitdir" or not target.strip():
            raise ValueError("Invalid gitdir")
        git_dir = common = (repo_dir / target.strip()).resolve()
        link = git_dir / "commondir"
        if link.is_file():
            shared = link.read_text("utf8").strip()
            if not shared:
                raise ValueError("Empty commondir")
            common = (git_dir / shared).resolve()
            if not common.is_dir():
                raise ValueError("Invalid commondir")
    head = (git_dir / "HEAD").read_text("utf8").strip()
    sha = ""
    if re.fullmatch("[a-fA-F0-9]{40}", head):
        sha = head[:7]
        branch = "detached_" + sha
    elif head.startswith("ref: refs/heads/"):
        ref = head[5:]
        branch = ref.removeprefix("refs/heads/")
        if (branch.endswith(".") or ".." in branch or "@{" in branch
                or re.search(r"[\x00-\x20\x7f:\\~^?*\[]", branch)
                or any(not part or part.startswith(".") or part.endswith(".lock") for part in branch.split("/"))):
            raise ValueError("Invalid branch")
        try:
            loose = common / ref
            if loose.is_file():
                value = loose.read_text("ascii").strip()
                if re.fullmatch("[a-fA-F0-9]{40}", value):
                    sha = value[:7]
            elif (common / "packed-refs").is_file():
                with (common / "packed-refs").open(encoding="utf8") as refs:
                    for line in refs:
                        value, _, name = line.strip().partition(" ")
                        if name == ref and re.fullmatch("[a-fA-F0-9]{40}", value):
                            sha = value[:7]
                            break
        except (OSError, UnicodeError):
            pass  # A branch remains usable even when its SHA is unavailable.
    else:
        raise ValueError("Invalid HEAD")
    root = common.parent.resolve()
    return GitContext(True, str(root), root.name, branch, sha, str(repo_dir))


def get_git_dirty_files(
    cwd: str | Path,
    *,
    timeout_seconds: float = 0.5,
    max_files: int = 5,
) -> list[str]:
    """Return up to `max_files` modified/untracked file paths for Git-diff-aware BM25 cold recall.

    Fail-Open contract: returns `[]` on non-git dirs or timeout; never raises.

    via `git status --porcelain -z`.
    """
    try:
        data = _git(cwd,timeout_seconds,"status","--porcelain","-z","--no-renames","-uall")
        return [s[3:] for s in data.split("\0") if s and not s[3:].startswith(".memcard/")][:max_files]
    except (OSError,subprocess.SubprocessError):
        return []
