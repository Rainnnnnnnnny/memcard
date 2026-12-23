#!/usr/bin/env python3
"""Whitelist release synchronizer and privacy/hygiene auditor for MemCard.

Usage:
  # Audit a repository checkout (used by CI and pre-release checks):
  python scripts/sync_release.py --audit-dir .

  # Sync allowlisted files from a development workspace to a clean release repo:
  python scripts/sync_release.py --source /path/to/dev --target /path/to/release --dry-run
  python scripts/sync_release.py --source /path/to/dev --target /path/to/release --delete-extra
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import shutil
import sys
from pathlib import Path

# Declarative allowlist defining the exact public open-source surface.
ALLOWED_ROOT_FILES: frozenset[str] = frozenset({
    ".env.example",
    ".gitignore",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "MANIFEST.in",
    "README.md",
    "README.zh-CN.md",
    "SECURITY.md",
    "config.example.yaml",
    "pyproject.toml",
})

ALLOWED_RELATIVE_FILES: frozenset[str] = frozenset({
    "benchmarks/p2_offline.py",
    "scripts/sync_release.py",
})

ALLOWED_RECURSIVE_DIRS: tuple[str, ...] = (
    ".github",
    "benchmarks/codex_ab_kit",
    "docs/assets",
    "src",
    "tests",
)

# Directories ignored when walking a target/audit repo (never synced from source).
IGNORED_TOP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "build",
    "dist",
    "htmlcov",
})

SKIP_NAMES: frozenset[str] = frozenset({
    "__pycache__",
    ".DS_Store",
    "Thumbs.db",
})

SKIP_SUFFIXES: tuple[str, ...] = (
    ".pyc",
    ".pyo",
    ".egg-info",
    ".db",
    ".db-wal",
    ".db-shm",
    ".db-journal",
    ".swp",
)

TEXT_SUFFIXES: frozenset[str] = frozenset({
    ".py",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".html",
    ".ps1",
    ".sh",
    ".in",
    ".example",
    ".gitignore",
})

# High-confidence secret & local-machine path leak detectors.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI-style API key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("GitHub personal access token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

# Catch accidental hardcoded personal Windows/macOS home paths outside synthetic placeholders.
LOCAL_HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\Users\\|/Users/)([A-Za-z0-9._-]+)",
)
SAFE_PLACEHOLDER_USERS: frozenset[str] = frozenset({
    "alice",
    "bob",
    "dev",
    "demo",
    "example",
    "runner",
    "test",
    "user",
    "username",
    "you",
    "yourname",
})

# Catch accidental raw email addresses (excluding GitHub noreply and synthetic domains).
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
SAFE_EMAIL_DOMAINS: frozenset[str] = frozenset({
    "example.com",
    "example.org",
    "example.net",
    "example.invalid",
    "example.local",
    "users.noreply.github.com",
    "acme.test",
    "localhost.localdomain",
})

FORBIDDEN_FILE_GLOBS: tuple[str, ...] = (
    "*.db",
    "*.db-wal",
    "*.db-shm",
    "*.zip",
    "*.sqlite",
    "*.sqlite3",
    ".env",
    "config.yaml",
    "local.token",
    "daemon.json",
)


def is_skipped_path(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        if part in SKIP_NAMES:
            return True
        if any(part.endswith(suf) for suf in SKIP_SUFFIXES):
            return True
    return False


def is_allowed_relpath(rel_posix: str) -> bool:
    if rel_posix in ALLOWED_ROOT_FILES or rel_posix in ALLOWED_RELATIVE_FILES:
        return True
    for prefix in ALLOWED_RECURSIVE_DIRS:
        if rel_posix.startswith(prefix + "/"):
            return True
    return False


def collect_allowlisted_files(source: Path) -> list[str]:
    found: set[str] = set()
    for rel in sorted(ALLOWED_ROOT_FILES | ALLOWED_RELATIVE_FILES):
        p = source / rel
        if p.is_file():
            found.add(rel)
    for d in ALLOWED_RECURSIVE_DIRS:
        base = source / d
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(source)
            if is_skipped_path(rel.parts):
                continue
            found.add(rel.as_posix())
    return sorted(found)


def audit_directory(root: Path, extra_deny: list[re.Pattern[str]] | None = None,
                    *, selected: list[str] | None = None) -> list[str]:
    """Verify every public file in `root` is allowlisted and free of privacy/secret leaks."""
    errors: list[str] = []
    root = root.resolve()

    # 1. Check mandatory root files exist
    for mandatory in ("pyproject.toml", "LICENSE", "README.md", "README.zh-CN.md", "CHANGELOG.md"):
        if not (root / mandatory).is_file():
            errors.append(f"Missing required root file: {mandatory}")

    # 2. Walk every file in `root` (skipping ignored runtime/build dirs)
    paths = sorted(root.rglob("*")) if selected is None else (root / name for name in selected)
    for p in paths:
        rel = p.relative_to(root)
        parts = rel.parts
        if not parts:
            continue
        if parts[0] in IGNORED_TOP_DIRS or parts[0].endswith(".egg-info"):
            continue
        if any(part == "__pycache__" for part in parts):
            continue
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            errors.append(f"Linked path in public repo: {rel.as_posix()}")
            continue
        if not p.is_file():
            continue
        rel_posix = rel.as_posix()

        if any(fnmatch.fnmatch(p.name, pat) for pat in FORBIDDEN_FILE_GLOBS):
            errors.append(f"Forbidden file present: {rel_posix}")
            continue

        if not is_allowed_relpath(rel_posix):
            errors.append(f"Non-allowlisted file in public repo: {rel_posix}")
            continue

        # 3. Scan text files without echoing sensitive matches to CI logs.
        is_text = p.suffix.lower() in TEXT_SUFFIXES or p.name in (".gitignore", ".env.example", "LICENSE")
        if not is_text:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"Invalid UTF-8 in {rel_posix}")
            continue

        for label, pat in SECRET_PATTERNS:
            if pat.search(text):
                errors.append(f"Potential secret ({label}) in {rel_posix}")

        for m in LOCAL_HOME_PATH_RE.finditer(text):
            user = m.group(1).lower()
            if user not in SAFE_PLACEHOLDER_USERS:
                errors.append(f"Hardcoded local user home path in {rel_posix}")
                break

        for m in EMAIL_RE.finditer(text):
            domain = m.group(1).lower()
            if domain not in SAFE_EMAIL_DOMAINS:
                errors.append(f"Non-placeholder email in {rel_posix}")
                break

        for pat in extra_deny or []:
            if pat.search(text) or pat.search(rel_posix):
                errors.append(f"Matched extra deny pattern in {rel_posix}")

    return errors


def sync_release(
    source: Path,
    target: Path,
    *,
    dry_run: bool = False,
    delete_extra: bool = False,
    extra_deny: list[re.Pattern[str]] | None = None,
) -> int:
    source = source.resolve()
    target = target.resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        print("ERROR: --source and --target must not overlap.", file=sys.stderr)
        return 2
    if not source.is_dir():
        print(f"ERROR: source directory not found: {source}", file=sys.stderr)
        return 2

    files = collect_allowlisted_files(source)
    errors = audit_directory(source, extra_deny, selected=files)
    for name in files:
        dst = target / name
        if dst.is_symlink() or dst.resolve() != dst:
            errors.append(f"Linked destination: {name}")
    if errors:
        print("PREFLIGHT FAILED:", *errors, sep="\n  - ", file=sys.stderr)
        return 1
    copied = 0
    unchanged = 0
    for rel_posix in files:
        src_file = source / rel_posix
        dst_file = target / rel_posix
        src_bytes = src_file.read_bytes()
        if dst_file.is_file() and dst_file.read_bytes() == src_bytes:
            unchanged += 1
            continue
        copied += 1
        if dry_run:
            print(f"[dry-run] copy {rel_posix}")
        else:
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            print(f"sync {rel_posix}")

    removed = 0
    if delete_extra and target.is_dir():
        keep_set = set(files)
        for p in sorted(target.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(target)
            if rel.parts[0] in IGNORED_TOP_DIRS or rel.parts[0].endswith(".egg-info"):
                continue
            if any(part == "__pycache__" for part in rel.parts):
                continue
            rel_posix = rel.as_posix()
            if rel_posix not in keep_set:
                removed += 1
                if dry_run:
                    print(f"[dry-run] delete {rel_posix}")
                else:
                    p.unlink()
                    print(f"delete {rel_posix}")
        if not dry_run:
            # Prune empty directories (excluding ignored top dirs)
            for d in sorted((p for p in target.rglob("*") if p.is_dir()), key=lambda x: len(x.parts), reverse=True):
                rel = d.relative_to(target)
                if rel.parts[0] in IGNORED_TOP_DIRS:
                    continue
                try:
                    d.rmdir()
                except OSError:
                    pass

    print(
        f"{'[dry-run] ' if dry_run else ''}Summary: {len(files)} allowlisted "
        f"({copied} updated, {unchanged} unchanged, {removed} deleted)."
    )

    if not dry_run:
        errors = audit_directory(target, extra_deny=extra_deny)
        if errors:
            print("AUDIT FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(f"AUDIT PASSED: {target} ({len(files)} files verified clean).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MemCard allowlist release sync & privacy auditor.")
    parser.add_argument("--audit-dir", type=Path, help="Audit an existing release checkout for allowlist & privacy compliance.")
    parser.add_argument("--source", type=Path, help="Development workspace root to copy allowlisted files from.")
    parser.add_argument("--target", type=Path, help="Clean release repository root to copy allowlisted files into.")
    parser.add_argument("--dry-run", action="store_true", help="Preview sync actions without writing to target.")
    parser.add_argument("--delete-extra", action="store_true", help="Delete files in target that are not in the allowlist.")
    parser.add_argument(
        "--extra-deny-regex",
        action="append",
        default=[],
        help="Optional extra case-insensitive regex patterns to flag during audit.",
    )
    args = parser.parse_args(argv)
    extra_deny = [re.compile(pat, re.IGNORECASE) for pat in args.extra_deny_regex]

    if args.audit_dir is not None:
        errors = audit_directory(args.audit_dir, extra_deny=extra_deny)
        if errors:
            print("AUDIT FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(f"AUDIT PASSED: {args.audit_dir.resolve()} is clean.")
        return 0

    if args.source is not None and args.target is not None:
        return sync_release(
            args.source,
            args.target,
            dry_run=args.dry_run,
            delete_extra=args.delete_extra,
            extra_deny=extra_deny,
        )

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
