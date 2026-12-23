"""Re-check ownership and live service identity before applying any local fix."""
from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from episodic_ctx.config import get_memcard_home
from episodic_ctx.daemon import lifecycle
from episodic_ctx.storage.file_ledger import _atomic_write_text
from .self_check import HTTP_ACTIONS, _json, _mapping, inspect_hosts, live_state, run_diagnostics

_ORDER = ("ensure_home_runtime", "clean_stale_daemon_state", "start_daemon",
          "restart_daemon", "repair_installed_hooks")
SAFE_FIX_ACTIONS = frozenset(_ORDER)
_LOCK = threading.Lock()


@dataclass(frozen=True)
class FixActionPlan:
    action: str
    executable: bool
    requires_cli: bool
    command: str


def plan_repairs(report, *, allow_cli_actions: bool, requested_actions: list[str] | None = None) -> list[FixActionPlan]:
    selected = SAFE_FIX_ACTIONS if requested_actions is None else set(requested_actions)
    if selected - SAFE_FIX_ACTIONS:
        raise ValueError("Unknown repair action")
    plans = []
    for action in _ORDER:
        matches = [i for i in report.items if i.fix_action == action]
        if action in selected and matches:
            allowed = allow_cli_actions or (action in HTTP_ACTIONS and all(i.fix_via_http for i in matches))
            plans.append(FixActionPlan(action, allowed, not allowed, matches[0].command))
    return plans


def _check_paths(root, *paths):
    for path in paths:
        if path.resolve() != root.resolve() / path.relative_to(root) or path.is_symlink():
            raise ValueError("Redirected repair path")
        if path.exists() and path.is_file() and path.stat().st_nlink != 1:
            raise ValueError("Shared repair file")


def _runtime(home):
    path = home / "local.token"
    neutral = home / "tmp/neutral_cwd"
    _check_paths(home, path, neutral)
    neutral.mkdir(parents=True, exist_ok=True)
    if not path.exists() or not path.read_text("utf8").strip():
        # Restore the active token to avoid invalidating installed HTTP hooks on next boot.
        state = live_state(home)
        _atomic_write_text(path, state.token if state else lifecycle.generate_local_token())
        if os.name != "nt":
            path.chmod(0o600)


def start_verified(home, *, restart, force=False):
    lifecycle.companion_config(home)  # Never stop a usable service on invalid configuration.
    state = live_state(home)
    if restart:
        if not state or (not force and state.build_id == lifecycle.compute_code_build_id()):
            raise RuntimeError("Service changed")
        token_path = home / "local.token"
        if not token_path.is_file() or not token_path.read_text("utf8").strip():
            _runtime(home)
        httpx.post(state.base_url + "/internal/shutdown", headers={lifecycle.TOKEN_HEADER: state.token},
                   trust_env=False, timeout=3).raise_for_status()
        for _ in range(60):
            if not (home / "daemon.json").exists():
                with lifecycle.daemon_lease(home) as acquired:
                    if acquired:
                        break
            time.sleep(.1)
        else:
            raise TimeoutError("Shutdown pending")
    elif state or (home / "daemon.json").exists():
        raise RuntimeError("State changed")
    started = lifecycle.ensure_daemon_running(memcard_home=home, timeout_seconds=6)
    verified = live_state(home)
    if not started or not verified or (started.pid, started.port) != (verified.pid, verified.port) or (
            verified.build_id != lifecycle.compute_code_build_id()):
        raise RuntimeError("Startup unverified")
    return verified


def _reinstall(check, home, state):
    adapter = check.adapter
    root = adapter.home_dir
    if check.name == "antigravity":
        root = adapter.workspace_dir or root
        files = [adapter.plugin_json_path, adapter.hooks_path, adapter.mcp_config_path,
                 adapter.rules_path, adapter.skill_path]
    elif check.name == "codex":
        files = [adapter.hooks_path, adapter.config_toml_path]
    else:
        files = [adapter.settings_path, root / ".claude.json"]
    _check_paths(root, *files, *(p.with_name(p.name + ".memcard.bak") for p in files))
    if check.name == "antigravity":
        desc = str(_json(adapter.plugin_json_path).get("description", ""))
        if not desc and adapter.rules_path.exists():
            desc = adapter.rules_path.read_text("utf8")
        if not desc and adapter.skill_path.exists():
            desc = next((line for line in adapter.skill_path.read_text("utf8").splitlines()
                         if line.startswith("description:")), "")
        lang = "en"
        if re.search("[一-龥]", desc):
            lang = "bilingual" if " / " in desc or "Follow Pinned Canon" in desc else "zh"
        binary = shutil.which("memcard")
        if not binary:
            candidate = Path(sys.executable).with_name("memcard.exe" if os.name == "nt" else "memcard")
            if not candidate.is_file() or not os.access(candidate, os.X_OK):
                raise FileNotFoundError("memcard")
            binary = str(candidate)
        existing_env = _mapping(
            _mapping(_mapping(_json(adapter.mcp_config_path).get("mcpServers")).get("memcard")).get("env")
        ).get("MEMCARD_HOME")
        default_home = (adapter.home_dir / ".memcard").resolve()
        env_home = (
            existing_env.strip()
            if isinstance(existing_env, str) and existing_env.strip()
            else (str(home) if home.resolve() != default_home else None)
        )
        adapter.install(memcard_command=binary, lang=lang, memcard_home=env_home)
    elif check.http:
        if not state:
            raise RuntimeError("HTTP hooks require a live service")
        adapter.install(enable_app=check.app, http_hook=True, daemon_url=state.base_url, token=state.token)
    else:
        adapter.install(enable_app=check.app)


def _execute(action, home, user, cwd):
    if action == "ensure_home_runtime":
        _runtime(home)
    elif action == "clean_stale_daemon_state":
        path = home / "daemon.json"
        _check_paths(home, path, home / "daemon.lock")
        with lifecycle.daemon_lease(home) as acquired:
            if not acquired:
                raise BlockingIOError("Daemon still owns its record")
            original = path.read_bytes()
            if live_state(home) or path.read_bytes() != original:
                raise RuntimeError("State changed")
            path.unlink()
    elif action in ("start_daemon", "restart_daemon"):
        start_verified(home, restart=action == "restart_daemon")
    elif action == "repair_installed_hooks":
        state = live_state(home)
        failures = []
        for check in inspect_hosts(user, cwd, state):
            if check.repairable:
                try:
                    _reinstall(check, home, state)
                except Exception:
                    failures.append(check.name)
        if failures:
            raise RuntimeError("Incomplete host repair")
    else:
        raise ValueError("Unknown repair action")


def apply_repairs(*, home_dir=None, memcard_home=None, cwd=None, allow_cli_actions=False,
                  requested_actions=None, dry_run=False):
    home, user = memcard_home or get_memcard_home(), home_dir or Path.home()
    params = dict(home_dir=user, memcard_home=home, cwd=cwd)
    with _LOCK:
        before = run_diagnostics(**params, preview=dry_run)
        plans = plan_repairs(before, allow_cli_actions=allow_cli_actions, requested_actions=requested_actions)
        applied, skipped = [], []
        for plan in plans:
            if dry_run or not plan.executable:
                continue
            try:
                _execute(plan.action, home, user, cwd)
                applied.append(plan.action)
            except Exception as exc:
                skipped.append(dict(action=plan.action, reason=type(exc).__name__))
        after = before if dry_run else run_diagnostics(**params)
        for action in applied.copy():
            if action in after.fixable_actions:
                applied.remove(action)
                skipped.append(dict(action=action, reason="unresolved"))
        return dict(dry_run=dry_run, applied=applied, skipped=skipped, planned=[asdict(p) for p in plans],
                    requires_cli=[asdict(p) for p in plans if p.requires_cli],
                    before_overall=before.overall, after_overall=after.overall, report=asdict(after))
