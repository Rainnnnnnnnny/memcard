"""Mode resolution, capacity accounting and atomic companion configuration changes."""
import shutil
import threading
import tomllib
from pathlib import Path
from typing import NamedTuple, get_args

import yaml

from .config import HandoffConfig, ModeHarness, ModesConfig
from .models import utc_now_iso
from .storage.file_ledger import _atomic_write_text

HOSTS = get_args(ModeHarness)
_write_lock = threading.Lock()


class Resolution(NamedTuple):
    configured_mode: str
    effective_mode: str
    source: str
    executor: str
    downgrade_reason: str


def _configured(modes, host, project):
    key = f"{project}::{host}"
    if project and key in modes.per_project_harness:
        return modes.per_project_harness[key], "project_harness"
    if host in modes.per_harness:
        return modes.per_harness[host], "harness"
    return modes.active, "default"


def ticket_mode(config, host, project):
    """Transfer policy uses the selected profile, independent of transient backend outages."""
    return _configured(config.modes, host, project)[0] if host in HOSTS else "standard"


def _codex_app():
    try:
        data = tomllib.loads((Path.home() / ".codex/config.toml").read_text(encoding="utf8"))
        entry = data["mcp_servers"]["memcard"]
        args = entry["args"]
        return entry.get("enabled", True) and isinstance(args, list) and "mcp" in args and "--app" in args
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _local_backend(config, host):
    """Synchronous fallback for callers without an engine or async probe."""
    from .llm.backends.base import resolve_cli_binary
    backend = config.backend
    primary = config.models.primary
    if backend.provider == "ollama":
        return True
    if backend.provider in ("auto", "byok_http") and (
            primary.resolve_api_key() or "127.0.0.1" in primary.base_url or "localhost" in primary.base_url):
        return True
    provider = {"claude_code": "claude_cli", "codex": "codex_cli", "antigravity": "antigravity"}[host]
    if backend.provider not in ("auto", provider):
        return False
    if host == "claude_code":
        return shutil.which(backend.claude_binary) is not None
    return resolve_cli_binary(getattr(backend, host + "_binary")) is not None


def resolve_mode(config, harness, project_id=None, *, capability_probe=None):
    mode, source = _configured(config.modes, harness, project_id)
    executor = getattr(config.modes.enhanced.executors, harness)
    reason = ""
    if mode == "enhanced":
        if executor == "silent_cli_primary":
            if not (capability_probe(harness) if capability_probe else _local_backend(config, harness)):
                reason = "backend_unavailable"
        elif harness == "claude_code":
            reason = "gate0_unverified"
        elif harness == "codex" and not _codex_app():
            reason = "requires_app_mode"
    return Resolution(mode, "standard" if reason else mode, source, executor, reason)


async def backend_ready(view):
    driver = view.backend
    try:
        if hasattr(driver, "probe"):
            return bool((await driver.probe()).available)
        return bool(getattr(view, "_custom_backend", False) and hasattr(driver, "complete_json")
                    and not getattr(driver, "offline", False))
    except (OSError, RuntimeError, ValueError):
        return False


def uses_silent_primary(config, host, project):
    return (_configured(config.modes, host, project)[0] == "enhanced"
            and getattr(config.modes.enhanced.executors, host) == "silent_cli_primary")


async def capabilities(engine, project):
    from .daemon.routes_hooks import bind_engine_harness
    result = {}
    for host in HOSTS:
        if uses_silent_primary(engine.config, host, project):
            result[host] = await backend_ready(bind_engine_harness(engine, host))
    return result


def active_folds(engine):
    busy = set(engine._in_flight_folds).union(getattr(engine, "_rescue_tasks", {}))
    now = utc_now_iso()
    with engine.repo._connect() as db:
        busy.update(r[0] for r in db.execute("""SELECT mother_sid FROM fold_leases
            WHERE status IN ('ISSUED','CLAIMED') AND expires_at>?
              AND NOT (status='ISSUED' AND claim_deadline_at<>'' AND claim_deadline_at<=?)""", (now, now)))
    return busy


def capacity(engine, sid):
    busy = active_folds(engine)
    return sid not in busy and len(busy) < min(2, engine.config.modes.enhanced.max_concurrent_workers)


def mode_state(engine, project, host=None, available=None):
    if host not in HOSTS:
        with engine.repo._connect() as db:
            row = db.execute("""SELECT source_harness FROM workspace_focus
                WHERE project_id=? ORDER BY focused_at DESC LIMIT 1""", (project,)).fetchone()
            host = row[0] if row and row[0] in HOSTS else "antigravity"
    probe = available.get if available is not None else None
    if probe is None and getattr(engine, "_custom_backend", False):
        def probe(_host):
            return hasattr(engine.backend, "complete_json") and not getattr(engine.backend, "offline", False)
    return dict(active=engine.config.modes.active, project_id=project, current_harness=host,
                active_folds_count=len(active_folds(engine)),
                harnesses={h: resolve_mode(engine.config, h, project,
                           capability_probe=probe)._asdict() for h in HOSTS})


def change_mode(engine, home, body):
    path = home / "config.yaml"
    cfg = engine.config
    host, project = body.harness, body.project_id
    with _write_lock:
        with engine.repo.fold_transaction(), engine.repo._connect() as db:
            modes, handoff = _persist(cfg, path, body, host, project, db)
        cfg.modes, cfg.handoff = modes, handoff


def _persist(cfg, path, body, host, project, db):
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf8")) if path.exists() else None
    except yaml.YAMLError as exc:
        raise ValueError("Invalid config.yaml") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Invalid config.yaml")
    section = raw.setdefault("modes", cfg.modes.model_dump(mode="json"))
    modes = ModesConfig.model_validate(section)
    handoff = HandoffConfig.model_validate(raw.get("handoff", cfg.handoff.model_dump()))
    if body.scope == "project_harness":
        key = f"{project}::{host}"
        if _configured(modes, host, None)[0] == body.mode:
            modes.per_project_harness.pop(key, None)
        else:
            modes.per_project_harness[key] = body.mode
        section["per_project_harness"] = modes.per_project_harness
    else:
        modes.per_harness[host] = body.mode
        section["per_harness"] = modes.per_harness
        if project:
            modes.per_project_harness.pop(f"{project}::{host}", None)
            section["per_project_harness"] = modes.per_project_harness
    if body.mode == "standard" and handoff.on_downgrade == "cancel":
        now = utc_now_iso()
        for row in db.execute("""SELECT lease_id, project_id FROM fold_leases
                WHERE source_harness=? AND status IN ('ISSUED','CLAIMED') AND expires_at>?""",
                (host, now)).fetchall():
            pid = row["project_id"]
            if body.scope == "project_harness" and pid != project:
                continue
            if (_configured(cfg.modes, host, pid)[0] == "enhanced"
                    and _configured(modes, host, pid)[0] == "standard"):
                db.execute("""UPDATE fold_leases SET status='FAILED', completed_at=?,
                    failure_reason='mode_downgraded' WHERE lease_id=?""", (now, row["lease_id"]))
    _atomic_write_text(path, yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
    return modes, handoff
