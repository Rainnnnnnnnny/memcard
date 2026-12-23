"""Single-process daemon lifecycle, dynamic port discovery (`daemon.json`), and local CSRF token.

Locked Decision #4:
- Single process / single writer sharing SQLite & FileLedger hot-reload cache.
- Prefers `127.0.0.1:8787`; if occupied by a non-MemCard process, scans `8788..8799` and
  persists the actual bound `{pid, host, port, token, version}` into `~/.memcard/daemon.json`.
- `memcard hook`, `memcard mcp`, and `memcard ui` discover the live port & token from `daemon.json`.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import socket
import os
import sys
import time
import subprocess
from contextlib import contextmanager
from fastapi import HTTPException, Request
from episodic_ctx.storage.file_ledger import _atomic_write_text
from dataclasses import asdict, dataclass
from pathlib import Path

from episodic_ctx import __version__
from episodic_ctx.hook_entry import valid_daemon_record
from episodic_ctx.config import get_memcard_home
from episodic_ctx.models import utc_now_iso

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
PORT_SCAN_END = 8799
TOKEN_HEADER = "X-MemCard-Token"


def compute_code_build_id() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(__version__.encode())
    for name in ("proxy/server.py", "mcp_server/server.py", "daemon/routes_ui.py",
                 "daemon/routes_hooks.py", "ui/panel.html", "__init__.py", "mcp_server/app_bridge.py",
                 "daemon/lifecycle.py", "harnesses/base.py", "storage/sqlite_repo.py", "storage/file_ledger.py",
                 "onboarding/bootstrap.py", "rhythm/estimator.py", "builder/handoff_renderer.py",
                 "diagnostics/__init__.py", "diagnostics/self_check.py", "diagnostics/repair.py",
                 "harnesses/codex.py", "harnesses/claude_code.py", "harnesses/antigravity.py"):
        try:
            stat = (root / name).stat()
            digest.update(f"{name}:{stat.st_mtime_ns}:{stat.st_size}".encode())
        except OSError:
            digest.update(f"{name}:missing".encode())
    return digest.hexdigest()[:12]


PROCESS_BUILD_ID = compute_code_build_id()


@dataclass(frozen=True)
class DaemonState:
    pid: int
    host: str
    port: int
    token: str
    version: str = __version__
    started_at: str = ""
    build_id: str = PROCESS_BUILD_ID

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def daemon_state_path(*, memcard_home: Path | None = None) -> Path:
    return (memcard_home or get_memcard_home()).resolve() / "daemon.json"


def generate_local_token() -> str:
    return secrets.token_hex(32)


def read_daemon_state(*, memcard_home: Path | None = None) -> DaemonState | None:
    path = daemon_state_path(memcard_home=memcard_home)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not valid_daemon_record(raw):
            return None
        return DaemonState(
            pid=int(raw["pid"]),
            host=str(raw.get("host", DEFAULT_HOST)),
            port=int(raw["port"]),
            token=str(raw["token"]),
            version=str(raw.get("version", "")),
            build_id=str(raw.get("build_id", "")),
            started_at=str(raw.get("started_at", "")),
        )
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None


def write_daemon_state(state: DaemonState, *, memcard_home: Path | None = None) -> Path:
    path = daemon_state_path(memcard_home=memcard_home)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(state)
    if not payload["started_at"]:
        payload["started_at"] = utc_now_iso()
    _atomic_write_text(path,json.dumps(payload,indent=2)+"\n")
    if os.name!="nt":
        path.chmod(0o600)
    return path


def pick_available_port(
    host: str = DEFAULT_HOST,
    preferred: int = DEFAULT_PORT,
    scan_end: int = PORT_SCAN_END,
) -> int:
    """Bind-test `preferred..scan_end` (fallback ephemeral) and return the first free port.

    clean socket bind probe (handling Windows SO_EXCLUSIVEADDRUSE).
    """
    for port in [*range(preferred,scan_end+1),0]:
        with socket.socket() as sock:
            if hasattr(socket,"SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            try:
                sock.bind((host,port))
                return sock.getsockname()[1]
            except OSError:
                if not port:
                    raise


def spawn_detached_daemon(home: Path, *, popen=subprocess.Popen) -> subprocess.Popen:
    from episodic_ctx.hook_entry import spawn_detached_daemon as spawn
    return spawn(home, popen=popen)


def ensure_daemon_running(*, timeout_seconds: float = 3.0, memcard_home: Path | None = None) -> DaemonState | None:
    """Return live DaemonState, spawning a detached local daemon if not running.

    Probe `/health` from `daemon.json`; if unreachable, spawn detached subprocess
    (`CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW` on Windows, `start_new_session=True` on POSIX)
    and poll `/health` up to `timeout_seconds` (Fail-Open returning None if unreachable).
    """
    home = memcard_home or get_memcard_home()
    state = live_state(home)
    if state:
        return state
    try:
        spawn_detached_daemon(home, popen=subprocess.Popen)
    except OSError:
        return None
    end = time.monotonic()+timeout_seconds
    while time.monotonic()<end:
        time.sleep(.05)
        state = live_state(home)
        if state:
            return state
    return None


def live_state(home=None, *, timeout=.25):
    import httpx
    state = read_daemon_state(memcard_home=home)
    if state:
        try:
            response = httpx.get(state.base_url + "/health", timeout=timeout, trust_env=False)
            pid = response.raise_for_status().json().get("pid")
            if type(pid) is int and pid == state.pid:
                return state
        except (httpx.HTTPError, OSError, ValueError, AttributeError, OverflowError, RecursionError):
            pass


@contextmanager
def daemon_lease(home):
    """Serialize stale-record cleanup with the service's entire lifetime."""
    with (home / "daemon.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
        else:
            yield True


def fold_request_timeout(home):
    """Allow a lightweight pass, primary escalation and CLI cleanup before a read timeout."""
    import httpx
    backend = companion_config(home).backend
    return httpx.Timeout(65.0, read=max(65.0, backend.timeout_lightweight_seconds
                                        + backend.timeout_primary_seconds + 15.0))


def companion_config(home=None):
    from episodic_ctx.config import build_memcard_default_config
    home = home or get_memcard_home()
    cfg = build_memcard_default_config(memcard_home=home)
    config_path = home/"config.yaml"
    if config_path.exists():
        import yaml
        for name,data in (yaml.safe_load(config_path.read_text(encoding="utf8")) or {}).items():
            if name in ("backend","orchestration","daemon","models"):
                obj = getattr(cfg,name)
                setattr(cfg,name,type(obj).model_validate({**obj.model_dump(),**data}))
    return cfg


def serve():
    for stream in ("stdout", "stderr"):
        if getattr(sys, stream) is None:
            setattr(sys, stream, open(os.devnull, "w", encoding="utf-8"))
    import uvicorn
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.storage.scope import ScopeManager
    from episodic_ctx.proxy.server import create_app

    home = get_memcard_home()
    home.mkdir(parents=True,exist_ok=True)
    with daemon_lease(home) as acquired:
        if not acquired:
            return
        cfg = companion_config(home)
        engine = EpisodicEngine(cfg)
        manager = ScopeManager(engine.repo)
        preferred = int(os.getenv("MEMCARD_PORT",cfg.daemon.preferred_port))
        port = pick_available_port(preferred=preferred,scan_end=max(preferred,cfg.daemon.port_scan_max))
        token_path = home/"local.token"
        if not token_path.exists():
            _atomic_write_text(token_path,generate_local_token())
            if os.name!="nt":
                token_path.chmod(0o600)
        state = DaemonState(os.getpid(),DEFAULT_HOST,port,token_path.read_text(encoding="utf8").strip())
        engine.ui_url = f"{state.base_url}/ui"
        app = create_app(cfg,engine=engine,scope_manager=manager,local_token=state.token)
        server = uvicorn.Server(uvicorn.Config(app,host=DEFAULT_HOST,port=port,access_log=False))

        async def shutdown(request: Request):
            if request.headers.get(TOKEN_HEADER)!=state.token:
                raise HTTPException(403)
            server.should_exit = True
            return {"stopping":True}
        app.post("/internal/shutdown")(shutdown)
        write_daemon_state(state)
        try:
            server.run()
        finally:
            daemon_state_path().unlink(missing_ok=True)


if __name__=="__main__":
    serve()
