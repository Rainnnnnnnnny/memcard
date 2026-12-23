"""Local single-process MemCard daemon (Hooks + White-Box UI + optional BYOK Proxy)."""

from episodic_ctx.daemon.lifecycle import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    PORT_SCAN_END,
    DaemonState,
    daemon_state_path,
    read_daemon_state,
    write_daemon_state,
)
from episodic_ctx.daemon.routes_hooks import create_hook_router
from episodic_ctx.daemon.routes_ui import create_ui_router

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "PORT_SCAN_END",
    "DaemonState",
    "daemon_state_path",
    "read_daemon_state",
    "write_daemon_state",
    "create_hook_router",
    "create_ui_router",
]
