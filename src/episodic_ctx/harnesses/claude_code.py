"""Claude Code harness adapter (Stage 1).

Locked Decisions:
- Default hook mode: `command` Hook (`memcard hook claude <event>`) for automatic Daemon startup
  and hard process-env `MEMCARD_INTERNAL=1` recursion circuit-breaking.
- Optional `--claude-http-hook` mode for users running an always-on Daemon.
- `PreCompact` hook timeout configured to 60s to match the 45s 4-step anti-irreversible-loss rescue.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from episodic_ctx.harnesses.base import HarnessAdapter, IncrementalParseResult, InstallResult
from episodic_ctx.models import HarnessKind
from episodic_ctx.harnesses.base import parse_log,hook_config,update_files,load_json

CLAUDE_HOOK_COMMANDS: dict[str, str] = {
    "SessionStart": "memcard hook claude session-start",
    "UserPromptSubmit": "memcard hook claude user-prompt-submit",
    "PreCompact": "memcard hook claude pre-compact",
    "Stop": "memcard hook claude stop",
}


class ClaudeCodeAdapter(HarnessAdapter):
    """Incremental JSONL parser, hook protocol adapter, and settings installer for Claude Code.

    Behavior:
    - Implement `parse_incremental_turns`: handle Claude JSONL (`user`/`assistant`, `tool_use`/
      `tool_result`, `isCompactSummary`/`compact_boundary`, dual-layer prose vs IO token estimates,
      strict `\n` complete-line cursor, `strip_memcard_context`).
    - Implement idempotent `install` / `uninstall` on `~/.claude/settings.json` (plus MCP config)
      with `.memcard.bak` backup on first edit, supporting `http_hook: bool = False`.
    """

    harness: HarnessKind = "claude_code"

    def __init__(self, *, home_dir: Path | None = None) -> None:
        self.home_dir = (home_dir or Path.home()).resolve()

    @property
    def settings_path(self) -> Path:
        return self.home_dir / ".claude" / "settings.json"

    def detect(self) -> tuple[bool, str]:
        binary = shutil.which("claude")
        if binary:
            return True, f"claude binary at {binary}"
        if (self.home_dir / ".claude").exists():
            return True, f"config dir at {self.home_dir / '.claude'}"
        return False, "claude binary and ~/.claude not found"

    def parse_incremental_turns(
        self,
        transcript_path: Path,
        *,
        session_id: str,
        start_offset: int = 0,
        start_turn_id: int = 1,
        cjk_factor: float = 0.75,
    ) -> IncrementalParseResult:
        return parse_log(transcript_path,session_id,start_offset,start_turn_id,cjk_factor)

    def format_session_start_stdout(self, inject_text: str) -> str:
        if not inject_text.strip():
            return ""
        return json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": inject_text,
                }
            },
            ensure_ascii=False,
        )

    def install(
        self,
        *,
        dry_run: bool = False,
        enable_app: bool = False,
        http_hook: bool = False,
        daemon_url: str = "http://127.0.0.1:8787",
        **options: Any,
    ) -> InstallResult:
        return self._change(True,dry_run,daemon_url if http_hook else None,options.get("token"),enable_app)

    def uninstall(self, *, dry_run: bool = False) -> InstallResult:
        return self._change(False,dry_run)

    def _change(self,install,dry_run,url=None,token=None,enable_app=False):
        files = {}
        if install or self.settings_path.exists():
            files[self.settings_path] = hook_config(self.settings_path,CLAUDE_HOOK_COMMANDS,install,url,token)
        path = self.home_dir/".claude.json"
        if install or path.exists():
            data = load_json(path)
            servers = data.setdefault("mcpServers",{})
            entry = dict(command="memcard",args=["mcp"])
            app_entry = dict(command="memcard", args=["mcp", "--app", "--harness", "claude_code"])
            managed = servers.get("memcard") in (entry, app_entry)
            if install and ("memcard" not in servers or managed):
                servers["memcard"] = app_entry if enable_app else entry
            elif not install and managed:
                servers.pop("memcard")
            else:
                # An unrelated custom entry is not owned by the installer.
                return update_files(self.harness, files, install, dry_run)
            if not servers:
                data.pop("mcpServers",None)
            files[path] = json.dumps(data,ensure_ascii=False,indent=2)+"\n"
        return update_files(self.harness,files,install,dry_run)
