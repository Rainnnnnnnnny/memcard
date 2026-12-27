"""OpenAI Codex harness adapter (Stage 1).

CRITICAL LOCKED INVARIANT — Command-Hash Lock:
The hook command strings written to `~/.codex/hooks.json` MUST remain permanently fixed as:
  - SessionStart:     "memcard hook codex session-start"
  - UserPromptSubmit: "memcard hook codex user-prompt-submit"
  - PreCompact:       "memcard hook codex pre-compact"
  - Stop:             "memcard hook codex stop"
NEVER embed version numbers, absolute paths, or changing flags in these strings, otherwise
every MemCard upgrade invalidates Codex's hook command hash and forces users to re-trust `/hooks`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from episodic_ctx.harnesses.base import HarnessAdapter, IncrementalParseResult, InstallResult
from episodic_ctx.models import HarnessKind
from episodic_ctx.harnesses.base import parse_log,hook_config,update_files,load_json

CODEX_HOOK_COMMANDS: dict[str, str] = {
    "SessionStart": "memcard hook codex session-start",
    "UserPromptSubmit": "memcard hook codex user-prompt-submit",
    "PreCompact": "memcard hook codex pre-compact",
    "Stop": "memcard hook codex stop",
}


class CodexAdapter(HarnessAdapter):
    """Incremental Rollout parser, hook protocol adapter, and hooks.json/config.toml installer for Codex.

    Behavior:
    - Implement `parse_incremental_turns`: handle Codex Rollout `.jsonl` (`response_item`,
      `function_call`/`function_call_output`, `event_msg` `user_message`/`agent_message`,
      `compacted`/`context_compacted`, dual-layer prose vs IO token estimates, strict `\n` cursor,
      `strip_memcard_context`).
    - Implement idempotent `install` / `uninstall`:
      1. Merge `CODEX_HOOK_COMMANDS` (immutable strings!) into `~/.codex/hooks.json` (`.memcard.bak`).
      2. Inspect `~/.codex/config.toml` via stdlib `tomllib` and surgically preserve comments/formatting
         while enabling `[features] hooks = true` and adding `[mcp_servers.memcard]`.
    """

    harness: HarnessKind = "codex"

    def __init__(self, *, home_dir: Path | None = None) -> None:
        self.home_dir = (home_dir or Path.home()).resolve()

    @property
    def hooks_path(self) -> Path:
        return self.home_dir / ".codex" / "hooks.json"

    @property
    def config_toml_path(self) -> Path:
        return self.home_dir / ".codex" / "config.toml"

    def detect(self) -> tuple[bool, str]:
        from episodic_ctx.llm.backends.base import resolve_cli_binary
        binary = resolve_cli_binary("codex")
        if binary:
            return True, f"codex binary at {binary}"
        if (self.home_dir / ".codex").exists():
            return True, f"config dir at {self.home_dir / '.codex'}"
        return False, "codex binary and ~/.codex not found"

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

    def install(self, *, dry_run: bool = False, enable_app: bool = False, **options: Any) -> InstallResult:
        return self._change(True,dry_run,enable_app)

    def uninstall(self, *, dry_run: bool = False) -> InstallResult:
        return self._change(False,dry_run)

    def _change(self,install,dry_run,enable_app=False):
        import json
        import re
        import tomllib

        files = {}
        if install or self.hooks_path.exists():
            files[self.hooks_path] = hook_config(self.hooks_path,CODEX_HOOK_COMMANDS,install)
        path = self.config_toml_path
        if install or path.exists():
            text = path.read_text(encoding="utf-8-sig") if path.exists() else ""
            parsed = tomllib.loads(text)
            features = parsed.get("features", {})
            new_flag, legacy_flag = features.get("hooks"), features.get("codex_hooks")
            section = re.search(r"(?m)^[ \t]*\[[ \t]*features[ \t]*\][^\n]*",text)
            if install and features.get("hooks", legacy_flag) is not True:
                if legacy_flag is None and new_flag is None:
                    line = "hooks = true # memcard-added"
                    if section:
                        text = text[:section.end()]+"\n"+line+text[section.end():]
                    else:
                        text += "\n[features] # memcard-added\n"+line+"\n"
                elif legacy_flag is False or new_flag is False:
                    start = section.end() if section else 0
                    name = "hooks" if new_flag is False else "codex_hooks"
                    key = name if section else r"features\." + name
                    text = text[:start]+re.sub(r"(?m)^([ \t]*"+key+r"\s*=\s*)false",r"\1true # memcard-was-false",text[start:],count=1)
            # Only replace a complete MemCard-owned block. Accept a missing
            # terminal newline and TOML formatters' spacing/quote changes.
            marker = re.compile(r"(?ms)^# memcard-begin[ \t]*\n(.*?)^# memcard-end[ \t]*$")
            base_args = ["mcp"]
            app_args = ["mcp", "--app", "--harness", "codex"]
            args = app_args if enable_app else base_args
            block = ('# memcard-begin\n[mcp_servers.memcard]\ncommand = "memcard"\n'
                     f'args = {json.dumps(args)}\nenv_vars = ["MEMCARD_HOME"]\n# memcard-end')
            match = marker.search(text)
            entry = parsed.get("mcp_servers", {}).get("memcard")
            managed = False
            if match and isinstance(entry, dict):
                section_data = tomllib.loads(match[1])
                managed = (section_data == {"mcp_servers": {"memcard": entry}}
                           and entry.get("command") == "memcard"
                           and entry.get("args") in (base_args, app_args)
                           and entry.get("env_vars", ["MEMCARD_HOME"]) == ["MEMCARD_HOME"]
                           and set(entry) <= {"command", "args", "env_vars"})
            if install:
                if entry is None:
                    text += "\n" + block + "\n"
                elif managed:
                    text = text[:match.start()] + block + text[match.end():]
                enabled = tomllib.loads(text).get("features", {})
                if enabled.get("hooks", enabled.get("codex_hooks")) is not True:
                    raise ValueError("Unsupported inline features table")
            else:
                if managed:
                    start, end = match.span()
                    if start and (start == 1 or text[start-2:start] == "\n\n" or not text[end:].strip()):
                        start -= 1
                    if end < len(text):
                        end += 1
                    text = text[:start] + text[end:]
                # A generic "hooks" key can also appear in unrelated TOML tables.
                # Restrict managed markers to the root dotted key or [features].
                in_features = False
                at_root = True
                kept = []
                for line in text.splitlines(keepends=True):
                    if line.lstrip().startswith("["):
                        at_root = False
                        in_features = bool(re.match(r"^\s*\[\s*features\s*\]", line))
                    elif in_features or at_root:
                        key = ("" if in_features else r"features\.") + r"(?:codex_)?hooks"
                        if re.fullmatch(key + r" = true # memcard-added\n?", line):
                            continue
                        line = re.sub(r"^([ \t]*" + key + r"\s*=\s*)true # memcard-was-false",
                                      r"\1false", line)
                    kept.append(line)
                text = "".join(kept)
                if not tomllib.loads(text).get("features"):
                    text = text.replace("\n[features] # memcard-added\n", "")
                tomllib.loads(text)
            files[path] = text
        result = update_files(self.harness, files, install, dry_run)
        if install and not dry_run and result.changed_files:
            from dataclasses import replace
            return replace(result, message="updated (first-time Codex setup: run /hooks in Codex CLI "
                           "or open Settings -> Hooks in Codex Desktop once to trust MemCard hooks)")
        return result
