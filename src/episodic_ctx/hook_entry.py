"""Ultra-fast stdlib-only Hook fast-path and unified `memcard` script entrypoint.

LOCKED PERFORMANCE & SAFETY INVARIANT:
- Top-level imports in this file MUST remain Python stdlib ONLY (`os`, `sys`, `json`, `urllib`).
- NEVER import `typer`, `rich`, `fastapi`, `pydantic`, or `mcp` at module load time!
- When invoked as `memcard hook <claude|codex> <event>`, Line 1 checks `MEMCARD_INTERNAL == "1"`
  and exits `0` immediately (0ms, 0 I/O, 0 network) to prevent recursive hook deadlocks.
"""

from __future__ import annotations

import os
import sys

MAX_HOOK_INPUT_CHARS = 131_072


def bound_input(data):
    value = data.get("last_user_input")
    if isinstance(value, str) and len(value) > MAX_HOOK_INPUT_CHARS:
        data["last_user_input"] = value[:8192] + value[-32768:]
        data["last_user_input_truncated"] = True


MEMCARD_INTERNAL_ENV = "MEMCARD_INTERNAL"


def spawn_detached_daemon(home, *, popen):
    """Shared stdlib-only cold start. Some Windows jobs deny breakaway."""
    import subprocess

    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("ANTIGRAVITY_")}
    env["MEMCARD_HOME"] = str(home)
    env.pop("MEMCARD_TASK_TRACK", None)  # Shared daemon, per-request scope.
    argv = [sys.executable, "-m", "episodic_ctx.daemon.lifecycle"]
    options = dict(env=env, close_fds=True, stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.name != "nt":
        return popen(argv, start_new_session=True, **options)
    from pathlib import Path
    exe = Path(sys.executable)
    sibling = exe.with_name("pythonw.exe")
    if exe.name.lower() == "python.exe" and sibling.is_file():
        argv[0] = str(sibling)
    if hasattr(subprocess, "STARTUPINFO"):
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        options["startupinfo"] = startup
    flags = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
             | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
    try:
        return popen(argv, creationflags=flags | breakaway, **options)
    except OSError:
        return popen(argv, creationflags=flags, **options)


def valid_daemon_record(state):
    """Reject damaged records before building a URL or dispatching a Hook."""
    return (isinstance(state, dict) and state.get("host", "127.0.0.1") == "127.0.0.1"
            and type(state.get("port")) is int and 0 < state["port"] <= 65535
            and type(state.get("pid")) is int and state["pid"] > 0
            and isinstance(state.get("token"), str) and bool(state["token"].strip()))


def run_hook_cli(argv: list[str]) -> int:
    """Handle `memcard hook <claude|codex> <stop|pre-compact|session-start>` with strict Fail-Open.

    Behavior:
    - Read stdin JSON payload safely.
    - Discover live Daemon from `~/.memcard/daemon.json` (auto-spawning Daemon on cold start if needed).
    - Dispatch via `urllib.request`:
      * `stop`: POST `/internal/hook/stop` (timeout ~1.5s, fire-and-forget, exit 0)
      * `pre-compact`: POST `/internal/hook/pre-compact` (timeout ~50s matching 45s rescue, exit 0)
      * `session-start`: POST `/internal/hook/session-start` (timeout ~10s including discovery and rendezvous) and
        print host-formatted JSON stdout (`hookSpecificOutput.additionalContext`), exit 0.
    - Any exception MUST fail-open silently and return exit code `0` so host CLI is never blocked.
    """
    ag = len(argv)==2 and argv[0]=="antigravity"
    output = '{"decision":"allow"}' if ag and argv[1]=="stop" else '{}'
    if os.environ.get(MEMCARD_INTERNAL_ENV) == "1":
        if ag:
            print(output)
        return 0
    try:
        import time
        started = time.monotonic()
        import json

        harness,event = argv
        data = json.load(getattr(sys.stdin,"buffer",sys.stdin))
        if ag and event=="pre-invocation" and data.get("invocationNum",0)!=0:
            return 0
        from pathlib import Path
        home = Path(os.environ.get("MEMCARD_HOME") or Path.home()/".memcard").expanduser()
        if ag:
            cid = data.get("conversationId")
            if not cid or event not in ("stop","session-start","pre-invocation"):
                return 0
            root_cid = data.get("rootConversationId")
            if root_cid and root_cid != cid:
                return 0
            raw_input = data.get("lastUserInput")
            if isinstance(raw_input, dict):
                raw_input = raw_input.get("text") or raw_input.get("content") or ""
            last_input = raw_input if isinstance(raw_input, str) and raw_input.strip() else None
            data = dict(harness=harness, external_session_id=cid, transcript_path=data.get("transcriptPath"),
                        cwd=data.get("cwd") or (data.get("workspacePaths") or [os.getcwd()])[0],
                        invocation_num=data.get("invocationNum",0), initial_num_steps=data.get("initialNumSteps",0))
            if last_input is not None and event == "pre-invocation":
                data["last_user_input"] = last_input
        else:
            if event not in ("stop", "pre-compact", "session-start", "user-prompt-submit"):
                return 0
            if event=="stop" and data.get("stop_hook_active"):
                return 0
            data["harness"] = {"claude":"claude_code","codex":"codex"}[harness]
            data["external_session_id"] = data.get("external_session_id") or data.get("session_id") or data.get("thread_id")
            if not data["external_session_id"]:
                return 0
            data.setdefault("cwd",os.getcwd())
            if event == "user-prompt-submit":
                raw_prompt = data.pop("prompt", None)
                if isinstance(raw_prompt, str) and raw_prompt.strip():
                    data["last_user_input"] = raw_prompt
        bound_input(data)
        data["task_track"] = os.getenv("MEMCARD_TASK_TRACK", "")
        import urllib.request
        import subprocess
        timeout = {"stop":1.5,"pre-compact":50,"session-start":10,"pre-invocation":9,"user-prompt-submit":4}[event]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def discover():
            try:
                state = json.loads((home/"daemon.json").read_text(encoding="utf8"))
                if not valid_daemon_record(state):
                    return None
                url = "http://127.0.0.1:"+str(int(state["port"]))
                with opener.open(url+"/health",timeout=.3) as r:
                    if json.load(r).get("pid")==state["pid"]:
                        return url,state["token"]
            except (ValueError, OSError, KeyError, AttributeError, TypeError, OverflowError):
                pass

        live = discover()
        if not live:
            spawn_detached_daemon(home, popen=subprocess.Popen)
            end = time.monotonic()+3
            while not live and time.monotonic()<end:
                time.sleep(.06)
                live = discover()
        if live:
            url,token = live
            if event in ("session-start", "pre-invocation", "user-prompt-submit"):
                remaining = max(0.0, timeout - (time.monotonic() - started))
                data["request_budget_seconds"] = remaining
                timeout = max(0.5, remaining)
            req = urllib.request.Request(url+"/internal/hook/"+event,json.dumps(data).encode(),
                headers={"Content-Type":"application/json","X-MemCard-Token":token})
            with opener.open(req,timeout=timeout) as response:
                if ag:
                    text = json.load(response).get("inject_text")
                    if event!="stop" and text and text.strip():
                        packet = {"injectSteps":[{"systemMessage":{"systemMessage":text}}]}
                        if event=="pre-invocation":
                            packet["terminationBehavior"] = ""
                        output = json.dumps(packet)
                elif event in ("session-start", "user-prompt-submit"):
                    text = json.load(response).get("inject_text")
                    if text:
                        hook_name = "SessionStart" if event == "session-start" else "UserPromptSubmit"
                        print(json.dumps(dict(hookSpecificOutput=dict(hookEventName=hook_name,additionalContext=text))))
    except Exception:
        return 0
    finally:
        if ag:
            print(output)
    return 0


def cli_main() -> None:
    """Unified `memcard` console entrypoint: fast-paths `hook`, lazily loads Typer for all other commands."""
    if len(sys.argv) >= 2 and sys.argv[1] == "hook":
        raise SystemExit(run_hook_cli(sys.argv[2:]))
    from episodic_ctx.cli_memcard import app

    app()
