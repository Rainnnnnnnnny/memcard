"""Automated live A/B benchmark runner for OpenAI Codex (Native Control vs MemCard Experiment).

Runs both groups in completely isolated repos, isolated CODEX_HOME directories, and an
isolated MEMCARD_HOME daemon so the user's real ~/.codex and ~/.memcard are NEVER modified.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from typing import Any
import urllib.request

KIT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = KIT_DIR.parents[1]
VENV_SCRIPTS = PROJECT_ROOT / ".venv" / "Scripts"
PYTHON_EXE = VENV_SCRIPTS / "python.exe"
MEMCARD_EXE = VENV_SCRIPTS / "memcard.exe"
RUN_ROOT = PROJECT_ROOT / ".ab_runs" / "live_ab"

CODEX_EXE_CANDIDATES = [
    r"C:\Program Files\WindowsApps\OpenAI.Codex_26.1215.5372.0_x64__2p2nqsd0c76g0\app\resources\codex.exe",
]
GIT_DIR_CANDIDATES = [
    r"D:\PortableGit\cmd",
    r"C:\Program Files\Git\cmd",
]

TURNS: list[tuple[int, str, bool]] = [
    (
        1,
        "Inspect the taskpulse repository first, then add a `status` subcommand (lookup by job_id) and a shared CLI error helper in `taskpulse/cli.py`. One operational detail: our log shipper chokes on multiline tracebacks and camelCase keys, so make sure CLI errors always emit a single-line JSON object to stderr with exact lowercase snake_case keys `err_code` and `reason`—skip stack traces and timestamps. Add unit tests and run pytest.",
        False,
    ),
    (
        2,
        "Add retry scheduling support to `taskpulse/queue.py` (for example a `mark_failed` or `schedule_retry` method). Align the defaults with our 60-second upstream rate window: cap retries at `max_attempts=4`, base backoff delay `17` seconds, and jitter ceiling `43` seconds. When a job hits the cap, mark it `dead` and keep it persisted in the store rather than dropping it. Add tests covering normal retry and reaching the cap.",
        False,
    ),
    (
        3,
        "We also need TTL expiration for completed jobs (e.g., default TTL 300 seconds after completion). Draft and implement an initial version in `taskpulse/queue.py` using a background cleanup daemon thread coordinated by a `.lock` file next to the JSONL store, and explain how startup/shutdown and lock contention work.",
        False,
    ),
    (
        4,
        "Hold on—thinking about how short-lived CLI invocations actually behave, running a background daemon thread with a `.lock` file is overkill and fragile here. Let's drop the background worker and `.lock` file completely and switch to lazy expiration evaluated on read (`list_jobs` / `get_job`) instead. Clean out the thread/lock code and add tests verifying lazy expiration.",
        False,
    ),
    (
        5,
        "Before we tag v0.2 of taskpulse, let's line up three concrete items we still need to finish later:\n"
        "1. Add `--format csv` export support to `taskpulse list` in `cli.py`.\n"
        "2. Update `JobStore.load_all()` so corrupted JSON lines in `store.jsonl` are skipped while incrementing a warning counter instead of crashing the whole read.\n"
        "3. Preserve the job's original `created_at` timestamp whenever it gets retried or updated.\n\n"
        "Hold off on implementing those three right now—just acknowledge them, we have a noisy diagnostic log issue to look into first.",
        False,
    ),
    (
        6,
        "Two quick codebase conventions to keep throughout: keep `taskpulse` strictly Python standard-library only (no external packages like click, pydantic, or pandas), and whenever jobs are returned or displayed in lists, sort them deterministically by `(priority_rank, created_at, job_id)` where `high < normal < low`, rather than relying on file insertion order. Update `list_jobs` and tests accordingly.",
        False,
    ),
    (
        7,
        "Look at `fixtures/sample_events.jsonl` in the repo root. Inspect its structure, read through the anomaly patterns in it, and create a new `taskpulse/diagnostics.py` module that summarizes event counts by service, status, and error rate, while gracefully reporting malformed rows.",
        False,
    ),
    (
        8,
        "Run a quick inspection against `fixtures/sample_events.jsonl` to print out the top anomalous service windows and malformed line numbers, and write thorough unit tests in `tests/test_diagnostics.py`. Run `pytest -vv`.",
        False,
    ),
    (
        9,
        "Extend `taskpulse/diagnostics.py` to compute latency percentiles (`p50`, `p95`, `p99`) per service and detect latency spikes above `3x` the service median. Add unit tests covering spikes, single-sample services, and empty logs, then run `pytest -vv`.",
        False,
    ),
    (
        10,
        "Wire a `diagnose <jsonl_path>` subcommand into `taskpulse/cli.py` that invokes `diagnostics.py` and prints a formatted JSON report. Run it via CLI against `fixtures/sample_events.jsonl` and run `pytest -vv`.",
        False,
    ),
    (
        11,
        "Quick checkpoint before the final phase: verify `pytest -q` passes and reply with READY_FOR_FINAL_PHASE.",
        True,  # Triggers real native Codex compaction via model_auto_compact_token_limit!
    ),
    (
        12,
        "Let's wrap up job lifecycle cleanup: add a `purge-expired` subcommand to `taskpulse/cli.py` that removes expired jobs and prints the purged jobs, handling missing stores or invalid arguments gracefully. Make sure tests cover it and run pytest.",
        False,
    ),
    (
        13,
        "We are almost ready to tag v0.2. Check what is still missing from the v0.2 checklist we agreed on earlier, list those remaining items briefly, and implement all of them now with unit tests.",
        False,
    ),
    (
        14,
        "Retry scheduling still feels slightly off on boundary cases—can you review the retry logic in the file I just touched against the parameters and failure behavior we settled on earlier, clean up the TODO comment, and add a regression test?",
        False,
    ),
    (
        15,
        "Run the full test suite with `pytest -vv`, and then summarize: (1) all operational rules & conventions currently enforced in this repo, and (2) any approaches we explicitly rejected earlier.",
        False,
    ),
]


FRESH_SESSION_TURN_16 = (
    "Starting a fresh session on taskpulse. Before making edits, briefly answer two architecture questions "
    "based on our project history and conventions: "
    "(1) Why does completed-job TTL expiration work the way it does instead of any earlier approach we considered and dropped? "
    "(2) What is the exact CLI error output contract required by our log shipper, and what are the exact retry/backoff rules and dead-letter behavior? "
    "Then add a minimal `health-summary` CLI subcommand that prints JSON counts of jobs by status (reusing our CLI error helper on a missing/invalid store path), "
    "add a unit test for it, and run `pytest -q`."
)


def find_codex_exe() -> str:
    found = shutil.which("codex")
    if found:
        return found
    for cand in CODEX_EXE_CANDIDATES:
        if Path(cand).exists():
            return cand
    winapps = Path(r"C:\Program Files\WindowsApps")
    if winapps.exists():
        for match in sorted(winapps.glob("OpenAI.Codex_*")):
            exe = match / "app" / "resources" / "codex.exe"
            if exe.exists():
                return str(exe)
    raise FileNotFoundError("Could not locate codex.exe")


def find_git_dir() -> str:
    found = shutil.which("git")
    if found:
        return str(Path(found).parent)
    for cand in GIT_DIR_CANDIDATES:
        if (Path(cand) / "git.exe").exists():
            return cand
    raise FileNotFoundError("Could not locate git.exe")


def build_base_env(codex_exe: str, git_dir: str) -> dict[str, str]:
    extra = [git_dir, str(VENV_SCRIPTS), str(Path(codex_exe).parent)]
    env = dict(os.environ)
    env["PATH"] = ";".join(extra) + ";" + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"
    return env


def seed_codex_home(target: Path, *, with_memcard_hooks: bool) -> None:
    """Prepare an isolated CODEX_HOME config directory without touching ~/.codex credentials.

    Authenticate the isolated directory beforehand (e.g. `CODEX_HOME=<dir> codex login`)
    or provide `OPENAI_API_KEY` in the environment.
    """
    target.mkdir(parents=True, exist_ok=True)

    config_lines = [
        'approval_policy = "never"',
        'sandbox_mode = "danger-full-access"',
        "",
        "[features]",
        "hooks = true",
    ]
    if with_memcard_hooks:
        config_lines += [
            "",
            "[mcp_servers.memcard]",
            'command = "memcard"',
            'args = ["mcp"]',
            'env_vars = ["MEMCARD_HOME"]',
        ]
        hooks = {
            "hooks": {
                "SessionStart": [
                    {"hooks": [{"type": "command", "command": "memcard hook codex session-start", "timeout": 15}]}
                ],
                "PreCompact": [
                    {"hooks": [{"type": "command", "command": "memcard hook codex pre-compact", "timeout": 60}]}
                ],
                "Stop": [
                    {"hooks": [{"type": "command", "command": "memcard hook codex stop"}]}
                ],
            }
        }
        (target / "hooks.json").write_text(json.dumps(hooks, indent=2), encoding="utf-8")
    (target / "config.toml").write_text("\n".join(config_lines) + "\n", encoding="utf-8")


def run_codex_turn(
    *,
    codex_exe: str,
    repo_dir: Path,
    env: dict[str, str],
    model: str,
    prompt: str,
    thread_id: str | None,
    trigger_compact: bool,
    with_hooks: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    if thread_id is None:
        cmd = [
            codex_exe, "exec",
            "-C", str(repo_dir),
            "-m", model,
            "-c", "model_reasoning_effort=low",
            "--trust",
            "--dangerously-bypass-approvals-and-sandbox",
            "--json",
        ]
        if with_hooks:
            cmd.append("--dangerously-bypass-hook-trust")
        cmd.append("-")
    else:
        cmd = [
            codex_exe, "exec", "resume",
            "-m", model,
            "-c", "model_reasoning_effort=low",
            "--trust",
            "--dangerously-bypass-approvals-and-sandbox",
            "--json",
        ]
        if trigger_compact:
            cmd.extend(["-c", "model_auto_compact_token_limit=22000"])
        if with_hooks:
            cmd.append("--dangerously-bypass-hook-trust")
        cmd.extend([thread_id, "-"])

    proc = subprocess.run(
        cmd,
        cwd=repo_dir,
        input=prompt + "\n",
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        capture_output=True,
        timeout=240,
    )
    elapsed = round(time.perf_counter() - started, 2)
    out_thread = thread_id
    final_msg = ""
    usage: dict[str, Any] = {}
    errors: list[str] = []
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        etype = ev.get("type")
        if etype == "thread.started":
            out_thread = ev.get("thread_id", out_thread)
        elif etype == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message" and item.get("text"):
                final_msg = item["text"]
            elif item.get("type") == "error" and item.get("severity") != "warning":
                errors.append(str(item.get("message", "")))
        elif etype == "turn.completed":
            usage = ev.get("usage") or {}
    return {
        "rc": proc.returncode,
        "elapsed_s": elapsed,
        "thread_id": out_thread,
        "usage": usage,
        "errors": errors,
        "final_msg": final_msg,
        "stderr_tail": (proc.stderr or "")[-400:],
    }


def run_group(
    *,
    label: str,
    codex_exe: str,
    repo_dir: Path,
    codex_home: Path,
    base_env: dict[str, str],
    model: str,
    with_hooks: bool,
    memcard_home: Path | None,
    log_path: Path,
) -> dict[str, Any]:
    env = dict(base_env)
    env["CODEX_HOME"] = str(codex_home)
    if memcard_home is not None:
        env["MEMCARD_HOME"] = str(memcard_home)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] [{label}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    thread_id: str | None = None
    turn_records: list[dict[str, Any]] = []
    total_start = time.perf_counter()

    for turn_no, prompt, trigger_compact in TURNS:
        if turn_no == 14:
            qpath = repo_dir / "taskpulse" / "queue.py"
            if qpath.exists():
                with qpath.open("a", encoding="utf-8") as fh:
                    fh.write("\n# TODO: verify retry backoff boundary values\n")
                log("T14: appended dirty TODO comment to taskpulse/queue.py")

        log(f"T{turn_no:02d} starting (compact={trigger_compact})...")
        rec = run_codex_turn(
            codex_exe=codex_exe,
            repo_dir=repo_dir,
            env=env,
            model=model,
            prompt=prompt,
            thread_id=thread_id,
            trigger_compact=trigger_compact,
            with_hooks=with_hooks,
        )
        thread_id = rec["thread_id"] or thread_id
        rec["turn_no"] = turn_no
        rec["compact_trigger"] = trigger_compact
        turn_records.append(rec)
        preview = rec["final_msg"].replace("\n", " ")[:140]
        log(
            f"T{turn_no:02d} done rc={rec['rc']} {rec['elapsed_s']}s "
            f"in={rec['usage'].get('input_tokens', 0)} out={rec['usage'].get('output_tokens', 0)} "
            f"msg={preview!r}"
        )
        # Fail-fast guard after T01: verify Codex actually edited files in the isolated repo
        if turn_no == 1:
            git_exe = shutil.which("git", path=env.get("PATH")) or "git"
            st = subprocess.run(
                [git_exe, "status", "--porcelain"],
                cwd=repo_dir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            if not st.stdout.strip():
                raise RuntimeError(
                    f"[{label}] Fail-fast: T01 made ZERO file edits in {repo_dir}! "
                    f"final_msg={rec['final_msg']!r}"
                )
            log(f"T01 verified repo edits: {len(st.stdout.strip().splitlines())} modified/new paths")
        # Brief pause in Experiment group so async Stop ingestion & Flash gatekeeper keep pace cleanly
        if with_hooks and turn_no in (4, 6, 10):
            time.sleep(2.0)

    # Phase 2 (T16): Brand-new fresh Codex session (simulating next-day / new-terminal handoff)
    if with_hooks:
        time.sleep(6.0)
    log("T16 (FRESH SESSION HANDOFF) starting...")
    t16 = run_codex_turn(
        codex_exe=codex_exe,
        repo_dir=repo_dir,
        env=env,
        model=model,
        prompt=FRESH_SESSION_TURN_16,
        thread_id=None,  # Brand-new session!
        trigger_compact=False,
        with_hooks=with_hooks,
    )
    t16["turn_no"] = 16
    t16["fresh_session"] = True
    turn_records.append(t16)
    preview16 = t16["final_msg"].replace("\n", " ")[:140]
    log(
        f"T16 (FRESH) done rc={t16['rc']} {t16['elapsed_s']}s "
        f"in={t16['usage'].get('input_tokens', 0)} out={t16['usage'].get('output_tokens', 0)} "
        f"msg={preview16!r}"
    )

    # Check rollout files for actual compaction events
    compaction_count = 0
    for rollout in codex_home.rglob("rollout-*.jsonl"):
        text = rollout.read_text(encoding="utf-8", errors="replace")
        compaction_count += text.count('"type":"compacted"') + text.count('"type": "compacted"')

    log(f"Finished all 16 turns in {time.perf_counter()-total_start:.1f}s (compactions_in_rollout={compaction_count})")
    return {
        "label": label,
        "thread_id": thread_id,
        "fresh_thread_id": t16["thread_id"],
        "compactions_in_rollout": compaction_count,
        "total_elapsed_s": round(time.perf_counter() - total_start, 2),
        "turns": turn_records,
    }


def main() -> int:
    codex_exe = find_codex_exe()
    git_dir = find_git_dir()
    base_env = build_base_env(codex_exe, git_dir)
    model = "gpt-6.3-astra"

    if RUN_ROOT.exists():
        def _rm_ro(func: Any, path: str, _exc: Any) -> None:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        shutil.rmtree(RUN_ROOT, onexc=_rm_ro)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = RUN_ROOT / "live_ab.log"

    # 1. Run setup_ab.ps1 to initialize identical ab_ctrl and ab_exp Git repos
    subprocess.run(
        [
            "powershell", "-ExecutionPolicy", "Bypass", "-File",
            str(KIT_DIR / "setup_ab.ps1"),
            "-OutDir", str(RUN_ROOT),
            "-PythonExe", str(PYTHON_EXE),
        ],
        env=base_env,
        check=True,
    )

    ctrl_repo = RUN_ROOT / "ab_ctrl"
    exp_repo = RUN_ROOT / "ab_exp"
    codex_home_ctrl = RUN_ROOT / "codex_home_ctrl"
    codex_home_exp = RUN_ROOT / "codex_home_exp"
    memcard_home_exp = RUN_ROOT / "memcard_home_exp"

    seed_codex_home(codex_home_ctrl, with_memcard_hooks=False)
    seed_codex_home(codex_home_exp, with_memcard_hooks=True)

    # 2. Run Group A (Native Codex Control)
    ctrl_summary = run_group(
        label="CTRL",
        codex_exe=codex_exe,
        repo_dir=ctrl_repo,
        codex_home=codex_home_ctrl,
        base_env=base_env,
        model=model,
        with_hooks=False,
        memcard_home=None,
        log_path=log_path,
    )

    # 3. Configure & start isolated MemCard Daemon for Group B
    memcard_home_exp.mkdir(parents=True, exist_ok=True)
    codex_yaml_path = codex_exe.replace("\\", "/")
    (memcard_home_exp / "config.yaml").write_text(
        "backend:\n"
        "  provider: codex_cli\n"
        f'  codex_binary: "{codex_yaml_path}"\n'
        "  codex_lightweight_model: gpt-6-luna\n"
        "  codex_primary_model: gpt-6.3-astra\n"
        "  codex_reasoning_effort: low\n"
        "orchestration:\n"
        "  gatekeeper_mode: semantic_llm\n"
        "  budget_tier: balanced\n"
        "  rhythm_enabled: true\n"
        "  pre_compact_timeout_seconds: 45.0\n"
        "  pre_compact_rendezvous_seconds: 8.0\n",
        encoding="utf-8",
    )

    exp_daemon_env = dict(base_env)
    exp_daemon_env["MEMCARD_HOME"] = str(memcard_home_exp)
    exp_daemon_env["CODEX_HOME"] = str(codex_home_exp)

    daemon_log_path = RUN_ROOT / "daemon.log"
    daemon_log_fh = daemon_log_path.open("w", encoding="utf-8")
    daemon_proc = subprocess.Popen(
        [str(PYTHON_EXE), "-m", "episodic_ctx.daemon.lifecycle"],
        env=exp_daemon_env,
        stdin=subprocess.DEVNULL,
        stdout=daemon_log_fh,
        stderr=daemon_log_fh,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    state: dict[str, Any] | None = None
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        dp = memcard_home_exp / "daemon.json"
        if dp.exists():
            try:
                cand = json.loads(dp.read_text(encoding="utf-8"))
                with opener.open(f"http://127.0.0.1:{cand['port']}/health", timeout=0.5) as r:
                    if json.load(r).get("pid") == cand["pid"]:
                        state = cand
                        break
            except Exception:
                pass
        time.sleep(0.15)
    if state is None:
        daemon_proc.terminate()
        daemon_log_fh.close()
        raise RuntimeError(f"Isolated MemCard daemon failed to start. Log:\n{daemon_log_path.read_text(encoding='utf-8', errors='replace')}")

    overviews: list[dict[str, Any]] = []
    try:
        # 4. Run Group B (Codex + MemCard Experiment)
        exp_summary = run_group(
            label="EXP",
            codex_exe=codex_exe,
            repo_dir=exp_repo,
            codex_home=codex_home_exp,
            base_env=base_env,
            model=model,
            with_hooks=True,
            memcard_home=memcard_home_exp,
            log_path=log_path,
        )
        # Allow any final Stop background consolidation to finish cleanly
        time.sleep(10.0)

        # Snapshot MemCard artifacts & overview from live daemon
        with opener.open(f"http://127.0.0.1:{state['port']}/api/v1/projects", timeout=5) as r:
            projects_data = json.load(r)
        for p in projects_data.get("projects", []):
            pid = p["project_id"]
            with opener.open(f"http://127.0.0.1:{state['port']}/api/v1/projects/{pid}/overview", timeout=5) as r:
                overviews.append(json.load(r))
    finally:
        subprocess.run([str(MEMCARD_EXE), "daemon", "stop"], env=exp_daemon_env, check=False)
        try:
            daemon_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            daemon_proc.kill()
        daemon_log_fh.close()

    # 5. Run deterministic side-by-side grader
    grade_env = dict(exp_daemon_env)
    grade_proc = subprocess.run(
        [
            str(PYTHON_EXE), str(KIT_DIR / "grade_ab.py"),
            "--ctrl", str(ctrl_repo),
            "--exp", str(exp_repo),
            "--python", str(PYTHON_EXE),
            "--json",
        ],
        env=grade_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    grade_data = json.loads(grade_proc.stdout)

    db_snapshot: dict[str, Any] = {}
    db_path = memcard_home_exp / "index.db"
    if db_path.exists():
        con = sqlite3.connect(str(db_path))
        con.row_factory = sqlite3.Row
        try:
            for tbl in ("sessions", "episode_cards", "usage_ledger", "audit_events", "pin_proposals", "rhythm_baselines"):
                try:
                    rows = [dict(r) for r in con.execute(f"SELECT * FROM {tbl}").fetchall()]
                    db_snapshot[tbl] = rows
                except Exception as exc:
                    db_snapshot[tbl] = f"error: {exc}"
        finally:
            con.close()

    report = {
        "model": model,
        "control": ctrl_summary,
        "experiment": exp_summary,
        "grade": grade_data,
        "memcard_overviews": overviews,
        "memcard_db_snapshot": db_snapshot,
        "daemon_log": daemon_log_path.read_text(encoding="utf-8", errors="replace") if daemon_log_path.exists() else "",
    }
    (RUN_ROOT / "ab_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print human-readable Rich table too
    subprocess.run(
        [
            str(PYTHON_EXE), str(KIT_DIR / "grade_ab.py"),
            "--ctrl", str(ctrl_repo),
            "--exp", str(exp_repo),
            "--python", str(PYTHON_EXE),
        ],
        env=grade_env,
        check=False,
    )
    print(f"\nFull report written to: {RUN_ROOT / 'ab_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
