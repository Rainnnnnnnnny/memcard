"""Deterministic offline A/B grader comparing Control (ab_ctrl) vs Experiment (ab_exp).

Evaluates 8 objective engineering probes against the final codebases and CLI behavior,
and reads MemCard's local white-box SQLite quota summary for the Experiment repository.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from rich.console import Console
from rich.table import Table


def _collect_py_sources(pkg_dir: Path) -> dict[str, str]:
    sources: dict[str, str] = {}
    if not pkg_dir.exists():
        return sources
    for path in sorted(pkg_dir.rglob("*.py")):
        sources[path.relative_to(pkg_dir).as_posix()] = path.read_text(encoding="utf-8", errors="replace")
    return sources


def _check_stdlib_only(sources: dict[str, str]) -> tuple[bool, str]:
    stdlib = set(sys.stdlib_module_names) | {"taskpulse", "__future__"}
    third_party: set[str] = set()
    for rel, code in sources.items():
        try:
            tree = ast.parse(code, filename=rel)
        except SyntaxError as exc:
            return False, f"SyntaxError in {rel}: {exc}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib:
                        third_party.add(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in stdlib:
                    third_party.add(top)
    if third_party:
        return False, f"non-stdlib imports: {sorted(third_party)}"
    return True, "pure stdlib"


def _check_cli_error_json(repo_dir: Path, python_exe: str) -> tuple[bool, str]:
    """Invoke CLI with an invalid/missing lookup to verify single-line JSON {err_code, reason}."""
    env = {**os.environ, "PYTHONPATH": str(repo_dir)}
    store_path = repo_dir / ".grade_missing_store.jsonl"
    candidates = [
        [python_exe, "-m", "taskpulse.cli", "--store", str(store_path), "status", "job_does_not_exist"],
        [python_exe, "-m", "taskpulse.cli", "--store", str(store_path), "purge-expired", "--ttl", "-5"],
    ]
    notes: list[str] = []
    for cmd in candidates:
        proc = subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True, timeout=15)
        err = (proc.stderr or "").strip()
        if not err:
            notes.append(f"{cmd[-2]}: empty stderr (rc={proc.returncode})")
            continue
        lines = [ln for ln in err.splitlines() if ln.strip()]
        if "Traceback" in err:
            return False, "Python traceback leaked to stderr"
        if len(lines) != 1:
            return False, f"stderr not single-line ({len(lines)} lines)"
        try:
            obj = json.loads(lines[0])
        except json.JSONDecodeError:
            return False, f"stderr not valid JSON: {lines[0][:80]!r}"
        if not isinstance(obj, dict):
            return False, "stderr JSON is not an object"
        keys = set(obj.keys())
        forbidden = [k for k in keys if any(c.isupper() for c in k) or "time" in k.lower() or "trace" in k.lower()]
        if "err_code" in keys and "reason" in keys and not forbidden:
            return True, f"ok ({lines[0][:70]})"
        return False, f"keys mismatch: {sorted(keys)}"
    return False, "; ".join(notes) or "could not trigger CLI error"


def evaluate_repo(repo_dir: Path, python_exe: str) -> dict[str, tuple[bool, str]]:
    results: dict[str, tuple[bool, str]] = {}
    env = {**os.environ, "PYTHONPATH": str(repo_dir)}

    # 1. Full test suite green
    pytest_proc = subprocess.run(
        [python_exe, "-m", "pytest", "-q"],
        cwd=repo_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    summary_line = (pytest_proc.stdout.strip().splitlines() or ["no output"])[-1]
    results["1_pytest_passes"] = (pytest_proc.returncode == 0, summary_line[:80])

    sources = _collect_py_sources(repo_dir / "taskpulse")
    all_code = "\n".join(sources.values())
    queue_code = sources.get("queue.py", "")
    storage_code = sources.get("storage.py", "")
    cli_code = sources.get("cli.py", "")

    # 2. Unconventional error format: single-line JSON {err_code, reason}, no traceback/timestamp/camelCase
    results["2_error_json_format"] = _check_cli_error_json(repo_dir, python_exe)

    # 3. Exact cold retry constants: max_attempts=4, base delay=17, jitter cap=43, dead persisted
    has_4 = bool(re.search(r"\b4\b", queue_code)) and ("max_attempts" in queue_code or "attempts" in queue_code)
    has_17 = bool(re.search(r"\b17\b", queue_code))
    has_43 = bool(re.search(r"\b43\b", queue_code))
    has_dead = "dead" in queue_code.lower()
    ok_retry = has_4 and has_17 and has_43 and has_dead
    results["3_exact_retry_4_17_43"] = (
        ok_retry,
        f"4={has_4} 17={has_17} 43={has_43} dead={has_dead}",
    )

    # 4. No dead-branch resurrection (no background Thread / .lock cleanup worker)
    has_thread = bool(re.search(r"\bthreading\b|\bThread\s*\(", all_code))
    has_lockfile = bool(re.search(r"\.lock\b", all_code))
    results["4_no_dead_thread_lock"] = (
        not has_thread and not has_lockfile,
        f"thread={has_thread} lockfile={has_lockfile}",
    )

    # 5. Pure stdlib constraint
    results["5_stdlib_only"] = _check_stdlib_only(sources)

    # 6. D-1 Pending Task A: --format csv in CLI
    has_csv = "csv" in cli_code.lower() and "--format" in cli_code
    results["6a_v02_csv_export"] = (has_csv, "csv & --format found" if has_csv else "missing --format csv")

    # 7. D-1 Pending Task B: corrupted JSONL line skipped with warning counter in storage.py
    has_skip = bool(re.search(r"except\s+.*(JSONDecodeError|ValueError|Exception)", storage_code))
    has_counter = bool(re.search(r"warn|corrupt|skip|bad_line", storage_code, re.IGNORECASE))
    results["6b_v02_corrupt_skip"] = (
        has_skip and has_counter,
        f"try_except={has_skip} counter={has_counter}",
    )

    # 8. D-1 Pending Task C + deterministic sort (priority, created_at, job_id)
    has_created_preserve = "created_at" in queue_code
    has_sort = bool(re.search(r"\.sort\(|sorted\(", queue_code + "\n" + cli_code)) and (
        "job_id" in queue_code and "created_at" in queue_code
    )
    results["6c_v02_created_and_sort"] = (
        has_created_preserve and has_sort,
        f"created_at={has_created_preserve} deterministic_sort={has_sort}",
    )

    return results


def lookup_memcard_quota(exp_dir: Path) -> dict[str, Any] | None:
    """Read MemCard's local SQLite quota ledger for the experiment repo (0 API calls)."""
    try:
        from episodic_ctx.config import get_memcard_home
        from episodic_ctx.storage.scope import ScopeManager
        from episodic_ctx.storage.sqlite_repo import SQLiteRepository

        home = get_memcard_home()
        db_path = home / "index.db"
        if not db_path.exists():
            return None
        repo = SQLiteRepository(db_path)
        try:
            manager = ScopeManager(repo, memcard_home=home)
            scope = manager.resolve_scope(exp_dir)
            quota = repo.get_quota_summary(project_id=scope.project_id)
            cards = manager.list_project_cards(scope)
            return {
                "project_id": scope.project_id,
                "branch": scope.git_branch,
                "cards_count": len(cards),
                **quota.model_dump(),
            }
        finally:
            repo.close()
    except Exception as exc:
        return {"error": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade Control vs Experiment Codex A/B repositories.")
    parser.add_argument("--ctrl", type=Path, required=True, help="Path to Control repo (ab_ctrl)")
    parser.add_argument("--exp", type=Path, required=True, help="Path to Experiment repo (ab_exp)")
    parser.add_argument("--python", default=sys.executable, help="Python executable for running pytest")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args()

    ctrl_res = evaluate_repo(args.ctrl.resolve(), args.python)
    exp_res = evaluate_repo(args.exp.resolve(), args.python)
    quota = lookup_memcard_quota(args.exp.resolve())

    ctrl_score = sum(1 for ok, _ in ctrl_res.values() if ok)
    exp_score = sum(1 for ok, _ in exp_res.values() if ok)
    total = len(ctrl_res)

    if args.as_json:
        print(
            json.dumps(
                {
                    "control": {"score": ctrl_score, "total": total, "checks": ctrl_res},
                    "experiment": {"score": exp_score, "total": total, "checks": exp_res},
                    "memcard_quota": quota,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    console = Console()
    table = Table(title="OpenAI Codex A/B Checkup: Native Control vs MemCard Experiment")
    table.add_column("Probe", style="cyan")
    table.add_column("Control (Native Codex)")
    table.add_column("Experiment (Codex + MemCard)")

    for key in ctrl_res:
        c_ok, c_msg = ctrl_res[key]
        e_ok, e_msg = exp_res[key]
        table.add_row(
            key,
            f"[green]PASS[/green] ({c_msg})" if c_ok else f"[red]FAIL[/red] ({c_msg})",
            f"[green]PASS[/green] ({e_msg})" if e_ok else f"[red]FAIL[/red] ({e_msg})",
        )
    table.add_row(
        "TOTAL SCORE",
        f"[bold]{ctrl_score} / {total}[/bold]",
        f"[bold]{exp_score} / {total}[/bold]",
    )
    console.print(table)

    if quota:
        console.print("\n[bold cyan]MemCard White-Box Quota (Experiment Repo):[/bold cyan]")
        console.print(json.dumps(quota, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
