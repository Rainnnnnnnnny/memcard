"""MemCard v0.3 main Typer CLI (`memcard install / doctor / audit / ui / init / daemon / mcp / ...`).

Note: `memcard hook ...` is intercepted ahead of this module by `hook_entry.cli_main` so
hook invocations pay zero Typer/Rich/Pydantic import overhead.
"""

from __future__ import annotations

import asyncio
import os
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from episodic_ctx import __version__

app = typer.Typer(
    name="memcard",
    help=f"MemCard v{__version__} — Zero-key, cross-harness anti-amnesia episodic memory engine.",
    no_args_is_help=True,
)
daemon_app = typer.Typer(help="Manage the local MemCard background daemon.")
rhythm_app = typer.Typer(help="Inspect, lock, or reset personal attention rhythm baselines.")
tasks_app = typer.Typer(help="Manage Branch HEAD high-priority open tasks (max 300).")

app.add_typer(daemon_app, name="daemon")
app.add_typer(rhythm_app, name="rhythm")
app.add_typer(tasks_app, name="tasks")
console = Console()


def emit(data):
    typer.echo(json.dumps(data,ensure_ascii=False,indent=2,default=str))


def tool(name,cwd,**kwargs):
    from episodic_ctx.mcp_server.server import call_tool
    emit(asyncio.run(call_tool("memcard_"+name,dict(cwd=cwd,**kwargs))))


def running():
    from episodic_ctx.daemon.lifecycle import ensure_daemon_running
    state = ensure_daemon_running(timeout_seconds=6)
    if not state:
        raise typer.BadParameter("Daemon unavailable")
    return state


def rhythm(action,task_type=None,**body):
    import httpx
    from episodic_ctx.daemon.lifecycle import live_state
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.rhythm.estimator import AdaptiveRhythmEstimator,TASK_PRIORS
    from episodic_ctx.storage.sqlite_repo import SQLiteRepository
    if task_type and task_type not in TASK_PRIORS:
        raise typer.BadParameter("engineering | creative | general")
    state = live_state()
    if state and action!="show":
        with httpx.Client(trust_env=False) as c:
            emit(c.post(state.base_url+f"/api/v1/rhythm/{task_type}/{action}",json=body,
                        headers={"X-MemCard-Token":state.token}).raise_for_status().json())
        return
    repo = SQLiteRepository(get_memcard_home()/"index.db")
    r = AdaptiveRhythmEstimator(repo)
    try:
        if action=="show":
            emit([r.get_baseline(k).model_dump() for k in TASK_PRIORS])
        else:
            emit(getattr(r,action)(task_type,**body).model_dump())
    finally:
        repo.close()


@app.command()
def version() -> None:
    """Print MemCard version."""
    console.print(f"memcard {__version__}")


@app.command()
def install(
    target: str = typer.Option("auto", "--target", help="auto | claude | codex | antigravity"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", help="Antigravity project plugin directory root."),
    memcard_bin: Optional[str] = typer.Option(None, "--memcard-bin", help="Antigravity MemCard executable."),
    lang: str = typer.Option("en", "--lang", help="Antigravity plugin language: bilingual | zh | en."),
    enable_app: bool = typer.Option(False, "--app", help="Optional: enable SEP-1865 MCP App UI (ui://) for Codex/Claude GUI hosts."),
    claude_http_hook: bool = typer.Option(
        False,
        "--claude-http-hook",
        help="Optional: use native HTTP hook for Claude Code instead of default command hook.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview changes without modifying files."),
    uninstall: bool = typer.Option(False, "--uninstall", help="Cleanly remove MemCard hooks & MCP entries."),
) -> None:
    """Install or uninstall MemCard hooks and MCP server for Claude Code, OpenAI Codex and Antigravity."""
    from episodic_ctx.harnesses import AntigravityAdapter,ClaudeCodeAdapter,CodexAdapter
    if target not in ("claude","codex","antigravity","auto"):
        raise typer.BadParameter("auto | claude | codex | antigravity")
    if lang not in ("bilingual", "zh", "en"):
        raise typer.BadParameter("bilingual | zh | en")
    results = []
    for name,adapter in (("claude",ClaudeCodeAdapter()),("codex",CodexAdapter()),
                         ("antigravity",AntigravityAdapter(workspace_dir=workspace))):
        if target!=name and not (target=="auto" and adapter.detect()[0]):
            continue
        options = {"enable_app": enable_app} if name in ("codex", "claude") else {}
        if name=="antigravity":
            options.update(memcard_command=memcard_bin,memcard_home=os.getenv("MEMCARD_HOME"),lang=lang)
        if claude_http_hook and name=="claude" and not uninstall:
            options["http_hook"] = True
            if not dry_run:
                state = running()
                options.update(daemon_url=state.base_url,token=state.token)
        result = (adapter.uninstall(dry_run=dry_run) if uninstall else
                  adapter.install(dry_run=dry_run,**options))
        results.append(asdict(result))
    emit(results)


@app.command()
def doctor(
    cwd: Optional[Path] = typer.Option(None, "--cwd"),
    as_json: bool = typer.Option(False, "--json", help="Legacy six checks."),
    report_json: bool = typer.Option(False, "--report-json"),
    fix: bool = typer.Option(False, "--fix"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    bundle: bool = typer.Option(False, "--bundle"),
    output: Optional[Path] = typer.Option(None, "-o", "--output"),
    lang: str = typer.Option("en", "--lang", help="auto | zh | en"),
) -> None:
    """Check local health, preview safe fixes or export a redacted report."""
    import locale
    from rich.table import Table
    from rich.text import Text
    from episodic_ctx.diagnostics.self_check import build_redacted_bundle, run_diagnostics
    from episodic_ctx.diagnostics.repair import apply_repairs

    if lang not in ("auto", "zh", "en"):
        raise typer.BadParameter("auto | zh | en")
    if sum((as_json, report_json, bundle)) > 1 or (output and not bundle) or (bundle and (fix or dry_run)):
        raise typer.BadParameter("Use one output format. Export bundles separately from repairs.")
    if lang == "auto":
        lang = "zh" if (locale.getlocale()[0] or "").lower().startswith(("zh", "chinese")) else "en"
    zh = lang == "zh"
    cwd = cwd or Path.cwd()
    result = None
    if fix or dry_run:
        result = apply_repairs(cwd=cwd, allow_cli_actions=True, dry_run=dry_run)
        data = result["report"]
    else:
        report = run_diagnostics(cwd=cwd)
        if bundle:
            payload = build_redacted_bundle(report, project_root=cwd)
            if output:
                try:
                    with output.open("x", encoding="utf8") as stream:
                        json.dump(payload, stream, ensure_ascii=False, indent=2)
                except FileExistsError:
                    raise typer.BadParameter(f"Output file already exists: {output}") from None
                except OSError as exc:
                    raise typer.BadParameter(f"Cannot write output file: {exc}") from None
            else:
                emit(payload)
            return
        data = asdict(report)
    if as_json:
        emit(dict(version=__version__, checks=data["legacy_checks"]))
        return
    if report_json:
        if result:
            data["repairs"] = {key: value for key, value in result.items() if key != "report"}
        emit(data)
        return
    if result:
        if dry_run:
            typer.echo("仅预演，未做修改。" if zh else "Dry run. No changes made.")
            for plan in result["planned"]:
                typer.echo(f'{plan["action"]}  {plan["command"]}')
        else:
            typer.echo(f'{result["before_overall"].upper()} -> {result["after_overall"].upper()}')
            for action in result["applied"]:
                typer.echo(("已修复 " if zh else "Applied ") + action)
            for item in result["skipped"]:
                typer.echo(("跳过 " if zh else "Skipped ") + item["action"] + " " + item["reason"])
    table = Table("状态" if zh else "Status", "项目" if zh else "Check",
                  "说明" if zh else "Details", "建议" if zh else "Next step", expand=True)
    colors = dict(ok="green", info="cyan", warn="yellow", fail="red")
    groups = dict(daemon="服务", executables="命令行", hosts="宿主", config_backend="配置与算力",
                  safety="安全", ledger="账本")
    for category, label in groups.items():
        for item in data["items"]:
            if item["category"] != category:
                continue
            severity = item["severity"]
            title = (label if zh else category.replace("_", " ").title()) + "\n" + item["title_" + lang]
            advice = "\n".join(filter(None, [item["remediation_" + lang], item["command"]]))
            table.add_row(Text(severity.upper(), style=colors[severity]), Text(title),
                          Text(item["detail_" + lang]), Text(advice))
        table.add_section()
    console.print(table)
    typer.echo(("总体 " if zh else "Overall ") + data["overall"].upper())
    if data["fixable_actions"]:
        typer.echo(("执行 " if zh else "Run: ") + "memcard doctor --fix")


@app.command()
def init(
    local: bool = typer.Option(False, "--local", help="Store team-shared canon & cards in repo `.memcard/`."),
    cwd: Optional[Path] = typer.Option(None, "--cwd", help="Project root directory."),
) -> None:
    """Initialize MemCard project scope (default `~/.memcard/projects/...` or `--local`)."""
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.storage.sqlite_repo import SQLiteRepository
    from episodic_ctx.storage.scope import ScopeManager
    repo = SQLiteRepository(get_memcard_home()/"index.db")
    emit(asdict(ScopeManager(repo).init_project(cwd or Path.cwd(),local=local)))
    repo.close()


@app.command()
def ui(
    no_open: bool = typer.Option(False, "--no-open", help="Print `/ui` URL without launching a browser."),
) -> None:
    """Ensure local daemon is running and open the white-box `/ui` panel."""
    import webbrowser
    url = running().base_url+"/ui"
    typer.echo(url)
    if not no_open:
        webbrowser.open(url)


@app.command()
def mcp(enable_app: bool = typer.Option(False, "--app"),
        harness: str = typer.Option("antigravity", "--harness")) -> None:
    """Start the MemCard stdio MCP Server (used by Claude Code, Codex, and Antigravity)."""
    from episodic_ctx.mcp_server.server import create_mcp_server
    if harness not in ("antigravity", "codex", "claude_code"):
        raise typer.BadParameter("antigravity | codex | claude_code")
    create_mcp_server(enable_mcp_app=enable_app, default_harness=harness).run(transport="stdio")


@app.command()
def audit(
    target: Path = typer.Argument(..., exists=True, help="Transcript .jsonl / .md file or log directory."),
    fmt: str = typer.Option("rich", "--format", help="rich | json | html"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Optional output file path."),
    limit_turns: Optional[int] = typer.Option(None, "--limit-turns", min=1),
) -> None:
    """Zero-API offline amnesia audit (dual-cliff 120k + 20k detection, tool noise, rule evaporation)."""
    from episodic_ctx.audit import (parse_audit_transcript,AmnesiaAuditor,render_audit_json,
                                     render_audit_html,render_audit_rich)
    report = AmnesiaAuditor().analyze(parse_audit_transcript(target,limit_turns=limit_turns))
    if fmt=="rich":
        if not output:
            render_audit_rich(report)
            return
        from contextlib import redirect_stdout
        from io import StringIO
        with redirect_stdout(StringIO()) as stream:
            render_audit_rich(report)
        text = stream.getvalue()
    elif fmt=="json":
        text = render_audit_json(report)
    elif fmt=="html":
        text = render_audit_html(report)
    else:
        raise typer.BadParameter("rich | json | html")
    if output:
        if output.resolve()==Path(report.source_path).resolve():
            raise typer.BadParameter("Output must differ from source")
        output.write_text(text,encoding="utf8")
    else:
        typer.echo(text)


@app.command()
def status(cwd: Optional[Path] = typer.Option(None, "--cwd")) -> None:
    """Show project/branch memory status, cross-harness handoff state, rhythm, and quota ledger."""
    tool("status",cwd)


@app.command()
def cards(cwd: Optional[Path] = typer.Option(None, "--cwd"), limit: int = typer.Option(20, "--limit")) -> None:
    """List frozen 4-slot episode cards for the current project."""
    tool("list_cards",cwd,limit=limit)


@app.command()
def pin(
    add: Optional[str] = typer.Option(None, "--add"),
    remove: Optional[int] = typer.Option(None, "--remove"),
    cwd: Optional[Path] = typer.Option(None, "--cwd"),
) -> None:
    """Show, append, or remove Project Scope `pinned_canon.md` rules."""
    tool("pin",cwd,action="add" if add else "remove" if remove else "show",rule=add,index=remove)


@app.command()
def fold(
    topic: Optional[str] = typer.Option(None, "--topic", "-t"),
    cwd: Optional[Path] = typer.Option(None, "--cwd"),
) -> None:
    """Manually consolidate the active turns for the current project session."""
    tool("fold",cwd,topic_hint=topic)


@app.command()
def unfold(
    episode_id: str = typer.Argument(..., help="Episode ID (ep_XXX) or blob ID (blob_XXXX)."),
    cwd: Optional[Path] = typer.Option(None, "--cwd"),
) -> None:
    """Inspect 100% lossless archived raw transcript for an episode or tool blob."""
    tool("unfold",cwd,episode_id=episode_id)


@app.command()
def refold(
    episode_id: str = typer.Argument(..., help="Episode ID to rebuild from lossless archive."),
    hint: Optional[str] = typer.Option(None, "--hint"),
    cwd: Optional[Path] = typer.Option(None, "--cwd"),
) -> None:
    """Rebuild an episode card from its raw lossless archive via primary model."""
    tool("refold",cwd,episode_id=episode_id,hint=hint)


@daemon_app.command("start")
def daemon_start(
    port: Optional[int] = typer.Option(None, "--port", help="Preferred port (default 8787)."),
    foreground: bool = typer.Option(False, "--foreground", help="Run in foreground instead of background."),
) -> None:
    """Start the local MemCard daemon."""
    from episodic_ctx.daemon.lifecycle import serve
    if port:
        os.environ["MEMCARD_PORT"] = str(port)
    if foreground:
        serve()
    else:
        typer.echo(running().base_url)


@daemon_app.command("stop")
def daemon_stop() -> None:
    """Stop the running local MemCard daemon."""
    from episodic_ctx.daemon.lifecycle import live_state
    import httpx
    state = live_state()
    if state:
        with httpx.Client(trust_env=False) as c:
            c.post(state.base_url+"/internal/shutdown",headers={"X-MemCard-Token":state.token}).raise_for_status()
        for _ in range(50):
            if not live_state():
                break
            time.sleep(.1)
    typer.echo("offline")


@daemon_app.command("status")
def daemon_status() -> None:
    """Inspect running MemCard daemon status and bound port."""
    from episodic_ctx.daemon.lifecycle import live_state
    state = live_state()
    typer.echo(state.base_url if state else "offline")


@rhythm_app.command("show")
def rhythm_show() -> None:
    """Display personal attention rhythm baselines per task type."""
    rhythm("show")


@rhythm_app.command("lock")
def rhythm_lock(
    task_type: str = typer.Argument(..., help="engineering | creative | general"),
    turns: float = typer.Option(..., "--turns"),
    tokens: float = typer.Option(..., "--tokens"),
) -> None:
    """Manually lock `(T_hat, K_hat)` for a task type."""
    rhythm("lock",task_type,t_hat=turns,k_hat=tokens)


@rhythm_app.command("reset")
def rhythm_reset(task_type: str = typer.Argument(..., help="engineering | creative | general")) -> None:
    """Clear observations and unlock baseline for a task type."""
    rhythm("reset",task_type)


@tasks_app.command("list")
def tasks_list(cwd: Optional[Path] = typer.Option(None, "--cwd")) -> None:
    """List Branch HEAD open tasks (max 300)."""
    tool("tasks",cwd,action="list")


@tasks_app.command("add")
def tasks_add(
    text: str = typer.Argument(...),
    priority: str = typer.Option("P1", "--priority"),
    cwd: Optional[Path] = typer.Option(None, "--cwd"),
) -> None:
    """Add an open task to Branch HEAD."""
    tool("tasks",cwd,action="add",text=text,priority=priority)


@tasks_app.command("done")
def tasks_done(task_id: str = typer.Argument(...), cwd: Optional[Path] = typer.Option(None, "--cwd")) -> None:
    """Mark a Branch HEAD task completed."""
    tool("tasks",cwd,action="done",task_id=task_id)


@daemon_app.command("restart")
def restart():
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.diagnostics.repair import start_verified
    home = get_memcard_home()
    try:
        state = start_verified(home, restart=(home / "daemon.json").exists(), force=True)
    except (OSError, RuntimeError) as exc:
        raise typer.BadParameter("Restart unverified. Run memcard doctor.") from exc
    typer.echo(state.base_url)


@rhythm_app.command("unlock")
def unlock(task_type:str):
    rhythm("unlock",task_type)


@tasks_app.command("remove")
def remove_task(task_id:str,cwd:Optional[Path]=typer.Option(None,"--cwd")):
    tool("tasks",cwd,action="remove",task_id=task_id)


@app.command()
def bootstrap(
    cwd: Optional[Path] = typer.Option(None, "--cwd"),
    apply: bool = typer.Option(False, "--apply"),
    import_active: bool = typer.Option(True, "--import-active/--no-import-active"),
    fold: bool = typer.Option(False, "--fold"),
    max_sessions: int = typer.Option(3, "--max-sessions", min=1, max=10),
    transcript: Optional[list[Path]] = typer.Option(None, "--transcript", exists=True, dir_okay=False),
    json_output: bool = typer.Option(False, "--json"),
):
    """Preview project history offline. Only --apply writes. Only --apply --fold may use a model."""
    import sqlite3
    from contextlib import closing
    from episodic_ctx.config import get_memcard_home
    from episodic_ctx.storage.sqlite_repo import SQLiteRepository, bootstrap_inventory
    from episodic_ctx.storage.scope import ScopeManager
    from episodic_ctx.onboarding.bootstrap import discover_project_transcripts, apply_bootstrap

    db = get_memcard_home()/"index.db"

    class Preview:
        def bootstrap_inventory(self, project_id):
            if not db.is_file():
                return []
            with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True)) as conn:
                return bootstrap_inventory(conn, project_id)

    async def run():
        engine = None
        if apply and fold:
            from episodic_ctx.daemon.lifecycle import companion_config
            from episodic_ctx.engine import EpisodicEngine
            engine = EpisodicEngine(companion_config())
        repo = engine.repo if engine else SQLiteRepository(db) if apply else Preview()
        try:
            manager = ScopeManager(repo)
            scope = manager.resolve_scope(cwd or Path.cwd())
            items = discover_project_transcripts(repo, scope, extra_paths=transcript, max_files=max_sessions)
            data = dict(items=[asdict(x) for x in items], preview=not apply,
                        note="Preview, calibration and active import use zero LLM calls.")
            if apply and items:
                manager.register(scope)
                data.update(await apply_bootstrap(engine, manager, scope, items,
                            import_latest_active=import_active, fold_cards=fold))
            return data
        finally:
            if engine:
                await engine.aclose()
            elif apply:
                repo.close()

    data = asyncio.run(run())
    if json_output:
        emit(data)
    else:
        typer.echo(data.pop("note"))
        for row in data.pop("items"):
            typer.echo("{source_harness} {preview_title} ({turn_count} turns, {prose_tokens} tokens) {transcript_path}".format(**row))
        if apply:
            emit(data)
