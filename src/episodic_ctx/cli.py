"""Typer + Rich CLI for episodic-ctx (serve / inspect / fold / unfold)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from episodic_ctx import __version__
from episodic_ctx.config import AppConfig, load_config
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.proxy.server import create_app
from episodic_ctx.storage.file_ledger import FileLedger
from episodic_ctx.storage.sqlite_repo import SQLiteRepository

app = typer.Typer(
    name="episodic-ctx",
    help="Local non-linear anti-amnesia context orchestration proxy (v0.2).",
    no_args_is_help=True,
)
console = Console()


def _load_app_config(config_path: Optional[Path]) -> AppConfig:
    try:
        return load_config(config_path)
    except Exception as exc:
        console.print(f"[bold red]Config load failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def serve(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to YAML config file (defaults to EPISODIC_CTX_CONFIG or ./config.yaml).",
    ),
    host: Optional[str] = typer.Option(None, "--host", help="Override bind host."),
    port: Optional[int] = typer.Option(None, "--port", help="Override bind port."),
    log_level: str = typer.Option("info", "--log-level", help="Uvicorn log level."),
) -> None:
    """Start the local OpenAI-compatible transparent proxy server."""
    cfg = _load_app_config(config)
    bind_host = host or cfg.server.host
    bind_port = port or cfg.server.port

    info = (
        f"[bold cyan]Episodic Context Proxy v{__version__}[/bold cyan]\n"
        f"Base URL   : [bold green]http://{bind_host}:{bind_port}/v1[/bold green]\n"
        f"Primary    : {cfg.models.primary.model} ({cfg.models.primary.base_url})\n"
        f"Gatekeeper : {cfg.orchestration.gatekeeper_mode} -> {cfg.models.gatekeeper.model}\n"
        f"Storage    : {cfg.storage.root_dir} (SQLite: {cfg.storage.sqlite_path})\n"
        f"Fallback   : passthrough_on_error={cfg.orchestration.fallback_passthrough_on_error}"
    )
    console.print(Panel(info, title="episodic-ctx serve", border_style="cyan"))

    fastapi_app = create_app(cfg)
    uvicorn.run(fastapi_app, host=bind_host, port=bind_port, log_level=log_level)


@app.command()
def inspect(
    session_id: Optional[str] = typer.Argument(
        None,
        help="Optional session_id to inspect in detail. Omit to list all sessions.",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    events: bool = typer.Option(False, "--events", help="Also display recent audit events."),
) -> None:
    """Inspect sessions, hot-reloaded frozen episode cards, and active working buffers."""
    cfg = _load_app_config(config)
    repo = SQLiteRepository(cfg.storage.sqlite_path)
    ledger = FileLedger(cfg.storage.root_dir, repo=repo)

    if session_id is None:
        sessions = repo.list_sessions()
        if not sessions:
            console.print("[yellow]No sessions recorded yet.[/yellow]")
            return

        table = Table(title="Episodic Context Sessions")
        table.add_column("Session ID", style="cyan", no_wrap=True)
        table.add_column("Turns", justify="right")
        table.add_column("Frozen Cards", justify="right", style="green")
        table.add_column("Active Turns", justify="right", style="yellow")
        table.add_column("Boundary Reset", justify="center")
        table.add_column("Updated At")

        for meta in sessions:
            active_cnt = len(repo.get_active_turns(meta.session_id))
            table.add_row(
                meta.session_id,
                str(meta.turn_count),
                str(meta.episode_count),
                str(active_cnt),
                "yes" if meta.boundary_damping_active else "no",
                meta.updated_at,
            )
        console.print(table)
        return

    meta = repo.get_session(session_id)
    if meta is None:
        console.print(f"[bold red]Session not found:[/bold red] {session_id}")
        raise typer.Exit(code=1)

    cards = ledger.load_cards(session_id)
    active_turns = repo.get_active_turns(session_id)

    header = (
        f"Session ID   : [bold cyan]{meta.session_id}[/bold cyan]\n"
        f"Total Turns  : {meta.turn_count} | Frozen Cards: {len(cards)} | "
        f"Active Buffer: {len(active_turns)} turns ({sum(t.token_estimate for t in active_turns)} est. tokens)\n"
        f"Boundary Damping Active: {meta.boundary_damping_active}\n"
        f"White-box Dir: {ledger.session_dir(session_id)}"
    )
    console.print(Panel(header, title="Session Timeline Overview", border_style="blue"))

    if not cards:
        console.print("[dim]No frozen episode cards yet.[/dim]")
    else:
        for card in cards:
            badge = " [bold green][User Verified][/bold green]" if card.user_verified else ""
            body_lines = [
                f"[bold]Topic:[/bold] {card.topic}",
                f"[bold]Turns:[/bold] {card.turn_range[0]}-{card.turn_range[1]} | "
                f"[bold]Model:[/bold] {card.consolidator_model} | "
                f"[bold]Tokens:[/bold] {card.token_estimate}",
                f"[bold]Archive:[/bold] {card.raw_pointer}",
                "",
                "[bold green]Confirmed:[/bold green] "
                + (" ; ".join(card.confirmed) if card.confirmed else "(none)"),
                "[bold yellow]Constraints:[/bold yellow] "
                + (" ; ".join(card.constraints) if card.constraints else "(none)"),
                "[bold red]Rejected (DO NOT REVIVE):[/bold red] "
                + (" ; ".join(card.rejected) if card.rejected else "(none)"),
                "[bold magenta]Open Questions:[/bold magenta] "
                + (" ; ".join(card.open_questions) if card.open_questions else "(none)"),
            ]
            console.print(
                Panel(
                    "\n".join(body_lines),
                    title=f"{card.episode_id}{badge}",
                    border_style="green" if card.user_verified else "white",
                )
            )

    if active_turns:
        act_table = Table(title="Active Working Buffer (100% Lossless)")
        act_table.add_column("Turn", justify="right", style="cyan")
        act_table.add_column("Tokens", justify="right")
        act_table.add_column("User Preview")
        for turn in active_turns:
            preview = turn.user_content.replace("\n", " ")[:90]
            act_table.add_row(str(turn.turn_id), str(turn.token_estimate), preview)
        console.print(act_table)

    if events:
        audit_events = repo.list_audit_events(session_id, limit=15)
        if audit_events:
            ev_table = Table(title="Recent Audit Events")
            ev_table.add_column("ID", justify="right")
            ev_table.add_column("Type", style="cyan")
            ev_table.add_column("Turn", justify="right")
            ev_table.add_column("Payload")
            for ev in audit_events:
                ev_table.add_row(
                    str(ev["id"]),
                    str(ev["event_type"]),
                    str(ev.get("turn_id") or "-"),
                    json.dumps(ev.get("payload", {}), ensure_ascii=False)[:110],
                )
            console.print(ev_table)


@app.command()
def fold(
    session_id: str = typer.Argument(..., help="Session ID whose active buffer should be folded."),
    topic: Optional[str] = typer.Option(None, "--topic", "-t", help="Optional topic hint for consolidator."),
    topic_shift: bool = typer.Option(
        False,
        "--topic-shift/--no-topic-shift",
        help="Mark topic_shift so next episode receives boundary soft-reset.",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
) -> None:
    """Manually consolidate and freeze the current Active Working Buffer of a session."""
    cfg = _load_app_config(config)

    async def _run_fold():
        engine = EpisodicEngine(cfg)
        try:
            if engine.repo.get_session(session_id) is None:
                return "not_found", None, engine
            card = await engine.manual_fold(session_id, topic_hint=topic, topic_shift=topic_shift)
            return "ok", card, engine
        finally:
            await engine.aclose()

    status, card, engine = asyncio.run(_run_fold())
    if status == "not_found":
        console.print(f"[bold red]Session not found:[/bold red] {session_id}")
        raise typer.Exit(code=1)
    if card is None:
        console.print(f"[yellow]Active buffer for session '{session_id}' is empty; nothing to fold.[/yellow]")
        return

    console.print(
        Panel(
            f"[bold green]Frozen {card.episode_id}[/bold green] "
            f"(Turns {card.turn_range[0]}-{card.turn_range[1]})\n"
            f"Topic   : {card.topic}\n"
            f"Model   : {card.consolidator_model}\n"
            f"JSON    : {engine.ledger.card_json_path(session_id, card.episode_id)}\n"
            f"Markdown: {engine.ledger.card_md_path(session_id, card.episode_id)}\n"
            f"Archive : {engine.ledger.archive_path(session_id, card.episode_id)}",
            title="Manual Fold Completed",
            border_style="green",
        )
    )


@app.command()
def pin(
    session_id: str,
    add: Optional[str] = typer.Option(None, "--add"),
    clear: bool = typer.Option(False, "--clear"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Show, append or clear pinned session rules."""
    if clear and add is not None:
        raise typer.BadParameter("Choose either --add or --clear")
    cfg = _load_app_config(config)
    repo = SQLiteRepository(cfg.storage.sqlite_path)
    ledger = FileLedger(cfg.storage.root_dir, repo=repo)
    if add is not None:
        if not add.strip():
            raise typer.BadParameter("Empty rule")
        ledger.session_dir(session_id)
        repo.get_or_create_session(session_id)
        ledger.add_pinned_rule(session_id, add)
    elif clear:
        ledger.clear_pinned_canon(session_id)
    text = ledger.load_pinned_canon(session_id)
    if len(text) > cfg.orchestration.pinned_canon_max_chars:
        console.print("Pinned rules exceed the recommended length.")
    console.print(text, markup=False)


@app.command()
def refold(
    session_id: str,
    episode_id: str,
    hint: Optional[str] = typer.Option(None, "--hint"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Rebuild an episode from its original archive and preserve the previous revision."""
    async def run():
        engine = EpisodicEngine(_load_app_config(config))
        try:
            return await engine.refold_episode(session_id, episode_id, hint)
        finally:
            await engine.aclose()

    try:
        card = asyncio.run(run())
    except (LookupError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"{card.episode_id} revision={card.revision}")


@app.command()
def unfold(
    session_id: str = typer.Argument(..., help="Session ID containing the archived episode."),
    episode_id: str = typer.Argument(..., help="Episode ID to inspect, e.g. ep_001."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    as_json: bool = typer.Option(False, "--json", help="Print raw JSON list instead of formatted transcript."),
) -> None:
    """Read and display the 100% lossless archived raw transcript for a frozen episode."""
    cfg = _load_app_config(config)
    repo = SQLiteRepository(cfg.storage.sqlite_path)
    ledger = FileLedger(cfg.storage.root_dir, repo=repo)

    turns = ledger.load_raw_archive(session_id, episode_id)
    if not turns:
        console.print(
            f"[bold red]Raw archive not found[/bold red] for session={session_id}, episode={episode_id}."
        )
        raise typer.Exit(code=1)

    if as_json:
        console.print_json(json.dumps([t.model_dump(mode="json") for t in turns], ensure_ascii=False))
        return

    card = ledger.load_card(session_id, episode_id)
    title = f"{session_id} / {episode_id}" + (f" — {card.topic}" if card else "")
    console.print(Panel(f"Loaded {len(turns)} lossless archived turn(s).", title=title, border_style="cyan"))
    for turn in turns:
        console.print(f"\n[bold cyan]--- Turn {turn.turn_id} (User) ---[/bold cyan]")
        console.print(turn.user_content)
        console.print(f"\n[bold green]--- Turn {turn.turn_id} (Assistant) ---[/bold green]")
        console.print(turn.assistant_content)


@app.command()
def replay(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    profile: str = typer.Option("general", "--profile"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    semantic: bool = typer.Option(False, "--semantic", help="Mock semantic_llm with primary consolidation"),
    max_turns: Optional[int] = typer.Option(None, "--max-turns", min=1),
) -> None:
    """Replay a transcript offline using deterministic MockTransport responses."""
    from episodic_ctx.replay import run_offline_replay
    if not dry_run:
        raise typer.BadParameter("Only --dry-run is supported")
    try:
        report = asyncio.run(run_offline_replay(file, profile=profile, max_turns=max_turns, semantic=semantic))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    table = Table(title=f"Offline Dry-Run ({profile})")
    table.add_column("Metric")
    table.add_column("Result")
    table.add_row("Turns", str(report.total_turns))
    table.add_row("Episodes", str(report.episodes_folded))
    table.add_row("Saved", f"{report.token_reduction_pct:.2f}%")
    table.add_row("Peak saved", f"{report.peak_reduction_pct:.2f}%")
    stability = "N/A" if report.prefix_stability_pct is None else f"{report.prefix_stability_pct:.2f}%"
    table.add_row("Static prefix stability", f"{stability} ({report.prefix_checks} checks)")
    table.add_row("Prefix-Diff checks", str(report.sync_checks))
    table.add_row("Effective history", f"{report.history_checks - report.history_mismatches}/{report.history_checks}")
    table.add_row("Raw archive fidelity", f"{report.archive_matches}/{report.archive_turns}" if report.archive_turns else "N/A")
    table.add_row("Card excerpt probes", f"{report.memory_matches}/{report.memory_probes}" if report.memory_probes else "N/A")
    table.add_row("Errors / warnings", f"{report.errors} / {report.warnings}")
    if report.warning_reasons:
        table.add_row("Warning reasons", json.dumps(report.warning_reasons))
    table.add_row("Routing", json.dumps(report.routing))
    console.print(table)
    if report.errors or report.archive_matches != report.archive_turns:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
