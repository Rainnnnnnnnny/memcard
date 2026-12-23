# MemCard (`v0.3.2`)

[![CI](https://github.com/Rainnnnnnnnny/memcard/actions/workflows/ci.yml/badge.svg)](https://github.com/Rainnnnnnnnny/memcard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/memcard-ctx.svg)](https://pypi.org/project/memcard-ctx/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**White-Box Anti-Amnesia Episodic Memory Engine** for **Google Antigravity**, **OpenAI Codex**, and **Claude Code** — with optional **BYOK / Ollama** transparent proxy support.

[English](README.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/memcard-demo.gif" alt="MemCard White-Box /ui Panel Demo: Cross-Harness 4-Slot Cards, Universal Ledger Search, Lossless Archive Unfold, and One-Click Diagnostics" width="960" />
</p>

<p align="center">
  <em>Interactive walkthrough on a synthetic project (<code>acme-billing-api</code> / <code>feat/idempotent-webhooks</code>): cross-harness 4-slot cards &rarr; universal <code>&lt;mark&gt;</code> search &rarr; 100% lossless raw turn unfold &rarr; one-click diagnostics.</em>
</p>

---

## Why MemCard?

Long coding sessions break down for four predictable reasons — long before a model hits its advertised physical context limit:

1. **Rule evaporation**: Hard constraints agreed in Turn 3 silently disappear after compaction or 40+ turns of tool logs.
2. **Dead-branch resurrection**: Approaches you explicitly rejected earlier come back from the dead after `/compact` or in a new chat window.
3. **Lossy compaction amnesia**: Host compaction flattens multi-step engineering history into vague prose without preserving exact decisions, open tasks, or raw turn recovery.
4. **Cross-tool memory silos**: Designing in Antigravity in the morning and implementing in Codex or Claude Code in the afternoon means re-explaining your whole project from scratch.

**MemCard** solves this with a local, zero-Docker, white-box episodic ledger (`~/.memcard/`):

- **Pinned Canon Never Evaporates**: Project-level invariants (`pinned_canon.md`) stay pinned across compactions, sessions, and tools.
- **Rejected Tombstones Never Resurrect**: Every episode freezes into an immutable **4-slot card** (`confirmed / constraints / rejected / open_questions`), isolating rejected approaches as first-class tombstones.
- **Pre-Compaction Rescue + Lossless Unfold**: Captures un-folded work before host compaction (`PreCompact` on Codex / Claude Code; incremental capture + `[MEMCARD FOLD REQUIRED]` native fold reminders on Antigravity), re-injects high-fidelity state afterward, and archives 100% raw transcripts locally for on-demand `memcard_unfold`.
- **Cross-Harness Seamless Handoff ("Swap Tools, Keep the Memory")**: Scoped cleanly by `(repo_hash, git_branch)`. Switch between **Antigravity ↔ Codex ↔ Claude Code** on the same repository and branch — Pinned Canon, Branch HEAD, Open Tasks (up to 300 tracked, Top 5 priority handoff), frozen 4-slot cards, and rejected tombstones travel with you automatically.
- **100% White-Box & Editable**: Plain Markdown + JSON + JSONL + SQLite on your machine, paired with a zero-CDN single-file `/ui` workbench (`ZH / EN` bilingual) that hot-reloads manual edits.

> **Positioning note**: MemCard is an **anti-amnesia & cross-harness continuity engine**, not a lossy summarizer or "token-cutting hack". Token savings via dead-draft removal, tool-output stubbing, and Prompt Cache prefix stability are an **optional bonus** available in BYOK Proxy mode (`episodic-ctx serve`).

---

## Architecture Overview

```mermaid
flowchart TB
    subgraph Hosts["Official Coding Agent Hosts (Same-Host Isolation)"]
        AG["Google Antigravity · Native Plugin + MCP App + memcard_commit_card"]
        CX["OpenAI Codex · Locked Hooks + MCP Server + PreCompact Rescue"]
        CC["Claude Code · Command/HTTP Hooks + MCP Server + PreCompact Rescue"]
    end

    subgraph Daemon["Local Single-Writer Daemon (127.0.0.1:8787 · Zero Docker)"]
        HK["Hook & MCP Gateway (MEMCARD_INTERNAL=1 Recursion Guard)"]
        ENG["Episodic Engine (Adaptive Rhythm + 4-Slot Validator + BM25 Recall)"]
        UI["White-Box /ui Workbench (Zero-CDN · ZH/EN · Diagnostics Drawer)"]
    end

    subgraph Ledger["Local White-Box Ledger (~/.memcard/)"]
        CANON["pinned_canon.md · Project-Wide Invariants"]
        BRANCH["Branch HEAD & Open Tasks · Scoped by (repo_hash, git_branch)"]
        CARDS["Immutable 4-Slot Cards · confirmed / constraints / rejected / open_questions"]
        RAW["100% Lossless Raw Archives · ep_NNN_raw.jsonl -> memcard_unfold"]
        DB["SQLite WAL Index (index.db)"]
    end

    AG <-->|"Official Hooks & MCP"| HK
    CX <-->|"Official Hooks & MCP"| HK
    CC <-->|"Official Hooks & MCP"| HK
    HK <--> ENG
    UI <-->|"Same-Origin CSRF Token"| ENG
    ENG <--> CANON
    ENG <--> BRANCH
    ENG <--> CARDS
    ENG <--> RAW
    ENG <--> DB
```

---

## Modes: Zero-Key Companion vs. BYOK / Ollama

| Dimension | **Zero-Key Companion Mode (Default)** | **BYOK / Ollama Mode (Optional)** |
|---|---|---|
| **Primary Goal** | Anti-amnesia, PreCompact rescue, lossless unfold, cross-harness handoff, white-box `/ui` | Same anti-amnesia ledger **plus** custom API/local Ollama folding or full `/v1/*` transparent proxy |
| **Extra API Key Needed?** | **No** (uses your host's native `memcard_commit_card` or same-host unmodified CLI) | Yes for remote BYOK (`PRIMARY_API_KEY` / `GATEKEEPER_API_KEY`); none for local Ollama (`127.0.0.1:11434/v1`) |
| **How It Integrates** | Official Hooks + MCP Server (`memcard install`) | Companion with `backend.provider: byok_http \| ollama`, **or** transparent proxy (`episodic-ctx serve`) |
| **Host Traffic / OAuth** | Never intercepts host OAuth or rewrites host `messages[]` | Proxy mode rewrites `/v1/chat/completions`, `/v1/responses`, `/v1/messages` explicitly pointed to `127.0.0.1:8787` |
| **Token Bill Reduction** | Not the primary goal (small/zero background overhead; fully metered in `/ui`) | **Bonus benefit in Proxy mode**: dead-draft pruning, large tool I/O stubbing, Prompt Cache breakpoints |

---

## 30-Second Quick Start

Requires **Python 3.11+**. Zero Docker, zero external vector databases.

```bash
# 1. Install
pip install memcard-ctx
# Or from a local checkout:
# pip install -e .

# 2. (Optional, zero-risk) Audit an existing local transcript offline (0 API calls)
memcard audit path/to/transcript.jsonl

# 3. Install official hooks & MCP for detected hosts (Antigravity / Codex / Claude Code)
memcard install
# Or target a specific host:
# memcard install --target antigravity --lang bilingual
# memcard install --target codex
# memcard install --target claude

# 4. Run one-click health check (and optional safe auto-fix)
memcard doctor
# memcard doctor --fix --dry-run

# 5. Open the local white-box panel
memcard ui
```

---

## Three-Host Installation & Capability Matrix

| Capability | **Google Antigravity** | **OpenAI Codex** | **Claude Code** |
|---|---|---|---|
| **Install Command** | `memcard install --target antigravity [--lang bilingual\|zh\|en]` | `memcard install --target codex` | `memcard install --target claude` |
| **Official Extension Points** | Native plugin (`~/.gemini/config/plugins/memcard/` or `<repo>/.agents/plugins/memcard/`): `plugin.json`, `hooks.json`, `mcp_config.json`, `rules/AGENTS.md`, `skills/memcard/SKILL.md` | `~/.codex/hooks.json` (locked immutable `CODEX_HOOK_COMMANDS`) + `~/.codex/config.toml` (`[features] hooks = true` & `[mcp_servers.memcard]`) | `~/.claude/settings.json` (command hook by default, or optional `--claude-http-hook`) + `~/.claude.json` (`mcpServers.memcard`) |
| **Pre-Compaction Rescue** | Incremental `Stop` capture + `[MEMCARD FOLD REQUIRED]` native fold instruction before threshold drift | Native `PreCompact` synchronous rescue (Fail-Open timeout) | Native `PreCompact` synchronous rescue (Fail-Open timeout) |
| **Post-Compaction / Handoff Injection** | `SessionStart` + `PreInvocation` (SQLite-persisted debounce per compaction epoch & cross-host handoff) | `SessionStart` (`startup` / `resume` / `compact` / `fork`) | `SessionStart` (`startup` / `resume` / `compact`) |
| **Zero-Key Folding Driver** | Desktop Antigravity folds natively in chat via `memcard_commit_card` (no `agy` CLI required); optional `agy -p` if installed | Unmodified `codex exec` (auto-reads `~/.codex/config.toml` model, Windows 11 MSIX discovery) or `memcard_commit_card` | Unmodified `claude -p` (`haiku`/`sonnet` with `--json-schema`) or `memcard_commit_card` |
| **White-Box UI** | Local `/ui` **+ native SEP-1865 MCP App side pane (`ui://memcard/panel.html`)** | Local `/ui` (`memcard ui`) + optional `--app` | Local `/ui` (`memcard ui`) + optional `--app` |
| **First-Time Note** | Reload Antigravity plugins if open; never edits `~/.gemini/config/config.json` | Run `/hooks` once inside Codex (or open Settings → Hooks) to trust the 3 locked commands | Ready immediately after install |

### Compliance & Privacy Hard Boundaries

- **Official interfaces only**: Uses strictly documented Plugins, Hooks, Rules, Skills, MCP / MCP App, and unmodified CLI binaries.
- **Zero credential handling**: Never reads, exports, or relays host OAuth tokens, CSRF tokens, `auth.json`, or `state.vscdb`. All child processes strip host internal auth env vars and inject `MEMCARD_INTERNAL=1` recursion protection.
- **Strict same-host isolation**: Never borrows another host's subscription CLI across lanes (e.g. a Codex session will never invoke `claude -p` or `agy -p`).
- **Zero silent disk scanning**: MemCard never scans historical chat folders on startup or install.
- **No unintended network calls**: In zero-key mode or when `byok_http` lacks an API key, MemCard never sends outbound requests to remote LLM endpoints.

---

## White-Box `/ui` Panel & "Learn from History" Cold Start

Run `memcard ui` to open `http://127.0.0.1:8787/ui` (or call `memcard_panel` inside Antigravity to open the same single-file panel in the side pane):

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-overview-en.png" alt="MemCard White-Box Panel Overview" width="960" />
</p>

| Universal Ledger Search (`<mark>` Highlight) | 100% Lossless Unfold & Zero-Cost Rhythm |
|---|---|
| ![Universal Ledger Search](https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-search-en.png) | ![Lossless Raw Turn Archive Unfold](https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-unfold-en.png) |

- **Pinned Canon & Branch HEAD**: Edit project invariants, Branch HEAD summary, and up to 300 Open Tasks with **20-step `Ctrl+Z` workspace undo** and collapsible Completed task restoration.
- **Frozen 4-Slot Cards Timeline**: Inspect `confirmed / constraints / rejected / open_questions` tagged by host (`Antigravity` / `Codex` / `Claude Code`), expand/collapse 100% lossless raw turn archives, hot-reload manual edits (`user_verified: true`), and promote any rule to Pinned Canon in one click.
- **Universal Ledger Search**: Search across Pinned Canon, HEAD, open/completed tasks, all 6 card fields, and unfolded active turns with pure-DOM `<mark>` highlighting and jump-to-field focus.
- **Bilingual (`ZH / EN`) + Offline Zero-CDN**: Instant UI language switch (`localStorage` persisted) and card output language follow (`auto / zh / en`). Works 100% offline.
- **"Learn from History" (`memcard bootstrap`) Cold Start**:
  - Installed MemCard mid-project when your ledger is empty and personal rhythm samples `n = 0`?
  - Click **Import History / 从历史学习** in the Rhythm panel (or run `memcard bootstrap --cwd .` to preview offline, then `memcard bootstrap --apply`).
  - Strictly **opt-in** and bound to the current project's exact `cwd`. Calibrates your personal fold rhythm offline at **zero LLM cost** (`weight = 0.6`, idempotent), optionally imports the latest active context (up to 20 turns, zero LLM), and keeps historical card folding off by default unless you explicitly enable it.

---

## One-Click Self-Check & Safe Auto-Fix (`memcard doctor`)

Hit a snag after upgrading Python, moving a virtualenv, or switching ports? MemCard ships with a unified local diagnostics & safe-repair engine accessible from **both CLI and `/ui`**:

```bash
# Human-readable colorized health table (Daemon, CLIs, Hooks, Config/Backend, Recursion Guard, SQLite Ledger)
memcard doctor
memcard doctor --lang zh

# Preview safe auto-fixes with zero disk writes
memcard doctor --fix --dry-run

# Apply safe allowlisted fixes (stale daemon.json cleanup, daemon start/restart, broken installed hook paths, Claude HTTP hook port sync)
memcard doctor --fix

# Export a 100% redacted support bundle for GitHub Issues (strips usernames, local paths, tokens, API keys, and all dialogue text)
memcard doctor --bundle -o memcard-diagnostics.json

# Machine-readable outputs
memcard doctor --json         # Strict 6-key compatibility contract
memcard doctor --report-json  # Full structured diagnostic report
```

In `/ui`, click **Diagnostics / 自检排障** in the top bar to inspect live status, run HTTP-safe repairs, see exact terminal commands for CLI-only actions (such as `memcard daemon restart`), or copy the redacted bundle.

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-diagnostics-en.png" alt="MemCard One-Click Diagnostics Drawer" width="960" />
</p>

**Safety boundaries**: Auto-fix **never** installs hosts you haven't installed, **never** mutates `CODEX_HOOK_COMMANDS`, **never** touches cards/archives/canon/tasks, and **never** kills the live Daemon mid-HTTP-response.

---

## Optional BYOK / Ollama Transparent Proxy Mode

For clients that support a custom OpenAI/Anthropic `base_url` (Cherry Studio, Cursor, Open WebUI, LobeChat, SDKs) and want active context rewriting (dead-draft pruning + large tool-output stubbing + Prompt Cache prefix stability):

```bash
cp config.example.yaml config.yaml
cp .env.example .env
# Fill PRIMARY_API_KEY and GATEKEEPER_API_KEY in .env (or use placeholder "ollama" for http://127.0.0.1:11434/v1)

episodic-ctx serve --config config.yaml
```

Point your client to `http://127.0.0.1:8787/v1` (`/v1/chat/completions`, `/v1/responses`, or `/v1/messages`). Supported in-chat commands: `/cards`, `/fold [topic]`, `/unfold ep_001 [question]`, `/refold ep_001 [hint]`, `/pin show|add|remove`, `/snapshot`, `/status`.

---

## White-Box Storage Layout

By default, MemCard stores everything under `~/.memcard/` without polluting your Git repositories (use `memcard init --local` for team-shared `.memcard/` inside a repo):

```text
~/.memcard/
├── config.yaml                          # Optional companion overrides
├── index.db                             # SQLite index (WAL mode, zero external DB)
├── daemon.json / local.token            # Local daemon discovery & CSRF token
└── projects/
    └── <repo_slug>_<hash8>/
        ├── pinned_canon.md              # Project-wide invariants (cross-branch, cross-host)
        ├── branches/
        │   └── <branch>_<hash6>/
        │       ├── state_snapshot.md    # Branch HEAD & Open Tasks
        │       ├── pending_tasks.json
        │       └── handoff_meta.json    # Cross-harness handoff metadata
        └── sessions/
            └── <session_id>/
                ├── cards/
                │   ├── ep_001.json      # Authoritative immutable 4-slot card (hot-reloads manual edits)
                │   ├── ep_001.md        # Human-readable Markdown view
                │   └── history/         # Previous revisions preserved on /refold
                └── archive/
                    ├── ep_001_raw.jsonl # 100% lossless archived raw turns
                    └── blobs/           # Externalized large tool outputs (proxy mode)
```

---

## CLI Cheat Sheet

| Command | Purpose |
|---|---|
| `memcard install [--target auto\|antigravity\|codex\|claude] [--uninstall]` | Idempotently install or cleanly remove official hooks & MCP |
| `memcard doctor [--fix] [--dry-run] [--bundle -o file] [--json] [--report-json]` | Run offline self-checks, safe repairs, or export redacted bundle |
| `memcard ui [--no-open]` | Start local Daemon if needed and open `http://127.0.0.1:8787/ui` |
| `memcard audit <transcript.jsonl\|.md> [--format rich\|json\|html]` | Zero-API offline amnesia & dual-cliff transcript audit |
| `memcard bootstrap [--apply] [--fold] [--cwd PATH]` | Opt-in project history discovery & zero-LLM rhythm calibration |
| `memcard status` / `cards` / `pin` / `tasks` / `fold` / `unfold` / `refold` | Manage project memory, cards, canon, and tasks from terminal |
| `memcard daemon start\|stop\|restart\|status` | Manage the local single-writer background Daemon |
| `memcard rhythm show\|lock\|unlock\|reset` | Inspect or pin your adaptive personal fold rhythm `(T_hat, K_hat)` |

---

## Development, Testing & Reproducible Benchmarks

All automated tests run **100% offline with synthetic fixtures and local mocks** (zero external API calls, zero writes to your real home directory):

```bash
pip install -e ".[dev]"
pytest -q
```

Included reproducible offline benchmarks:
- `benchmarks/p2_offline.py`: Synthetic hot-path latency benchmark (BM25 cold recall, SQLite reads, 45-card ledger load, overlapped foreground requests during background folding).
- `benchmarks/codex_ab_kit/`: Zero-overfit standalone `taskpulse` A/B verification kit comparing native Codex vs. Codex + MemCard across `/compact`.

---

## Maintenance, Feedback & Community

MemCard is under active development and will continue to be updated alongside Google Antigravity, OpenAI Codex, and Claude Code.

- **Bug reports & feature requests**: Open a [GitHub Issue](https://github.com/Rainnnnnnnnny/memcard/issues) using our structured templates (tip: run `memcard doctor --bundle -o report.json` to attach a 100% redacted diagnostics bundle).
- **Questions & ideas**: Join [GitHub Discussions](https://github.com/Rainnnnnnnnny/memcard/discussions) to share workflows, ask questions, or propose roadmap ideas.
- **Contributions**: Read [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, the 6 locked compatibility gates, and PR guidelines.
- **Security**: Please report vulnerabilities privately via GitHub Security Advisories — see [SECURITY.md](SECURITY.md).

---

## License

Released under the [MIT License](LICENSE).
