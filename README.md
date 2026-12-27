# MemCard (`v0.4.0`)

[![CI](https://github.com/Rainnnnnnnnny/memcard/actions/workflows/ci.yml/badge.svg)](https://github.com/Rainnnnnnnnny/memcard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/memcard-ctx.svg)](https://pypi.org/project/memcard-ctx/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**White-Box Anti-Amnesia Episodic Memory Engine** for **Google Antigravity**, **OpenAI Codex**, and **Claude Code** — with **Enhanced (Pro) Mode**, **Clean Rollover**, **Zero-Click Cross-Host Delta Return**, **Cross-Card Corrections**, **Global Memory Hub**, and optional **BYOK / Ollama** transparent proxy support.

[English](README.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/memcard-demo.gif" alt="MemCard v0.4.0 White-Box /ui Panel Demo: Enhanced Mode, Clean Rollover, Cross-Card Corrections & Canon Sync, Global Memory Hub, Universal Search, Lossless Unfold, and One-Click Diagnostics" width="960" />
</p>

<p align="center">
  <em>Recorded on a 100% synthetic project (<code>acme-billing-api</code> / <code>feat/idempotent-webhooks</code>): Enhanced Mode &amp; Clean Rollover &rarr; Cross-Card Corrections &amp; One-Click Canon Sync &rarr; Global Memory Hub &rarr; universal <code>&lt;mark&gt;</code> search &rarr; 100% lossless raw turn unfold &rarr; one-click diagnostics.</em>
</p>

---

## Why MemCard?

Long coding sessions break down for four predictable reasons — long before a model hits its advertised physical context limit:

1. **Rule evaporation**: Hard constraints agreed in Turn 3 silently disappear after compaction or 40+ turns of tool logs.
2. **Dead-branch resurrection**: Approaches you explicitly rejected earlier come back from the dead after `/compact` or in a new chat window.
3. **Lossy compaction amnesia**: Host compaction flattens multi-step engineering history into vague prose without preserving exact decisions, open tasks, or raw turn recovery.
4. **Cross-tool memory silos**: Designing in Antigravity in the morning and implementing in Codex or Claude Code in the afternoon means re-explaining your whole project from scratch — or worse, returning to an open window that has no idea what the other tool changed.

**MemCard** solves this with a local, zero-Docker, white-box episodic ledger (`~/.memcard/`):

- **Pinned Canon & Global Canon Never Evaporate**: Project-level invariants (`pinned_canon.md`) and cross-project user preferences (`global_canon.md`, scoped by `all / engineering / creative / general`) stay pinned across compactions, sessions, and tools — with project canon always taking precedence.
- **Rejected Tombstones Never Resurrect**: Every episode freezes into an immutable **4-slot card** (`confirmed / constraints / rejected / open_questions`), isolating rejected approaches as first-class tombstones.
- **Cross-Card Corrections Without Rewriting History**: Changed your mind 20 turns later? Append-only correction overlays (`replace / invalidate / restore`) override stale facts across handoffs, recall, and unfold without mutating frozen cards, flag conflicting rules in `Pinned Canon`, and offer **One-Click Sync Canon** with strict CAS protection.
- **Pre-Compaction Rescue, Targeted Clean Rollover & Lossless Unfold**: Rescues un-folded work before compaction (`PreCompact` on Codex / Claude Code; incremental `Stop` capture + async `memcard_folder` / native `[MEMCARD FOLD REQUIRED]` on Antigravity), packs a **Clean Rollover** ticket with a Hot Working Set + read-only `recovery_token` when a window gets heavy, and archives 100% raw transcripts locally for on-demand `memcard_unfold`.
- **Zero-Click Cross-Host Continuity ("Swap Tools, Keep the Memory")**: Scoped cleanly by `(repo_hash, git_branch)`. Switch freely between **Antigravity ↔ Codex ↔ Claude Code** — new windows inherit full context automatically, and already-open windows receive compact `[MEMCARD CROSS-HOST DELTA]` updates automatically on the next prompt.
- **100% White-Box & Editable**: Plain Markdown + JSON + JSONL + SQLite on your machine, paired with a zero-CDN single-file `/ui` workbench (`ZH / EN` bilingual) that hot-reloads manual edits.

> **Positioning note**: MemCard is an **anti-amnesia & cross-harness continuity engine**, not a lossy summarizer or "token-cutting hack". Token savings via dead-draft removal, tool-output stubbing, and Prompt Cache prefix stability are an **optional bonus** available in BYOK Proxy mode (`episodic-ctx serve`).

---

## What's New in `v0.4.0`

### 1. Standard vs. Enhanced (Pro) Mode & Dual-Track Collaboration
Switch between **Standard** (default, lightweight) and **Enhanced (Pro)** mode globally per host or per `(project, harness)` right from the `/ui` header:
- **Google Antigravity (`subagent_inherit`)**: Dispatches an archive-only, same-host async subagent (`memcard_folder`, `Model="inherit"`, `EnableWriteTools=False`) backed by persistent **Fold Leases** (300s TTL, max 2 concurrent workers, 60s mother-stop claim grace window). It inherits your live active model (dynamically read from the transcript and displayed in `/ui`), leaves your session count, shared Branch HEAD, Open Tasks, and rhythm stats untouched during background archiving, safely auto-syncs Branch HEAD once the mother session settles on a single host (with white-box unsynced-card preview + 1-click **Sync to HEAD** in `/ui`), and automatically sweeps un-folded tails from prior sessions.
- **OpenAI Codex & Claude Code (`silent_cli_primary`)**: Performs background primary-tier safe-prefix consolidation on `Stop` using your same-host unmodified CLI, combined with 0-LLM deterministic pre-gate screening, R30 `[Author Intent Notes]` continuity context, and change-driven Pinned Canon sync (`[MEMCARD CANON UPDATED]`).
- **Unified Prefix Commit Core & R29 Error-Preserving Stubs**: Every fold path runs through a single synchronous zero-`await` transactional commit engine with content-digest CAS, safe closed-turn prefix detection, and error-preserving tool stubs that keep real failures/stack traces intact without false positives on read-only file previews.

**Reviewing unsynced cards.** Expand the card preview under Branch HEAD to check the proposed summary. Automatic sync pauses if you edited HEAD during archiving, a previous window continued working, or an older card lacks a publication record. The panel checks both HEAD and card versions on save. Refresh and review any conflicting changes. Cards that failed integrity checks cannot be published with one click. If the summary cannot cover every unsynced card, review the timeline and save HEAD manually.

### 2. Targeted Clean Rollover & Zero-Click Cross-Host Delta Return
- **Clean Rollover Tickets (`rollover_tickets`)**: When a long session crosses the rollover threshold (`120k` tokens, or `50%` for `>260k` windows like Antigravity's `512k`), click **Prepare Rollover** in `/ui` to mint a 15-minute targeted handoff ticket containing a **Hot Working Set** (touched files, git dirty state, recent errors, active goal/next step), Stale-HEAD auto-augmentation, and a **read-only `recovery_token`** so the fresh window can inspect un-folded tail turns via `memcard_unfold(episode_id="active", recovery_token=...)`.
- **Zero-Click Cross-Host Delta Return**: Leave a window open in Antigravity while working in Codex or Claude Code (or vice versa) — the next time you message the earlier window, MemCard automatically injects a compact `[MEMCARD CROSS-HOST DELTA]` via `PreInvocation` (Antigravity) or `UserPromptSubmit` (Codex & Claude Code).

### 3. Cross-Card Correction Overlay & One-Click Canon Sync
- **Append-Only Truth Layer**: Never silently edits frozen cards or raw logs. Records `replace`, `invalidate`, or `restore` decisions across `session`, `branch`, or `project` scopes, with 10-minute short-TTL staging for unconfirmed hook cues, polarity-inversion validation, and concurrent same-baseline conflict arbitration (`Confirm` / `Retract`).
- **5-Point Anti-Revival Guards & Canon Sync**: Superseded claims are automatically patched across handoff packets, BM25 recall rankings (`superseded_by`), unfold annotations, stale HEAD publish checks, and global distillation. When an active correction conflicts with `Pinned Canon`, `/ui` surfaces a conflict banner with **One-Click Sync Canon** (guarded by `expected_sha256` + `base_seq` CAS; compound or ambiguous rules safely return `409` for manual editing).

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-corrections-en.png" alt="MemCard Cross-Card Corrections Overlay and One-Click Canon Sync" width="960" />
</p>

### 4. Global Memory Hub & Project Profiles
Switch between **Project** and **Global Hub** tabs in `/ui`, and assign each project a **Profile** (`engineering`, `creative`, or `general`):
- **Global Canon (`~/.memcard/global_canon.md`)**: Scope-filtered cross-project preferences (`all / engineering / creative / general`, up to 100k chars stored / 32k tokens hot-injected; Project Pinned Canon always wins on conflict).
- **Global Open Tasks & Reminders (`~/.memcard/global/pending_tasks.json`)**: Up to 1,000 personal cross-project tasks with up to 20 pinned reminders surfaced automatically across repos.
- **Global 4-Slot Cold Cards (`~/.memcard/global/cards/gc_XXX.{json,md}`)**: Zero default prompt token overhead, searchable on demand via `memcard_recall(include_global=True)`, with strict **6-Month Unrelated-Project Test** distillation from project cards.
- **Zero-LLM Cross-Project Preference Proposer (`auto_learning.json`)**: Detects universal preferences recurring across ≥ 2 distinct projects and queues explicit pending proposals (never auto-editing `global_canon.md`), with permanent dismiss blacklisting.

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-global-hub-en.png" alt="MemCard Global Memory Hub: Global Canon, Reminders, Preference Proposals, and Global Cold Cards" width="960" />
</p>

---

## Architecture Overview

```mermaid
flowchart TB
    subgraph Hosts["Official Coding Agent Hosts (Same-Host Isolation)"]
        AG["Google Antigravity · Native Plugin + MCP App + memcard_folder (subagent_inherit)"]
        CX["OpenAI Codex · 4 Locked Hooks + MCP Server + silent_cli_primary"]
        CC["Claude Code · Command/HTTP Hooks + MCP Server + silent_cli_primary"]
    end

    subgraph Daemon["Local Single-Writer Daemon (127.0.0.1:8787 · Zero Docker)"]
        HK["Hook & MCP Gateway (MEMCARD_INTERNAL=1 Recursion Guard + Delta Return)"]
        ENG["Episodic Engine (Prefix Commit Core · Fold Leases · Rollover · Corrections · BM25)"]
        UI["White-Box /ui Workbench (Project + Global Hub · Pro Mode · Zero-CDN · ZH/EN)"]
    end

    subgraph Ledger["Local White-Box Ledger (~/.memcard/)"]
        GLOBAL["Global Hub · global_canon.md + global/ (Reminders · Cold Cards · Proposals)"]
        CANON["pinned_canon.md · Project-Wide Invariants (Overrides Global Canon)"]
        BRANCH["Branch HEAD, Open Tasks & Corrections · Scoped by (repo_hash, git_branch)"]
        CARDS["Immutable 4-Slot Cards · confirmed / constraints / rejected / open_questions"]
        RAW["100% Lossless Raw Archives · ep_NNN_raw.jsonl -> memcard_unfold"]
        DB["SQLite WAL Index (index.db · Leases · Rollover Tickets · Corrections)"]
    end

    AG <-->|"Official Hooks & MCP"| HK
    CX <-->|"Official Hooks & MCP"| HK
    CC <-->|"Official Hooks & MCP"| HK
    HK <--> ENG
    UI <-->|"Same-Origin CSRF Token"| ENG
    ENG <--> GLOBAL
    ENG <--> CANON
    ENG <--> BRANCH
    ENG <--> CARDS
    ENG <--> RAW
    ENG <--> DB
```

---

## Modes: Zero-Key Companion (Standard / Enhanced) vs. BYOK / Ollama

| Dimension | **Zero-Key Companion · Standard (Default)** | **Zero-Key Companion · Enhanced (Pro Mode)** | **BYOK / Ollama Mode (Optional)** |
|---|---|---|---|
| **Primary Goal** | Anti-amnesia, PreCompact rescue, Clean Rollover, cross-host handoff & delta return, corrections, Global Hub | Same ledger **plus** background async folding (`memcard_folder` / `silent_cli_primary`), R30 intent notes, change-driven canon sync | Same anti-amnesia ledger **plus** custom API / local Ollama folding or full `/v1/*` transparent proxy |
| **Extra API Key Needed?** | **No** (native `memcard_commit_card` or same-host unmodified CLI) | **No** (Antigravity inherits active model via `memcard_folder`; Codex/Claude use same-host CLI) | Yes for remote BYOK (`PRIMARY_API_KEY` / `GATEKEEPER_API_KEY`); none for local Ollama (`127.0.0.1:11434/v1`) |
| **How It Integrates** | Official Hooks + MCP Server (`memcard install`) | Toggle **Pro** in `/ui` (per-host or per-project) or set `modes:` in `~/.memcard/config.yaml` | Companion `backend.provider: byok_http \| ollama`, **or** transparent proxy (`episodic-ctx serve`) |
| **Host Traffic / OAuth** | Never intercepts host OAuth or rewrites host `messages[]` | Strictly same-host official subagent / unmodified CLI; zero credential relay | Proxy mode rewrites `/v1/chat/completions`, `/v1/responses`, `/v1/messages` explicitly pointed to `127.0.0.1:8787` |
| **Token Bill Reduction** | Not the primary goal (zero/low overhead; metered in `/ui`) | Keeps long sessions crisp for rollover & handoff; metered per host in `/ui` | **Bonus benefit in Proxy mode**: dead-draft pruning, large tool I/O stubbing, Prompt Cache breakpoints |

---

## 30-Second Quick Start

Requires **Python 3.11+**. Zero Docker, zero external vector databases.

```bash
# 1. Install (or upgrade)
pip install -U memcard-ctx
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

> **Upgrading from `v0.3.x` to `v0.4.0`?** Run `pip install -U memcard-ctx && memcard install && memcard daemon restart`, then reload the MemCard plugin (Antigravity) or open a fresh session (Codex / Claude Code) so host-managed MCP schemas and Codex's 4th `UserPromptSubmit` hook take effect.

---

## Three-Host Installation & Capability Matrix

| Capability | **Google Antigravity** | **OpenAI Codex** | **Claude Code** |
|---|---|---|---|
| **Install Command** | `memcard install --target antigravity [--lang bilingual\|zh\|en]` | `memcard install --target codex` | `memcard install --target claude` |
| **Official Extension Points** | Native plugin (`~/.gemini/config/plugins/memcard/` or `<repo>/.agents/plugins/memcard/`): `plugin.json`, `hooks.json`, `mcp_config.json`, `rules/AGENTS.md`, `skills/memcard/SKILL.md` | `~/.codex/hooks.json` (4 locked immutable `CODEX_HOOK_COMMANDS`) + `~/.codex/config.toml` (`[features] hooks = true` & `[mcp_servers.memcard]`) | `~/.claude/settings.json` (command hook by default, or optional `--claude-http-hook`) + `~/.claude.json` (`mcpServers.memcard`) |
| **Pre-Compaction & Async Rescue** | Incremental `Stop` capture + `[MEMCARD FOLD REQUIRED]` native fold (Standard) or async `memcard_folder` via Fold Lease (Enhanced) | Native `PreCompact` synchronous rescue + `Stop` safe-prefix primary fold (Enhanced) | Native `PreCompact` synchronous rescue + `Stop` safe-prefix primary fold (Enhanced) |
| **Post-Compaction & Zero-Click Delta** | `SessionStart` + `PreInvocation` (rollover claim, `[MEMCARD CROSS-HOST DELTA]`, `[MEMCARD CANON UPDATED]`) | `SessionStart` (`startup`/`resume`/`compact`/`fork`) + `UserPromptSubmit` (`[MEMCARD CROSS-HOST DELTA]`) | `SessionStart` (`startup`/`resume`/`compact`) + `UserPromptSubmit` (`[MEMCARD CROSS-HOST DELTA]`) |
| **Zero-Key Folding Driver** | Standard: native `memcard_commit_card`; Enhanced: `subagent_inherit` (`memcard_folder` inheriting active model; no `agy` CLI required) | Unmodified `codex exec` (`silent_cli_primary`, auto-reads `~/.codex/config.toml`, Windows 11 MSIX discovery) or `memcard_commit_card` | Unmodified `claude -p` (`silent_cli_primary`, `haiku`/`sonnet` + `--json-schema`) or `memcard_commit_card` |
| **White-Box UI** | Local `/ui` **+ native SEP-1865 MCP App side pane (`ui://memcard/panel.html`)** | Local `/ui` (`memcard ui`) + optional `--app` | Local `/ui` (`memcard ui`) + optional `--app` |
| **First-Time / Upgrade Note** | Reload Antigravity plugin if open; never edits `~/.gemini/config/config.json` | Run `/hooks` once inside Codex (or Settings → Hooks) to trust the **4** locked commands | Ready immediately after install |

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
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-overview-en.png" alt="MemCard v0.4.0 White-Box Panel Overview" width="960" />
</p>

| Universal Ledger Search (`<mark>` Highlight) | 100% Lossless Unfold & Enhanced Telemetry |
|---|---|
| ![Universal Ledger Search](https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-search-en.png) | ![Lossless Raw Turn Archive Unfold](https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-unfold-en.png) |

- **Project Workbench + Global Hub**: Switch effortlessly between the active project (`engineering / creative / general` profile, safe project deletion, multi-perspective host context bar) and the cross-project **Global Memory Hub**.
- **Pinned Canon, Corrections & Clean Rollover**: Edit project invariants with one-click conflict sync, manage append-only cross-card corrections & pending hook inputs, mint targeted Clean Rollover tickets, and track up to 300 Open Tasks with **20-step `Ctrl+Z` workspace undo** and collapsible Completed task restoration.
- **Frozen 4-Slot Cards Timeline**: Inspect `confirmed / constraints / rejected / open_questions` tagged by host (`Antigravity` / `Codex` / `Claude Code`), expand/collapse 100% lossless raw turn archives, hot-reload manual edits (`user_verified: true`), promote rules to Pinned Canon, or distill transferable lessons to Global Cold Cards.
- **Universal Ledger Search**: Search across Pinned Canon, HEAD, open/completed tasks, all 6 card fields, and unfolded active turns with pure-DOM `<mark>` highlighting and jump-to-field focus.
- **Bilingual (`ZH / EN`), Safe Restart & Offline Zero-CDN**: Instant UI language switch (`localStorage` persisted), card output language follow (`auto / zh / en`), one-click PID-verified Daemon restart, and 100% offline zero-CDN execution.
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

In `/ui`, click **Diagnostics / 自检排障** in the top bar to inspect live status, run HTTP-safe repairs, trigger a verified Daemon restart, see exact terminal commands for CLI-only actions, or copy the redacted bundle.

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-diagnostics-en.png" alt="MemCard One-Click Diagnostics Drawer" width="960" />
</p>

**Safety boundaries**: Auto-fix **never** installs hosts you haven't installed, **never** mutates `CODEX_HOOK_COMMANDS`, **never** touches cards/archives/canon/tasks/corrections, and **never** kills the live Daemon mid-HTTP-response.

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
├── config.yaml                          # Optional companion & modes/handoff overrides
├── global_canon.md                      # Cross-project preferences (all/engineering/creative/general)
├── index.db                             # SQLite index (WAL mode: leases, rollover tickets, corrections)
├── daemon.json / local.token            # Local daemon discovery & CSRF token
├── global/
│   ├── pending_tasks.json               # Cross-project global tasks & reminders (max 1,000)
│   ├── auto_learning.json               # Zero-LLM cross-project preference proposals & dismiss list
│   └── cards/
│       └── gc_001.{json,md}             # Global 4-slot cold cards (0 default prompt cost)
└── projects/
    └── <repo_slug>_<hash8>/
        ├── pinned_canon.md              # Project-wide invariants (cross-branch, overrides global_canon.md)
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
                    └── blobs/           # Externalized large tool outputs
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
