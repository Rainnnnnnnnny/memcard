# Changelog

All notable changes to MemCard (`memcard-ctx`) will be documented in this file.

## [0.4.1] - 2027-01-01

Reliability & live-usability patch release improving background folding on continuous iterative/creative workflows and non-destructively hiding host-deleted conversations from active fold lists.

### Fixed
- **Iterative / Creative Route-Pivot Gatekeeper Guidance & Prior-Turn Context (`consolidator/prompts.py`, `gatekeeper/async_llm.py`)**:
  - Broadened `GATEKEEPER_SYSTEM_PROMPT` so `topic_shift` covers abandoning/finishing a prior technical or creative route and pivoting to a fundamentally different approach or next major stage within the same overarching goal (e.g., 2D prototype to 3D simulation, low-res test to production render), and `draft_invalidated` covers rejecting an entire trial route — while keeping the user-driven `is_close` redline and no-cut-on-minor-tweaks discipline intact.
  - Added a compact bounded prior-turn user-prompt overview (up to 6 earlier turns, ≤70 chars each) to `build_gatekeeper_messages` when active turns exceed the trailing 3-turn window, plus real context-window utilization percentage in the pressure prompt and creative/experimental stage examples in the pressure-gated `milestone_prefix` rule.
- **Standard-Mode Pressure Milestone Unlock & White-Box Gate Auditing (`daemon/routes_hooks.py`)**:
  - Enabled pressure-gated T-1 `milestone_prefix` lookback (preserving write isolation and both deterministic hard vetoes) for `Standard` mode alongside `Enhanced` mode, while keeping `smart_pre_gate` scoped to `Enhanced` mode.
  - Recorded `silent_fold_gate` and real `silent_fold_error` events in `Standard` mode (excluding unauthenticated zero-key no-ops) so background hold decisions and transient timeouts surface clearly in `/ui` Recent Activity.
- **Non-Destructive Filtering of Host-Deleted Conversations (`storage/sqlite_repo.py`, `mcp_server/server.py`, `daemon/routes_hooks.py`, `daemon/routes_ui.py`, `storage/rollover.py`, `onboarding/bootstrap.py`)**:
  - Added `is_transcript_deleted(transcript_path, cursor_hash)` checking `os.stat` outside the SQLite lock strictly for previously observed on-disk host transcripts (`cursor_hash` non-empty) that now return `FileNotFoundError`, keeping proxy/synthetic sessions and transient I/O errors untouched.
  - Automatically excluded deleted host conversations from manual fold dropdown candidates (`fold_candidates`), one-click fold ambiguity, parameterless `memcard_fold`, active-buffer previews, rollover `recent_active_sources`, and cross-host delta tails — while preserving 100% of already-frozen cards (in `/overview`, handoff previews, and `/search`) and historical billed token totals.
  - Persisted `cursor_hash` during `memcard bootstrap` imports so imported transcripts later deleted in the host are detected consistently.

## [0.4.0] - 2026-12-27

Major feature & architecture milestone: **Enhanced Mode (Pro Mode)** with same-host async folding, **Targeted Clean Rollover & Zero-Click Cross-Host Delta Return**, **Lightweight Cross-Card Corrections & One-Click Canon Sync**, **Global Memory Hub & Project Profiles**, and **24+ concurrency/integrity hardening fixes** — while preserving all **6 locked compatibility gates**.

### Added
- **Enhanced Mode (Pro Mode) & Dual-Track Collaboration (`modes.py`, `routes_hooks.py`, `panel.html`)**:
  - Toggle between `Standard` and `Enhanced (Pro)` mode globally per host or scoped to `(project, harness)` directly in `/ui`, with graceful `drain` / `cancel` downgrade controls and automatic fail-open fallback to `Standard` if a backend is unavailable.
  - **Google Antigravity (`subagent_inherit`)**: Dispatches an archive-only, same-host async subagent (`memcard_folder`, `Model="inherit"`, `EnableMCPTools=True`, `EnableWriteTools=False`) backed by persistent **Fold Leases** (`fold_leases`, 300s TTL, max 2 global concurrent workers, 1 per mother session, 60s mother-stop claim grace window, cross-session tail sweep). Displays the dynamically detected inherited host model (e.g. `gemini-4-neon-xhigh`) in `/ui` while keeping internal workers 100% invisible to session counts, shared HEAD, Open Tasks, and personal rhythm statistics. Once the mother session settles on a single host with no active lease, revision cue, or conflicting correction, MemCard safely auto-syncs Branch HEAD (without mutating Open Tasks), advances the sync cursor on manual `/ui` HEAD saves, and exposes a white-box collapsible preview + 1-click **Sync to HEAD** button whenever unsynced cards remain.
  - **OpenAI Codex & Claude Code (`silent_cli_primary`)**: Runs background primary-tier safe-prefix consolidation on `Stop`, paired with 0-LLM deterministic pre-gate screening, R30 `[Author Intent Notes]` continuity blocks, and change-driven Pinned Canon sync (`[MEMCARD CANON UPDATED]`).
- **Unified Prefix Commit Core & Error-Preserving Tool Stubs (`storage/prefix_commit.py`, `storage/fold_lease.py`, `consolidator/error_stub.py`)**:
  - Consolidated all folding paths onto a single synchronous, zero-`await` transactional commit core (`commit_folded_prefix`) with content-digest CAS, safe closed-turn prefix detection (`select_safe_prefix`), `late_continuation` protection, decoupled archive vs. Branch HEAD/task publishing, and exact `PreCompact` coverage tracking (`complete` / `partial` / `in_progress` / `raw_backup_only`).
  - Added **R29 Error-Preserving Tool Stubs** that prioritize real non-zero tool errors and stack traces within token budgets while eliminating false positives on read-only file previews (`read_file`) and `0 failed` summaries, and restoring real Antigravity tool names via FIFO call correlation.
- **Targeted Clean Rollover & Zero-Click Cross-Host Delta Return (`storage/rollover.py`, `harnesses/codex.py`)**:
  - Added **Clean Rollover Tickets** (`rollover_tickets`, 15-minute TTL) from `/ui` (with automatic `rollover_hint` at `120k` tokens or `50%` for `>260k` windows like Antigravity's `512k`), packaging a **Hot Working Set** (touched files, git dirty state, recent errors, goal/next step), Stale-HEAD auto-augmentation, and a **read-only `recovery_token`** for safe `memcard_unfold(episode_id="active", recovery_token=...)` tail recovery.
  - Added **Zero-Click Cross-Host Delta Return** (`[MEMCARD CROSS-HOST DELTA]`) so existing open windows on **Antigravity (`PreInvocation`), Codex (`UserPromptSubmit` — 4th immutable command in `CODEX_HOOK_COMMANDS`), and Claude Code (`UserPromptSubmit`)** automatically receive incremental branch updates when another host advances the ledger.
- **Lightweight Cross-Card Correction Overlay & One-Click Canon Sync (`storage/corrections.py`, `panel.html`)**:
  - Introduced an append-only `correction_records` overlay (`replace` / `invalidate` / `restore` across `session`, `branch`, and `project` scopes) that supersedes outdated claims without mutating immutable frozen cards or lossless raw archives.
  - Added 10-minute short-TTL `pending_user_inputs` staging for unconfirmed hook correction cues, 5-point anti-revival guards (handoff packet, recall ranking & superseded badges, unfold `correction_annotations`, stale HEAD publish blocking, and global distillation filtering), `polarity_inversion` validation, same-baseline concurrent conflict arbitration (`Confirm` / `Retract`), and **One-Click Sync Canon** (`POST .../sync-canon` with `expected_sha256` + `base_seq` CAS, rejecting ambiguous/compound rules with `409` instead of silently editing disk).
- **Global Memory Hub & Project Profiles (`storage/global_canon.py`, `storage/global_hub.py`, `panel.html`)**:
  - Added per-project **Profiles** (`engineering` / `creative` / `general`) plus workspace project auto-detection fixes and safe project slot deletion (atomically removing DB rows and ledger directories).
  - Added the **Global Memory Hub** (`/ui` Global Hub tab, `~/.memcard/global_canon.md`, `~/.memcard/global/`): scope-filtered Global Canon (`all / engineering / creative / general`, up to 100k chars stored / 32k tokens hot-injected; Project Pinned Canon always takes precedence), Global Open Tasks & Reminders (`pending_tasks.json`, up to 1,000 open tasks / 20 reminders), Global 4-Slot Cold Cards (`gc_XXX.{json,md}`, 0 default prompt overhead, on-demand BM25 recall via `memcard_recall(include_global=True)` and strict 6-Month Unrelated-Project Test distillation), and a zero-LLM **Cross-Project Preference Proposer** (`auto_learning.json`) with permanent dismiss blacklisting.
- **Multi-Perspective Foreground Isolation & One-Click Safe Restart (`mcp_server/server.py`, `daemon/lifecycle.py`, `panel.html`)**:
  - Separated live foreground session metering per host perspective (`browser`, `antigravity`, `codex`, `claude_code`) in `/overview`, excluding internal workers and empty 0-turn shells.
  - Added in-UI safe **Restart Daemon** with real PID-change verification (`daemon_pid`), aligned `#notice` / `#mcp-drift-warning` banners, and explicit host-managed MCP reload guidance.

### Changed & Hardened
- Automatic HEAD sync now checks the original lease baseline, publication verdict, card revisions and activity after handoff. Manual HEAD saves establish ownership even before the first card. Multi-card summaries account for every acknowledged card or leave the cursor unchanged.
- Clients calling `POST .../head/sync` or acknowledging pending cards via `PUT .../snapshot` must send `expected_head_sha256` and `expected_cards_version` from the same overview (`head_sha256` and `head_cards_version`). Refresh after a 409. Canon sync requires both `expected_sha256` and `base_seq`.
- Global distillation checks corrections across card fields and filters project-specific titles and entities. Global card JSON and Markdown share one recovery journal.
- **24+ Concurrency & Data-Integrity Hardening Fixes**: Enforced dual-digest (`expected_sha256` + `expected_tasks_sha256`) CAS on `PUT /snapshot`, hard-rejected `>300` task batches instead of silently truncating, added `expected_instance_id` / `expected_revision` CAS for global cards, switched `compute_code_build_id()` to content-based SHA-256 hashing across package sources and `panel.html`, hardened equal-length transcript rewrite detection, and tightened cross-track isolation across project-scoped corrections.
- **Backward-Compatible MCP Extensions (Locked 8 / 11 Tools)**: Preserved strictly 8 default MCP tools (11 with `--app`), adding only optional backward-compatible parameters (`recovery_token`, `lease`, `corrections`, `scope`, `category`, `remind`, `include_global`, `session_id`, `since`).
- **Four Locked Codex Hook Commands**: Extended `CODEX_HOOK_COMMANDS` with `UserPromptSubmit` (`memcard hook codex user-prompt-submit`) alongside `SessionStart`, `PreCompact`, and `Stop` to enable zero-click cross-host delta return in Codex.

## [0.3.3] - 2026-12-24

Antigravity subagent isolation, native fold re-nudge cadence, and `/ui` panel usability polish release.

### Fixed
- **Antigravity Subagent `t = 0ms` Hook Isolation (`hook_entry.py`)**: Inspected Antigravity's native `rootConversationId` field across `SessionStart`, `PreInvocation`, and `Stop`; when `rootConversationId != conversationId`, hooks immediately short-circuit (`{}` / `{"decision":"allow"}`) without contacting the Daemon, preventing built-in subagents (`browser`, `research`, etc.) from polluting active session counts or receiving redundant handoff injections.
- **Native Antigravity Fold Re-Nudge After Meaningful Progress (`routes_hooks.py`)**: Replaced permanent once-per-cycle silence after an unacted `[MEMCARD FOLD REQUIRED]` nudge with step-based re-nudging—staying debounced on immediate follow-ups while emitting a fresh reminder with updated `turn_range` and verbatim anchor samples once another `max(3, round(t_hat))` turns or `k_hat` prose tokens accumulate without folding.
- **`/ui` & Embedded MCP App Panel Layout Fixes (`panel.html`)**: Switched `html`/`body` from rigid `height: 100%` to `min-height: 100%` so the `position: sticky` top bar stays pinned while scrolling; removed duplicate lowercase harness labels next to card header badges (`[Antigravity] ep_003 · v1`); added a clarifying caption above the cross-host background-fold dropdown when the active host uses native zero-key commits and kept the selector and `Fold Now` button aligned on one row; applied `autoFitTextarea` to `Pinned Canon`, `Branch HEAD`, and card slots with clearer dark-mode scrollbars to prevent mid-line bottom clipping.

### Changed
- **Off-Peak Weekly & Manual macOS CI Schedule (`.github/workflows/ci-macos.yml`)**: Switched `macOS CI` from per-push triggering to weekly off-peak scheduled runs (`0 4 * * 1` UTC) plus manual `workflow_dispatch`, avoiding false red commits from GitHub-hosted macOS arm64 runner queue timeouts while keeping Linux/Windows CI green on every push.

## [0.3.2] - 2026-12-23

Live reliability, error observability, rhythm calibration accuracy, and `/ui` workbench polish release.

### Fixed
- **Structured Fold/Refold Error Handling & Timeout Headroom**: Replaced raw HTTP 500 leaks on `/api/v1/tools/{name}` and `/refold` with sanitized structured `502` / `504` responses (`backend_timeout`, `invalid_card_schema`, `backend_unavailable`, `invalid_backend_json`, `upstream_failure`) plus redacted `fold_failed` audit logging attributed to the exact session and harness (including implicit `memcard_refold` lookups). Increased companion-mode primary backend timeout from `45s` to `120s` (with matching `155s` MCP/App HTTP read headroom, overridable via `config.yaml`) and unified `422 / 502 / 504` detail surfacing across `call_tool`, `commit_native_card`, and `dispatch_app_api` without replaying mutating requests.
- **Personal Rhythm Protection & Verbatim Native Fold Anchors**: Prevented pressure-nudge and `120k`-cliff native folds from skewing personal natural-closure `t_hat` baselines across projects while preserving historical observations and normal manual fold learning. Native Antigravity `[MEMCARD FOLD REQUIRED]` nudges now pass `session_id`, exact stored `turn_range`, and up to 12 verbatim short anchor examples (with XML wrapper tags such as `<USER_REQUEST>` safely stripped on line boundaries).
- **Empty-Shell Filtering, Multi-Session Selection & Context Meter Alignment**: Filtered `0-turn / 0-card` empty shell sessions from `/ui` session lists, active counts, and fold candidates while preserving lossless host billing telemetry before the first completed turn. Aligned `overview()` context-window metering with the visible active session, refused ambiguous unaddressed multi-session folds/commits unless `session_id` is explicitly provided, and preserved multi-session `Fold Now` dropdown selection across 5-second `/ui` polling refreshes.
- **Anti-Self-Echo Stripping Hardening (`strip_memcard_context`)**: Hardened packet stripping to protect user prose, code blocks discussing MemCard markers, and truncated packets from accidental deletion while remaining backward-compatible with legacy inline prefix packets.
- **Antigravity 512K Context Window Inference**: Scoped `infer_model_context_window` by host so Antigravity Gemini sessions infer Antigravity's `512k` default context cap (instead of Gemini API's `1M` raw cap), keeping `/ui` percentage bars and warning colors aligned with Antigravity while preserving `1M` for non-Antigravity/explicit-`1m` models.
- **`/ui` Widescreen Alignment & Handoff Trail Compaction**: Centered `#build-warning` (`max-width: 1312px`) to match the main workspace grid on ultrawide monitors and compacted `#handoff-trail` to the latest 4 harness hops with full history on hover.

### Changed
- **Dedicated macOS CI Workflow (`.github/workflows/ci-macos.yml`)**: Split GitHub-hosted `macos-latest` runs into a dedicated workflow and upgraded all official GitHub Actions to Node 24 native majors so the primary Ubuntu + Windows + Build/Smoke/Privacy `ci.yml` badge stays reliably green with zero deprecation warnings.

## [0.3.1] - 2026-12-23

Open-source polish, cross-platform CI/CD automation, and community onboarding release.

### Added
- **Cross-Platform CI Pipeline (`.github/workflows/ci.yml`)**: Runs the full offline test suite + Node.js `panel.html` DOM tests across **Ubuntu, macOS, and Windows** (`Python 3.11 / 3.12 / 3.13`), explicitly verifies all **6 locked compatibility gates**, audits repository privacy hygiene, builds `sdist`/`wheel` with `twine check`, and executes a 30-second clean-venv cold-start smoke test.
- **Zero-Secret PyPI Trusted Publishing & GitHub Release Pipeline (`.github/workflows/release.yml`)**: Automatically validates tag/package version alignment, runs full offline tests and allowlist hygiene audits, publishes `memcard-ctx` to PyPI via OIDC Trusted Publishing (`pypa/gh-action-pypi-publish`), and creates/updates the GitHub Release attaching `dist/*` with changelog notes.
- **Zero-Privacy Visual Showcase & Mermaid Architecture**: Added isolated synthetic-project (`acme-billing-api`) high-resolution `/ui` panel screenshots (`ui-overview-en.png`, `ui-search-en.png`, `ui-unfold-en.png`, `ui-diagnostics-en.png`), lightweight animated walkthrough GIF (`memcard-demo.gif`, ~621 KB), CI/PyPI/Python/MIT badges, and Mermaid architecture diagrams to both `README.md` and `README.zh-CN.md`.
- **Open-Source Community & Release Hygiene Tooling**: Added structured GitHub Issue Forms (`.github/ISSUE_TEMPLATE/bug_report.yml` guiding `memcard doctor --bundle`, `feature_request.yml`, `config.yml`), `CONTRIBUTING.md`, `SECURITY.md` (private reporting via GitHub Security Advisories), and the declarative allowlist synchronizer & privacy auditor (`scripts/sync_release.py`).

### Changed
- **Dynamic Antigravity Plugin Version**: `AntigravityAdapter` now writes `plugin.json`'s `version` dynamically from `episodic_ctx.__version__` so installed native plugin metadata stays in sync across releases.
- **Pin MCP SDK v1 Range**: Constrained `mcp>=1.20.0,<2.0.0` in `pyproject.toml` to prevent breaking imports against `mcp` 2.x while keeping full compatibility with `mcp.server.fastmcp`.

## [0.3.0] - 2026-12-23

First public open-source release of **MemCard** — White-Box Anti-Amnesia Episodic Memory Engine across **Google Antigravity**, **OpenAI Codex**, and **Claude Code**, while preserving full backward compatibility with the optional BYOK / Ollama transparent proxy (`episodic-ctx`).

### Added
- **Zero-Key Companion Architecture**: Single-writer local Daemon (`127.0.0.1`), shared MCP Server (8 standard tools / 11 tools with `--app`), official Hook adapters for Antigravity, OpenAI Codex, and Claude Code, strict same-host isolation, and `MEMCARD_INTERNAL=1` recursion circuit-breaking.
- **3-Tier Scoped White-Box Ledger (`~/.memcard/`)**: Project-wide `pinned_canon.md` + frozen 4-slot cards (`confirmed / constraints / rejected / open_questions`) + `(repo_hash, git_branch)` Branch HEAD & Open Tasks (up to 300 tracked, Top 5 priority handoff) + 100% lossless session raw turn archives (`memcard_unfold`).
- **Google Antigravity Native Plugin & MCP App**: Idempotent installer (`memcard install --target antigravity`), native zero-key `memcard_commit_card` folding, SQLite-persisted `PreInvocation` debounce with explicit `[MEMCARD FOLD REQUIRED]` reminders, and native SEP-1865 side-pane UI (`ui://memcard/panel.html`).
- **White-Box `/ui` Workbench**: Single-file zero-CDN dark/light UI with `ZH / EN` toggle, live edit hot-reload, 20-step `Ctrl+Z` workspace undo + Completed task restore, universal ledger search with pure-DOM `<mark>` highlighting, live cross-harness handoff arrival banner, and transparent rhythm/quota ledger.
- **Opt-In "Learn from History" Cold Start (`memcard bootstrap`)**: Strict project-`cwd`-bound local transcript discovery, zero-LLM offline personal fold rhythm calibration, and optional latest-context import.
- **One-Click Self-Check & Safe Auto-Fix (`memcard doctor` + `/ui` Diagnostics Drawer)**: 6-category offline health diagnostics, allowlisted idempotent repairs (`--fix`, `--dry-run`), 100% redacted support bundle export (`--bundle -o`), and strict preservation of the legacy 6-key `doctor --json` contract.
- **Zero-API Offline Amnesia Audit (`memcard audit`)**: Scans authorized local transcripts for dual-cliff risk, tool-log ratio, compaction count, and rule evaporation.
- **Reproducible Offline Benchmarks**: Included synthetic `benchmarks/p2_offline.py` latency benchmark and sanitized `benchmarks/codex_ab_kit/` A/B verification suite.
