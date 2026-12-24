# Changelog

All notable changes to MemCard (`memcard-ctx`) will be documented in this file.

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
