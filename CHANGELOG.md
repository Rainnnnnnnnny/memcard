# Changelog

All notable changes to MemCard (`memcard-ctx`) will be documented in this file.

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
