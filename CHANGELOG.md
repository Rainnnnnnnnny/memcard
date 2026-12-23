# Changelog

All notable changes to MemCard (`memcard-ctx`) will be documented in this file.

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
