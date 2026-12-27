# Contributing to MemCard

Thank you for your interest in contributing to **MemCard (`memcard-ctx`)**!
Bug reports, test cases, documentation improvements, UI polish, and new coding-agent harness adapters are always welcome.

For open-ended questions or roadmap ideas, please start a thread in [GitHub Discussions](https://github.com/Rainnnnnnnnny/memcard/discussions).

---

## Development Setup

Requirements:
- **Python 3.11+**
- **Git** (for Git branch/worktree scope tests)
- **Node.js 20+** (optional but recommended; enables the single-file `panel.html` DOM stub tests)

```bash
git clone https://github.com/Rainnnnnnnnny/memcard.git
cd memcard
python -m venv .venv
# Activate .venv, then:
pip install -e ".[dev]"
```

Run the full offline test suite (zero external API calls, zero writes to your real home directory):

```bash
pytest -q
```

Verify repository allowlist and privacy hygiene before opening a PR:

```bash
python scripts/sync_release.py --audit-dir .
```

---

## Six Locked Compatibility Gates

Every pull request must preserve MemCard's **6 locked compatibility gates** (enforced automatically in CI):

1. **MCP Tool Count**: `create_mcp_server()` with default `enable_mcp_app=False` must expose **strictly 8 tools** (`MCP_TOOL_NAMES`); only `--app` mode exposes 11 tools + `ui://memcard/panel.html`. New UI-only endpoints (such as `/search`) belong on the local HTTP router, not as extra default MCP tools.
2. **Legacy `doctor --json` Contract**: `memcard doctor --json` must preserve the exact **6 top-level `checks` keys**: `daemon`, `clis`, `hooks`, `recursion_breaker`, `backend`, `ledger`.
3. **Zero-CDN Safe `panel.html`**: `src/episodic_ctx/ui/panel.html` must remain a single offline HTML file containing **zero** occurrences of `innerHTML`, `http://`, `https://`, `prompt(`, `.classList`, or `.setAttribute(`, and strictly **one** `window.setInterval(pollOverview,5000)` polling loop. All dynamic rendering (including `<mark>` search highlighting) must use pure DOM APIs.
4. **Fast Stdlib-Only Hook Entry**: Top-level imports in `src/episodic_ctx/hook_entry.py` must remain **100% Python standard library** so host hook invocations incur zero Typer/Pydantic/FastAPI startup latency.
5. **Zero `await` Inside Transactions**: No `await` expression is allowed inside any `fold_transaction()` or `.transaction()` block (prevents SQLite write-lock stalls under concurrent async requests).
6. **Immutable `CODEX_HOOK_COMMANDS`**: The four registered Codex CLI hook commands in `CODEX_HOOK_COMMANDS` (`SessionStart`, `UserPromptSubmit`, `PreCompact`, `Stop`) must never be altered (preserves existing user `/hooks` trust approvals).

Run the dedicated gate checks locally:

```bash
pytest -q tests/test_v03_stage26_diagnostics_and_repair.py -k "test_compatibility_gates or test_cli_contract"
pytest -q tests/test_v03_stage241_live_ux_and_search.py -k "codex or compat"
```

---

## Compliance & Privacy Hard Boundaries

Contributions must never violate these architectural invariants:

- **Official interfaces only**: Only integrate with documented Plugins, Hooks, Rules, Skills, MCP / SEP-1865 MCP App, and unmodified host CLIs.
- **Zero credential handling**: Never read, copy, export, or relay host OAuth tokens, CSRF tokens, `auth.json`, or `state.vscdb`. Child processes must strip host internal auth env vars and set `MEMCARD_INTERNAL=1`.
- **Strict same-host isolation**: Never route one host's session to another host's subscription CLI.
- **Zero silent disk scanning**: Never scan user transcript directories automatically on startup or install.
- **Synthetic test data only**: Never commit real personal conversations, private workspace paths, API keys, or real user home paths in tests, docs, benchmarks, or screenshots.

---

## Bilingual Documentation & UI

- Keep [README.md](README.md) and [README.zh-CN.md](README.zh-CN.md) in sync when adding user-facing CLI flags, host capabilities, or workflow changes.
- Any user-visible strings added to `src/episodic_ctx/ui/panel.html` or `src/episodic_ctx/diagnostics/` must provide both English and Simplified Chinese translations.

---

## Pull Request Checklist

- [ ] All tests pass offline (`pytest -q`).
- [ ] All 6 locked compatibility gates pass.
- [ ] Privacy & allowlist audit passes (`python scripts/sync_release.py --audit-dir .`).
- [ ] New behavior includes synthetic unit/integration tests.
- [ ] User-facing changes update `README.md`, `README.zh-CN.md`, and `CHANGELOG.md` as appropriate.
