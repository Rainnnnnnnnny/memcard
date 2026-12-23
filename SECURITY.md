# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.3.x` | Yes |
| `< 0.3.0` | No |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub Issues or Discussions.**

Report suspected vulnerabilities privately via **GitHub Security Advisories**:

- https://github.com/Rainnnnnnnnny/memcard/security/advisories/new

Please include:
1. A clear description of the vulnerability and affected component (Daemon HTTP API, Hook adapter, MCP Server, `/ui` panel, `doctor --fix`, or BYOK proxy).
2. Minimal reproduction steps on a synthetic project.
3. Your MemCard version (`memcard version`), Python version, and operating system.
4. Any suggested mitigation or patch if you have one.

You can expect an initial acknowledgment through the private advisory thread, and we will coordinate disclosure once a fix is released.

---

## Security & Privacy Model

MemCard is designed as a **local-first, zero-credential, white-box** memory engine:

- **Loopback-Only Local Daemon**: Binds strictly to `127.0.0.1` (default port `8787`, scanning `8788..8799`). Never listens on `0.0.0.0`.
- **Per-Install Local CSRF Protection**: All mutating `/api/v1/*` and `/internal/*` endpoints require the per-installation `X-MemCard-Token` stored in `~/.memcard/local.token` (`0600` on POSIX).
- **Zero-CDN, Pure-DOM `/ui`**: `panel.html` serves with `X-Frame-Options: DENY` and `Cache-Control: no-store`, loads zero external scripts/styles/fonts, and forbids `innerHTML` to prevent DOM XSS from untrusted ledger content.
- **Zero Host Credential Access**: MemCard never reads, exports, or relays host OAuth tokens, CSRF tokens, `auth.json`, or `state.vscdb`, strips host internal auth environment variables from child processes, and sets `MEMCARD_INTERNAL=1` to break hook recursion loops.
- **Safe Repair Allowlist**: `memcard doctor --fix` only runs audited, idempotent allowlisted repairs — it never installs unconfigured hosts, never mutates `CODEX_HOOK_COMMANDS`, and never edits or deletes user memory cards, archives, canon, or tasks.
- **Redacted Support Bundles**: `memcard doctor --bundle` strips local usernames, home/project paths, tokens, API keys, and omits all conversation/card text. Always review a bundle before sharing if you have custom environment requirements.
