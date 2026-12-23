"""Pluggable compute backends for MemCard Gatekeeper (When) and Consolidator (What).

Locked design constraints:
- Subscription-first zero-extra-key drivers: ClaudeCliBackend, CodexCliBackend.
- BYOK drivers: ByokHttpBackend (OpenAI-compatible + native Anthropic Messages + Ollama).
- Every headless CLI invocation MUST inject `MEMCARD_INTERNAL=1`, isolate an empty neutral `cwd`,
  disable/minimize thinking & tools/MCP, and pipe prompts over UTF-8 `stdin` (Windows argv safety).
"""

from episodic_ctx.llm.backends.antigravity import AntigravityBackend
from episodic_ctx.llm.backends.base import (
    MEMCARD_INTERNAL_ENV,
    BackendError,
    BackendJSONResult,
    BackendProbeResult,
    LLMBackend,
    ensure_neutral_cwd,
    format_messages_for_cli,
    resolve_cli_argv,
    resolve_cli_binary,
)
from episodic_ctx.llm.backends.byok_http import ByokHttpBackend, LegacyClientBackendAdapter
from episodic_ctx.llm.backends.claude_cli import ClaudeCliBackend
from episodic_ctx.llm.backends.codex_cli import CodexCliBackend
from episodic_ctx.llm.backends.factory import create_backend

__all__ = [
    "MEMCARD_INTERNAL_ENV",
    "AntigravityBackend",
    "BackendError",
    "BackendJSONResult",
    "BackendProbeResult",
    "LLMBackend",
    "ByokHttpBackend",
    "LegacyClientBackendAdapter",
    "ClaudeCliBackend",
    "CodexCliBackend",
    "create_backend",
    "ensure_neutral_cwd",
    "format_messages_for_cli",
    "resolve_cli_argv",
    "resolve_cli_binary",
]
