"""Thin protocol adapters for Coding Harnesses (Claude Code, OpenAI Codex, and Antigravity)."""

from episodic_ctx.harnesses.antigravity import (
    ANTIGRAVITY_ALLOWED_PLUGIN_KEYS,
    ANTIGRAVITY_HOOK_COMMANDS,
    ANTIGRAVITY_PLUGIN_NAME,
    AntigravityAdapter,
)
from episodic_ctx.harnesses.base import (
    MEMCARD_CONTEXT_END,
    MEMCARD_CONTEXT_START,
    HarnessAdapter,
    strip_memcard_context,
)
from episodic_ctx.harnesses.claude_code import ClaudeCodeAdapter
from episodic_ctx.harnesses.codex import CODEX_HOOK_COMMANDS, CodexAdapter
from episodic_ctx.harnesses.git_context import GitContext, detect_git_context, get_git_dirty_files

__all__ = [
    "MEMCARD_CONTEXT_START",
    "MEMCARD_CONTEXT_END",
    "strip_memcard_context",
    "HarnessAdapter",
    "AntigravityAdapter",
    "ANTIGRAVITY_PLUGIN_NAME",
    "ANTIGRAVITY_HOOK_COMMANDS",
    "ANTIGRAVITY_ALLOWED_PLUGIN_KEYS",
    "ClaudeCodeAdapter",
    "CodexAdapter",
    "CODEX_HOOK_COMMANDS",
    "GitContext",
    "detect_git_context",
    "get_git_dirty_files",
]
