"""Local OpenAI-compatible streaming transparent proxy server (FastAPI)."""

from episodic_ctx.proxy.server import create_app

__all__ = ["create_app"]
