"""OpenAI Chat Completions wire format."""
import json
import time
import uuid
from typing import Any
from collections.abc import AsyncIterator

from episodic_ctx.models import extract_text_content
from .base import CanonicalRequest, ProtocolAdapter


def _build_synthetic_completion(model: str, content: str) -> dict[str, Any]:
    now = int(time.time())
    return {
        "id": f"chatcmpl-episodic-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": now,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


async def _synthetic_sse_stream(model: str, content: str) -> AsyncIterator[bytes]:
    now = int(time.time())
    cmpl_id = f"chatcmpl-episodic-{uuid.uuid4().hex[:12]}"
    first_chunk = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": now,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
    }
    final_chunk = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": now,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


def _extract_choice_text(completion_json: dict[str, Any]) -> str:
    choices = completion_json.get("choices") or []
    if not choices or not isinstance(choices, list):
        return ""
    msg = choices[0].get("message") or {}
    return extract_text_content(msg.get("content"))


class OpenAIChatAdapter(ProtocolAdapter):
    path = "chat/completions"

    def parse_request(self, raw_payload):
        return CanonicalRequest(raw_payload["messages"], raw_payload.get("model"), bool(raw_payload.get("stream")))

    def render_upstream_payload(self, raw_payload, built_context):
        return dict(raw_payload, messages=built_context.messages)

    extract_assistant_text = staticmethod(_extract_choice_text)
    build_synthetic_response = staticmethod(_build_synthetic_completion)
    build_synthetic_stream = staticmethod(_synthetic_sse_stream)
