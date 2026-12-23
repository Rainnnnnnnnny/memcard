"""Anthropic Messages block conversion and cache boundary placement."""
import json
import uuid

from .base import CanonicalRequest, ProtocolAdapter, event, partition
from episodic_ctx.models import extract_text_content


def _incoming(blocks):
    if isinstance(blocks, str):
        return blocks
    content = []
    for b in blocks:
        if b["type"] == "text":
            content.append({"type": "text", "text": b["text"]})
        elif b["type"] == "image" and b["source"]["type"] == "base64":
            src = b["source"]
            url = f"data:{src['media_type']};base64,{src['data']}"
            content.append({"type": "image_url", "image_url": {"url": url}})
        else:
            raise ValueError("Unsupported Anthropic content block")
    return content


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    result = []
    for b in content or []:
        if b["type"] == "text":
            result.append({"type": "text", "text": b["text"]})
        elif b["type"] == "image_url":
            mime, data = b["image_url"]["url"].removeprefix("data:").split(";base64,", 1)
            result.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
        else:
            raise ValueError("Unsupported stored block")
    return result


class AnthropicMessagesAdapter(ProtocolAdapter):
    path = "messages"

    def parse_request(self, raw_payload):
        messages = []
        system = raw_payload.get("system")
        if system:
            for b in ([{"type": "text", "text": system}] if isinstance(system, str) else system):
                messages.append({"role": "system", "content": b["text"]})
        for m in raw_payload["messages"]:
            role, content = m["role"], m["content"]
            if role not in ("assistant", "user"):
                raise ValueError("Unsupported role")
            if isinstance(content, str):
                messages.append({"role": role, "content": content})
                continue
            calls, regular, results = [], [], []
            for b in content:
                if b["type"] == "tool_use" and role == "assistant":
                    calls.append({"type": "function", "id": b["id"], "function": {
                        "name": b["name"], "arguments": json.dumps(b["input"], ensure_ascii=False)}})
                elif b["type"] == "tool_result" and role == "user":
                    result = {"role": "tool", "tool_call_id": b["tool_use_id"],
                              "content": _incoming(b.get("content", ""))}
                    if "is_error" in b:
                        result["is_error"] = b["is_error"]
                    results.append(result)
                else:
                    regular.append(b)
            messages.extend(results)
            if regular or calls:
                item = {"role": role, "content": _incoming(regular)}
                if calls:
                    item["tool_calls"] = calls
                if results:
                    results[-1]["following_content"] = item["content"]
                else:
                    messages.append(item)
        return CanonicalRequest(messages, raw_payload.get("model"), bool(raw_payload.get("stream")))

    def render_upstream_payload(self, raw_payload, built_context):
        static, dynamic = partition(built_context)
        system = [{"type": "text", "text": extract_text_content(m["content"])} for m in static if m["content"]]
        if system:
            # Pair mode appends an artificial acknowledgement after the ledger.
            marker = -2 if len(system) >= 2 and static[-1]["role"] == "assistant" else -1
            system[marker]["cache_control"] = {"type": "ephemeral"}
        messages = []
        for m in dynamic:
            role = "assistant" if m["role"] == "assistant" else "user"
            if m["role"] == "tool":
                content = m["content"]
                result = {"type": "tool_result", "tool_use_id": m["tool_call_id"],
                          "content": content if isinstance(content, str) else _blocks(content)}
                if "is_error" in m:
                    result["is_error"] = m["is_error"]
                blocks = [result, *_blocks(m.get("following_content"))]
            else:
                blocks = _blocks(m.get("content"))
                for c in m.get("tool_calls") or []:
                    fn = c["function"]
                    blocks.append({"type": "tool_use", "id": c["id"], "name": fn["name"],
                                   "input": json.loads(fn["arguments"])})
            if not blocks:
                continue
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": blocks})
        if not messages or messages[0]["role"] != "user":
            raise ValueError("Expected a leading user message")
        return dict(raw_payload, system=system, messages=messages)

    def extract_assistant_text(self, response_json):
        return "".join(b["text"] for b in response_json["content"] if b["type"] == "text")

    def build_synthetic_response(self, model, text):
        return {"id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant", "model": model,
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}}

    async def build_synthetic_stream(self, model, text):
        msg = self.build_synthetic_response(model, text)
        yield event("message_start", message=dict(msg, content=[], stop_reason=None))
        yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
        yield event("content_block_delta", index=0, delta={"type": "text_delta", "text": text})
        yield event("content_block_stop", index=0)
        yield event("message_delta", delta={"stop_reason": "end_turn", "stop_sequence": None}, usage={"output_tokens": 0})
        yield event("message_stop")
