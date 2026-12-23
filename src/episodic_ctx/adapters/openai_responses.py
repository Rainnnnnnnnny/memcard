"""OpenAI Responses item conversion."""
import time
import uuid

from .base import CanonicalRequest, ProtocolAdapter, event, partition
from episodic_ctx.models import extract_text_content


def _canonical(content):
    if isinstance(content, str):
        return content
    blocks = []
    for b in content:
        if b["type"] in ("input_text", "output_text", "text"):
            blocks.append({"type": "text", "text": b["text"]})
        elif b["type"] == "input_image":
            blocks.append({"type": "image_url", "image_url": {"url": b["image_url"], "detail": b.get("detail", "auto")}})
        else:
            raise ValueError("Unsupported input block")
    return blocks


def _content(content, role):
    if isinstance(content, str):
        return content
    blocks = []
    for b in content:
        if b["type"] == "image_url":
            image = b["image_url"]
            blocks.append({"type": "input_image", "image_url": image["url"], "detail": image.get("detail", "auto")})
        elif b["type"] == "text":
            blocks.append({"type": "output_text" if role == "assistant" else "input_text", "text": b["text"]})
        else:
            raise ValueError("Unsupported stored content")
    return blocks


class OpenAIResponsesAdapter(ProtocolAdapter):
    path = "responses"

    def parse_request(self, raw_payload):
        messages = []
        if raw_payload.get("instructions"):
            messages.append({"role": "system", "content": raw_payload["instructions"]})
        items = raw_payload["input"]
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        for item in items:
            kind = item.get("type", "message")
            if kind == "message":
                messages.append({"role": item["role"], "content": _canonical(item["content"])})
            elif kind == "function_call":
                if not messages or messages[-1]["role"] != "assistant":
                    messages.append({"role": "assistant", "content": None})
                messages[-1].setdefault("tool_calls", []).append({
                    "type": "function", "id": item["call_id"],
                    "function": {"name": item["name"], "arguments": item["arguments"]}})
            elif kind == "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": _canonical(item["output"])})
            else:
                raise ValueError("Unsupported Responses item")
        return CanonicalRequest(messages, raw_payload.get("model"), bool(raw_payload.get("stream")))

    def render_upstream_payload(self, raw_payload, built_context):
        static, dynamic = partition(built_context)
        items = []
        for m in dynamic:
            role = m["role"]
            if role == "tool":
                items.append({"type": "function_call_output", "call_id": m["tool_call_id"],
                              "output": _content(m["content"], role)})
                continue
            if m.get("content") or not m.get("tool_calls"):
                items.append({"type": "message", "role": role, "content": _content(m["content"], role)})
            for call in m.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
        payload = dict(raw_payload, input=items)
        if static:
            payload["instructions"] = "\n\n".join(extract_text_content(m["content"]) for m in static)
        return payload

    def extract_assistant_text(self, response_json):
        return response_json.get("output_text") or "".join(
            b["text"] for item in response_json.get("output", []) for b in item.get("content", [])
            if b["type"] in ("text", "output_text"))

    def build_synthetic_response(self, model, text):
        return {"id": "resp_" + uuid.uuid4().hex, "object": "response", "created_at": int(time.time()),
                "model": model, "status": "completed", "output_text": text, "output": [
                    {"type": "message", "role": "assistant", "status": "completed", "id": "msg_" + uuid.uuid4().hex,
                     "content": [{"type": "output_text", "text": text, "annotations": []}]}]}

    async def build_synthetic_stream(self, model, text):
        response = self.build_synthetic_response(model, text)
        item = response["output"][0]
        part = item["content"][0]
        start = dict(response, output=[], output_text="", status="in_progress")
        indexes = {"item_id": item["id"], "output_index": 0, "content_index": 0}
        yield event("response.created", response=start, sequence_number=0)
        yield event("response.in_progress", response=start, sequence_number=1)
        yield event("response.output_item.added", output_index=0, item=dict(item, content=[], status="in_progress"), sequence_number=2)
        yield event("response.content_part.added", **indexes, part=dict(part, text=""), sequence_number=3)
        yield event("response.output_text.delta", **indexes, delta=text, sequence_number=4)
        yield event("response.output_text.done", **indexes, text=text, sequence_number=5)
        yield event("response.content_part.done", **indexes, part=part, sequence_number=6)
        yield event("response.output_item.done", output_index=0, item=item, sequence_number=7)
        yield event("response.completed", response=response, sequence_number=8)
