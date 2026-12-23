"""Request-local, read-only archive calls. Internal hops never become dialogue turns."""
import json

from episodic_ctx.llm.client import UpstreamLLMError

NAME = "episodic_unfold"


def native_tools(path, prepared, raw):
    if not prepared.auto_unfold:
        return raw
    fn = prepared.forwarded_payload["tools"][-1]["function"]
    if path == "messages":
        spec = {"name": NAME, "description": fn["description"], "input_schema": fn["parameters"]}
    else:
        spec = {"type": "function", **fn}
    return dict(raw, tools=[*raw["tools"], spec])


def _call(key, name, args):
    return {"type": "function", "id": key, "function": {"name": name, "arguments": args}}


def _calls(path, data):
    if path == "messages":
        return [_call(b["id"], b["name"], json.dumps(b["input"]))
                for b in data.get("content", []) if b.get("type") == "tool_use"]
    if path == "responses":
        return [_call(b["call_id"], b["name"], b["arguments"])
                for b in data.get("output", []) if b.get("type") == "function_call"]
    return [c for choice in data.get("choices", []) for c in choice.get("message", {}).get("tool_calls") or []]


def _valid(data):
    return (not data.get("error") and not data.get("incomplete_details")
            and data.get("status", "completed") == "completed"
            and data.get("stop_reason") in (None, "tool_use", "end_turn", "stop_sequence")
            and all(c.get("finish_reason") in (None, "stop", "tool_calls") for c in data.get("choices", [])))


def _stream_calls(path, lines):
    calls, arguments = {}, {}
    done = failed = False
    for line in lines:
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            if path == "chat/completions":
                failed |= done
                done = True
            continue
        try:
            event = json.loads(body)
        except ValueError:
            failed = True
            continue
        kind = event.get("type")
        failed |= done or "error" in event or kind in ("error", "response.incomplete", "response.failed")
        index = event.get("index", 0)
        if path == "messages":
            block = event.get("content_block") or {}
            delta = event.get("delta") or {}
            if block.get("type") == "tool_use":
                calls[index] = _call(block["id"], block["name"], json.dumps(block.get("input", {})))
            if delta.get("type") == "input_json_delta":
                arguments[index] = arguments.get(index, "") + delta["partial_json"]
            if kind == "message_delta":
                failed |= not _valid(delta)
            if kind == "message_stop":
                done = True
        elif path == "responses":
            index = event.get("output_index", 0)
            item = event.get("item") or {}
            if item.get("type") == "function_call":
                calls[index] = _call(item["call_id"], item["name"], item.get("arguments", ""))
                if kind == "response.output_item.done":
                    arguments.pop(index, None)
            if kind == "response.function_call_arguments.delta":
                arguments[index] = arguments.get(index, "") + event["delta"]
            if kind == "response.function_call_arguments.done":
                arguments[index] = event["arguments"]
            if kind == "response.completed":
                response = event["response"]
                failed |= not response or not _valid(response)
                final = _calls(path, response)
                if final:
                    calls = dict(enumerate(final))
                    arguments.clear()
                done = True
        else:
            failed |= not _valid(event)
            for choice in event.get("choices", []):
                for part in (choice.get("delta") or {}).get("tool_calls") or []:
                    key = (choice.get("index", 0), part.get("index", 0))
                    call = calls.setdefault(key, _call("", "", ""))
                    call["id"] += part.get("id") or ""
                    for field in ("name", "arguments"):
                        call["function"][field] += (part.get("function") or {}).get(field) or ""
    for key, text in arguments.items():
        calls[key]["function"]["arguments"] = text
    return list(calls.values()), done and not failed


def _extend(path, payload, calls, results):
    images = [img for result in results for img in result.pop("images", [])]
    if path == "messages":
        blocks = [{"type": "tool_use", "id": c["id"], "name": NAME,
                   "input": json.loads(c["function"]["arguments"])} for c in calls]
        outputs = [{"type": "tool_result", "tool_use_id": r["tool_call_id"], "content": r["content"]}
                   for r in results]
        for img in images:
            mime, data = img["image_url"]["url"].removeprefix("data:").split(";base64,", 1)
            outputs.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
        return dict(payload, messages=[*payload["messages"], {"role": "assistant", "content": blocks},
                                       {"role": "user", "content": outputs}])
    if path == "responses":
        items = [{"type": "function_call", "call_id": c["id"], **c["function"]} for c in calls]
        outputs = [{"type": "function_call_output", "call_id": r["tool_call_id"], "output": r["content"]}
                   for r in results]
        if images:
            outputs.append({"type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": img["image_url"]["url"]} for img in images]})
        return dict(payload, input=[*payload["input"], *items, *outputs])
    assistant = {"role": "assistant", "tool_calls": calls, "content": None}
    suffix = [{"role": "user", "content": images}] if images else []
    return dict(payload, messages=[*payload["messages"], assistant, *results, *suffix])


def next_payload(engine, prepared, path, payload, hop, *, data=None, lines=None):
    if not prepared.auto_unfold:
        return None
    try:
        calls, valid = _stream_calls(path, lines) if lines is not None else (_calls(path, data), _valid(data))
        if not any(c["function"]["name"] == NAME for c in calls):
            return None
        ids = {c["id"] for c in calls}
        if (not valid or len(ids) != len(calls) or not all(ids)
                or hop >= engine.config.orchestration.max_auto_unfold_hops):
            raise UpstreamLLMError("Incomplete or exhausted private tool request")
        results = engine.resolve_unfold_calls(prepared, calls)
        if not results:
            raise UpstreamLLMError("Mixed private and client tools cannot be executed together")
        return _extend(path, payload, calls, results)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise UpstreamLLMError("Malformed tool response") from exc


async def final_lines(engine, prepared, path, request):
    """Only opt-in tool requests need buffering: a call can follow arbitrary text."""
    payload = prepared.forwarded_payload
    hop = 0
    while True:
        stream = request(payload)
        if not prepared.auto_unfold:
            async for line in stream:
                yield line
            return
        lines = [line async for line in stream]
        payload = next_payload(engine, prepared, path, payload, hop, lines=lines)
        if payload is None:
            for line in lines:
                yield line
            return
        hop += 1
