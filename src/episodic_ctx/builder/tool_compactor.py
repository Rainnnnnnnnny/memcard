"""Lossless logical turns and a separate, disposable prompt view."""
import json
from copy import deepcopy
from dataclasses import dataclass, field

from episodic_ctx.models import Turn, estimate_tokens, extract_text_content


@dataclass
class ParsedConversation:
    system_messages: list[dict] = field(default_factory=list)
    completed_turns: list[Turn] = field(default_factory=list)
    trailing_user_text: str | None = None
    in_progress_messages: list[dict] = field(default_factory=list)
    is_mid_tool_loop: bool = False


def measure(messages, cjk_factor=0.75):
    prose = io = 0
    for m in messages:
        content = m.get("content")
        text = extract_text_content(content)
        if m["role"] == "tool":
            io += estimate_tokens(text, cjk_factor=cjk_factor)
        else:
            prose += estimate_tokens(text, cjk_factor=cjk_factor)
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") != "text":
                    io += estimate_tokens(json.dumps(block, ensure_ascii=False), cjk_factor=cjk_factor)
        if m.get("following_content"):
            extra, media = measure([{"role": "user", "content": m["following_content"]}], cjk_factor)
            prose += extra
            io += media
        if m.get("tool_calls"):
            io += estimate_tokens(json.dumps(m["tool_calls"], ensure_ascii=False), cjk_factor=cjk_factor)
    return prose, io


def split_conversation_into_turns(messages, *, cjk_factor=0.75) -> ParsedConversation:
    result = ParsedConversation()
    pending = result.in_progress_messages
    outstanding = set()
    for m in messages:
        role = m["role"]
        if role in ("system", "developer") and not pending and not result.completed_turns:
            result.system_messages.append(m)
            continue
        if m.get("function_call"):
            raise ValueError("Legacy function_call")
        if role == "user" and not pending:
            pending.append(m)
        elif role == "tool" and m.get("tool_call_id") in outstanding:
            outstanding.remove(m["tool_call_id"])
            pending.append(m)
        elif role == "assistant" and pending and not outstanding:
            pending.append(m)
            if m.get("tool_calls"):
                outstanding = {c["id"] for c in m["tool_calls"]}
                if len(outstanding) != len(m["tool_calls"]):
                    raise ValueError("Duplicate tool call IDs")
                continue
            prose, io = measure(pending, cjk_factor)
            result.completed_turns.append(Turn(
                session_id="incoming", turn_id=len(result.completed_turns) + 1,
                user_content=extract_text_content(pending[0].get("content")),
                assistant_content=extract_text_content(m.get("content")),
                raw_messages=list(pending), has_tool_calls=len(pending) > 2,
                token_estimate=prose + io, prose_token_estimate=prose, io_token_estimate=io,
            ))
            pending.clear()
        else:
            raise ValueError("Unsupported or unpaired conversation")
    if outstanding:
        raise ValueError("Incomplete tool results")
    if pending:
        result.trailing_user_text = extract_text_content(pending[0].get("content"))
        result.is_mid_tool_loop = len(pending) > 1
    return result


def compact_active_turns_if_needed(turns, ledger, session_id, *, io_watermark, stub_after_turns,
                                   min_chars, cjk_factor=0.75):
    if len(turns) <= stub_after_turns or sum(t.io_token_estimate for t in turns) < io_watermark:
        return turns
    view = list(turns)
    for idx, turn in enumerate(turns[:-stub_after_turns]):
        if not turn.raw_messages:
            continue
        messages = deepcopy(turn.raw_messages)
        tools = {c["id"]: c["function"]["name"] for m in messages for c in m.get("tool_calls") or []}
        total_output = sum(len(extract_text_content(m.get("content"))) for m in messages if m["role"] == "tool")
        for m in messages:
            content = m.get("content")
            if m["role"] == "tool":
                name = tools.get(m.get("tool_call_id"), m.get("name", "unknown"))

                if total_output >= min_chars and content:
                    # Store the complete result as one object, preserving block boundaries.
                    blob = ledger.save_blob(session_id, {"type": "tool", "tool": name, "content": content})
                    text = extract_text_content(content)
                    preview = " ".join(text[:120].split())
                    m["content"] = (f'[ARCHIVED TOOL OUTPUT: {blob} | tool={name} | {len(text)} chars | '
                                    f'preview: "{preview}" | use /unfold {blob}]')
                    content = None
            for parts in (content, m.get("following_content")):
                if not isinstance(parts, list):
                    continue
                for i, block in enumerate(parts):
                    if not isinstance(block, dict) or block.get("type") != "image_url":
                        continue
                    image = block["image_url"]
                    url = image if isinstance(image, str) else image["url"]
                    if url.startswith("data:image/") and ";base64," in url and len(url) >= min_chars:
                        mime, data = url[5:].split(";base64,", 1)
                        size = len(data.rstrip("=")) * 3 // 4
                        blob = ledger.save_blob(session_id, {"type": "image", "mime": mime, "content": block})
                        parts[i] = {"type": "text", "text": f"[ARCHIVED IMAGE: {blob} | mime={mime} | {size} bytes | use /unfold {blob}]"}
        prose, io = measure(messages, cjk_factor)
        view[idx] = turn.model_copy(update={"raw_messages": messages, "io_token_estimate": io,
                                            "token_estimate": prose + io})
    return view
