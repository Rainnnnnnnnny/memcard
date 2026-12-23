"""Base HarnessAdapter protocol and Anti-Self-Echo context stripping helpers."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from episodic_ctx.models import HarnessKind, Turn

MEMCARD_CONTEXT_START = "<!-- MEMCARD_CONTEXT_START -->"
MEMCARD_CONTEXT_END = "<!-- MEMCARD_CONTEXT_END -->"

_LEADING_SPACE = re.compile(r"\s*")


def strip_memcard_context(text: str) -> str:
    """Strip complete leading packets only. A nested start invalidates a truncated packet."""
    if not text or MEMCARD_CONTEXT_START not in text:
        return text
    pos = 0
    while True:
        start = _LEADING_SPACE.match(text, pos).end()
        if not text.startswith(MEMCARD_CONTEXT_START, start):
            break
        body = start + len(MEMCARD_CONTEXT_START)
        end = text.find(MEMCARD_CONTEXT_END, body)
        if end < 0 or text.find(MEMCARD_CONTEXT_START, body, end) >= 0:
            break
        content = text[body:end]
        # Older adapters joined an inline echo directly to the next user message.
        if "\n" in content and not (content.lstrip().startswith("[MEMCARD ") and content.endswith("\n")):
            break
        pos = end + len(MEMCARD_CONTEXT_END)
    return text[pos:].strip() if pos else text


@dataclass(frozen=True)
class IncrementalParseResult:
    turns: list[Turn]
    new_offset: int
    compaction_detected: bool = False
    warnings: list[str] = field(default_factory=list)
    host_total_tokens: int = 0
    host_delta_tokens: int = 0
    compact_offset: int = 0
    host_context_tokens: int = 0
    transcript_truncated: bool = False
    observed_compact_offset: int = 0
    host_context_window: int = 0
    host_model: str = ""


@dataclass(frozen=True)
class InstallResult:
    harness: HarnessKind
    installed: bool
    changed_files: list[str] = field(default_factory=list)
    backup_files: list[str] = field(default_factory=list)
    message: str = ""


class HarnessAdapter(ABC):
    """Thin protocol translator for a Coding Harness (incremental parser + hook formatting + installer)."""

    harness: HarnessKind

    @abstractmethod
    def detect(self) -> tuple[bool, str]:
        """Return `(detected, detail)` checking whether this harness is installed locally."""

    @abstractmethod
    def parse_incremental_turns(
        self,
        transcript_path: Path,
        *,
        session_id: str,
        start_offset: int = 0,
        start_turn_id: int = 1,
        cjk_factor: float = 0.75,
    ) -> IncrementalParseResult:
        """Read newly appended complete JSONL lines starting at `start_offset` (tolerant of partial tail)."""

    @abstractmethod
    def format_session_start_stdout(self, inject_text: str) -> str:
        """Format `SessionStart` injection text according to host CLI hook stdout protocol."""

    @abstractmethod
    def install(self, *, dry_run: bool = False, **options: Any) -> InstallResult:
        """Non-destructively install hooks + MCP config (with `.memcard.bak` backup & idempotency)."""

    @abstractmethod
    def uninstall(self, *, dry_run: bool = False) -> InstallResult:
        """Cleanly remove MemCard hook & MCP entries without disturbing user custom settings."""


def ag_compaction(event):
    kind = str(event.get("type")).lower()
    if kind == "system_message":
        text = str(event.get("content", ""))
        return "MEMCARD_CONTEXT_START" not in text and any(
            marker in text.lower() for marker in ("compacted", "running_summary"))
    return kind == "planner_response" and any(
        isinstance(call, dict) and call.get("name") == "update_running_summary"
        for call in event.get("tool_calls") or [])


def parse_log(path,sid,offset,turn_id,factor, *, snapshot=None):
    from io import BytesIO
    import json
    from episodic_ctx.models import estimate_tokens

    turns,warnings = [],[]
    compact = False
    compact_offset = 0
    window, model = 0, ""
    context_tokens = pending_context_tokens = 0
    total = delta = pending_delta = 0

    def tokens(data, *keys):
        for key in keys:
            if not isinstance(data, dict):
                return 0
            data = data.get(key)
        return data if type(data) is int and data > 0 else 0

    user,assistant,raw,tools = "",[],[],[]
    pending = None
    last = None

    def finish():
        nonlocal user,assistant,raw,tools,pending
        if user or assistant or tools:
            answer = "\n".join(assistant)
            prose = estimate_tokens(user+"\n"+answer,cjk_factor=factor)
            io = sum(estimate_tokens(json.dumps(x,ensure_ascii=False),cjk_factor=factor) for x in tools)
            turns.append(Turn(session_id=sid,turn_id=turn_id+len(turns),user_content=user,
                assistant_content=answer,raw_messages=raw,has_tool_calls=bool(tools),
                prose_token_estimate=prose,io_token_estimate=io,token_estimate=prose+io))
        user,assistant,raw,tools,pending = "",[],[],[],None

    if snapshot is None and not path.is_file():
        return IncrementalParseResult([],offset,warnings=["missing transcript"])
    truncated = (path.stat().st_size if snapshot is None else len(snapshot)) < offset
    cursor = 0 if truncated else offset
    with (path.open("rb") if snapshot is None else BytesIO(snapshot)) as stream:
        stream.seek(cursor)
        for line in stream:
            if not line.endswith(b"\n"):
                break
            start = cursor
            cursor += len(line)
            try:
                event = json.loads(line)
            except (ValueError,UnicodeError):
                warnings.append(f"invalid JSON at {start}")
                continue
            if not isinstance(event,dict):
                continue
            kind = event.get("type")
            ag_kind = str(kind).lower()
            before_metadata = window, model
            if kind in ("session_meta", "turn_context"):
                meta = event.get("payload")
            elif kind == "event_msg":
                payload = event.get("payload")
                meta = payload.get("info") if isinstance(payload, dict) and payload.get("type") == "token_count" else None
            else:
                meta = event if ag_kind == "planner_response" else event.get("message")
            if isinstance(meta, dict):
                name = meta.get("model")
                if isinstance(name, str) and name.strip():
                    if model and model != name.strip():
                        window = 0  # A previous model's window is no longer evidence.
                    model = name.strip()
                for key in ("model_context_window", "context_window", "max_context_tokens"):
                    value = meta.get(key)
                    if isinstance(value, int) and 4096 <= value <= 10_000_000:
                        window = value
                        break
            boundary = (event.get("isCompactSummary") or event.get("subtype") == "compact_boundary"
                        or kind in ("compacted", "context_compacted", "compact_boundary"))
            if boundary:
                compact, context_tokens = True, 0
            compact_step = ag_compaction(event)
            if compact_step:
                context_tokens = 0
                compact, compact_offset = True, cursor
            if ag_kind in ("system_message", "error_message"):
                continue
            if ag_kind == "generic":
                if not (user or assistant or tools) or not event.keys() & {"content","error","exit_code"}:
                    continue
                event = dict(event, type="tool_result")
            if kind == "token_usage_record":
                total = max(total, tokens(event, "payload", "thread_token_usage", "total_tokens"))
                continue
            item = event.get("payload") if kind in ("response_item","event_msg") else event.get("message",event)
            if isinstance(item,str):
                item = {"content":item}
            if not isinstance(item,dict):
                continue
            typ = item.get("type")
            if kind == "event_msg" and typ == "token_count":
                context_tokens = tokens(item, "info", "last_token_usage", "total_tokens") or context_tokens
                total = max(total, tokens(item, "info", "total_token_usage", "total_tokens"))
                continue
            before_delta, before_context = delta, context_tokens
            if item is event.get("message") and isinstance(item.get("usage"), dict):
                delta += sum(tokens(item["usage"], key) for key in (
                    "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"))
            if boundary or typ in ("compacted", "context_compacted", "compact_boundary"):
                context_tokens = 0
                compact = True
                continue
            role = {"user_message":"user","agent_message":"assistant"}.get(typ,item.get("role",kind))
            content = item.get("content",item.get("message",""))
            if ag_kind == "user_input":
                role = "user"
            elif ag_kind == "planner_response":
                role = "assistant"
                content = event.get("content") or event.get("response") or event.get("text", "")
                delta += sum(tokens(event,k) for k in ("input_tokens","output_tokens","cache_read_tokens"))
            elif ag_kind == "generic":
                content = [event]
            if not compact_step and delta > before_delta:
                context_tokens = delta - before_delta
            if typ in ("function_call","function_call_output","custom_tool_call","custom_tool_call_output"):
                content = [item]
            blocks = content if isinstance(content,list) else [content]
            texts,actions = [],[]
            if ag_kind == "planner_response":
                actions.extend(dict(call, type="tool_use", input=call.get("args"))
                               for call in event.get("tool_calls") or [] if isinstance(call,dict))
            for block in blocks:
                if isinstance(block,str):
                    texts.append(block)
                elif isinstance(block,dict):
                    if block.get("type") in ("tool_use","tool_result","function_call","function_call_output",
                                             "custom_tool_call","custom_tool_call_output"):
                        actions.append(block)
                    elif isinstance(block.get("text"),str):
                        texts.append(block["text"])
            text = strip_memcard_context("\n".join(texts)).strip()
            if role=="user" and (text.startswith("<environment_context>") or "environments.environment_context" in
                    ((item.get("internal_chat_message_metadata_passthrough") or {}).get("content_item_kinds") or [])):
                text = ""
            if role in ("user","assistant") and text:
                if last and last[:2]==(role,text) and last[2]!=kind:
                    continue
                last = role,text,kind
                if role=="user":
                    finish()
                    user,pending = text,start
                    pending_metadata = before_metadata
                    pending_delta = before_delta
                    pending_context_tokens = before_context
                    pending_compaction = compact, compact_offset
                else:
                    assistant.append(text)
                raw.append({"role":role,"content":text})
            if actions:
                tools.extend(actions)
                for action in actions:
                    call_id = action.get("id") or action.get("call_id") or action.get("tool_use_id")
                    if action["type"] in ("tool_result","function_call_output","custom_tool_call_output"):
                        raw.append(dict(role="tool",tool_call_id=call_id,original=action,
                                        content=action.get("output",action.get("content",""))))
                    else:
                        fn = dict(name=action.get("name","tool"),arguments=action.get("arguments",action.get("input")))
                        raw.append(dict(role="assistant",tool_calls=[dict(id=call_id,function=fn)],original=action))
    # Antigravity needs immediate recovery even when token accounting
    # must rewind an incomplete user turn and replay it later.
    observed_compact_offset = compact_offset
    if pending is not None and not assistant and not tools:
        compact, compact_offset = pending_compaction
        window, model = pending_metadata
        context_tokens = pending_context_tokens
        cursor = pending
        delta = pending_delta  # Replayed lines must not contribute twice.
    else:
        finish()
    return IncrementalParseResult(turns, cursor, compact, warnings, total, delta, compact_offset,
                                  context_tokens, truncated, observed_compact_offset, window, model)


def update_files(harness,files,install,dry_run):
    import shutil
    from episodic_ctx.storage.file_ledger import _atomic_write_text
    changed,backups = [],[]
    for path,text in files.items():
        if (path.read_text(encoding="utf-8-sig") if path.exists() else "")==text:
            continue
        changed.append(str(path))
        backup = path.with_name(path.name+".memcard.bak")
        if path.exists() and not backup.exists():
            backups.append(str(backup))
            if not dry_run:
                shutil.copy2(path,backup)
        if not dry_run:
            _atomic_write_text(path,text)
    return InstallResult(harness,install,changed,backups,"preview" if dry_run else "updated" if changed else "unchanged")


def load_json(path):
    import json
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def owned_http_hook(hook, suffix):
    """A generic loopback endpoint alone does not identify a MemCard hook."""
    import re
    return (hook.get("type") == "http" and isinstance(hook.get("headers"), dict)
            and "X-MemCard-Token" in hook["headers"]
            and bool(re.fullmatch(r"http://127\.0\.0\.1:[0-9]+" + re.escape(suffix),
                                  str(hook.get("url")))))


def hook_config(path,commands,install,http_url=None,token=None):
    import json
    data = load_json(path)
    hooks = data.setdefault("hooks",{})
    for event,command in commands.items():
        suffix = "/internal/hook/"+command.split()[-1]
        groups = []
        for group in hooks.get(event,[]):
            entries = group.get("hooks",[])
            remaining = [h for h in entries if h.get("command") != command and not
                         (command.startswith("memcard hook claude ") and owned_http_hook(h, suffix))]
            if remaining or not entries:
                groups.append(dict(group,hooks=remaining) if entries else group)
        if install:
            entry = {"type":"command","command":command}
            if http_url:
                entry = {"type":"http","url":http_url.rstrip("/")+suffix,
                         "headers":{"X-MemCard-Token":token or ""}}
            if event=="PreCompact":
                entry["timeout"] = 60
            elif event=="SessionStart":
                entry["timeout"] = 15
            groups.append({"hooks":[entry]})
        if groups:
            hooks[event] = groups
        else:
            hooks.pop(event,None)
    if not hooks:
        data.pop("hooks",None)
    return json.dumps(data,indent=2,ensure_ascii=False)+"\n"
