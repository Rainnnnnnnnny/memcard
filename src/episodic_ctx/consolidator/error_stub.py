"""Compact tool evidence with a bounded, error-first view of long logs."""
from collections import deque
import json
import re

from episodic_ctx.models import extract_text_content

REJECTION_RULE = ("凡前文尝试过、因报错/不支持而改道或已被替代的方案，一律归入 rejected"
                  "（附简短报错归因），严禁误列入 open_questions 或 pending_tasks；"
                  "拿不准是否仍需做时宁可不建待办。")

_SIGNAL = re.compile(
    r"Traceback \(most recent call last\)|\b(?:\w*(?:Exception|Error):|AssertionError|TypeError|"
    r"ValueError|PermissionError|Access is denied|FAILED\b|HTTP(?:/[\d.]+)?\s+[45]\d\d\b|"
    r"status(?: code)?[: =]+[45]\d\d\b|(?:(?:Command|Process) exited with code|exit[ _]code)[: =\s]+-?[1-9]\d*)"
    r"|报错|异常|失败|不支持", re.I)


_ZERO_FAIL = re.compile(r"(?:没有|无)(?:报错|异常)|\b(?:no|0)\s+errors?\b|\b0\s+failed\b|(?<!\d)0\s*失败|零\s*失败", re.I)
_META_SIGNAL = re.compile(r"Traceback |(?:exit_code|status_code|returncode)=|is_error:|status:")
_READONLY_FILE_TOOLS = frozenset({
    "read_file", "view_file", "view_file_outline", "view_code_item",
    "list_dir", "find_by_name", "grep_search", "read",
})
_READONLY_HEADER_RE = re.compile(
    r"^(?:(?:Created At|Completed At):[^\n]*\n){0,2}(?:Showing lines \d+-\d+ of \d+|Partial read \(lines \d+-\d+ of \d+\))"
)
_NUMBERED_LINE_RE = re.compile(r"^\s*\d+[:→\t]")


def _match_line_signal(line: str):
    cleaned = _ZERO_FAIL.sub(lambda m: " " * len(m.group(0)), line)
    return _SIGNAL.search(cleaned)


def _structured_signals(value):
    if isinstance(value, list):
        for part in value:
            yield from _structured_signals(part)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in ("exit_code", "returncode", "status_code") and type(item) is int:
                if item and (key != "status_code" or not 200 <= item < 400):
                    yield f"{key}={item}"
            elif (key == "is_error" and item is True) or (key == "error" and item):
                yield f"{key}: {item}"[:300]
            elif key == "status" and isinstance(item, str) and item.upper() == "ERROR":
                yield f"status: {item}"
            elif key in ("content", "original", "output", "text", "stderr", "message"):
                yield from _structured_signals(item)


def _is_benign_readonly_file_content(message, *, tool_name: str = "") -> bool:
    if next(_structured_signals(message), None) is not None:
        return False
    text = result_text(message).lstrip() if isinstance(message, dict) else ""
    if not text:
        return False
    if _READONLY_HEADER_RE.match(text):
        return True
    if tool_name and tool_name.lower() in _READONLY_FILE_TOOLS:
        numbered = sum(1 for ln in text.splitlines()[:20] if _NUMBERED_LINE_RE.match(ln))
        if numbered >= 3:
            return True
    return False


def _signals(value, *, tool_name: str = ""):
    if isinstance(value, dict) and _is_benign_readonly_file_content(value, tool_name=tool_name):
        return
    if isinstance(value, list):
        for part in value:
            yield from _signals(part)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in ("exit_code", "returncode", "status_code") and type(item) is int:
                if item and (key != "status_code" or not 200 <= item < 400):
                    yield f"{key}={item}"
            elif (key == "is_error" and item is True) or (key == "error" and item):
                yield f"{key}: {item}"[:300]
            elif key == "status" and isinstance(item, str) and item.upper() == "ERROR":
                yield f"status: {item}"
            elif key in ("content", "original", "output", "text", "stderr", "message"):
                yield from _signals(item)
    elif isinstance(value, str):
        for line in value.splitlines():
            match = _match_line_signal(line)
            if match:
                start = max(0, match.start() - 40)
                yield line[start:start + 300].strip()


def detect_tool_error_signal(message, *, tool_name: str = ""):
    return next(_signals(message, tool_name=tool_name), None) is not None


def result_text(message):
    value = message.get("content", message.get("output"))
    return extract_text_content(value) or (json.dumps(value, ensure_ascii=False) if value else "")


def error_summary(message, limit=1200, *, tool_name: str = ""):
    hits = list(dict.fromkeys(_signals(message, tool_name=tool_name)))
    if not hits:
        return ""
    # Prefer concrete causes over exit metadata and traceback headers under tight budgets.
    hits.sort(key=lambda line: bool(_META_SIGNAL.match(line)))
    if len(hits) > 8:
        hits = hits[:4] + hits[-4:]
    lines = result_text(message).splitlines()
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    has_text_signal = any(not _META_SIGNAL.match(h) for h in hits)
    if len(hits) < 12:
        for i, line in enumerate(lines):
            if _match_line_signal(line):
                for neighbor in lines[max(0, i-1):i] + lines[i+1:i+2]:
                    stripped = neighbor.strip()
                    if stripped and stripped[:200] not in hits:
                        hits.append(stripped[:200])
                if len(hits) >= 12:
                    break
    if not has_text_signal and non_empty:
        tail = [ln[-200:] for ln in non_empty[-6:]]
        head = [non_empty[0][:120]] if len(non_empty) > 6 else []
        hits = [*tail, *head, *hits]
    elif len(hits) < 12 and non_empty:
        hits.extend([non_empty[-1][-200:], non_empty[0][:120]])
    return "\n".join(dict.fromkeys(hits[:12]))[:limit]


def tool_events(turn, ledger):
    names = {}
    unnamed: deque[str] = deque()
    events = []
    for msg in turn.raw_messages or []:
        for call in msg.get("tool_calls") or []:
            cid = call.get("id")
            fn_name = (call.get("function") or {}).get("name")
            if cid:
                names[cid] = fn_name
            elif fn_name:
                unnamed.append(str(fn_name))
        if msg.get("role") != "tool":
            continue
        orig = msg.get("original") if isinstance(msg.get("original"), dict) else {}
        cid = msg.get("tool_call_id")
        inferred = names.get(cid) if cid else (unnamed.popleft() if unnamed else None)
        name = str(msg.get("name") or inferred or orig.get("name") or "tool")[:80]
        text = result_text(msg)
        summary = error_summary(msg, tool_name=name)
        blob = ""
        if len(text) >= 600 or (summary and (len(text) > len(summary) or len(json.dumps(msg, ensure_ascii=False)) >= 600)):
            if ledger:
                blob = ledger.save_blob(turn.session_id, msg)
        if summary:
            content = "[TOOL ERROR: " + name + "] " + summary
        elif len(text) >= 600:
            preview = " ".join(text[:240].split())[:120]
            content = f"[TOOL OK: {name} | {len(text)} chars | preview: {preview}]"
        else:
            content = text
        events.append(dict(tool=name, tool_call_id=cid, is_error=bool(summary),
                           content=content + (f" blob={blob}" if blob else ""), blob_id=blob))
    return events
