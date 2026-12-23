"""Auto-detecting offline transcript parsers (Claude Code / Codex / Antigravity / Generic)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import json
import re
from collections import Counter
from episodic_ctx.models import estimate_tokens
from episodic_ctx.harnesses.base import ag_compaction, strip_memcard_context

TranscriptFormat = Literal["claude_code", "codex", "antigravity", "generic_jsonl", "markdown"]


@dataclass(frozen=True)
class AuditTurn:
    turn_id: int
    user_text: str
    assistant_text: str
    user_tokens: int
    assistant_tokens: int
    tool_io_tokens: int
    tool_call_count: int = 0
    timestamp: str | None = None


@dataclass(frozen=True)
class CompactionEvent:
    at_turn_id: int
    kind: str
    detail: str = ""


@dataclass(frozen=True)
class AuditTranscript:
    source_path: str
    source_format: TranscriptFormat
    turns: list[AuditTurn]
    compaction_events: list[CompactionEvent] = field(default_factory=list)
    telemetry_signals: dict[str, int] = field(default_factory=dict)


def parse_audit_transcript(
    path: str | Path,
    *,
    limit_turns: int | None = None,
    cjk_factor: float = 0.75,
) -> AuditTranscript:
    """Auto-detect and parse a Claude Code, Codex, Antigravity, or generic transcript offline.

    fast streaming line parser (strict `\n` splitting, <2s on 500+ turns).
    """
    path = Path(path)
    if path.is_dir():
        candidates = (p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in (".jsonl",".md"))
        path = max(candidates,key=lambda p:p.stat().st_mtime_ns,default=None)
        if not path:
            raise ValueError("No JSONL or Markdown transcript")
    fmt = "markdown" if path.suffix.lower()==".md" else "generic_jsonl"
    turns,events,signals = [],[],Counter()
    user,answers,io,calls,stamp = "",[],0,0,None
    last = None

    def tokens(text):
        return estimate_tokens(text,cjk_factor=cjk_factor)

    def finish():
        nonlocal user,answers,io,calls,stamp
        if user or answers or io:
            answer = "\n".join(answers)
            turns.append(AuditTurn(len(turns)+1,user,answer,tokens(user),tokens(answer),io,calls,stamp))
        user,answers,io,calls,stamp = "",[],0,0,None

    def tool(block):
        nonlocal io,calls
        kind = block.get("type","")
        calls += int(kind not in ("tool_result","function_call_output","custom_tool_call_output","tool","output"))
        io += int(block.get("tokens") or tokens(json.dumps(block,ensure_ascii=False)))
        name = block.get("name")
        if name in ("read_thread","list_threads","update_running_summary"):
            signals[name] += 1

    if fmt=="markdown":
        role = "user"
        with path.open(encoding="utf-8-sig",newline="\n") as stream:
            for line in stream:
                match = re.match(r"^(?:#+\s*)?(?:\*\*)?(user|用户|👤 用户|assistant|model|助手|🤖 助手)(?:\*\*)?(?:[:：]|\s|$)\s*(.*)",line,re.I)
                if match:
                    role = "user" if match[1].lower() in ("user","用户","👤 用户") else "assistant"
                    if role=="user":
                        finish()
                        if limit_turns and len(turns)>=limit_turns:
                            break
                    line = match[2]
                elif line.startswith("## Turn "):
                    continue
                elif line.startswith("### 🔧"):
                    role = "tool"
                    calls += 1
                if role=="user":
                    user = (user+"\n"+line.strip().lstrip("> ")).strip()
                elif role=="tool":
                    io += tokens(line)
                elif line.strip():
                    answers.append(line.strip())
        finish()
        return AuditTranscript(str(path),fmt,turns)

    with path.open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                signals["malformed_lines"] += 1
                continue
            if not isinstance(row,dict):
                continue
            kind = str(row.get("type","")).lower()
            item = row
            if kind in ("response_item","event_msg","session_meta","turn_context","compacted"):
                fmt,item = "codex",row.get("payload") or {}
            elif kind in ("user","assistant","system") and "message" in row and isinstance(row["message"],dict):
                fmt,item = "claude_code",row["message"]
            elif (path.name=="transcript.jsonl" or "step_index" in row or "stepIndex" in row or
                  kind.startswith(("cascade","planner","user_input","tool_call","model_response")) or
                  "antigravity" in str(row.get("source","")).lower()):
                fmt = "antigravity"
            elif kind in ("user","assistant","system") and "message" in row:
                fmt,item = "claude_code",row["message"]
            if not isinstance(item,dict):
                item = {"content":item}
            typ = str(item.get("type",kind)).lower()
            if ag_compaction(row):
                events.append(CompactionEvent(len(turns)+int(bool(user or answers or io)), "update_running_summary"))
            if kind in ("system_message","error_message"):
                continue
            if kind == "generic":
                if (user or answers or io) and row.keys() & {"content","error","exit_code"}:
                    tool(dict(row,type="tool_result"))
                continue
            if kind == "planner_response":
                item = dict(row,content=row.get("content") or row.get("response") or row.get("text",""))
            if (row.get("isCompactSummary") or row.get("subtype")=="compact_boundary" or
                    kind=="compacted" or typ in ("context_compacted","compacted","update_running_summary")):
                events.append(CompactionEvent(len(turns)+int(bool(user or answers or io)),typ))
                signals[typ] += 1
                continue
            if "user" in row or "user_text" in row or "user_content" in row:
                finish()
                if limit_turns and len(turns)>=limit_turns:
                    break
                user = str(row.get("user",row.get("user_text",row.get("user_content",""))))
                answer = str(row.get("assistant",row.get("assistant_text",row.get("assistant_content",""))))
                io = int(row.get("tool_io_tokens",row.get("io_token_estimate",0)))
                calls = int(row.get("tool_call_count",0))
                for entry in row.get("tool_calls") or []:
                    if isinstance(entry,dict):
                        tool(entry)
                turns.append(AuditTurn(len(turns)+1,user,answer,int(row.get("user_tokens",tokens(user))),
                    int(row.get("assistant_tokens",tokens(answer))),io,calls,row.get("timestamp")))
                user,io,calls = "",0,0
                if limit_turns and len(turns)>=limit_turns:
                    break
                continue
            if typ in ("tool","tool_use","tool_result","function_call","function_call_output","custom_tool_call",
                       "custom_tool_call_output","tool_call","output","tool_response"):
                tool(item)
                continue
            role = str(item.get("role",item.get("speaker",typ))).lower()
            if role in ("user_message","user_input","human","userinput") or role.endswith("_user_input"):
                role = "user"
            if role in ("agent_message","planner_response","model_response","model","agent","ai") or role.endswith("_planner_response"):
                role = "assistant"
            if role=="tool":
                tool(dict(item,type="tool"))
                continue
            if role not in ("user","assistant"):
                continue
            content = item.get("content",item.get("text",item.get("message",item.get("parts",""))))
            texts,actions = [],[]
            for block in content if isinstance(content,list) else [content]:
                if isinstance(block,str):
                    texts.append(block)
                elif isinstance(block,dict):
                    if block.get("type") in ("tool_use","tool_result","tool_call"):
                        actions.append(block)
                    elif block.get("text"):
                        texts.append(str(block["text"]))
            text = strip_memcard_context("\n".join(texts)).strip()
            if text and not (last and last[:2]==(role,text) and last[2]!=kind):
                last = role,text,kind
                if role=="user":
                    finish()
                    if limit_turns and len(turns)>=limit_turns:
                        break
                    user,stamp = text,row.get("timestamp")
                else:
                    answers.append(text)
            for action in actions+(item.get("tool_calls") or []):
                if isinstance(action,dict):
                    tool(action)
    finish()
    return AuditTranscript(str(path),fmt,turns,events,dict(signals))
