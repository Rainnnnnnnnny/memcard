"""Offline dual-cliff amnesia forensic analyzer (0 LLM calls, 0 network).

Empirical context pressure thresholds:
- Axis 1 (`CLIFF_TOOL_PRESSURE_TOKENS = 120_000`): Tool-output compaction cliff where assistant-side
  conclusions drop steeply without structured episodic cards.
- Axis 2 (`CLIFF_CODEX_USER_TOKENS = 20_000`): OpenAI Codex `COMPACT_USER_MESSAGE_MAX_TOKENS` hard cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math
import time
from episodic_ctx.storage.pin_proposals import PinProposalDetector

from episodic_ctx.audit.parsers import AuditTranscript

CLIFF_TOOL_PRESSURE_TOKENS: int = 120_000
CLIFF_CODEX_USER_TOKENS: int = 20_000


@dataclass(frozen=True)
class AmnesiaAuditReport:
    source_path: str
    source_format: str
    total_turns: int
    total_tokens: int
    prose_tokens: int
    user_prose_tokens: int
    assistant_prose_tokens: int
    tool_io_tokens: int
    tool_noise_ratio_pct: float
    total_tool_calls: int
    detected_compactions: int
    estimated_compaction_cycles: int
    tool_cliff_turn: int | None
    codex_user_cliff_turn: int | None
    user_instructions_past_20k_pct: float
    early_rule_evaporation_risks: list[dict[str, Any]] = field(default_factory=list)
    repeated_prohibitions: list[dict[str, Any]] = field(default_factory=list)
    interrupted_task_risks: list[dict[str, Any]] = field(default_factory=list)
    projected_memcard_cards: int = 0
    projected_active_reduction_pct: float = 0.0
    risk_level: str = "LOW"
    analysis_ms: float = 0.0


class AmnesiaAuditor:
    """Pure-Python deterministic amnesia analyzer (<2s on 500-turn logs, zero API calls).

    `analyze(transcript: AuditTranscript) -> AmnesiaAuditReport` computing:
    1. Volume & tool noise ratio;
    2. Exact turn crossing `CLIFF_TOOL_PRESSURE_TOKENS` (120k) and `CLIFF_CODEX_USER_TOKENS` (20k);
    3. Early-rule evaporation candidates (first 30% user turns containing constraint/prohibition cues);
    4. Repeated user prohibitions (>=2 times across distinct turns, D-2 signature);
    5. Interrupted high-tool-burst task risk segments (D-1 signature);
    6. Projected MemCard protection impact.
    """

    def analyze(self, transcript: AuditTranscript) -> AmnesiaAuditReport:
        start = time.perf_counter()
        n = len(transcript.turns)
        user = assistant = io = calls = 0
        cliff = user_cliff = None
        early,repeats,interruptions = [],{},[]
        detector = PinProposalDetector(None)
        burst = 0
        for i,t in enumerate(transcript.turns):
            user += t.user_tokens
            assistant += t.assistant_tokens
            io += t.tool_io_tokens
            calls += t.tool_call_count
            if cliff is None and user+assistant+io >= CLIFF_TOOL_PRESSURE_TOKENS:
                cliff = t.turn_id
            if user_cliff is None and user>=CLIFF_CODEX_USER_TOKENS:
                user_cliff = t.turn_id
            rules = detector.extract_prohibitions(t.user_text)
            if i < math.ceil(.3*n) and (rules or any(k in t.user_text.lower() for k in
                    ("必须","务必","只允许","约束","始终","一定","must ","always ","only "))):
                early.append(dict(turn_id=t.turn_id,excerpt=(rules or [t.user_text])[0][:160]))
            for rule in rules:
                key = detector.normalize(rule)
                if not key:
                    continue
                if key not in repeats:
                    key = next((old for old in repeats if detector.similar(old,key)),key)
                group = repeats.setdefault(key,dict(rule=rule[:160],turn_ids=[],hit_count=0))
                if not group["turn_ids"] or group["turn_ids"][-1]!=t.turn_id:
                    group["turn_ids"].append(t.turn_id)
                    group["hit_count"] += 1
            if t.tool_call_count>=3 or t.tool_io_tokens>=3000:
                burst += 1
            else:
                burst = 0
            if burst and i+1<n:
                nxt = transcript.turns[i+1]
                if nxt.user_text and (burst>=2 or t.tool_call_count>=5 or t.tool_io_tokens>=8000 or
                        any(k in nxt.user_text.lower() for k in ("另外","先","换","顺便","instead","next "))):
                    if burst==1 or not interruptions or interruptions[-1]["interrupted_at"]!=t.turn_id:
                        interruptions.append(dict(turn_id=t.turn_id,excerpt=t.user_text[:120],interrupted_at=nxt.turn_id))
                    else:
                        interruptions[-1]["interrupted_at"] = nxt.turn_id
        total = user+assistant+io
        count = len(transcript.compaction_events)
        # Only events after an instruction can have displaced it.
        last_pressure = max([cliff or 0,user_cliff or 0,
                             *(event.at_turn_id for event in transcript.compaction_events)])
        early = [item for item in early if item["turn_id"]<=last_pressure]
        repeated = [r for r in repeats.values() if r["hit_count"]>=2]
        projected = min(n,max(n//10,(user+assistant)//8000))
        risk = ("HIGH" if (cliff and user_cliff) or (count and early) else
                "MEDIUM" if cliff or user_cliff or count or repeated or interruptions else "LOW")
        return AmnesiaAuditReport(transcript.source_path,transcript.source_format,n,total,user+assistant,
            user,assistant,io,round(io*100/max(total,1),2),calls,count,total//CLIFF_TOOL_PRESSURE_TOKENS,
            cliff,user_cliff,round(100*max(0,user-CLIFF_CODEX_USER_TOKENS)/max(user,1),2),
            early,repeated,interruptions,projected,
            round(100*max(0,total-8000-projected*300)/max(1,total),2) if projected else 0,
            risk,round((time.perf_counter()-start)*1000,3))
