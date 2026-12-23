"""Cross-Harness Handoff and Post-Compact Recovery context packet renderer.

Wraps all injected context in deterministic anti-self-echo sentinels so transcript parsers
NEVER re-ingest MemCard's own injected ledger back into new episode cards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from episodic_ctx.harnesses.base import MEMCARD_CONTEXT_END, MEMCARD_CONTEXT_START
from episodic_ctx.storage.file_ledger import trim_head_text
from episodic_ctx.models import EpisodeCard, HarnessKind, PendingTask, Turn

HandoffMode = Literal["handoff", "compact_recovery", "project_memory"]


@dataclass(frozen=True)
class HandoffPacket:
    inject_text: str
    mode: HandoffMode
    handoff_from: HarnessKind | None = None
    cards_included: list[str] = field(default_factory=list)
    recalled_cold_ids: list[str] = field(default_factory=list)
    open_tasks_count: int = 0
    raw_tail_fallback_used: bool = False
    estimated_tokens: int = 0


def render_handoff_context(
    *,
    project_slug: str,
    git_branch: str,
    current_harness: HarnessKind,
    previous_harness: HarnessKind | None = None,
    source: Literal["startup", "resume", "compact", "fork", "clear"] = "startup",
    pinned_canon: str = "",
    branch_head_state: str = "",
    open_tasks: list[PendingTask] | None = None,
    hot_cards: list[EpisodeCard] | None = None,
    recalled_cold_cards: list[EpisodeCard] | None = None,
    rejected_tombstones: list[str] | None = None,
    raw_tail_fallback_turns: list[Turn] | None = None,
    pending_pin_proposals_count: int = 0,
    max_tokens: int = 2200,
) -> HandoffPacket:
    """Render token-budgeted injection packet wrapped in MEMCARD_CONTEXT sentinels.

    Locked priority order (when trimming for `max_tokens`):
    1. Project `pinned_canon` (NEVER truncated)
    2. Branch HEAD state + up to 5 open `PendingTask`s (cures D-1)
    3. Raw tail fallback turns (ONLY when `compact` rescue failed due to extreme offline error)
    4. Recent hot cards (with `[Claude Code]` / `[Codex]` badges) + Git-diff recalled cold cards
       + project rejected tombstones
    5. Subtle 1-line hint if `pending_pin_proposals_count > 0` + MCP recall/unfold hint.

    Returns empty `inject_text=""` when project has zero stored memory (zero noise on fresh repos).

    deterministic priority assembly & sentinel wrapping using
    `MEMCARD_CONTEXT_START` / `MEMCARD_CONTEXT_END`.
    """
    _ = (MEMCARD_CONTEXT_START, MEMCARD_CONTEXT_END)
    from episodic_ctx.models import estimate_tokens

    mode = "project_memory"
    label = f"PROJECT MEMORY | project: {project_slug}"
    if source=="compact":
        mode,label = "compact_recovery","POST-COMPACT RECOVERY"
    elif previous_harness and previous_harness!=current_harness:
        mode = "handoff"
        label = f"HANDOFF from {previous_harness} → {current_harness} | project: {project_slug}"
    tasks = sorted((t for t in open_tasks or [] if t.status=="open"), key=lambda t: t.priority)
    tail = (raw_tail_fallback_turns or []) if source=="compact" else []
    if not any((pinned_canon.strip(),branch_head_state.strip(),tasks,hot_cards,recalled_cold_cards,tail,rejected_tombstones)):
        return HandoffPacket("",mode)

    parts = [MEMCARD_CONTEXT_START,f"[MEMCARD {label} | branch: {git_branch}]"]
    if pinned_canon.strip():
        parts.append("## Pinned Canon\n"+pinned_canon.strip())

    def packet(extra=""):
        return "\n".join([*parts,*([extra] if extra else []),MEMCARD_CONTEXT_END])

    def include(text):
        if estimate_tokens(packet(text))>max_tokens:
            return False
        parts.append(text)
        return True

    def excerpt(label, text, *, tail=False):
        def clip(size):
            return text[-size:] if tail else text[:size]

        lo,hi = 0,len(text)
        while lo<hi:
            mid = (lo+hi+1)//2
            if estimate_tokens(packet(label+clip(mid)))<=max_tokens:
                lo = mid
            else:
                hi = mid-1
        return bool(lo and include(label+clip(lo)))

    if branch_head_state:
        excerpt("## HEAD State\n",trim_head_text(branch_head_state))
    count = 0
    for t in tasks[:5]:
        heading = "## Open Tasks\n" if count == 0 else ""
        if include(f"{heading}- [ ] [{t.priority}] {t.text}"):
            count += 1
    if len(tasks) > count:
        include(f"... (+{len(tasks) - count} more open tasks; call memcard_tasks to list all)")
    used = False
    for turn in reversed(tail):
        used |= excerpt(f"Raw T{turn.turn_id} ",f"User: {turn.user_content[-1500:]}\nAssistant: {turn.assistant_content[-1500:]}", tail=True)
    hot,cold = [],[]
    included_rejected: set[str] = set()
    for cards,ids in [(list(reversed(hot_cards or []))[:5],hot),((recalled_cold_cards or [])[:3],cold)]:
        for c in cards:
            badge = {"claude_code":"Claude Code","codex":"Codex","antigravity":"Antigravity"}.get(c.source_harness,c.source_harness)
            lines = [f"[{badge}] {c.session_id}/{c.episode_id} {c.topic}"]
            for slot in ("confirmed","constraints","rejected","open_questions"):
                lines.extend(f"{slot}: {x}" for x in getattr(c,slot))
            if include("\n".join(lines)):
                ids.append(c.episode_id)
                included_rejected.update(c.rejected)
    for item in rejected_tombstones or []:
        if item not in included_rejected:
            include("Rejected: "+item)
    if pending_pin_proposals_count:
        include(f"{pending_pin_proposals_count} 条红线提议待确认，运行 memcard ui")
    if mode == "handoff" and tasks:
        include("Handoff protocol: if the user sends a brief check-in or continue prompt, briefly confirm "
                "receipt in the user's language and ask whether to proceed with the top open task (Yes / No) "
                "before modifying files; if the user gives an explicit instruction, execute directly.")
    include("MCP: memcard_unfold / memcard_recall")
    text = packet()
    if not pinned_canon and estimate_tokens(text)>max_tokens:
        return HandoffPacket("",mode)
    return HandoffPacket(text,mode,previous_harness if mode=="handoff" else None,hot,cold,count,used,estimate_tokens(text))
