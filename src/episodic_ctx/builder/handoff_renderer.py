"""Cross-Harness Handoff and Post-Compact Recovery context packet renderer.

Wraps all injected context in deterministic anti-self-echo sentinels so transcript parsers
NEVER re-ingest MemCard's own injected ledger back into new episode cards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from episodic_ctx.harnesses.base import MEMCARD_CONTEXT_END, MEMCARD_CONTEXT_START
from episodic_ctx.storage.file_ledger import trim_head_text
from episodic_ctx.storage.global_canon import (
    GLOBAL_CANON_HEADING,
    GLOBAL_CANON_MAX_INJECT_TOKENS,
    GLOBAL_REMINDER_INJECT_LIMIT,
    clip_global_canon_to_budget,
)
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
    recovery_token: str | None = None
    rollover_ticket_id: str | None = None
    tail_truncated: bool = False
    stale_head_augmented: bool = False
    ambiguous_candidates: bool = False


def safe_context_data(text: str) -> str:
    # Treat literal examples of our protocol delimiters as data.
    return text.replace(MEMCARD_CONTEXT_START, "[MEMCARD_CONTEXT_START]").replace(
        MEMCARD_CONTEXT_END, "[MEMCARD_CONTEXT_END]")


def render_handoff_context(
    *,
    project_slug: str,
    git_branch: str,
    current_harness: HarnessKind,
    previous_harness: HarnessKind | None = None,
    source: Literal["startup", "resume", "compact", "fork", "clear"] = "startup",
    pinned_canon: str = "",
    global_canon: str = "",
    global_reminders: list[Any] | None = None,
    branch_head_state: str = "",
    open_tasks: list[PendingTask] | None = None,
    hot_cards: list[EpisodeCard] | None = None,
    recalled_cold_cards: list[EpisodeCard] | None = None,
    rejected_tombstones: list[str] | None = None,
    raw_tail_fallback_turns: list[Turn] | None = None,
    pending_pin_proposals_count: int = 0,
    max_tokens: int = 2200,
    expand_budget_for_global: bool = False,
    rollover_ticket: dict | None = None,
    hot_working_set: dict | None = None,
    recovery_token: str | None = None,
    recovery_mother_sid: str | None = None,
    stale_head_cards: list[EpisodeCard] | None = None,
    stale_head_policy: str = "auto_augment",
    ambiguous_candidates_hint: str = "",
    ambiguous_mode: bool = False,
    wait_timed_out: bool = False,
    auto_relay: bool = False,
    sweep_prompt: str = "",
    correction_state: dict | None = None,
    upstream: list[tuple[str, str, str]] | None = None,
) -> HandoffPacket:
    """Protect Canon, newest uncovered decisions and recovery instructions before card detail."""
    from episodic_ctx.models import estimate_tokens

    mode = "project_memory"
    label = f"PROJECT MEMORY | project: {project_slug}"
    if source=="compact":
        mode,label = "compact_recovery","POST-COMPACT RECOVERY"
    elif rollover_ticket is not None or (previous_harness and previous_harness!=current_harness):
        mode = "handoff"
        label = f"HANDOFF from {previous_harness} → {current_harness} | project: {project_slug}"
    tasks = sorted((t for t in open_tasks or [] if t.status=="open"), key=lambda t: t.priority)
    reminders = list(global_reminders or [])[:GLOBAL_REMINDER_INJECT_LIMIT]
    tail = (raw_tail_fallback_turns or []) if (source == "compact" or rollover_ticket is not None or auto_relay) else []
    if ambiguous_mode:
        reminders, tail, stale_head_cards, rejected_tombstones = [], [], [], []
        branch_head_state, recovery_token, hot_working_set = "", None, None
        pending_pin_proposals_count = 0
        ambiguous_candidates_hint = ambiguous_candidates_hint or "Choose a source or task_track before rollover."
    clipped_global = clip_global_canon_to_budget(global_canon, max_tokens=GLOBAL_CANON_MAX_INJECT_TOKENS)
    decisions = (correction_state or {}).get("active",[])
    pending = (correction_state or {}).get("pending_inputs",[])
    if not any((decisions,pending,ambiguous_mode, rollover_ticket, auto_relay and (tail or hot_working_set), stale_head_cards, pinned_canon.strip(),clipped_global,reminders,branch_head_state.strip(),tasks,hot_cards,recalled_cold_cards,tail,rejected_tombstones)):
        return HandoffPacket("",mode)

    effective_max_tokens = max_tokens
    if expand_budget_for_global:
        global_overhead = 0
        if clipped_global:
            global_overhead += estimate_tokens(f"{GLOBAL_CANON_HEADING}\n{clipped_global}")
        if reminders:
            rem_lines = ["## Global Reminders"] + [
                f"- [ ] [{getattr(r, 'priority', 'P1')}|{getattr(r, 'scope', 'all')}] {getattr(r, 'text', str(r))}"
                for r in reminders
            ]
            global_overhead += estimate_tokens("\n".join(rem_lines))
        effective_max_tokens = max_tokens + global_overhead

    parts = [MEMCARD_CONTEXT_START, safe_context_data(f"[MEMCARD {label} | branch: {git_branch}]")]
    footer = []
    if ambiguous_mode:
        footer.append(ambiguous_candidates_hint)
    elif recovery_token and tail:
        footer.append(f'memcard_unfold(episode_id="active", recovery_token="{recovery_token}")')

    if stale_head_cards and stale_head_policy == "prompt_sync" and not ambiguous_mode:
        footer.append("[Stale-HEAD] Review newer cards and sync HEAD before relying on it.")
        stale_head_cards = []

    if sweep_prompt and not ambiguous_mode:
        footer.append(sweep_prompt)

    def packet(extra=""):
        return "\n".join([*parts,*([extra] if extra else []),*footer,MEMCARD_CONTEXT_END])

    def include(text, *, limit: int | None = None):
        cap = effective_max_tokens if limit is None else min(effective_max_tokens, limit)
        if estimate_tokens(packet(text))>cap:
            return False
        parts.append(safe_context_data(text))
        return True

    def excerpt(label, text, *, tail=False, limit: int | None = None):
        cap = effective_max_tokens if limit is None else min(effective_max_tokens, limit)
        def clip(size):
            return text[-size:] if tail else text[:size]

        lo,hi = 0,len(text)
        while lo<hi:
            mid = (lo+hi+1)//2
            if estimate_tokens(packet(label+clip(mid)))<=cap:
                lo = mid
            else:
                hi = mid-1
        return bool(lo and include(label+clip(lo), limit=cap))

    if decisions or pending:
        from episodic_ctx.storage.corrections import affected, matches, describe
        header = "## Active User Corrections\n"
        warning = "旧结论已失效，请查最新决定。"
        notice = ""
        if pending:
            notice = "[UNCONFIRMED PENDING INPUT] 暂停依赖冲突旧值，待确认：" + pending[0]["input_text"][-140:]
        lines = [describe(r) for r in reversed(decisions)]
        block = header + "\n".join([*lines,notice]).strip()
        if not include(block):
            brief = header + (lines[0][:100] if lines else "") + "\n" + warning
            if pending:
                brief += "\n[UNCONFIRMED PENDING INPUT] " + pending[0]["input_text"][-64:]
            if not include(brief):
                if not include(header + warning):
                    footer.clear()
                    recovery_token = None
                    include(header + warning)
        if any(r["canon_conflict"] for r in decisions):
            include("⚠️ Note: Active User Corrections above supersede conflicting older canon rules; review in /ui to sync pinned_canon.md.")
        def restored(text):
            return any(r["action"]=="restore" and r["status"]=="active" and matches(r["replacement_claim"],text)
                       for r in decisions)
        def annotate(text):
            hit = affected(decisions,text)
            if hit:
                return f"[SUPERSEDED by {hit['correction_id']}] {text}"
            if any(text in p["input_text"] or any(matches(x,text) for x in json.loads(p["matched_claims_json"]))
                   for p in pending):
                return "[UNCONFIRMED — 待复核] "+text
            return text
        def marked(cards):
            return [c.model_copy(update={
                "topic": annotate(c.topic),
                **{slot: [annotate(x) for x in getattr(c, slot)]
                   for slot in ("confirmed", "constraints", "open_questions", "entities")},
                "rejected": [annotate(x) for x in c.rejected if not restored(x)],
            }) for c in cards or []]
        import json
        hot_cards, recalled_cold_cards, stale_head_cards = map(marked,(hot_cards,recalled_cold_cards,stale_head_cards))
        rejected_tombstones = [x for x in rejected_tombstones or [] if not restored(x)]
        tasks = [t.model_copy(update={"text":"[依据已变更，待复核] "+t.text}) if annotate(t.text)!=t.text else t for t in tasks]
        if branch_head_state:
            branch_head_state = annotate(branch_head_state)
        if hot_working_set:
            hot_working_set = dict(hot_working_set)
            for key in ("goal","next_step"):
                if hot_working_set.get(key):
                    hot_working_set[key] = annotate(hot_working_set[key])
    if not ambiguous_mode:
        for parent, preview, token in upstream or []:
            pointer = f'Upstream {parent}: memcard_unfold(episode_id="active", recovery_token="{token}")'
            if estimate_tokens(packet(pointer)) + 100 > effective_max_tokens:
                break
            footer.append(pointer)
            line = f"Upstream {parent}: " + preview
            if preview and estimate_tokens(packet(line)) + 100 <= effective_max_tokens:
                include(line)
    if pinned_canon.strip():
        pinned = "## Pinned Canon\n" + pinned_canon.strip()
        if not include(pinned):
            marker = "[Pinned Canon truncated: open /ui → Pinned Canon for full rules]"
            if estimate_tokens(packet(marker)) <= effective_max_tokens:
                footer.insert(0, marker)
            excerpt("## Pinned Canon\n", pinned_canon.strip())
    if clipped_global:
        if not include(f"{GLOBAL_CANON_HEADING}\n{clipped_global}"):
            excerpt(f"{GLOBAL_CANON_HEADING}\n", clipped_global)
    used = False
    truncated = len(tail) > 2
    # Legacy callers without a recovery capability retain the compact suffix preview.
    legacy_preview = tail and not recovery_token and rollover_ticket is None and not auto_relay and max_tokens < 400
    if not legacy_preview and tail:
        base_used = estimate_tokens(packet())
        avail = max(0, effective_max_tokens - base_used)
        has_core = bool(stale_head_cards or branch_head_state.strip() or tasks or ((rollover_ticket or auto_relay) and hot_working_set))
        tail_limit = (
            min(effective_max_tokens, base_used + max(120, min(700, int(avail * 0.45))))
            if has_core and avail > 120
            else effective_max_tokens
        )
        # Prioritize newest uncovered user decisions before assistant tail excerpts so
        # long assistant replies never starve older user turns or HEAD / Open Tasks / Hot Working Set.
        for role, attr in (("User", "user_content"), ("Assistant", "assistant_content")):
            for turn in reversed(tail[-2:]):
                content = getattr(turn, attr)
                if not content:
                    continue
                prefix = f"Raw T{turn.turn_id} {role}: "
                if len(content) <= 1500 and include(prefix + content, limit=tail_limit):
                    used = True
                else:
                    truncated = True
                    used |= excerpt(prefix, content[-1500:], tail=True, limit=tail_limit)
    if not (tail and (truncated or wait_timed_out or auto_relay)):
        recovery_token = None
        footer[:] = [line for line in footer if not line.startswith("memcard_unfold(")]

    augmented = set()
    included_rejected: set[str] = set()
    recent_stale = list(reversed((stale_head_cards or [])[-3:]))
    if recent_stale:
        stale_used = estimate_tokens(packet())
        stale_avail = max(0, effective_max_tokens - stale_used)
        has_after_stale = bool(branch_head_state.strip() or tasks or ((rollover_ticket or auto_relay) and hot_working_set))
        stale_limit = (
            min(effective_max_tokens, stale_used + max(150, min(600, int(stale_avail * 0.45))))
            if has_after_stale and stale_avail > 150
            else effective_max_tokens
        )
        for card in recent_stale:
            heading = "## HEAD State [Stale-HEAD]\n" if not augmented else ""
            lines = [f"[{card.source_harness}] {card.session_id}/{card.episode_id} {card.topic}"]
            lines.extend(f"{slot}: {v}" for slot in ("confirmed", "constraints", "rejected")
                         for v in getattr(card, slot))
            body = "\n".join(lines)
            if include(heading + body, limit=stale_limit):
                included_rejected.update(card.rejected)
            elif not excerpt(heading, body, limit=stale_limit):
                break
            augmented.add((card.session_id, card.episode_id))
    if branch_head_state:
        excerpt("Previous HEAD:\n" if augmented else "## HEAD State\n", trim_head_text(branch_head_state))
    count = 0
    for t in tasks[:5]:
        heading = "## Open Tasks\n" if count == 0 else ""
        if include(f"{heading}- [ ] [{t.priority}] {t.text}"):
            count += 1
    if len(tasks) > count:
        include(f"... (+{len(tasks) - count} more open tasks; call memcard_tasks to list all)")
    if (rollover_ticket or auto_relay) and hot_working_set:
        mother_label = recovery_mother_sid or (rollover_ticket["mother_sid"] if rollover_ticket else "")
        lines = ["## Hot Working Set " + mother_label]
        for key in ("goal", "next_step", "head_commit_sha", "changed_files", "recent_files", "recent_errors"):
            value = hot_working_set.get(key)
            if value:
                lines.append(f"{key}: " + (", ".join(value) if isinstance(value, list) else value))
        excerpt("", "\n".join(lines))
    rem_count = 0
    for rem in reminders:
        heading = "## Global Reminders\n" if rem_count == 0 else ""
        r_prio = getattr(rem, "priority", "P1")
        r_scope = getattr(rem, "scope", "all")
        r_text = getattr(rem, "text", str(rem))
        if include(f"{heading}- [ ] [{r_prio}|{r_scope}] {r_text}"):
            rem_count += 1
    for turn in reversed(tail[-2:] if legacy_preview else []):
        prefix = f"Raw T{turn.turn_id} "
        content = f"User: {turn.user_content}\nAssistant: {turn.assistant_content}"
        if include(prefix + content):
            used = True
        else:
            truncated = True
            used |= excerpt(prefix, content, tail=True)
    hot,cold = [],[]
    for cards,ids in [(list(reversed(hot_cards or []))[:5],hot),((recalled_cold_cards or [])[:3],cold)]:
        for c in cards:
            if (c.session_id, c.episode_id) in augmented:
                ids.append(c.episode_id)
                continue
            if ambiguous_mode:
                if include(f"[{c.source_harness}] {c.session_id}/{c.episode_id}"):
                    ids.append(c.episode_id)
                continue
            badge = {"claude_code":"Claude Code","codex":"Codex","antigravity":"Antigravity"}.get(c.source_harness,c.source_harness)
            lines = [f"[{badge}] {c.session_id}/{c.episode_id} {c.topic}"]
            for slot in ("confirmed","constraints","rejected","open_questions"):
                lines.extend(f"{slot}: {x}" for x in getattr(c, slot)
                             if slot != "rejected" or x not in included_rejected)
            if include("\n".join(lines)):
                ids.append(c.episode_id)
                included_rejected.update(c.rejected)
            elif ids is hot and not hot:
                # Keep the highest priority hot card ahead of smaller, older cards.
                # Bound each slot so a long confirmation cannot hide a reversal.
                prefix = f"[{badge}] {c.session_id}/{c.episode_id} "
                summary = [c.topic[:80]]
                for slot in ("rejected", "confirmed", "constraints", "open_questions"):
                    values = getattr(c, slot)
                    if values:
                        summary.append(f"{slot}: " + values[0][:96])
                compact = "\n".join(summary)
                if include(prefix + compact):
                    if c.rejected and len(c.rejected[0]) <= 96:
                        included_rejected.add(c.rejected[0])
                    ids.append(c.episode_id)
                elif excerpt(prefix, compact):
                    ids.append(c.episode_id)
                else:
                    break
    for item in rejected_tombstones or []:
        if item not in included_rejected:
            if include("Rejected: "+item):
                included_rejected.add(item)
    if pending_pin_proposals_count:
        include(f"{pending_pin_proposals_count} 条红线提议待确认，运行 memcard ui")
    if mode == "handoff" and tasks and not ambiguous_mode:
        include("Handoff protocol: if the user sends a brief check-in or continue prompt, briefly confirm "
                "receipt in the user's language and ask whether to proceed with the top open task (Yes / No) "
                "before modifying files; if the user gives an explicit instruction, execute directly.")
    include("MCP: memcard_unfold / memcard_recall")
    text = packet()
    if estimate_tokens(text)>effective_max_tokens:
        return HandoffPacket("",mode)
    return HandoffPacket(text,mode,previous_harness if mode=="handoff" else None,hot,cold,count,used,estimate_tokens(text),
                         recovery_token, (rollover_ticket or {}).get("ticket_id"), truncated,
                         bool(augmented), ambiguous_mode)
