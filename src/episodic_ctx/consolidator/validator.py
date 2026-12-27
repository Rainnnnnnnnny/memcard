"""Deterministic checks over the four semantic slots only."""

import re
from dataclasses import dataclass

from episodic_ctx.consolidator.router import ConsolidationRouter
from episodic_ctx.models import EpisodeSlots, GateDecision, Turn, extract_text_content


_ANCHOR = re.compile(r'\[T(\d+)\](?:\s*["“]([^"”]*)["”])?')
HARD_INTEGRITY_ISSUES: frozenset[str] = frozenset({
    "polarity_inversion",
    "all_empty",
    "contradiction",
    "invalid_turn_anchor",
    "anchor_not_found",
    "missing_rejected",
})


def _is_anchor_too_long(quote: str) -> bool:
    if quote.isascii() and len(quote.split()) <= 4 and re.search(r"[\s_./<>:-]", quote):
        return len(quote) > 26
    return len(quote) > 15


def anchor_sample(turn):
    """Use a verbatim span accepted by the same evidence and quote rules as validation."""
    for text in _evidence(turn):
        # Keep a hard boundary between spans so the quote remains verbatim.
        plain = re.sub(r'</?[A-Za-z_][\w.:-]*(?:\s[^<>]*)?/?>', '\n', text or "")
        match = re.search(r'[^\s"“”<>\[\]](?:[^"“”<>\[\]\r\n]{0,14})', plain)
        if match:
            return f'[T{turn.turn_id}] "{match[0].rstrip()}"'
    return f"[T{turn.turn_id}] (no quotable text)"


def _evidence(turn):
    yield turn.user_content
    yield turn.assistant_content
    for message in turn.raw_messages or []:
        yield extract_text_content(message.get("content"))
        yield extract_text_content(message.get("following_content"))
        for call in message.get("tool_calls") or []:
            yield str(call["function"].get("arguments", ""))



@dataclass(frozen=True)
class IntegrityReport:
    passed: bool
    severe: bool
    issues: list[str]


class IntegrityValidator:
    def validate(self, slots: EpisodeSlots, turns: list[Turn], decision: GateDecision) -> IntegrityReport:
        items = slots.confirmed + slots.constraints + slots.rejected + slots.open_questions
        issues = []

        def normalized(values: list[str]) -> set[str]:
            return {body for value in values if (body := "".join(_ANCHOR.sub("", value).lower().split()))}

        if not items:
            issues.append("all_empty")
        if normalized(slots.confirmed) & normalized(slots.rejected):
            issues.append("contradiction")
        if not slots.rejected and (decision.draft_invalidated or ConsolidationRouter.count_revision_turns(turns) >= 2):
            issues.append("missing_rejected")
        if len(turns) >= 4 and sum(map(len, items)) < 60:
            issues.append("over_compressed")
        severe = bool(issues)
        sources = {turn.turn_id: turn for turn in turns}
        for item in items:
            anchors = list(_ANCHOR.finditer(item))
            # Confirmed facts may also contain single-scene commitments. Flag
            # absent provenance without forcing escalation for legacy extracts.
            if not anchors and (item in slots.constraints + slots.rejected or
                                (item in slots.confirmed and "missing_rejected" not in issues)):
                issues.append("missing_anchor")
            for match in anchors:
                source = sources.get(int(match[1]))
                quote = match[2]
                if source and quote and item in slots.confirmed and not any(quote in r for r in slots.rejected):
                    from .router import user_statements
                    term = re.escape(quote.strip())
                    negative = rf"{term}\s*(?:明显|完全|根本|已经|确实)?\s*(?:是错的|不对|有误|不成立|已?作废|已?废弃|is wrong|is incorrect)|(?:不要用|不要启用|不要使用|禁止使用|别用|废弃|作废|否决|推翻|do not use)\s*{term}"
                    if any(re.search(negative,line,re.I) for line in user_statements(source.user_content)):
                        issues.append("polarity_inversion")
                        severe = True
                if source is None:
                    issues.append("invalid_turn_anchor")
                elif not quote or not quote.strip():
                    issues.append("missing_anchor")
                elif _is_anchor_too_long(quote):
                    issues.append("anchor_too_long")
                elif not any(quote in text for text in _evidence(source)):
                    issues.append("anchor_not_found")
        # Missing citations alone are advisory for legacy unannotated cards.
        issues = list(dict.fromkeys(issues))
        return IntegrityReport(not any(i != "missing_anchor" for i in issues), severe, issues)
