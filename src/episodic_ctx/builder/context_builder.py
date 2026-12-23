"""Attention-aware U-shaped Context Builder with byte-stable active prefix and ephemeral unfold.

Static system, pinned rules and frozen ledger precede the mutable snapshot,
ephemeral references, boundary reset, active turns and current message.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from episodic_ctx.models import BuiltContext, EpisodeCard, Turn
from episodic_ctx.builder.tool_compactor import measure

BOUNDARY_RESET_TEXT = (
    "[TOPIC BOUNDARY RESET] 新话题回合开始。"
    "请勿沿用上一已闭合回合的回复篇幅、格式或风格惯性，直接按当前用户意图作答。"
)


def _format_slot_line(label: str, items: list[str]) -> str | None:
    if not items:
        return None
    joined = "；".join(items)
    return f"- {label}: {joined}"


def render_pinned_canon(text: str) -> str:
    return "[GLOBAL PINNED CANON - IMMUTABLE RULES]\n" + text.strip()


def render_state_snapshot(text: str) -> str:
    return "[CURRENT STATE SNAPSHOT - MUTABLE HEAD]\n" + text.strip()


def render_frozen_ledger(cards: list[EpisodeCard], *, two_tier_trigger_cards=20, hot_card_window=15
                         ) -> tuple[str, list[str], list[str]]:
    split = max(0, len(cards) - hot_card_window) if two_tier_trigger_cards and len(cards) > two_tier_trigger_cards else 0
    cold, hot = cards[:split], cards[split:]
    return _render_cards(hot, cold), [c.episode_id for c in hot], [c.episode_id for c in cold]


def _render_cards(cards, cold=()) -> str:
    """Deterministically render frozen EpisodeCards into a compact Markdown ledger block."""
    if not cards and not cold:
        return ""

    lines: list[str] = [
        "[EPISODIC MEMORY LEDGER - READ ONLY]",
        "以下为本会话已闭合阶段的结构化结论卡。请严格遵守 Constraints，绝对不要复活 Rejected 中已否决的旧方案。",
        "如用户提及某段历史细节，可提示用户使用 `/unfold <episode_id>`。",
        "",
    ]
    for c in cold:
        row = (f"- {c.episode_id} [T{c.turn_range[0]}-T{c.turn_range[1]}] 主题：{c.topic} | "
               f"实体：{', '.join(c.entities)} | 约束:{len(c.constraints)} 废案:{len(c.rejected)} | /unfold {c.episode_id}")
        lines.append(" ".join(row.splitlines()))
    for card in cards:
        verified_tag = " [User Verified]" if card.user_verified else ""
        lines.append(
            f"### {card.episode_id} (Turns {card.turn_range[0]}-{card.turn_range[1]}) | 主题：{card.topic}{verified_tag}"
        )
        for label, items in (
            ("Confirmed", card.confirmed),
            ("Constraints", card.constraints),
            ("Rejected (DO NOT REVIVE)", card.rejected),
            ("Open Questions", card.open_questions),
        ):
            formatted = _format_slot_line(label, items)
            if formatted is not None:
                lines.append(formatted)
        lines.append("")

    return "\n".join(lines).rstrip()


def separate_images(value, images):
    """Keep image data in native content blocks, outside textual transcripts."""
    if isinstance(value, list):
        return [separate_images(item, images) for item in value]
    if isinstance(value, dict):
        if value.get("type") == "image_url" and "image_url" in value:
            images.append(value)
            return {"type": "text", "text": f"[Attached image {len(images)}]"}
        return {k: separate_images(v, images) for k, v in value.items()}
    return value


def render_ephemeral_unfold(unfolded_archives: dict[str, list[Turn]], *, images=None) -> str:
    """Render archived raw turns into an ephemeral, single-turn reference block."""
    if not unfolded_archives:
        return ""

    lines: list[str] = [
        "[EPHEMERAL ARCHIVE UNFOLD - CURRENT TURN ONLY]",
        "以下为本轮临时调取的已归档回合原始无损对话记录（仅本轮可见，下轮自动收回）。",
        "请优先服从上方 Frozen Cards 中已定稿的 Confirmed/Constraints，切勿把历史草稿中的 Rejected 废案重新激活。",
        "",
    ]
    if images is None:
        images = []
    for ep_id, turns in unfolded_archives.items():
        lines.append(f"#### Archived Raw Transcript: {ep_id}")
        for turn in turns:
            lines.append(f"[Turn {turn.turn_id} | User]: {turn.user_content}")
            if turn.raw_messages:
                lines.append("[Raw messages] " + json.dumps(separate_images(turn.raw_messages, images), ensure_ascii=False))
            lines.append(f"[Turn {turn.turn_id} | Assistant]: {turn.assistant_content}")
        lines.append("")

    return "\n".join(lines).rstrip()


def compute_messages_sha256(messages: list[dict[str, Any]]) -> str:
    """Deterministic byte-level SHA-256 hash of an OpenAI messages slice."""
    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ContextBuilder:
    """Assembles the U-shaped message list sent to the primary LLM."""

    def __init__(
        self,
        *,
        ledger_injection_mode: Literal["system", "user_assistant_pair"] = "system",
    ) -> None:
        self.ledger_injection_mode = ledger_injection_mode

    def build(
        self,
        *,
        system_messages: list[dict[str, Any]],
        frozen_cards: list[EpisodeCard],
        active_turns: list[Turn],
        current_user_message: str | None,
        unfolded_archives: dict[str, list[Turn]] | None = None,
        boundary_damping_active: bool = False,
        piggyback_system_suffix: str | None = None,
        preflight_system_suffix: str | None = None,
        pinned_canon: str | None = None,
        state_snapshot: str | None = None,
        two_tier_trigger_cards: int = 0,
        hot_card_window: int = 0,
        in_progress_messages: list[dict] | None = None,
        unfolded_blobs: dict[str, dict] | None = None,
        recalled_cards: list[EpisodeCard] | None = None,
        full_linear_token_estimate: int = 0,
        cjk_factor: float = 0.75,
    ) -> BuiltContext:
        """Assemble [System] + [Frozen Cards] + [Ephemeral Unfold?] + [Active Buffer] + [Current User]."""
        messages: list[dict[str, Any]] = []

        piggyback_system_suffix = "\n\n".join(filter(None, (piggyback_system_suffix, preflight_system_suffix)))
        # 1. Original System Prompt (preserved verbatim; optional deterministic piggyback suffix)
        if system_messages:
            for idx, msg in enumerate(system_messages):
                copied = dict(msg)
                if piggyback_system_suffix and idx == len(system_messages) - 1:
                    base_content = str(copied.get("content", ""))
                    copied["content"] = f"{base_content}\n\n{piggyback_system_suffix}".strip()
                messages.append(copied)
        elif piggyback_system_suffix:
            messages.append({"role": "system", "content": piggyback_system_suffix})

        if pinned_canon:
            messages.append({"role": "system", "content": render_pinned_canon(pinned_canon)})

        # Frozen Episode Cards (top high-attention anchor)
        card_ids_used: list[str] = []
        cold_ids = []
        if frozen_cards:
            ledger_text, card_ids_used, cold_ids = render_frozen_ledger(
                frozen_cards, two_tier_trigger_cards=two_tier_trigger_cards, hot_card_window=hot_card_window or 15)
            if self.ledger_injection_mode == "user_assistant_pair":
                messages.append({"role": "user", "content": ledger_text})
                messages.append(
                    {
                        "role": "assistant",
                        "content": "已确认以上 Frozen Episode Cards，我将严格遵守所有 Constraints 并杜绝复活 Rejected 废案。",
                    }
                )
            else:
                messages.append({"role": "system", "content": ledger_text})

        breakpoint_index = len(messages) - 1 if messages else None
        static_sha = compute_messages_sha256(messages)
        if state_snapshot:
            messages.append({"role": "system", "content": render_state_snapshot(state_snapshot)})
        if recalled_cards:
            messages.append({"role": "system", "content": "[EPHEMERAL RECALL]\n" + _render_cards(recalled_cards)})

        for blob_id, blob in (unfolded_blobs or {}).items():
            label = f"[EPHEMERAL ARCHIVE UNFOLD - CURRENT TURN ONLY] {blob_id}"
            if blob["type"] == "image":
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": label + " " + blob["mime"]}, blob["content"]]})
            elif isinstance(blob["content"], list):
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": label}, *blob["content"]]})
            else:
                messages.append({"role": "system", "content": label + "\n" + blob["content"]})

        # Ephemeral Unfold Block (optional, current turn only, NEVER enters Active Buffer)
        unfolded_ids: list[str] = []
        if unfolded_archives:
            non_empty = {ep_id: turns for ep_id, turns in unfolded_archives.items() if turns}
            if non_empty:
                unfolded_ids = list(non_empty.keys())
                images = []
                unfold_text = render_ephemeral_unfold(non_empty, images=images)
                if self.ledger_injection_mode == "user_assistant_pair":
                    messages.append({"role": "user", "content": unfold_text})
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "已读取本轮临时展开的历史原文，仅用于当前回合参考。",
                        }
                    )
                else:
                    messages.append({"role": "system", "content": unfold_text})

                if images:
                    messages.append({"role": "user", "content": [
                        {"type": "text", "text": "[Temporary archive images]"}, *images]})

        # 4. Active Working Buffer (100% lossless original stream + optional topic boundary soft reset)
        damping_applied = False
        if boundary_damping_active:
            damping_applied = True
            if self.ledger_injection_mode == "user_assistant_pair":
                messages.append({"role": "user", "content": BOUNDARY_RESET_TEXT})
                messages.append({"role": "assistant", "content": "明白，已切换至新话题回合。"})
            else:
                messages.append({"role": "system", "content": BOUNDARY_RESET_TEXT})

        active_turn_ids: list[int] = []
        for turn in active_turns:
            active_turn_ids.append(turn.turn_id)
            if turn.raw_messages:
                messages.extend(turn.raw_messages)
                continue
            messages.append({"role": "user", "content": turn.user_content})
            messages.append({"role": "assistant", "content": turn.assistant_content})

        # Compute deterministic hash of everything preceding the current user message
        prefix_sha = compute_messages_sha256(messages)

        if in_progress_messages:
            messages.extend(in_progress_messages)
        elif current_user_message is not None:
            messages.append({"role": "user", "content": current_user_message})

        return BuiltContext(
            messages=messages,
            cache_breakpoint_index=breakpoint_index,
            static_prefix_sha256=static_sha,
            pinned_canon_used=bool(pinned_canon),
            snapshot_used=bool(state_snapshot),
            recalled_card_ids=[c.episode_id for c in recalled_cards or []],
            estimated_full_linear_tokens=full_linear_token_estimate,
            estimated_prompt_tokens=sum(measure(messages, cjk_factor)),
            cold_index_card_ids=cold_ids,
            card_ids_used=card_ids_used,
            unfolded_episode_ids=unfolded_ids,
            active_turn_ids=active_turn_ids,
            boundary_damping_applied=damping_applied,
            prefix_sha256=prefix_sha,
        )
