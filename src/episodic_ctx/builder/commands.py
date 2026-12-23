"""Parser for user slash commands (/unfold, /fold, /cards) and explicit episode ID references."""

from __future__ import annotations

import re

from episodic_ctx.models import ParsedCommand

_EPISODE_ID_RE = re.compile(r"\b(ep_\d{3,})\b", re.IGNORECASE)
_UNFOLD_CMD_RE = re.compile(r"^\s*/unfold(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_FOLD_CMD_RE = re.compile(r"^\s*/fold(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_CARDS_CMD_RE = re.compile(r"^\s*/cards(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)


def _extract_unique_episode_ids(text: str) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for match in _EPISODE_ID_RE.finditer(text):
        ep_id = match.group(1).lower()
        if ep_id not in seen:
            seen.add(ep_id)
            result.append(ep_id)
    return result


def parse_user_command(
    user_text: str,
    *,
    auto_unfold_episode_refs: bool = True,
) -> ParsedCommand:
    """Inspect a user prompt for `/unfold`, `/fold`, `/cards`, or explicit `ep_XXX` references."""
    raw = user_text or ""
    stripped = raw.strip()

    if stripped.lower() == "/status":
        return ParsedCommand(kind="status", is_standalone=True)
    parts = stripped.split(maxsplit=2)
    if parts and parts[0].lower() in ("/pin", "/snapshot", "/refold"):
        kind = parts[0][1:].lower()
        argument = parts[2] if len(parts) == 3 else ""
        target = parts[1].lower() if len(parts) >= 2 else "show"
        if kind == "refold":
            ids = [target] if _EPISODE_ID_RE.fullmatch(target) else []
            return ParsedCommand(kind=kind, episode_ids=ids, argument=argument, is_standalone=True)
        return ParsedCommand(kind=kind, subcommand=target, argument=argument, is_standalone=True)

    # 1. /cards [ep_XXX ...]
    cards_match = _CARDS_CMD_RE.match(stripped)
    if cards_match:
        rest = (cards_match.group(1) or "").strip()
        ep_ids = _extract_unique_episode_ids(rest)
        return ParsedCommand(
            kind="cards",
            episode_ids=ep_ids,
            argument=rest,
            cleaned_prompt="",
            is_standalone=True,
        )

    # 2. /fold [optional topic hint] (\n optional follow-up prompt)
    fold_match = _FOLD_CMD_RE.match(stripped)
    if fold_match:
        rest = (fold_match.group(1) or "").strip()
        if "\n" in rest:
            first_line, follow_up = rest.split("\n", 1)
            follow_up_clean = follow_up.strip()
            return ParsedCommand(
                kind="fold",
                episode_ids=[],
                argument=first_line.strip(),
                cleaned_prompt=follow_up_clean,
                is_standalone=(follow_up_clean == ""),
            )
        return ParsedCommand(
            kind="fold",
            episode_ids=[],
            argument=rest,
            cleaned_prompt="",
            is_standalone=True,
        )

    # 3. /unfold <ep_id> [ep_id2 ...] [optional user question]
    unfold_match = _UNFOLD_CMD_RE.match(stripped)
    if unfold_match:
        rest = (unfold_match.group(1) or "").strip()
        ep_ids: list[str] = []
        blob_ids = []
        # Consume leading episode IDs right after /unfold
        remaining = rest
        while True:
            token_match = re.match(r"^(ep_\d{3,}|blob_[0-9a-f]{6,16})(?:\s+|$)", remaining, re.IGNORECASE)
            if not token_match:
                break
            ep_id = token_match.group(1).lower()
            ids = blob_ids if ep_id.startswith("blob_") else ep_ids
            if ep_id not in ids:
                ids.append(ep_id)
            remaining = remaining[token_match.end():].lstrip()

        # Also catch any additional ep_XXX mentioned later in the same /unfold prompt
        for extra_id in _extract_unique_episode_ids(remaining):
            if extra_id not in ep_ids:
                ep_ids.append(extra_id)

        cleaned = remaining.strip()
        return ParsedCommand(
            kind="unfold",
            blob_ids=blob_ids,
            episode_ids=ep_ids,
            argument=rest,
            cleaned_prompt=cleaned,
            is_standalone=(cleaned == ""),
        )

    # 4. Inline `/unfold ep_XXX` embedded mid-sentence
    inline_unfold = re.search(r"/unfold\s+(ep_\d{3,})", stripped, re.IGNORECASE)
    if inline_unfold:
        ep_ids = _extract_unique_episode_ids(stripped)
        cleaned = re.sub(r"/unfold\s+ep_\d{3,}", "", stripped, flags=re.IGNORECASE).strip()
        return ParsedCommand(
            kind="unfold",
            episode_ids=ep_ids,
            argument=inline_unfold.group(1).lower(),
            cleaned_prompt=cleaned or stripped,
            is_standalone=False,
        )

    # 5. Plain prompt with optional explicit reference to an archived episode ID (e.g. "参考 ep_002")
    if auto_unfold_episode_refs:
        referenced = _extract_unique_episode_ids(stripped)
        if referenced:
            return ParsedCommand(
                kind="none",
                episode_ids=referenced,
                argument="",
                cleaned_prompt=raw,
                is_standalone=False,
            )

    return ParsedCommand(
        kind="none",
        episode_ids=[],
        argument="",
        cleaned_prompt=raw,
        is_standalone=False,
    )
