"""White-box cross-project / cross-harness Global Canon (`~/.memcard/global_canon.md`).

Design invariants:
- White-box Markdown file stored at `MEMCARD_HOME/global_canon.md`.
- Supports 4 canonical scopes aligned 1:1 with project profiles: `all`, `engineering` (shortcut alias `work`),
  `creative` (shortcut alias `chat`), and `general`; unheaded top-level lines default to `all`.
- Generous personal storage cap (`100_000` chars) paired with spacious per-profile hot-injection
  ceiling (`32_000` tokens) so power users are never artificially boxed in while light users pay
  only for what they actually write.
- Supports manual white-box editing, conversational AI add/erase (`memcard_pin(scope="global")`),
  and safe cross-project repeated-preference auto-promotion with erase-blacklist protection.
- Project-level `Pinned Canon` ALWAYS takes precedence over `Global Canon`.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from episodic_ctx.models import estimate_tokens

GLOBAL_CANON_FILENAME = "global_canon.md"
GLOBAL_CANON_SCOPES: tuple[str, ...] = ("all", "engineering", "creative", "general")
VALID_PROFILES: tuple[str, ...] = ("engineering", "creative", "general")
GLOBAL_CANON_MAX_CHARS: int = 100_000
GLOBAL_CANON_MAX_INJECT_TOKENS: int = 32_000
GLOBAL_MAX_OPEN_TASKS: int = 1_000
GLOBAL_REMINDER_INJECT_LIMIT: int = 20
GLOBAL_CANON_HEADING = "## Global Canon (User Preferences — Project Pinned Canon takes precedence)"

_SCOPE_HEADING_RE = re.compile(
    r"^\s*#{1,3}\s*(all|work|engineering|chat|creative|general)(?:\b|[\s(（:：—-]|$)",
    re.IGNORECASE,
)


def normalize_global_canon_text(raw_text: str) -> str:
    return (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def global_canon_sha256(raw_text: str) -> str:
    normalized = normalize_global_canon_text(raw_text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_profile_name(profile: str | None) -> str:
    cleaned = (profile or "engineering").strip().lower()
    if cleaned == "work":
        return "engineering"
    if cleaned == "chat":
        return "creative"
    return cleaned if cleaned in VALID_PROFILES else "engineering"


def normalize_global_scope(scope: str | None, *, default: str = "all") -> str:
    cleaned = (scope or default).strip().lower()
    if cleaned in ("engineering", "work"):
        return "engineering"
    if cleaned in ("creative", "chat"):
        return "creative"
    if cleaned == "general":
        return "general"
    if cleaned == "all":
        return "all"
    return default


def profile_to_global_scope(profile: str | None) -> str:
    return normalize_profile_name(profile)


def _dedup_rule_key(line: str) -> str:
    stripped = re.sub(r"^[-*•]\s+", "", line.strip())
    return " ".join(stripped.split()).lower()


def _format_rule_line(rule: str) -> str:
    cleaned = " ".join(re.sub(r"^[-*•]\s+", "", (rule or "").strip()).split())
    return f"- {cleaned}" if cleaned else ""


def parse_global_canon(raw_text: str) -> dict[str, list[str]]:
    """Parse white-box `global_canon.md` into the 4 canonical scopes (`all/engineering/creative/general`)."""
    sections: dict[str, list[str]] = {scope: [] for scope in GLOBAL_CANON_SCOPES}
    current = "all"
    normalized = normalize_global_canon_text(raw_text)
    if not normalized:
        return sections
    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("<!--") and line.endswith("-->"):
            continue
        match = _SCOPE_HEADING_RE.match(line)
        if match:
            current = normalize_global_scope(match.group(1), default="all")
            continue
        sections[current].append(line)
    return sections


def filter_global_canon_for_profile(raw_text: str, profile: str | None = "engineering") -> str:
    """Return deduplicated global rules active for `profile` (`all` + `engineering/creative/general`)."""
    target_scope = profile_to_global_scope(profile)
    sections = parse_global_canon(raw_text)
    lines: list[str] = []
    seen: set[str] = set()
    for scope in ("all", target_scope):
        for line in sections[scope]:
            key = _dedup_rule_key(line)
            if not key or key in seen:
                continue
            seen.add(key)
            lines.append(line)
    return "\n".join(lines)


def clip_global_canon_to_budget(
    effective_text: str,
    *,
    max_tokens: int = GLOBAL_CANON_MAX_INJECT_TOKENS,
) -> str:
    """Defensively bound an already-filtered global canon block to `max_tokens`."""
    text = normalize_global_canon_text(effective_text)
    if not text or max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    kept: list[str] = []
    for line in text.split("\n"):
        candidate = "\n".join([*kept, line]) if kept else line
        if estimate_tokens(candidate) <= max_tokens:
            kept.append(line)
        else:
            break
    if kept:
        return "\n".join(kept)
    first = text.split("\n", 1)[0]
    lo, hi = 0, len(first)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(first[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return first[:lo].rstrip()


def render_effective_global_canon(
    raw_text: str,
    profile: str | None = "engineering",
    *,
    max_tokens: int = GLOBAL_CANON_MAX_INJECT_TOKENS,
) -> str:
    """Filter `raw_text` for `profile` and defensively cap at `max_tokens`."""
    filtered = filter_global_canon_for_profile(raw_text, profile)
    return clip_global_canon_to_budget(filtered, max_tokens=max_tokens)


def validate_global_canon(
    raw_text: str,
    *,
    max_chars: int = GLOBAL_CANON_MAX_CHARS,
    max_inject_tokens: int = GLOBAL_CANON_MAX_INJECT_TOKENS,
) -> str:
    """Validate white-box global canon before saving; raises ValueError if over limit."""
    normalized = normalize_global_canon_text(raw_text)
    if len(normalized) > max_chars:
        raise ValueError(
            f"Global canon exceeds max length ({len(normalized)}/{max_chars} chars)"
        )
    for profile in VALID_PROFILES:
        filtered = filter_global_canon_for_profile(normalized, profile)
        tokens = estimate_tokens(filtered) if filtered else 0
        if tokens > max_inject_tokens:
            raise ValueError(
                f"Global canon for profile '{profile}' exceeds max injection budget "
                f"({tokens}/{max_inject_tokens} tokens)"
            )
    return normalized


def add_rule_to_global_canon(
    raw_text: str,
    rule: str,
    *,
    category: str = "all",
    max_chars: int = GLOBAL_CANON_MAX_CHARS,
    max_inject_tokens: int = GLOBAL_CANON_MAX_INJECT_TOKENS,
) -> tuple[str, bool]:
    """Insert a deduplicated rule under `## <category>` in `global_canon.md`."""
    target_scope = normalize_global_scope(category, default="all")
    formatted = _format_rule_line(rule)
    normalized = normalize_global_canon_text(raw_text)
    if not formatted:
        return normalized, False
    key = _dedup_rule_key(formatted)
    sections = parse_global_canon(normalized)
    existing_keys = {
        _dedup_rule_key(item)
        for sc in (("all",) if target_scope == "all" else ("all", target_scope))
        for item in sections[sc]
    }
    if key in existing_keys:
        return normalized, False

    if not normalized:
        updated = f"## {target_scope}\n{formatted}"
    else:
        lines = normalized.split("\n")
        target_heading_idx: int | None = None
        next_heading_idx: int = len(lines)
        for idx, line in enumerate(lines):
            m = _SCOPE_HEADING_RE.match(line.strip())
            if not m:
                continue
            sc = normalize_global_scope(m.group(1), default="all")
            if target_heading_idx is None:
                if sc == target_scope:
                    target_heading_idx = idx
            else:
                next_heading_idx = idx
                break
        if target_heading_idx is not None:
            insert_at = next_heading_idx
            while insert_at > target_heading_idx + 1 and not lines[insert_at - 1].strip():
                insert_at -= 1
            lines.insert(insert_at, formatted)
            updated = "\n".join(lines)
        else:
            updated = f"{normalized}\n\n## {target_scope}\n{formatted}"

    validated = validate_global_canon(
        updated, max_chars=max_chars, max_inject_tokens=max_inject_tokens
    )
    return validated, True


def remove_rule_from_global_canon(
    raw_text: str,
    *,
    rule: str | None = None,
    index: int | None = None,
    category: str | None = None,
    exact_only: bool = False,
) -> tuple[str, list[str]]:
    """Remove matching rule(s) from `global_canon.md`, returning `(updated_text, removed_rules)`."""
    normalized = normalize_global_canon_text(raw_text)
    if not normalized:
        return "", []
    scope_filter = normalize_global_scope(category, default="all") if category else None
    target_key = _dedup_rule_key(rule or "")
    lines = normalized.split("\n")
    current_scope = "all"
    rule_positions: list[tuple[int, str, str]] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or (stripped.startswith("<!--") and stripped.endswith("-->")):
            continue
        m = _SCOPE_HEADING_RE.match(stripped)
        if m:
            current_scope = normalize_global_scope(m.group(1), default="all")
            continue
        if scope_filter is None or current_scope == scope_filter:
            rule_positions.append((idx, stripped, _dedup_rule_key(stripped)))

    to_delete: set[int] = set()
    removed: list[str] = []
    if exact_only:
        # Undo may only remove the one unedited line inserted by approval.
        matches = [r for r in rule_positions if lines[r[0]] == _format_rule_line(rule or "")]
        if not target_key or len(matches) != 1:
            return normalized, []
        idx, text, _ = matches[0]
        to_delete.add(idx)
        removed.append(text)
    elif target_key:
        exact = [item for item in rule_positions if item[2] == target_key]
        matches = exact or [item for item in rule_positions if target_key in item[2]]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous rule: {[m[1] for m in matches]}")
        for idx, text, _ in matches:
            to_delete.add(idx)
            removed.append(text)
    elif index is not None and 1 <= index <= len(rule_positions):
        idx, text, _ = rule_positions[index - 1]
        to_delete.add(idx)
        removed.append(text)

    if not to_delete:
        return normalized, []

    kept = [line for idx, line in enumerate(lines) if idx not in to_delete]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    if cleaned and not any(parse_global_canon(cleaned).values()):
        cleaned = ""
    return cleaned, removed


def describe_global_canon(
    raw_text: str,
    *,
    active_profile: str | None = "engineering",
    max_chars: int = GLOBAL_CANON_MAX_CHARS,
    max_inject_tokens: int = GLOBAL_CANON_MAX_INJECT_TOKENS,
) -> dict[str, Any]:
    """Build white-box metadata payload for `/api/v1/global-canon`, `/api/v1/global/overview`, and `overview()`."""
    normalized = normalize_global_canon_text(raw_text)
    prof = normalize_profile_name(active_profile)
    sections = parse_global_canon(normalized)
    profile_tokens: dict[str, int] = {}
    for p in VALID_PROFILES:
        filtered = filter_global_canon_for_profile(normalized, p)
        profile_tokens[p] = estimate_tokens(filtered) if filtered else 0
    effective_text = render_effective_global_canon(
        normalized, prof, max_tokens=max_inject_tokens
    )
    over_limit = (len(normalized) > max_chars) or any(
        tok > max_inject_tokens for tok in profile_tokens.values()
    )
    return {
        "text": normalized,
        "sha256": global_canon_sha256(normalized),
        "sections": sections,
        "char_count": len(normalized),
        "max_chars": max_chars,
        "max_inject_tokens": max_inject_tokens,
        "effective_profile": prof,
        "effective_scope": profile_to_global_scope(prof),
        "effective_text": effective_text,
        "effective_tokens": profile_tokens[prof],
        "profile_tokens": profile_tokens,
        "over_limit": over_limit,
    }
