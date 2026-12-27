"""Global Memory Hub white-box ledger (`~/.memcard/global/`).

Provides:
- Global Open Tasks & cross-project Reminders (`~/.memcard/global/pending_tasks.json`, capped at 1000 open)
- Global 4-Slot Cold Memory Cards (`~/.memcard/global/cards/gc_XXX.{json,md}`, 0 default prompt token overhead,
  BM25/keyword recall on demand)
- Cross-Project Non-Standard Preference Proposer (`~/.memcard/global/auto_learning.json`):
  zero-LLM deterministic detector that observes clean user speech (stripping attachments/metadata/code),
  strictly rejects any project-specific or code-bearing sentence, and creates PENDING proposals (never
  silently mutating `global_canon.md`) once a truly universal preference recurs across >= 2 distinct
  projects (or carries an explicit imperative global directive), with permanent dismiss blacklisting.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from episodic_ctx.models import utc_now_iso
from episodic_ctx.storage.file_ledger import ConcurrencyConflictError, FileLedger, _atomic_write_text
from episodic_ctx.storage.global_canon import (
    GLOBAL_CANON_FILENAME,
    GLOBAL_MAX_OPEN_TASKS,
    GLOBAL_REMINDER_INJECT_LIMIT,
    add_rule_to_global_canon,
    describe_global_canon,
    normalize_global_canon_text,
    normalize_global_scope,
    profile_to_global_scope,
    remove_rule_from_global_canon,
)
from episodic_ctx.storage.pin_proposals import PROHIBITION_CUES

GlobalScopeKind = Literal["all", "engineering", "creative", "general"]
GlobalSourceKind = Literal["manual", "ai", "promoted", "distilled", "auto"]

GLOBAL_DISTILL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "worth_promoting",
        "skip_reason",
        "topic",
        "scope",
        "confirmed",
        "constraints",
        "rejected",
        "open_questions",
        "entities",
    ],
    "properties": {
        "worth_promoting": {"type": "boolean"},
        "skip_reason": {"type": "string"},
        "topic": {"type": "string"},
        "scope": {"type": "string", "enum": ["all", "engineering", "creative", "general"]},
        "confirmed": {"type": "array", "items": {"type": "string"}},
        "constraints": {"type": "array", "items": {"type": "string"}},
        "rejected": {"type": "array", "items": {"type": "string"}},
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "entities": {"type": "array", "items": {"type": "string"}},
    },
}

_ANCHOR_RE = re.compile(r"\[T\d+\]\s*(?:[\"“][^\"”]{0,80}[\"”]\s*)?")
_PATH_INLINE_RE = re.compile(
    r"(?:[a-zA-Z]:\\[\w.\\/-]+|(?:src|tests|docs|scripts)/[\w./:-]+(?:#L\d+(?:-L?\d+)?)?)"
)
_TRANSFERABLE_RULE_RE = re.compile(
    r"(?:never|always|avoid|must\s+not|do\s+not|prefer|keep\s+.+\s+synchronous|"
    r"绝不|严禁|禁止|始终|一律|避免|不要|必须|优先|统一用|默认用|先给结论)",
    re.IGNORECASE,
)


def build_distill_messages(card: Any, *, target_scope: str) -> list[dict[str, str]]:
    """Build single-pass messages for compliant same-host LLM distillation with a strict universality gate."""
    sc = normalize_global_scope(target_scope, default="engineering")
    payload = {
        "topic": getattr(card, "topic", ""),
        "confirmed": list(getattr(card, "confirmed", ()) or ()),
        "constraints": list(getattr(card, "constraints", ()) or ()),
        "rejected": list(getattr(card, "rejected", ()) or ()),
        "open_questions": list(getattr(card, "open_questions", ()) or ()),
        "entities": list(getattr(card, "entities", ()) or ()),
    }
    system = (
        "You are a strict gatekeeper deciding whether a project episodic memory card contains "
        "genuinely UNIVERSAL, cross-project knowledge worth saving to the user's Global Memory Hub. "
        "Apply the 6-Month Unrelated-Project Test to EVERY point: "
        "'Six months from now, in a COMPLETELY DIFFERENT repository and tech stack, is this exact rule or pitfall "
        "still directly actionable and valuable?'\n"
        "RULES:\n"
        "1. Most project cards are feature changelogs, UI layout tweaks, threshold tuning, naming changes, or "
        "single-app bugfixes. If so, set worth_promoting=false and explain concisely in skip_reason.\n"
        "2. NEVER inflate, stretch, or paraphrase project-specific fixes into generic textbook platitudes just to fill a card.\n"
        "3. Only set worth_promoting=true when truly durable, transferable insights exist (e.g. OS/runtime/DB pitfalls, "
        "hard security/compliance invariants, enduring personal workflow or writing-style rules).\n"
        "4. When worth_promoting=true, keep at most 1-3 ultra-crisp, atomic bullets per applicable slot and leave "
        "empty slots as []. STRICTLY REMOVE file paths, code identifiers, parameter names, test counts, build/task IDs, "
        "versions, and [T#] anchors. Write in the same language as the input card.\n"
        "Return strict JSON matching the schema with scope in all|engineering|creative|general."
    )
    user = (
        f"Suggested scope: {sc}\n"
        f"Source project card:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_native_distill_prompt(card: Any, *, target_scope: str) -> str:
    """Build a zero-key native MCP App instruction with an explicit universality rejection gate."""
    sc = normalize_global_scope(target_scope, default="engineering")
    payload = {
        "episode_id": getattr(card, "episode_id", ""),
        "topic": getattr(card, "topic", ""),
        "confirmed": list(getattr(card, "confirmed", ()) or ()),
        "constraints": list(getattr(card, "constraints", ()) or ()),
        "rejected": list(getattr(card, "rejected", ()) or ()),
        "open_questions": list(getattr(card, "open_questions", ()) or ()),
        "entities": list(getattr(card, "entities", ()) or ()),
    }
    return (
        "[MemCard · Distill to Global Hub (Strict Universality Gate)]\n"
        "Apply the 6-Month Unrelated-Project Test before writing ANYTHING to Global Memory:\n"
        "1. Keep ONLY genuinely universal, durable insights (hard OS/DB/tooling pitfalls, enduring invariants, "
        "or long-term personal workflow/style rules) that still directly help 6 months from now in a completely unrelated repo.\n"
        "2. NEVER stretch or inflate single-project UI tweaks, parameter tuning, naming decisions, or repo-specific bugfixes "
        "into generic textbook essays. Strip ALL file paths, code identifiers, test counts, build/task IDs, versions, and [T#] anchors.\n"
        "3. If nothing in this card passes the universality gate, DO NOT call `memcard_commit_card` — simply tell the user "
        "concisely why the card was skipped (project-specific, not universal enough for Global Memory).\n"
        "4. Only if genuinely universal lessons remain, keep at most 1-3 crisp atomic bullets per relevant slot (leave others empty) and save via:\n"
        f"`memcard_commit_card(scope=\"global\", category=\"{sc}\", topic=..., confirmed=..., "
        f"constraints=..., rejected=..., open_questions=[], entities=...)`\n\n"
        f"Source project card:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _clean_distilled_line(line: str) -> str:
    text = _ANCHOR_RE.sub("", (line or "").strip())
    text = _PATH_INLINE_RE.sub("", text)
    text = re.sub(r"\(\s*\)|（\s*）", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" ·,;，；:-")
    return text


def filter_distilled_items(items: list[Any], *, max_items: int = 3) -> list[str]:
    """Post-filter LLM or local distilled bullets so project-specific/code artifacts never leak into Global Hub."""
    kept: list[str] = []
    seen: set[str] = set()
    for raw in items or []:
        raw_s = str(raw or "").strip()
        if not raw_s or _looks_project_specific(raw_s):
            continue
        cleaned = _clean_distilled_line(raw_s)
        if len(cleaned) < 6 or len(cleaned) > 160 or _looks_project_specific(cleaned):
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(cleaned)
        if len(kept) >= max_items:
            break
    return kept


def distilled_topic(topic: str) -> str:
    cleaned = _clean_distilled_line(topic)
    if not cleaned or _looks_project_specific(cleaned):
        return "通用经验" if re.search(r"[\u4e00-\u9fff]", topic) else "Global Insight"
    return cleaned


def distilled_entities(items) -> list[str]:
    return [v for item in items if (v := str(item).strip()) and not _looks_project_specific(v)][:8]


def distill_card_locally(card: Any, *, target_scope: str) -> dict[str, Any]:
    """Strict deterministic offline fallback distiller: never promotes project-specific lines."""
    sc = normalize_global_scope(target_scope, default="engineering")
    raw_topic = distilled_topic(getattr(card, "topic", ""))

    def _distill_slot(items: list[str], *, max_items: int = 3) -> list[str]:
        preferred: list[str] = []
        seen: set[str] = set()
        for raw in items:
            raw_s = str(raw or "").strip()
            if not raw_s or _looks_project_specific(raw_s):
                continue
            cleaned = _clean_distilled_line(raw_s)
            if len(cleaned) < 8 or len(cleaned) > 140 or _looks_project_specific(cleaned):
                continue
            if not _TRANSFERABLE_RULE_RE.search(cleaned):
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            preferred.append(cleaned)
            if len(preferred) >= max_items:
                break
        return preferred

    confirmed = _distill_slot(list(getattr(card, "confirmed", ()) or ()))
    constraints = _distill_slot(list(getattr(card, "constraints", ()) or ()))
    rejected = _distill_slot(list(getattr(card, "rejected", ()) or ()))
    total = len(confirmed) + len(constraints) + len(rejected)
    entities = distilled_entities(getattr(card, "entities", ()))
    return {
        "worth_promoting": total > 0,
        "skip_reason": "" if total > 0 else "No universal cross-project rules survived strict filtering (card is project-specific).",
        "scope": sc,
        "topic": raw_topic,
        "confirmed": confirmed,
        "constraints": constraints,
        "rejected": rejected,
        "open_questions": [],
        "entities": entities,
    }

GLOBAL_DIR_NAME = "global"
GLOBAL_TASKS_FILE = "pending_tasks.json"
GLOBAL_CARDS_DIR = "cards"
GLOBAL_AUTO_FILE = "auto_learning.json"

PREFERENCE_CUES: tuple[str, ...] = (
    *PROHIBITION_CUES,
    "以后都",
    "每次都",
    "始终",
    "一律",
    "偏好",
    "习惯",
    "先给结论",
    "统一用",
    "默认用",
    "记住我",
    "全局记住",
    "写入全局",
    "记到全局",
    "always ",
    "prefer ",
    "remember globally",
    "save to global",
)

# Strictly imperative user directives — NEVER bare topic nouns like "全局偏好" or "跨项目".
EXPLICIT_GLOBAL_INTENT_CUES: tuple[str, ...] = (
    "全局记住",
    "记住全局",
    "写入全局",
    "记到全局",
    "以后所有项目都",
    "所有项目都请",
    "所有项目一律",
    "所有项目始终",
    "remember globally",
    "save to global",
    "across all projects always",
    "in all projects always",
    "for all projects always",
)

_PROJECT_SPECIFIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[a-zA-Z]:\\"),
    re.compile(r"(?:^|\s)/(?:Users|home|var|etc|tmp|opt)/"),
    re.compile(r"\b(?:src|tests|docs|scripts|api|lib|app)/[\w./-]+", re.I),
    re.compile(r"\b[\w-]+\.(?:py|ts|tsx|js|jsx|json|yaml|yml|toml|sql|md|html|css|sh|ps1|exe|log|db)\b", re.I),
    re.compile(r"https?://|localhost|127\.0\.0\.1|:\d{4,5}\b", re.I),
    re.compile(r"(?:这个项目|本仓库|本项目|当前项目|当前分支|本卡|这张卡|这个页面|这个面板|this project|this repo|this branch|this file|this card)", re.I),
    # Code identifiers, assignments, DOM selectors, anchors, versions, and quantitative build/token metrics
    re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"),
    re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b"),
    re.compile(r"\b[A-Za-z_]\w*\(\)"),
    re.compile(r"=\s*(?:True|False|None|\d+|[\"'])|(?:==|!=|>=|<=)\s*\d+"),
    re.compile(r"(?:^|\s)[#.][a-z][a-z0-9_-]{2,}\b", re.I),
    re.compile(r"\[T\d+\]|\b(?:ep|gc)_\d+\b", re.I),
    re.compile(r"\bv\d+\.\d+|\b\d+\s*/\s*\d+\b|\b\d[\d,]*\s*(?:tok|tokens?|chars?|ms|KB|MB)\b", re.I),
    re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{8,16}\b", re.I),
    re.compile(r"^\s*[\"'\u201c\u201d]|[\"']\s*:|[{}]"),
)

_MEMCARD_BLOCK_RE = re.compile(r"<!--\s*MEMCARD_CONTEXT_START\s*-->.*?<!--\s*MEMCARD_CONTEXT_END\s*-->", re.S)
_META_TAG_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|SYSTEM_MESSAGE|send_user_message_question_reply)>.*?"
    r"(?:</(?:ADDITIONAL_METADATA|SYSTEM_MESSAGE|send_user_message_question_reply)>|$)",
    re.S | re.I,
)
_USER_REQ_RE = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", re.S | re.I)
_FENCED_CODE_RE = re.compile(r"```.*?```", re.S)
_ATTACHED_LINE_RE = re.compile(r"(?m)^\s*(?:Attached context:\s*@\[[^\]]+\]|\[MemCard\s*·[^\]]+\]).*$")

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


class GlobalTask(BaseModel):
    id: str
    text: str
    priority: Literal["P0", "P1", "P2"] = "P1"
    scope: GlobalScopeKind = "all"
    remind: bool = False
    status: Literal["open", "done"] = "open"
    source: Literal["manual", "ai", "auto"] = "manual"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @field_validator("scope", mode="before")
    @classmethod
    def _normalize_scope(cls, value: Any) -> str:
        return normalize_global_scope(str(value) if value is not None else None, default="all")


class CorruptStateError(ValueError):
    """An existing ledger cannot safely be updated."""


def validate_slots(values):
    for key in ("confirmed","constraints","rejected","open_questions","entities"):
        v = values.get(key)
        if v is not None and (not isinstance(v,list) or not all(isinstance(x,str) for x in v)):
            raise ValueError(f"{key} must be list[str]")


class GlobalCard(BaseModel):
    instance_id: str = ""

    def model_post_init(self, context):
        if not self.instance_id:
            self.instance_id = str(uuid.uuid5(uuid.NAMESPACE_URL, self.card_id + self.created_at))

    card_id: str
    scope: GlobalScopeKind = "all"
    topic: str
    confirmed: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    source: GlobalSourceKind = "manual"
    source_project_id: str | None = None
    source_episode_id: str | None = None
    revision: int = 1
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @field_validator("scope", mode="before")
    @classmethod
    def _normalize_scope(cls, value: Any) -> str:
        return normalize_global_scope(str(value) if value is not None else None, default="all")


class GlobalAutoEvent(BaseModel):
    id: str
    rule_text: str
    normalized_key: str
    scope: GlobalScopeKind = "all"
    project_ids: list[str] = Field(default_factory=list)
    project_count: int = 1
    status: Literal["active", "acked", "undone"] = "active"
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("scope", mode="before")
    @classmethod
    def _normalize_scope(cls, value: Any) -> str:
        return normalize_global_scope(str(value) if value is not None else None, default="all")


def _normalize_rule_key(rule: str) -> str:
    lowered = re.sub(r"^[-*•]\s+", "", (rule or "").strip()).lower()
    for cue in (*EXPLICIT_GLOBAL_INTENT_CUES, "请", "帮我", "please "):
        lowered = lowered.replace(cue, "")
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", lowered)


def _grams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)} | set(re.findall(r"[a-z0-9_]+", text))


def _similar_keys(a: str, b: str, threshold: float = 0.58) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    negative = r"不要|禁止|别|避免|不得|严禁|never|donot|dont|avoid|forbid|mustnot"
    if bool(re.search(negative,a)) != bool(re.search(negative,b)):
        return False
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return False
    return len(ga & gb) >= threshold * max(1, len(ga | gb))


def _looks_project_specific(sentence: str) -> bool:
    return any(pat.search(sentence) for pat in _PROJECT_SPECIFIC_PATTERNS)


def _extract_clean_user_speech(user_content: str) -> str:
    """Strip host metadata, attached JSON payloads, MemCard blocks, and fenced code before scanning preferences."""
    text = _MEMCARD_BLOCK_RE.sub(" ", user_content or "")
    text = _META_TAG_RE.sub(" ", text)
    m = _USER_REQ_RE.search(text)
    if m:
        text = m.group(1)
    text = _FENCED_CODE_RE.sub(" ", text)
    text = _ATTACHED_LINE_RE.sub(" ", text)
    return text


def _extract_preference_candidates(user_content: str) -> list[tuple[str, bool]]:
    """Extract clean `(sentence, explicit_global)` universal preference candidates from user speech only."""
    cleaned_speech = _extract_clean_user_speech(user_content)
    results: list[tuple[str, bool]] = []
    for raw in re.split(r"[。！？!?；;\n]|\.(?=\s|$)", cleaned_speech):
        sentence = " ".join(raw.strip().split())
        if len(sentence) < 5 or len(sentence) > 120:
            continue
        if _looks_project_specific(sentence):
            continue
        low = sentence.lower()
        explicit = any(cue in low for cue in EXPLICIT_GLOBAL_INTENT_CUES)
        has_cue = explicit or any(cue in low for cue in PREFERENCE_CUES)
        if not has_cue:
            continue
        results.append((sentence, explicit))
    return results


def _render_global_card_md(card: GlobalCard) -> str:
    lines = [
        f"# {card.card_id} · {card.topic}",
        "",
        f"- scope: {card.scope}",
        f"- source: {card.source}",
        f"- revision: v{card.revision}",
        f"- updated_at: {card.updated_at}",
        "",
    ]
    for title, items in (
        ("Confirmed", card.confirmed),
        ("Constraints", card.constraints),
        ("Rejected (DO NOT REVIVE)", card.rejected),
        ("Open Questions", card.open_questions),
        ("Entities", card.entities),
    ):
        if items:
            lines.append(f"## {title}")
            lines.extend(f"- {item}" for item in items)
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _tokenize_search(text: str) -> list[str]:
    low = (text or "").lower()
    raw = _TOKEN_RE.findall(low)
    out = list(raw)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", low)
    for run in cjk_runs:
        out.extend(run[i : i + 2] for i in range(len(run) - 1))
    return out


def recall_global_cards(
    query: str,
    cards: list[GlobalCard],
    *,
    profile: str | None = None,
    limit: int = 3,
) -> list[GlobalCard]:
    """Deterministic zero-LLM BM25/keyword recall over cold Global 4-Slot Cards."""
    q_tokens = _tokenize_search(query)
    if not q_tokens or not cards or limit <= 0:
        return []
    q_set = set(q_tokens)
    q_lower = query.strip().lower()
    target_scope = profile_to_global_scope(profile) if profile else None

    docs: list[tuple[GlobalCard, list[str], str]] = []
    df: dict[str, int] = {}
    for card in cards:
        blob = " ".join(
            [
                card.topic,
                *card.confirmed,
                *card.constraints,
                *card.rejected,
                *card.open_questions,
                *card.entities,
            ]
        )
        toks = _tokenize_search(blob)
        docs.append((card, toks, blob.lower()))
        for tok in set(toks):
            df[tok] = df.get(tok, 0) + 1

    n_docs = len(docs)
    avgdl = sum(len(toks) for _, toks, _ in docs) / max(1, n_docs)
    scored: list[tuple[float, GlobalCard]] = []
    for card, toks, blob_low in docs:
        if not toks:
            continue
        tf: dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        score = 0.0
        dl = len(toks)
        for qtok in q_set:
            freq = tf.get(qtok, 0)
            if not freq:
                continue
            idf = math.log(1.0 + (n_docs - df.get(qtok, 0) + 0.5) / (df.get(qtok, 0) + 0.5))
            score += idf * ((freq * 2.2) / (freq + 1.2 * (0.25 + 0.75 * dl / max(1.0, avgdl))))
        if q_lower and q_lower in blob_low:
            score += 3.0
        if score <= 0:
            continue
        if target_scope and card.scope in ("all", target_scope):
            score *= 1.15
        scored.append((score, card))

    scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
    return [card for _, card in scored[:limit]]


class GlobalHubLedger:
    """Coordinates `~/.memcard/global/` tasks, cold 4-slot cards, and cross-project auto-learning."""

    def __init__(self, repo: Any, *, memcard_home: Path) -> None:
        self.repo = repo
        self.memcard_home = Path(memcard_home).resolve()

    @cached_property
    def _card_files(self) -> FileLedger:
        # Diagnostic previews have no writable repository or publication journal.
        return FileLedger(self.cards_dir, repo=self.repo)

    @property
    def root_dir(self) -> Path:
        return self.memcard_home / GLOBAL_DIR_NAME

    @property
    def tasks_path(self) -> Path:
        return self.root_dir / GLOBAL_TASKS_FILE

    @property
    def cards_dir(self) -> Path:
        return self.root_dir / GLOBAL_CARDS_DIR

    @property
    def auto_path(self) -> Path:
        return self.root_dir / GLOBAL_AUTO_FILE

    @property
    def canon_path(self) -> Path:
        return self.memcard_home / GLOBAL_CANON_FILENAME

    # ---- Global Tasks & Reminders ----

    def _read_tasks_unlocked(self) -> list[GlobalTask]:
        try:
            raw = json.loads(self.tasks_path.read_text("utf8"))
            if not isinstance(raw, list):
                raise ValueError()
            tasks = [GlobalTask.model_validate(item) for item in raw]
            if len({t.id for t in tasks}) != len(tasks):
                raise ValueError()
            return tasks
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            raise CorruptStateError(str(self.tasks_path)) from exc

    def _write_tasks_unlocked(self, tasks: list[GlobalTask]) -> list[GlobalTask]:
        open_count = sum(1 for t in tasks if t.status == "open")
        if open_count > GLOBAL_MAX_OPEN_TASKS:
            raise ValueError(
                f"Global open task limit ({GLOBAL_MAX_OPEN_TASKS}) reached; close a task before adding more"
            )
        payload = [t.model_dump() for t in tasks]
        _atomic_write_text(self.tasks_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return tasks

    def list_tasks(self, *, scope: str | None = None, include_done: bool = True) -> list[GlobalTask]:
        with self.repo.fold_transaction():
            tasks = self._read_tasks_unlocked()
        if scope and scope != "all":
            target = normalize_global_scope(scope, default="all")
            tasks = [t for t in tasks if t.scope in ("all", target)]
        if not include_done:
            tasks = [t for t in tasks if t.status == "open"]
        return tasks

    def active_reminders(self, profile: str | None = "engineering", *, limit: int = GLOBAL_REMINDER_INJECT_LIMIT) -> list[GlobalTask]:
        """Return open global tasks flagged `remind=True` matching `profile` (`all` + mapped scope)."""
        target = profile_to_global_scope(profile)
        with self.repo.fold_transaction():
            tasks = self._read_tasks_unlocked()
        matched = [
            t for t in tasks
            if t.status == "open" and t.remind and t.scope in ("all", target)
        ]
        matched.sort(key=lambda t: (t.priority, t.created_at))
        return matched[:limit]

    def add_task(
        self,
        text: str,
        *,
        priority: Literal["P0", "P1", "P2"] = "P1",
        scope: str = "all",
        remind: bool | None = None,
        source: Literal["manual", "ai", "auto"] = "manual",
    ) -> tuple[GlobalTask, list[GlobalTask]]:
        cleaned = " ".join((text or "").split())
        if not cleaned:
            raise ValueError("Task text must not be empty")
        sc = normalize_global_scope(scope, default="all")
        should_remind = (priority == "P0") if remind is None else bool(remind)
        now = utc_now_iso()
        with self.repo.fold_transaction():
            tasks = self._read_tasks_unlocked()
            # Deduplicate active identical global task gracefully
            for existing in tasks:
                if existing.status == "open" and existing.scope == sc and existing.text.strip().lower() == cleaned.lower():
                    updated = existing.model_copy(
                        update=dict(
                            priority=min(existing.priority, priority),
                            remind=existing.remind or should_remind,
                            updated_at=now,
                        )
                    )
                    tasks = [updated if t.id == existing.id else t for t in tasks]
                    return updated, self._write_tasks_unlocked(tasks)
            item = GlobalTask(
                id=uuid.uuid4().hex[:10],
                text=cleaned,
                priority=priority,
                scope=sc,  # type: ignore[arg-type]
                remind=should_remind,
                status="open",
                source=source,
                created_at=now,
                updated_at=now,
            )
            tasks.append(item)
            return item, self._write_tasks_unlocked(tasks)

    def update_task(
        self,
        task_id: str | None = None,
        *,
        match_text: str | None = None,
        text: str | None = None,
        priority: Literal["P0", "P1", "P2"] | None = None,
        scope: str | None = None,
        remind: bool | None = None,
        status: Literal["open", "done"] | None = None,
    ) -> list[GlobalTask]:
        now = utc_now_iso()
        with self.repo.fold_transaction():
            tasks = self._read_tasks_unlocked()
            target_idx = self._find_task_index(tasks, task_id=task_id, match_text=match_text)
            if target_idx is None:
                raise KeyError(task_id or match_text or "task")
            cur = tasks[target_idx]
            patch: dict[str, Any] = {"updated_at": now}
            if text is not None:
                cleaned = " ".join(text.split())
                if not cleaned:
                    raise ValueError("Task text must not be empty")
                patch["text"] = cleaned
            if priority is not None:
                patch["priority"] = priority
            if scope is not None:
                patch["scope"] = normalize_global_scope(scope, default=cur.scope)
            if remind is not None:
                patch["remind"] = bool(remind)
            if status is not None:
                patch["status"] = status
            tasks[target_idx] = GlobalTask.model_validate({**cur.model_dump(), **patch})
            return self._write_tasks_unlocked(tasks)

    def remove_task(self, task_id: str | None = None, *, match_text: str | None = None) -> tuple[bool, list[GlobalTask]]:
        with self.repo.fold_transaction():
            tasks = self._read_tasks_unlocked()
            target_idx = self._find_task_index(tasks, task_id=task_id, match_text=match_text)
            if target_idx is None:
                return False, tasks
            tasks.pop(target_idx)
            return True, self._write_tasks_unlocked(tasks)

    @staticmethod
    def _find_task_index(tasks: list[GlobalTask], *, task_id: str | None, match_text: str | None) -> int | None:
        if task_id:
            for i, t in enumerate(tasks):
                if t.id == task_id:
                    return i
            return None
        needle = " ".join((match_text or "").split()).lower()
        if needle:
            exact = [i for i,t in enumerate(tasks) if t.text.strip().lower() == needle]
            if exact:
                return exact[0] if len(exact)==1 else None
            sub = [i for i, t in enumerate(tasks) if needle in t.text.lower()]
            if len(sub) == 1:
                return sub[0]
        return None

    # ---- Global 4-Slot Cold Memory Cards ----

    def _publish_card(self, card: GlobalCard) -> None:
        self._card_files.publish_files({
            self.cards_dir / f"{card.card_id}.json": card.model_dump_json(indent=2) + "\n",
            self.cards_dir / f"{card.card_id}.md": _render_global_card_md(card),
        })

    def _read_cards_unlocked(self) -> list[GlobalCard]:
        self._card_files._recover_if_needed()
        if not self.cards_dir.exists():
            return []
        cards: list[GlobalCard] = []
        for path in sorted(self.cards_dir.glob("gc_*.json")):
            try:
                cards.append(GlobalCard.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        cards.sort(key=lambda c: (c.created_at, c.card_id))
        return cards

    def _next_card_id_unlocked(self, *, allocate=True) -> str:
        counter = self.root_dir / "card_sequence"
        max_num = int(counter.read_text("ascii")) if counter.exists() else 0
        if self.cards_dir.exists():
            for path in self.cards_dir.glob("gc_*.json"):
                m = re.fullmatch(r"gc_(\d+)", path.stem)
                if m:
                    max_num = max(max_num, int(m.group(1)))
        _atomic_write_text(counter, str(max_num + int(allocate)))
        return f"gc_{max_num + 1:03d}"

    def list_cards(self, *, scope: str | None = None, limit: int | None = None) -> list[GlobalCard]:
        with self.repo.fold_transaction():
            cards = self._read_cards_unlocked()
        if scope and scope != "all":
            target = normalize_global_scope(scope, default="all")
            cards = [c for c in cards if c.scope in ("all", target)]
        if limit is not None and limit > 0:
            return cards[-limit:]
        return cards

    def get_card(self, card_id: str) -> GlobalCard | None:
        if not re.fullmatch(r"gc_\d{3,}", card_id or ""):
            return None
        with self._card_files.transaction():
            path = self.cards_dir / f"{card_id}.json"
            if not path.exists():
                return None
            return GlobalCard.model_validate_json(path.read_text(encoding="utf-8"))

    def create_card(
        self,
        *,
        topic: str,
        scope: str = "all",
        confirmed: list[str] | None = None,
        constraints: list[str] | None = None,
        rejected: list[str] | None = None,
        open_questions: list[str] | None = None,
        entities: list[str] | None = None,
        source: GlobalSourceKind = "manual",
        source_project_id: str | None = None,
        source_episode_id: str | None = None,
    ) -> GlobalCard:
        validate_slots(locals())
        cleaned_topic = " ".join((topic or "").split())
        if not cleaned_topic:
            raise ValueError("Global card topic must not be empty")
        sc = normalize_global_scope(scope, default="all")
        now = utc_now_iso()
        with self._card_files.transaction():
            card_id = self._next_card_id_unlocked()
            card = GlobalCard(
                instance_id=str(uuid.uuid4()),
                card_id=card_id,
                scope=sc,  # type: ignore[arg-type]
                topic=cleaned_topic,
                confirmed=[str(x).strip() for x in (confirmed or []) if str(x).strip()],
                constraints=[str(x).strip() for x in (constraints or []) if str(x).strip()],
                rejected=[str(x).strip() for x in (rejected or []) if str(x).strip()],
                open_questions=[str(x).strip() for x in (open_questions or []) if str(x).strip()],
                entities=[str(x).strip() for x in (entities or []) if str(x).strip()],
                source=source,
                source_project_id=source_project_id,
                source_episode_id=source_episode_id,
                revision=1,
                created_at=now,
                updated_at=now,
            )
            self._publish_card(card)
            return card

    def update_card(
        self,
        card_id: str,
        changes: dict[str, Any],
        *,
        expected_revision: int | None = None,
        expected_instance_id: str | None = None,
    ) -> GlobalCard:
        if not re.fullmatch(r"gc_\d{3,}", card_id or ""):
            raise KeyError(card_id)
        with self._card_files.transaction():
            path = self.cards_dir / f"{card_id}.json"
            if not path.exists():
                raise KeyError(card_id)
            old = GlobalCard.model_validate_json(path.read_text(encoding="utf-8"))
            validate_slots(changes)
            if old.card_id != card_id or (expected_instance_id is not None and expected_instance_id != old.instance_id):
                raise ConcurrencyConflictError("Card identity changed")
            if expected_revision is not None and int(expected_revision) != old.revision:
                raise ConcurrencyConflictError(
                    f"Global card revision conflict: expected v{expected_revision}, current is v{old.revision}"
                )
            patch: dict[str, Any] = {"revision": old.revision + 1, "updated_at": utc_now_iso()}
            if "scope" in changes and changes["scope"] is not None:
                patch["scope"] = normalize_global_scope(str(changes["scope"]), default=old.scope)
            if "topic" in changes and changes["topic"] is not None:
                cleaned_topic = " ".join(str(changes["topic"]).split())
                if not cleaned_topic:
                    raise ValueError("Global card topic must not be empty")
                patch["topic"] = cleaned_topic
            for slot in ("confirmed", "constraints", "rejected", "open_questions", "entities"):
                if slot in changes and changes[slot] is not None:
                    patch[slot] = [str(x).strip() for x in changes[slot] if str(x).strip()]
            updated = GlobalCard.model_validate({**old.model_dump(), **patch})
            self._publish_card(updated)
            return updated

    def delete_card(self, card_id: str, *, expected_revision=None, expected_instance_id=None) -> bool:
        if not re.fullmatch(r"gc_\d{3,}", card_id or ""):
            return False
        with self._card_files.transaction():
            jpath = self.cards_dir / f"{card_id}.json"
            mpath = self.cards_dir / f"{card_id}.md"
            existed = jpath.exists() or mpath.exists()
            if not jpath.exists():
                return False
            old = GlobalCard.model_validate_json(jpath.read_bytes())
            if (old.card_id != card_id or (expected_revision is not None and expected_revision != old.revision)
                    or (expected_instance_id is not None and expected_instance_id != old.instance_id)):
                raise ConcurrencyConflictError("Card identity or revision changed")
            self._next_card_id_unlocked(allocate=False)  # reserve legacy high-water before removing a file
            self._card_files.publish_files({jpath: None, mpath: None})
            return existed

    def recall_cards(self, query: str, *, profile: str | None = None, limit: int = 3) -> list[GlobalCard]:
        with self.repo.fold_transaction():
            cards = self._read_cards_unlocked()
        return recall_global_cards(query, cards, profile=profile, limit=limit)

    # ---- Cross-Project Auto-Learning & Erase Blacklist ----

    def _read_auto_unlocked(self) -> dict[str, Any]:
        default = {"candidates": {}, "dismissed": [], "events": []}
        try:
            raw = json.loads(self.auto_path.read_text("utf8"))
            if not isinstance(raw, dict) or not all(isinstance(raw.get(k), type(v)) for k,v in default.items()):
                raise ValueError()
            for entry in raw["candidates"].values():
                if not isinstance(entry, dict) or not isinstance(entry.get("projects"), dict):
                    raise ValueError()
            if not all(isinstance(k, str) for k in raw["dismissed"]):
                raise ValueError()
            for item in raw["events"]:
                GlobalAutoEvent.model_validate(item)
            return raw
        except FileNotFoundError:
            return default
        except (OSError, ValueError) as exc:
            raise CorruptStateError(str(self.auto_path)) from exc

    def _write_auto_unlocked(self, state: dict[str, Any]) -> None:
        _atomic_write_text(self.auto_path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")

    def mark_dismissed_rules(self, rules: list[str]) -> None:
        """Record erased/undone rules so auto-learning never re-adds them behind the user's back."""
        keys = [_normalize_rule_key(r) for r in rules if _normalize_rule_key(r)]
        if not keys:
            return
        with self.repo.fold_transaction():
            state = self._read_auto_unlocked()
            dismissed = list(state["dismissed"])
            for k in keys:
                if k not in dismissed:
                    dismissed.append(k)
                state["candidates"].pop(k, None)
            for item in state["events"]:
                if item.get("status") == "acked" and _normalize_rule_key(item["rule_text"]) in keys:
                    item.pop("inserted_rule", None)
                if item.get("status") == "active":
                    ev_key = str(item.get("normalized_key") or _normalize_rule_key(str(item.get("rule_text") or "")))
                    if any(_similar_keys(ev_key, k, threshold=0.65) for k in keys):
                        item["status"] = "undone"
            state["dismissed"] = dismissed[-2000:]
            self._write_auto_unlocked(state)

    def list_active_auto_events(self) -> list[GlobalAutoEvent]:
        with self.repo.fold_transaction():
            state = self._read_auto_unlocked()
        out: list[GlobalAutoEvent] = []
        for item in state["events"]:
            try:
                ev = GlobalAutoEvent.model_validate(item)
                if ev.status == "active":
                    out.append(ev)
            except Exception:
                continue
        return out

    def acknowledge_auto_event(self, event_id: str) -> GlobalAutoEvent:
        """Approve a pending cross-project proposal and persist it into `global_canon.md`."""
        with self.repo.fold_transaction():
            state = self._read_auto_unlocked()
            for item in state["events"]:
                if item.get("id") == event_id:
                    if item.get("status") != "active":
                        return GlobalAutoEvent.model_validate(item)
                    rule_text = str(item.get("rule_text") or "").strip()
                    scope = normalize_global_scope(str(item.get("scope") or "all"), default="all")
                    if rule_text:
                        raw = (
                            normalize_global_canon_text(self.canon_path.read_text(encoding="utf-8"))
                            if self.canon_path.exists()
                            else ""
                        )
                        updated, added = add_rule_to_global_canon(raw, rule_text, category=scope)
                        if added:
                            _atomic_write_text(self.canon_path, (updated + "\n") if updated else "")
                            item["inserted_rule"] = True
                    item["status"] = "acked"
                    self._write_auto_unlocked(state)
                    return GlobalAutoEvent.model_validate(item)
        raise KeyError(event_id)

    def undo_auto_event(self, event_id: str) -> GlobalAutoEvent:
        """Dismiss a proposal (and remove from `global_canon.md` if previously written) and permanently blacklist it."""
        with self.repo.fold_transaction():
            state = self._read_auto_unlocked()
            found: dict[str, Any] | None = None
            for item in state["events"]:
                if item.get("id") == event_id:
                    found = item
                    break
            if found is None:
                raise KeyError(event_id)
            raw = normalize_global_canon_text(self.canon_path.read_text(encoding="utf-8")) if self.canon_path.exists() else ""
            if found.get("status") == "acked" and found.get("inserted_rule") is True:
                updated, removed = remove_rule_from_global_canon(
                    raw, rule=found["rule_text"], category=found["scope"], exact_only=True)
                if removed:
                    _atomic_write_text(self.canon_path, (updated + "\n") if updated else "")
            found["status"] = "undone"
            norm_key = str(found.get("normalized_key") or _normalize_rule_key(str(found.get("rule_text") or "")))
            if norm_key and norm_key not in state["dismissed"]:
                state["dismissed"].append(norm_key)
            state["candidates"].pop(norm_key, None)
            self._write_auto_unlocked(state)
            return GlobalAutoEvent.model_validate(found)

    def observe_turn_for_global_promotion(
        self,
        *,
        project_id: str,
        project_profile: str,
        user_content: str,
    ) -> list[GlobalAutoEvent]:
        """Observe clean user speech; propose universal preferences recurring across >= 2 projects
        (or carrying an explicit imperative global directive) WITHOUT silently mutating `global_canon.md`.
        """
        candidates = _extract_preference_candidates(user_content)
        if not candidates:
            return []
        mapped_scope = profile_to_global_scope(project_profile)
        proposed: list[GlobalAutoEvent] = []
        with self.repo.fold_transaction():
            state = self._read_auto_unlocked()
            dismissed: list[str] = state["dismissed"]
            raw_canon = (
                normalize_global_canon_text(self.canon_path.read_text(encoding="utf-8"))
                if self.canon_path.exists()
                else ""
            )
            existing_canon_keys = {
                _normalize_rule_key(line)
                for line in raw_canon.splitlines()
                if line.strip() and not line.strip().startswith("#")
            }
            active_event_keys = {
                str(ev.get("normalized_key") or _normalize_rule_key(str(ev.get("rule_text") or "")))
                for ev in state["events"]
                if ev.get("status") == "active"
            }
            dirty = False
            for sentence, explicit in candidates:
                key = _normalize_rule_key(sentence)
                if len(key) < 4:
                    continue
                if any(_similar_keys(key, dk, threshold=0.65) for dk in dismissed):
                    continue
                if any(_similar_keys(key, ck, threshold=0.72) for ck in existing_canon_keys):
                    continue
                # Find or merge into existing candidate bucket
                matched_key = next(
                    (ck for ck in state["candidates"] if _similar_keys(key, ck)),
                    None,
                )
                bucket_key = matched_key or key
                entry = state["candidates"].get(bucket_key) or {
                    "rule_text": sentence,
                    "projects": {},
                    "promoted": False,
                }
                entry["projects"][project_id] = mapped_scope
                entry["rule_text"] = sentence if explicit else entry.get("rule_text", sentence)
                state["candidates"][bucket_key] = entry
                dirty = True

                project_ids = sorted(entry["projects"].keys())
                should_propose = (not entry.get("promoted")) and (explicit or len(project_ids) >= 2)
                if not should_propose:
                    continue
                if any(_similar_keys(bucket_key, ak, threshold=0.65) for ak in active_event_keys):
                    entry["promoted"] = True
                    continue
                scopes = set(entry["projects"].values())
                target_scope: GlobalScopeKind = (
                    "all" if explicit or len(scopes) > 1 else next(iter(scopes), "all")  # type: ignore[assignment]
                )
                entry["promoted"] = True
                ev = GlobalAutoEvent(
                    id=uuid.uuid4().hex[:10],
                    rule_text=entry["rule_text"],
                    normalized_key=bucket_key,
                    scope=target_scope,
                    project_ids=project_ids,
                    project_count=len(project_ids),
                    status="active",
                    created_at=utc_now_iso(),
                )
                state["events"].append(ev.model_dump())
                state["events"] = state["events"][-200:]
                active_event_keys.add(bucket_key)
                proposed.append(ev)
            if dirty:
                self._write_auto_unlocked(state)
        return proposed

    def overview_payload(self, *, active_profile: str = "engineering") -> dict[str, Any]:
        with self.repo.fold_transaction():
            raw = (
                normalize_global_canon_text(self.canon_path.read_text(encoding="utf-8"))
                if self.canon_path.exists()
                else ""
            )
            tasks = self._read_tasks_unlocked()
            cards = self._read_cards_unlocked()
            state = self._read_auto_unlocked()
        canon_info = describe_global_canon(raw, active_profile=active_profile)
        active_events = [
            GlobalAutoEvent.model_validate(item).model_dump()
            for item in state["events"]
            if item.get("status") == "active"
        ]
        open_tasks = [t for t in tasks if t.status == "open"]
        reminders = [t for t in open_tasks if t.remind]
        return {
            "canon": canon_info,
            "tasks": [t.model_dump() for t in tasks],
            "cards": [c.model_dump() for c in cards],
            "auto_events": active_events,
            "open_tasks_count": len(open_tasks),
            "max_open_tasks": GLOBAL_MAX_OPEN_TASKS,
            "active_reminders_count": len(reminders),
            "max_reminders_inject": GLOBAL_REMINDER_INJECT_LIMIT,
            "cards_count": len(cards),
        }
