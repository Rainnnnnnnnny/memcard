"""Reconcile client histories without rewriting frozen episodes."""
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Literal

from episodic_ctx.builder.commands import parse_user_command
from episodic_ctx.models import SessionMeta, Turn, estimate_tokens

_DYNAMIC = re.compile(
    r"(?im)^.*(?:current time|current date|timestamp|request-id)\s*:.*$|"
    r"\d{4}[-/]\d\d[-/]\d\d(?:[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?)?|"
    r"\d\d:\d\d(?::\d\d)?|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"
)


def denoise_system_prompt(text, extra_patterns=()):
    text = _DYNAMIC.sub("", text)
    for pattern in extra_patterns:
        text = re.sub(pattern, "", text)
    return " ".join(text.split())


def filter_synthetic_pairs(prior_pairs):
    result = []
    for user, answer in prior_pairs:
        command = parse_user_command(user, auto_unfold_episode_refs=False)
        if command.is_standalone and command.kind in {"cards", "fold", "status", "pin", "snapshot", "refold"}:
            continue
        if answer.lstrip().startswith(("[episodic-ctx]", "### 会话记忆账本", "### Episodic Context 状态")):
            continue
        result.append((user, answer))
    return result


@dataclass
class SyncResult:
    action: Literal["noop", "backfill", "rollback_active", "forked_branch"]
    session: SessionMeta
    rolled_back_turn_ids: list[int]
    lcp_length: int


@dataclass
class SyncPlan(SyncResult):
    """An immutable-by-convention read view. Nothing is rolled back during inference."""
    source_sid: str
    original: list[Turn]
    additions: list[Turn]
    epoch: int

    def active_view(self, repo, cards):
        if self.action == "noop":
            return repo.get_active_turns(self.session.session_id)
        frozen_end = max((card.turn_range[1] for card in cards), default=0)
        prefix = [t.model_copy(update={"session_id": self.session.session_id, "episode_id": None})
                  for t in self.original[:self.lcp_length] if t.turn_id > frozen_end]
        return prefix + self.additions

    def commit(self, repo, ledger):
        """Caller holds the same publication transaction as the new assistant turn."""
        sid = self.session.session_id
        if repo.history_epoch(self.source_sid) != self.epoch:
            raise HistoryConflict("Session history was regenerated")
        if self.action == "noop":
            return
        if repo.get_all_turns(self.source_sid) != self.original:
            raise HistoryConflict("History changed while generating")
        if self.action == "forked_branch":
            if repo.get_session(sid):
                raise HistoryConflict("Branch already committed")
            repo.fork_session(self.source_sid, sid, self.lcp_length + 1)
            copies = ledger.clone_session_prefix(self.source_sid, sid, max_end_turn=self.lcp_length)
            for turn in self.original[:self.lcp_length]:
                _append(repo, sid, turn)
            for card in copies:
                start, end = card.turn_range
                repo.mark_turns_folded(sid, list(range(start, end + 1)), card.episode_id)
        elif self.action == "rollback_active":
            rolled = repo.rollback_active_turns(sid, after_turn_id=self.lcp_length)
            if rolled != self.rolled_back_turn_ids:
                raise HistoryConflict("Rollback target changed")
        for turn in self.additions:
            _append(repo, sid, turn)


class HistoryConflict(RuntimeError):
    """A stale generation must never erase or overwrite newer history."""


def _append(repo, sid, turn):
    repo.append_turn(sid, turn.user_content, turn.assistant_content,
                     prose_token_estimate=turn.prose_token_estimate,
                     io_token_estimate=turn.io_token_estimate, raw_messages=turn.raw_messages)


def _structured_identity(turn):
    """Compare original semantic blocks, ignoring provider IDs and transport metadata."""
    messages = turn.raw_messages or []
    if not any(m.get("tool_calls") or m["role"] == "tool" or
               (isinstance(m.get("content"), list) and any(
                   isinstance(b, dict) and b.get("type") != "text" for b in m["content"]))
               for m in messages):
        return ""
    ids = {}
    trace = []
    for m in messages:
        calls = []
        for call in m.get("tool_calls") or []:
            fn = call["function"]
            ids[call["id"]] = len(ids)
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            calls.append((fn["name"], args))
        content = m.get("content")
        if isinstance(content, list):
            content = [b["text"] if isinstance(b, dict) and b.get("type") == "text" else b for b in content]
            if len(content) == 1 and isinstance(content[0], str):
                content = content[0]
        trace.append((m["role"], content or "", calls, ids.get(m.get("tool_call_id")),
                      m.get("is_error", False), m.get("following_content")))
    return hashlib.sha256(json.dumps(trace, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def plan_client_history(repo, ledger, session, prior_pairs, latest_user, *,
                        explicit_header_used: bool, cjk_factor: float = 0.75, completed_turns=None) -> SyncPlan:
    pairs = filter_synthetic_pairs(prior_pairs)
    rich = [turn for turn in completed_turns or []
            if filter_synthetic_pairs([(turn.user_content, turn.assistant_content)])]
    sid = session.session_id
    epoch = repo.history_epoch(sid)
    if explicit_header_used and not pairs and session.turn_count:
        first = repo.first_user_content(sid)
        if first is not None and latest_user.strip() != first.strip():
            return SyncPlan("noop", session, [], 0, sid, [], [], epoch)
    stored = repo.get_all_turns(sid)
    lcp = 0
    for turn, (user, answer) in zip(stored, pairs):
        if user.strip() != turn.user_content.strip():
            # A forwarded command is stored as its effective follow-up, never as
            # another request to inject the temporary archive on the next turn.
            cmd = parse_user_command(user, auto_unfold_episode_refs=False)
            matches_followup = cmd.kind in ("fold", "unfold") and cmd.cleaned_prompt == turn.user_content
            matches_unfold = (cmd.kind == "unfold" and cmd.is_standalone
                              and turn.user_content.startswith("我已临时展开历史归档回合 ")
                              and all(key in turn.user_content for key in cmd.episode_ids + cmd.blob_ids))
            if not (matches_followup or matches_unfold):
                break
        if answer.strip() and turn.assistant_content.strip() and answer.strip() != turn.assistant_content.strip():
            break
        if rich and _structured_identity(turn) != _structured_identity(rich[lcp]):
            break
        lcp += 1

    if len(stored) == lcp == len(pairs):
        return SyncPlan("noop", session, [], lcp, sid, [], [], epoch)

    action, rolled = "backfill", []
    if lcp < len(stored) and lcp + 1 < session.active_start_turn:
        divergence = pairs[lcp][0] if lcp < len(pairs) else latest_user
        if lcp < len(rich) and (identity := _structured_identity(rich[lcp])):
            divergence += "|" + identity
        digest = hashlib.sha256(f"{sid}|{lcp}|{divergence}".encode()).hexdigest()[:6]
        child = f"{sid[:80]}__b{digest}"
        branch = repo.get_session(child)
        if branch:
            if branch.parent_session_id != sid or branch.branch_turn_id != lcp + 1:
                raise ValueError("Branch ID collision")
            return plan_client_history(repo, ledger, branch, pairs, latest_user,
                                       explicit_header_used=explicit_header_used, cjk_factor=cjk_factor, completed_turns=rich)
        action = "forked_branch"
        session = SessionMeta(session_id=child, parent_session_id=sid, branch_turn_id=lcp + 1,
                              profile=session.profile)
    elif lcp < len(stored):
        action = "rollback_active"

        rolled = [t.turn_id for t in stored[lcp:]]

    additions = []
    for index, (user, answer) in enumerate(pairs[lcp:], lcp):
        turn = rich[index] if rich else None
        if turn and (turn.io_token_estimate or turn.has_tool_calls):
            additions.append(turn.model_copy(update={"session_id": session.session_id, "turn_id": index + 1}))
        else:
            tokens = sum(estimate_tokens(s, cjk_factor=cjk_factor) for s in (user, answer))
            additions.append(Turn(session_id=session.session_id, turn_id=index + 1, user_content=user,
                                  assistant_content=answer, token_estimate=tokens))
    return SyncPlan(action, session, rolled, lcp, sid, stored, additions, epoch)


def sync_client_history(repo, ledger, session, prior_pairs, latest_user, **kwargs) -> SyncResult:
    """Explicit synchronous reconciliation for callers with already accepted history."""
    plan = plan_client_history(repo, ledger, session, prior_pairs, latest_user, **kwargs)
    with ledger.transaction():
        plan.commit(repo, ledger)
        return SyncResult(plan.action, repo.get_session(plan.session.session_id),
                          plan.rolled_back_turn_ids, plan.lcp_length)
