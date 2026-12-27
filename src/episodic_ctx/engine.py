"""Core orchestration engine tying together Storage, ContextBuilder, Gatekeeper, Consolidator, and Auditor.

Key guarantees:
- Session resolution via explicit header OR deterministic first-(system+user) SHA-256 fingerprint.
- Hot-reloads manually edited white-box cards before assembling each request.
- Active Working Buffer is never rewritten while an episode is open (Cache-Friendly).
- Background async Gatekeeper + Single-Pass Consolidator never block the primary response stream.
- Seamless fallback passthrough on any orchestration/storage/gatekeeper error when configured.
"""

from __future__ import annotations

from episodic_ctx.llm.backends import LLMBackend, create_backend

import asyncio
import hashlib
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import httpx

from episodic_ctx.auditor.drift_auditor import DriftAuditor
from episodic_ctx.builder.tool_compactor import split_conversation_into_turns, compact_active_turns_if_needed, measure
from episodic_ctx.builder.recall import extract_fallback_entities, recall_cold_cards
from episodic_ctx.builder.commands import parse_user_command
from episodic_ctx.builder.context_builder import ContextBuilder, separate_images
from episodic_ctx.config import AppConfig, PROFILE_SPECS
from episodic_ctx.sync import HistoryConflict, SyncPlan, denoise_system_prompt, plan_client_history
from episodic_ctx.builder.stream_filter import GATE, preflight_spec, strip_hidden_tags, HiddenTagSpec
from episodic_ctx.consolidator.prompts import PREFLIGHT_SYSTEM_INSTRUCTION
from episodic_ctx.consolidator.consolidator import SinglePassConsolidator
from episodic_ctx.consolidator.router import ConsolidationRouter
from episodic_ctx.gatekeeper.async_llm import AsyncLLMGatekeeper
from episodic_ctx.gatekeeper.base import BaseGatekeeper, ManualOnlyGatekeeper
from episodic_ctx.gatekeeper.guardrails import SafetyGuardrails
from episodic_ctx.gatekeeper.piggyback import PiggybackGatekeeper
from episodic_ctx.llm.client import OpenAICompatClient
from episodic_ctx.models import (
    BuiltContext,
    EpisodeCard,
    GateDecision,
    HarnessKind,
    ParsedCommand,
    SessionMeta,
    Turn,
    extract_text_content,
    estimate_tokens,
)
from episodic_ctx.storage import file_ledger
from episodic_ctx.storage.file_ledger import ConcurrencyConflictError, FileLedger
from episodic_ctx.storage.sqlite_repo import SQLiteRepository

logger = logging.getLogger(__name__)

_SAFE_HEADER_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_session_header(raw_header: str) -> str:
    value = raw_header.strip()
    if not value:
        raise ValueError("Invalid empty session header")
    if (len(value) > 96 or _SAFE_HEADER_RE.search(value) or ".." in value
            or value.startswith(".") or value.endswith(".")):
        # Hash the complete input. Lossy replacement/truncation aliases unrelated clients.
        return "sid_" + hashlib.sha256(value.encode("utf-8")).hexdigest()
    return value


def compute_session_fingerprint(messages: list[dict[str, Any]], *, mode="denoised_system_and_user", extra_patterns=()) -> str:
    """Compute a deterministic 16-hex fingerprint from the first system + first user message."""
    first_system = ""
    first_user = ""
    for msg in messages:
        role = str(msg.get("role", "")).lower()
        if role in ("system", "developer") and not first_system:
            first_system = extract_text_content(msg.get("content")).strip()
        elif role == "user" and not first_user:
            first_user = extract_text_content(msg.get("content")).strip()
        if first_system and first_user:
            break
    first_system = "" if mode == "first_user_only" else denoise_system_prompt(first_system, extra_patterns)
    seed = f"{first_system}\n---\n{first_user}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


@dataclass
class PreparedRequest:
    action: Literal["forward", "synthetic_reply", "passthrough"]
    session_id: str
    forwarded_payload: dict[str, Any]
    user_content_to_store: str | None = None
    synthetic_text: str | None = None
    built_context: BuiltContext | None = None
    is_piggyback: bool = False
    tags: list[HiddenTagSpec] = field(default_factory=list)
    in_progress_messages: list[dict] = field(default_factory=list)
    generation_done: bool = False
    answer: str | None = None
    tool_pending: bool = False
    cached_tokens: int | None = None
    sync_plan: SyncPlan | None = None
    auto_unfold: bool = False
    telemetry: dict[str, str] = field(default_factory=dict)
    fallback_reason: str | None = None
    unfolded_episode_ids: list[str] = field(default_factory=list)


class EpisodicEngine:
    """Central stateful coordinator for the local episodic context middleware."""

    def __init__(
        self,
        config: AppConfig,
        *,
        backend: LLMBackend | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        preferred_harness: HarnessKind | None = None,
        gatekeeper: BaseGatekeeper | None = None,
        consolidator: SinglePassConsolidator | None = None,
    ) -> None:
        self.config = config
        self.repo = SQLiteRepository(config.storage.sqlite_path)
        self.ledger = FileLedger(config.storage.root_dir, repo=self.repo)
        self.llm_client = OpenAICompatClient(transport=transport)
        self._custom_backend = backend is not None or transport is not None
        self._auto_backend = not self._custom_backend and config.backend.provider == "auto"
        self.backend = (backend if transport is None else None) or create_backend(
            config,
            llm_client=self.llm_client,
            preferred_harness=preferred_harness,
            has_custom_transport=transport is not None,
        )
        self.builder = ContextBuilder(
            ledger_injection_mode=config.orchestration.ledger_injection_mode
        )
        self.guardrails = SafetyGuardrails(config.orchestration)
        self.router = ConsolidationRouter(config.models, config.orchestration)
        self.consolidator = consolidator or SinglePassConsolidator(
            llm_client=self.llm_client, backend=self.backend, usage_recorder=self.repo.record_backend_usage,
            router=self.router,
        )
        from episodic_ctx.rhythm.estimator import AdaptiveRhythmEstimator
        self.rhythm_estimator = AdaptiveRhythmEstimator(self.repo, wake_ratio=config.orchestration.rhythm_wake_ratio)
        self.gatekeeper = gatekeeper or self._create_gatekeeper()
        self.auditor = DriftAuditor(repo=self.repo)

        self._last_metrics: dict[str, dict[str, str]] = {}
        self._in_flight_folds: set[str] = set()
        self._pending_gates: dict[str, deque[tuple[Turn, str, int | None, int | None]]] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._read_queues: dict[str, asyncio.Lock] = {}
        self._generations: dict[str, deque[PreparedRequest]] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def _create_gatekeeper(self) -> BaseGatekeeper:
        mode = self.config.orchestration.gatekeeper_mode
        if mode == "piggyback":
            return PiggybackGatekeeper(self.config.orchestration, self.guardrails)
        if mode == "manual_only":
            return ManualOnlyGatekeeper()
        return AsyncLLMGatekeeper(
            llm_client=self.llm_client, backend=self.backend, usage_recorder=self.repo.record_backend_usage,
            endpoint=self.config.models.gatekeeper, rhythm_estimator=self.rhythm_estimator,
            orchestration=self.config.orchestration,
            guardrails=self.guardrails,
        )

    def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    async def aclose(self) -> None:
        await self.wait_for_background_tasks(timeout=10.0)
        await self.backend.aclose()
        await self.llm_client.aclose()
        self.ledger.close()
        self.repo.close()

    async def wait_for_background_tasks(self, timeout: float = 10.0) -> None:
        """Await any in-flight background gatekeeper/consolidation tasks cleanly."""
        if not self._background_tasks:
            return
        pending = list(self._background_tasks)
        await asyncio.wait(pending, timeout=timeout)

    def resolve_session(
        self,
        messages: list[dict[str, Any]],
        *,
        explicit_session_header: str | None = None,
    ) -> SessionMeta:
        """Deterministic session matching: explicit header > first-(system+user) SHA-256 fingerprint."""
        cfg = self.config.orchestration
        fingerprint = compute_session_fingerprint(messages, mode=cfg.fingerprint_mode,
                                                  extra_patterns=cfg.fingerprint_denoise_patterns)
        if explicit_session_header and explicit_session_header.strip():
            sid = sanitize_session_header(explicit_session_header)
            return self.repo.get_or_create_session(sid, fingerprint=None)

        existing = self.repo.find_session_by_fingerprint(fingerprint)
        if existing is not None:
            return existing
        return self.repo.get_or_create_session(f"sess_{fingerprint}", fingerprint=fingerprint)

    def _split_incoming_messages(self, messages):
        return split_conversation_into_turns(messages, cjk_factor=self.config.orchestration.cjk_tokens_per_char)

    def resolve_unfold_calls(self, prepared, calls):
        if not prepared.auto_unfold or not calls or any(
            c.get("function", {}).get("name") != "episodic_unfold" for c in calls
        ):
            return []
        results = []
        for call in calls:
            try:
                target = json.loads(call["function"]["arguments"])["target_id"]
                if re.fullmatch(r"ep_\d{3,}", target):
                    sid = prepared.session_id
                    plan = prepared.sync_plan
                    if plan and plan.action == "forked_branch":
                        sid = plan.source_sid
                        inherited, _ = self.ledger.prefix_view(sid, plan.lcp_length)
                        if target not in {card.episode_id for card in inherited}:
                            raise ValueError("Archive outside branch")
                    data = [t.model_dump(mode="json") for t in self.ledger.load_raw_archive(sid, target)]
                else:
                    data = self.ledger.load_blob(prepared.session_id, target)
            except (ValueError, TypeError, KeyError, OSError):
                data = None
            images = []
            body = separate_images(data or {"error": "Archive unavailable"}, images)
            result = {"role": "tool", "tool_call_id": call["id"],
                      "content": json.dumps(body, ensure_ascii=False)}
            if images:
                result["images"] = images
            results.append(result)
        return results

    async def prepare_request(
        self,
        raw_payload: dict[str, Any],
        *,
        explicit_session_header: str | None = None,
        profile: str | None = None,
    ) -> PreparedRequest:
        """Prepare an incoming OpenAI /v1/chat/completions payload with U-shaped orchestration.

        Enforces Hard Invariant 7: if any error occurs and `fallback_passthrough_on_error=True`,
        returns `action="passthrough"` with the original unmodified client payload.
        """
        messages = raw_payload.get("messages")
        if not isinstance(messages, list):
            return PreparedRequest(
                action="passthrough",
                session_id="passthrough",
                forwarded_payload=dict(raw_payload),
                fallback_reason="messages field missing or not a list",
            )

        try:
            return await self._prepare_request_inner(
                raw_payload,
                messages,
                explicit_session_header=explicit_session_header, profile=profile,
            )
        except Exception as exc:
            if not self.config.orchestration.fallback_passthrough_on_error:
                raise
            logger.exception("Orchestration prepare_request failed; falling back to raw passthrough: %s", exc)
            return PreparedRequest(
                action="passthrough",
                session_id=explicit_session_header or "fallback",
                forwarded_payload=dict(raw_payload),
                fallback_reason=str(exc),
            )

    async def _prepare_request_inner(
        self,
        raw_payload: dict[str, Any],
        messages: list[dict[str, Any]],
        *,
        explicit_session_header: str | None,
        profile: str | None,
    ) -> PreparedRequest:
        session = self.resolve_session(messages, explicit_session_header=explicit_session_header)
        sid = session.session_id

        parsed = self._split_incoming_messages(messages)
        system_messages = parsed.system_messages
        prior_pairs = [(t.user_content, t.assistant_content) for t in parsed.completed_turns]
        latest_user_text = parsed.trailing_user_text
        if latest_user_text is None:
            return PreparedRequest(
                action="passthrough",
                session_id=sid,
                forwarded_payload=dict(raw_payload),
                fallback_reason="non-prose or tool-call message flow",
            )

        cfg = self.config.orchestration
        cmd = (ParsedCommand() if parsed.is_mid_tool_loop else
               parse_user_command(latest_user_text, auto_unfold_episode_refs=cfg.auto_unfold_episode_refs))
        new_session = session.created_at == session.updated_at and not session.parent_session_id
        sync = None
        sync_action = "noop"
        async with self._get_session_lock(sid):
            # Local commands operate on the selected ledger. A shortened transcript
            # attached to an inspection is not a request to regenerate history.
            local_command = cmd.is_standalone and cmd.kind in {
                "fold", "refold", "pin", "snapshot", "status", "cards"
            }
            if not local_command and (cfg.enable_prefix_diff_sync or (not session.turn_count and prior_pairs)):
                sync = plan_client_history(self.repo, self.ledger, session, prior_pairs, latest_user_text,
                                           explicit_header_used=bool(explicit_session_header),
                                           cjk_factor=cfg.cjk_tokens_per_char, completed_turns=parsed.completed_turns)
                session, sync_action = sync.session, sync.action
                sid = session.session_id
            selected = profile if profile in PROFILE_SPECS else session.profile
            if profile not in PROFILE_SPECS and new_session and not session.parent_session_id:
                selected = cfg.default_profile
            if selected != session.profile and sync_action != "forked_branch":
                self.repo.update_session_profile(sid, selected)
                session.profile = selected

        if cmd.kind == "status":
            active = self.repo.get_active_turns(sid)
            metrics = self._last_metrics.get(sid, {})
            quota = self.get_quota_summary(sid)
            health = self._health(sid)
            fold = health["last_fold"]
            summary = (f"{fold['episode_id']} · {fold['tier']} / {fold['model']} · "
                       f"{fold.get('duration_ms', '未知')} ms") if fold else "暂无"
            alerts = "、".join(health["latest_alerts"]) or "暂无"
            text = (
                f"### Episodic Context 状态\n- 会话 ID `{sid}` · Profile `{selected}`\n"
                f"- 冻结卡 {len(self.ledger.load_cards(sid))} 张 · 活跃 {len(active)} 轮\n"
                f"- 正文 Token {sum(t.prose_token_estimate for t in active)} · IO Token {sum(t.io_token_estimate for t in active)}\n"
                f"- 省流比 {metrics.get('Saved-Pct', '0')}% · 本地静态前缀 {metrics.get('Static-Prefix', 'none')}\n"
                f"- 供应商缓存 {metrics.get('Provider-Cache', 'unknown')}\n"
                f"- 最近封包 {summary}\n- 最近异常或告警 {alerts}\n"
                f"- pinned_canon {len(self.ledger.load_pinned_canon(sid))} 字 · state_snapshot {len(self._snapshot(sid))} 字\n"
                f"- quota Flash {quota.flash_calls} · Pro {quota.pro_calls} · 后台 Token "
                f"{quota.bg_input_tokens + quota.bg_output_tokens} · 估算占比 {quota.estimated_overhead_pct}%\n"
                f"- 后台封包 {sid in self._in_flight_folds}"
            )
            return PreparedRequest("synthetic_reply", sid, dict(raw_payload), synthetic_text=text)

        if cmd.kind in ("pin", "snapshot", "refold"):
            try:
                if cmd.kind == "refold":
                    if not cmd.episode_ids:
                        raise ValueError("用法 /refold ep_001 [修正提示]")
                    card = await self.refold_episode(sid, cmd.episode_ids[0], cmd.argument or None)
                    text = f"已从归档原文重建 {card.episode_id}，revision={card.revision}"
                else:
                    async with self._get_session_lock(sid):
                        text = self._memory_command(sid, cmd)
            except Exception as exc:
                logger.warning("Memory command failed: %s", exc)
                text = f"操作失败：{exc}" if isinstance(exc, (ValueError, LookupError)) else "操作失败，请检查本地日志。"
            return PreparedRequest(action="synthetic_reply", session_id=sid, forwarded_payload=dict(raw_payload),
                                   synthetic_text=f"[episodic-ctx] {text}")

        # Command 1: /cards -> return white-box ledger summary immediately without calling upstream LLM
        if cmd.kind == "cards":
            cards = self.ledger.load_cards(sid)
            active_turns = self.repo.get_active_turns(sid)
            summary = self._format_cards_command_reply(sid, cards, active_turns, cmd.episode_ids)
            return PreparedRequest(
                action="synthetic_reply",
                session_id=sid,
                forwarded_payload=dict(raw_payload),
                synthetic_text=summary,
            )

        # Command 2: /fold -> manual consolidation of current Active Buffer
        if cmd.kind == "fold":
            card = await self.manual_fold(sid, topic_hint=cmd.argument or None)
            if cmd.is_standalone:
                if card is None:
                    text = f"[episodic-ctx] 会话 `{sid}` 当前活跃回合为空，暂无可折叠内容。"
                else:
                    text = (
                        f"[episodic-ctx] 已手动折叠并永久冻结 `{card.episode_id}` "
                        f"(Turns {card.turn_range[0]}-{card.turn_range[1]} | 主题：{card.topic})。\n"
                        f"- Confirmed: {len(card.confirmed)} 条\n"
                        f"- Constraints: {len(card.constraints)} 条\n"
                        f"- Rejected: {len(card.rejected)} 条\n"
                        f"- 本地白盒文件: `{self.ledger.card_json_path(sid, card.episode_id)}` & `.md`"
                    )
                return PreparedRequest(
                    action="synthetic_reply",
                    session_id=sid,
                    forwarded_payload=dict(raw_payload),
                    synthetic_text=text,
                )
            # If user supplied follow-up prompt after `/fold ...\n<prompt>`, continue with fresh buffer
            latest_user_text = cmd.cleaned_prompt
            session = self.repo.get_session(sid) or session

        # Command 3: /unfold or explicit ep_XXX reference -> load lossless archive for THIS turn only
        blobs = {bid: blob for bid in cmd.blob_ids if (blob := self.ledger.load_blob(sid, bid))}
        if cmd.kind == "unfold" and not cmd.episode_ids and not blobs:
            return PreparedRequest(
                action="synthetic_reply",
                session_id=sid,
                forwarded_payload=dict(raw_payload),
                synthetic_text=(
                    "[episodic-ctx] 用法：`/unfold <episode_id> [可选追问]`，例如 `/unfold ep_001`。"
                    "可先输入 `/cards` 查看当前会话已冻结的回合编号。"
                ),
            )

        unfolded_archives: dict[str, list[Turn]] = {}
        missing_ep_ids: list[str] = []
        if cmd.episode_ids:
            archive_sid = sid
            allowed = None
            if sync and sync.action == "forked_branch":
                archive_sid = sync.source_sid
                inherited, _ = self.ledger.prefix_view(archive_sid, sync.lcp_length)
                allowed = {card.episode_id for card in inherited}
            for ep_id in cmd.episode_ids:
                raw_turns = (self.ledger.load_raw_archive(archive_sid, ep_id)
                             if allowed is None or ep_id in allowed else [])
                if raw_turns:
                    unfolded_archives[ep_id] = raw_turns
                    if cfg.rhythm_enabled and cmd.kind == "unfold":
                        self.record_unfold(sid, raw_turns)
                else:
                    missing_ep_ids.append(ep_id)

            if cmd.kind == "unfold" and not unfolded_archives and not blobs:
                return PreparedRequest(
                    action="synthetic_reply",
                    session_id=sid,
                    forwarded_payload=dict(raw_payload),
                    synthetic_text=(
                        f"[episodic-ctx] 未找到归档原文：{', '.join(missing_ep_ids)}。"
                        f"可先输入 `/cards` 查看当前会话 `{sid}` 已冻结的回合编号。"
                    ),
                )

        effective_user_prompt = latest_user_text
        if cmd.kind == "unfold":
            if cmd.cleaned_prompt:
                effective_user_prompt = cmd.cleaned_prompt
            else:
                ep_list = ", ".join([*unfolded_archives, *blobs])
                effective_user_prompt = (
                    f"我已临时展开历史归档回合 {ep_list} 的原始对话记录。"
                    "请确认已读取其中的关键细节，简要列出需要注意的要点，并等待我的下一步指令。"
                )

        # Stage cold disk reads outside the lock. load_cards rechecks its stamp
        # before consuming the staged bytes, including after a concurrent fold.
        # FIFO staging prevents a warm follower overtaking a cold request before
        # begin_generation. Neither the engine lock nor SQLite is held across I/O.
        async with self._read_queues.setdefault(sid, asyncio.Lock()):
            await self.ledger.prefetch_cards(sync.source_sid if sync and sync.action == "forked_branch" else sid)
        # Synchronize snapshot read with any in-flight background fold for this session,
        # and hot-reload frozen cards from disk (picks up any manual JSON/MD edits immediately).
        async with self._get_session_lock(sid):
            cfg = self.config.orchestration
            fork = sync is not None and sync.action == "forked_branch"
            pinned = self.ledger.load_pinned_canon(sync.source_sid if fork else sid) if cfg.enable_pinned_canon else ""
            if len(pinned) > cfg.pinned_canon_max_chars:
                self.repo.record_audit_event(sid, "pinned_canon_warning", {"chars": len(pinned)})
            if fork:
                frozen_cards, head = self.ledger.prefix_view(sync.source_sid, sync.lcp_length)
                snapshot = head[:cfg.state_snapshot_max_chars] if cfg.enable_state_snapshot else ""
            else:
                snapshot = self._snapshot(sid)
                frozen_cards = self.ledger.load_cards(sid)
                session = self.repo.get_session(sid) or session
            active_turns = sync.active_view(self.repo, frozen_cards) if sync else self.repo.get_active_turns(sid)

        mode = cfg.preflight_mode or PROFILE_SPECS[selected].preflight_mode_default
        preflight = mode == "on" or (mode == "auto" and bool(pinned or any(c.constraints for c in frozen_cards)))
        tags = [preflight_spec(cfg.preflight_max_chars)] if preflight else []
        if cfg.gatekeeper_mode == "piggyback":
            tags.append(GATE)
        progress = parsed.in_progress_messages
        if cmd.kind in ("unfold", "fold"):
            progress = [{"role": "user", "content": effective_user_prompt}]
        linear = sum(t.token_estimate for t in active_turns) + sum(c.token_estimate for c in frozen_cards)
        linear += sum(measure([*system_messages, *progress], cfg.cjk_tokens_per_char))
        if cfg.tool_stub_enabled:
            watermark = PROFILE_SPECS[selected].tool_stub_io_watermark_override or cfg.tool_stub_io_watermark
            active_turns = compact_active_turns_if_needed(
                active_turns, self.ledger, sid, io_watermark=watermark, stub_after_turns=cfg.tool_stub_after_turns,
                min_chars=cfg.tool_stub_min_chars, cjk_factor=cfg.cjk_tokens_per_char)
        recalled = []
        if cfg.enable_entity_recall and cfg.two_tier_trigger_cards and len(frozen_cards) > cfg.two_tier_trigger_cards:
            recalled = recall_cold_cards(effective_user_prompt, frozen_cards[:-cfg.hot_card_window],
                                         max_results=cfg.max_recalled_cards)
        built = self.builder.build(
            two_tier_trigger_cards=cfg.two_tier_trigger_cards, hot_card_window=cfg.hot_card_window,
            recalled_cards=recalled, unfolded_blobs=blobs, in_progress_messages=progress,
            full_linear_token_estimate=linear,
            preflight_system_suffix=PREFLIGHT_SYSTEM_INSTRUCTION if preflight else None,
            system_messages=system_messages,
            pinned_canon=pinned,
            state_snapshot=file_ledger.model_snapshot(snapshot),
            cjk_factor=cfg.cjk_tokens_per_char,
            frozen_cards=frozen_cards,
            active_turns=active_turns,
            current_user_message=effective_user_prompt,
            unfolded_archives=unfolded_archives or None,
            boundary_damping_active=session.boundary_damping_active,
            piggyback_system_suffix=self.gatekeeper.system_prompt_suffix(),
        )

        static_sha = built.static_prefix_sha256 if built.cache_breakpoint_index is not None else ""
        prefix = "none" if not static_sha else "same" if session.last_static_prefix_sha == static_sha else "changed"
        metrics = {
            "Session-Id": sid, "Profile": selected, "Cards-Count": str(len(frozen_cards)),
            "Active-Turns": str(len(active_turns)), "Prompt-Tokens": str(built.estimated_prompt_tokens),
            "Saved-Pct": f"{100 * (1 - built.estimated_prompt_tokens / linear) if linear else 0:.2f}",
            "Cache-Prefix-Hit": str(prefix == "same").lower(),
            "Static-Prefix": prefix, "Provider-Cache": "unknown",
            "In-Flight-Fold": str(sid in self._in_flight_folds).lower(),
        }
        if sync_action != "noop":
            metrics["Sync-Action"] = sync_action
        self._last_metrics[sid] = metrics
        if session.last_static_prefix_sha != static_sha and not fork:
            self.repo.update_session_prefix_sha(sid, static_sha)
        forwarded_payload = dict(raw_payload)
        forwarded_payload["messages"] = built.messages
        tools = raw_payload.get("tools")
        auto_unfold = bool(cfg.enable_model_unfold_tool and isinstance(tools, list)
                           and not any((t.get("function") or t).get("name") == "episodic_unfold" for t in tools)
                           and (frozen_cards or any((self.ledger.archive_dir(sid) / "blobs").glob("blob_*.json"))))
        if auto_unfold:
            forwarded_payload["tools"] = [*tools, {"type": "function", "function": {
                "name": "episodic_unfold", "description": "Read a session archive by episode or blob ID",
                "parameters": {"type": "object", "properties": {"target_id": {"type": "string"}},
                               "required": ["target_id"]}}}]
        # Honor configured primary model if client sent a placeholder or omitted it
        if not forwarded_payload.get("model"):
            forwarded_payload["model"] = self.config.models.primary.model

        return PreparedRequest(
            action="forward",
            tags=tags,
            auto_unfold=auto_unfold,
            sync_plan=sync,
            in_progress_messages=progress if parsed.is_mid_tool_loop or isinstance(progress[0].get("content"), list) else [],
            telemetry={"X-Episodic-" + k: v for k, v in metrics.items()},
            session_id=sid,
            forwarded_payload=forwarded_payload,
            user_content_to_store=effective_user_prompt,
            built_context=built,
            is_piggyback=(self.config.orchestration.gatekeeper_mode == "piggyback"),
            unfolded_episode_ids=built.unfolded_episode_ids,
        )

    def record_unfold(self, sid, turns):
        meta = self.repo.get_session(sid)
        if (turns and meta and turns[-1].session_id==sid and
                0 <= meta.turn_count - turns[-1].turn_id <= 2):
            self.rhythm_estimator.record_unfold_feedback(task_type=self.repo.get_session(sid).profile,
                session_id=sid, folded_turns=len(turns), folded_prose_tokens=sum(t.prose_token_estimate for t in turns))

    def _snapshot(self, sid: str) -> str:
        cfg = self.config.orchestration
        text = self.ledger.load_state_snapshot(sid) if cfg.enable_state_snapshot else ""
        return text if file_ledger.is_structured_snapshot(text) else text[:cfg.state_snapshot_max_chars]

    def _memory_command(self, sid: str, cmd: ParsedCommand) -> str:
        action, arg = cmd.subcommand, cmd.argument
        if action in ("clear", "show") and arg:
            raise ValueError("show 与 clear 不接受参数")
        if cmd.kind == "snapshot":
            if action == "clear":
                self.ledger.clear_state_snapshot(sid)
            elif action != "show":
                raise ValueError("用法 /snapshot [show | clear]")
            return self.ledger.load_state_snapshot(sid) or "当前快照为空。"
        if action == "add":
            text, _ = self.ledger.add_pinned_rule(sid, arg)
        elif action == "remove" and arg.isdecimal():
            text, removed = self.ledger.remove_pinned_rule(sid, int(arg))
            if not removed:
                raise ValueError("规则序号不存在")
        elif action == "clear":
            self.ledger.clear_pinned_canon(sid)
            text = ""
        elif action == "show":
            text = self.ledger.load_pinned_canon(sid)
        else:
            raise ValueError("用法 /pin [show | add <规则> | remove <序号> | clear]")
        limit = self.config.orchestration.pinned_canon_max_chars
        warning = f"已超过建议上限 {limit} 字，请精简。\n" if len(text) > limit else ""
        return warning + (text or "常驻规则为空。")

    async def refold_episode(self, sid: str, episode_id: str, user_hint: str | None = None) -> EpisodeCard:
        async with self._get_session_lock(sid):
            old = self.ledger.load_card(sid, episode_id)
            if old is None:
                raise LookupError("未找到冻结卡片")
            from episodic_ctx.storage import corrections
            manager, scope = getattr(self,"_refold_scope",(None,None))
            baseline_correction_seq = corrections.sequence(self.repo,scope,sid)
            source = self.repo.get_episode_source(sid, episode_id)
            if not source:
                # Legacy split folds have no durable invalidation cue. Do not infer
                # a replacement from the current (possibly edited) next turn.
                events = self.repo.list_audit_events(sid, event_type="consolidation", limit=-1)
                if any(ev["payload"].get("episode_id") == episode_id and
                       ev["payload"].get("draft_invalidated") for ev in events):
                    raise ValueError("缺少原始否决证据，已保留原卡")
            turns = self.ledger.load_raw_archive(sid, episode_id)
            if not turns:
                raise LookupError("未找到归档原文")
            from episodic_ctx.storage.prefix_commit import compute_turns_digest
            frozen = [t for t in reversed(self.repo.get_folded_turns(sid)) if t.episode_id == episode_id]
            normalized = [t.model_copy(update={"episode_id":episode_id}) for t in turns]
            if frozen and compute_turns_digest(normalized) != compute_turns_digest(frozen):
                raise ValueError("Archive does not match folded evidence")
        outcome = await self.consolidator.refold_episode(
            sid, episode_id, turns, previous_revision=old.revision, user_hint=user_hint,
            profile_instruction=PROFILE_SPECS[self.repo.get_session(sid).profile].consolidator_focus,
            invalidation_cue=source.get("invalidation_cue"),
            draft_invalidated=source.get("draft_invalidated", False),
            invalidation_target=source.get("invalidation_target", ""),
        )
        async with self._get_session_lock(sid):
            if source.get("draft_invalidated") and not outcome.card.rejected:
                raise ValueError("重抽遗漏原始否决记录，已保留原卡")
            if self.ledger.load_card(sid, episode_id) != old:
                raise ConcurrencyConflictError("卡片已变更，请重新检查后再试")
            outcome.card.turn_range = old.turn_range
            outcome.card.rejected = list(dict.fromkeys([*old.rejected,*outcome.card.rejected]))
            outcome.card.source_harness = old.source_harness
            outcome.card.project_id, outcome.card.git_branch = old.project_id, old.git_branch
            with self.ledger.transaction():
                if self.ledger.load_raw_archive(sid,episode_id) != turns:
                    raise ConcurrencyConflictError("Archive changed during refold")
                # Refolds only refresh the historical card. Never publish a branch snapshot.
                if scope and corrections.sequence(self.repo,scope,sid)>baseline_correction_seq:
                    live = corrections.state(manager,scope,sid)["active"]
                    if any(corrections.affected(live,v) for v in outcome.card.confirmed):
                        self.repo.record_audit_event(sid,"stale_publish_blocked",{
                            "episode_id":episode_id,"reason":"superseded_by_correction","source":"refold"})
                card = self.ledger.replace_episode_via_refold(outcome.card, old_card=old)
            if outcome.integrity_report and outcome.integrity_report.issues:
                self.repo.record_audit_event(sid, "integrity_warning",
                                             {"episode_id": episode_id, "issues": outcome.integrity_report.issues})
            return card

    def begin_generation(self, prepared: PreparedRequest) -> None:
        """Reserve order before upstream I/O. Never hold a session lock during generation."""
        self._generations.setdefault(prepared.session_id, deque()).append(prepared)

    def finish_generation(self, prepared: PreparedRequest, delivered: bool) -> None:
        """Drain completed slots in request order, skipping cancelled/failed slots."""
        sid = prepared.session_id
        queue = self._generations[sid]
        if not delivered:
            prepared.answer = None
        prepared.generation_done = True
        while queue and queue[0].generation_done:
            item = queue.popleft()
            if item.answer is None:
                if not item.tool_pending:
                    try:
                        self.repo.record_audit_event(sid, "generation_aborted", {"reason": "incomplete_response"})
                    except Exception:
                        logger.exception("Could not audit interrupted generation")
                continue
            metrics = self._last_metrics.get(sid)
            if metrics is not None:
                metrics["Provider-Cache"] = item.telemetry.get("X-Episodic-Provider-Cache", "unknown")
            self.schedule_post_turn(
                session_id=sid, user_content=item.user_content_to_store, prepared=item,
                assistant_content_raw=item.answer, is_piggyback=item.is_piggyback,
                tags=item.tags, in_progress_messages=item.in_progress_messages,
            )
        if not queue:
            self._generations.pop(sid, None)

    def schedule_post_turn(
        self,
        *,
        session_id: str,
        user_content: str,
        assistant_content_raw: str,
        is_piggyback: bool = False,
        tags: list[HiddenTagSpec] | None = None,
        in_progress_messages: list[dict] | None = None,
        prepared: PreparedRequest | None = None,
    ) -> asyncio.Task[None]:
        """Persist the completed turn to Active Buffer and launch async Gatekeeper/Consolidator."""
        clean_assistant, hidden = strip_hidden_tags(assistant_content_raw, tags or ([GATE] if is_piggyback else []))
        if is_piggyback:
            clean_assistant = clean_assistant.rstrip()

        task = asyncio.create_task(
            self._post_turn_pipeline(
                session_id=session_id,
                user_content=user_content,
                assistant_content_clean=clean_assistant,
                prepared=prepared,
                preflight=hidden.get("preflight"),
                raw_messages=([*in_progress_messages, {"role": "assistant", "content": clean_assistant}]
                              if in_progress_messages else None),
                assistant_content_raw=assistant_content_raw,
            )
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    async def _post_turn_pipeline(
        self,
        *,
        session_id: str,
        user_content: str,
        assistant_content_clean: str,
        assistant_content_raw: str,
        prepared: PreparedRequest | None = None,
        preflight: str | None = None,
        raw_messages: list[dict] | None = None,
    ) -> None:
        """Background pipeline: append turn -> run Gatekeeper -> consolidate & freeze if triggered.

        Hard Invariant 7: Never propagates exceptions out of background processing; any failure
        leaves Active Buffer lossless and uncorrupted.
        """
        try:
            async with self._get_session_lock(session_id):
                prose, io = measure(raw_messages, self.config.orchestration.cjk_tokens_per_char) if raw_messages else (None, 0)
                with self.ledger.transaction():
                    if prepared and prepared.sync_plan:
                        prepared.sync_plan.commit(self.repo, self.ledger)
                        if prepared.sync_plan.action == "forked_branch":
                            self.repo.update_session_profile(session_id, prepared.telemetry["X-Episodic-Profile"])
                            if prepared.built_context.cache_breakpoint_index is not None:
                                self.repo.update_session_prefix_sha(session_id, prepared.built_context.static_prefix_sha256)
                    turn = self.repo.append_turn(
                        session_id, user_content, assistant_content_clean,
                        raw_messages=raw_messages, prose_token_estimate=prose, io_token_estimate=io,
                        cjk_factor=self.config.orchestration.cjk_tokens_per_char,
                    )
                    if prepared and prepared.cached_tokens is not None:
                        self.repo.record_audit_event(session_id, "provider_cache", {
                            "cached_tokens": prepared.cached_tokens,
                            "state": prepared.telemetry["X-Episodic-Provider-Cache"]}, turn_id=turn.turn_id)
                    if preflight is not None:
                        self.repo.record_audit_event(session_id, "preflight_audit", {"text": preflight}, turn_id=turn.turn_id)
                used = first_active = None
                if self.config.orchestration.gatekeeper_mode == "semantic_llm" and prepared and prepared.built_context:
                    built = prepared.built_context
                    first_active = built.active_turn_ids[0] if built.active_turn_ids else turn.turn_id
                    used = built.estimated_prompt_tokens + estimate_tokens(
                        assistant_content_raw, cjk_factor=self.config.orchestration.cjk_tokens_per_char
                    )
                if session_id in self._in_flight_folds:
                    self._pending_gates.setdefault(session_id, deque()).append((turn, assistant_content_raw, used, first_active))
                    self.repo.record_audit_event(session_id, "fold_skipped", {"reason": "in_flight"}, turn_id=turn.turn_id)
                    return
                self._in_flight_folds.add(session_id)

            try:
                await self._drain_gates(session_id, turn, assistant_content_raw, used, first_active)
            finally:
                self._in_flight_folds.discard(session_id)
                self._pending_gates.pop(session_id, None)
        except HistoryConflict as exc:
            self.repo.record_audit_event(session_id, "generation_aborted", {"reason": str(exc)})
        except Exception as exc:
            logger.warning(
                "Background post-turn orchestration failed for session %s (silently degraded): %s",
                session_id,
                exc,
            )
            try:
                self.repo.record_audit_event(
                    session_id,
                    "fallback_error",
                    {"stage": "background_post_turn", "error": str(exc)},
                )
            except Exception:
                pass

    async def _drain_gates(self, sid: str, turn: Turn, raw: str, used=None, first_active=None) -> None:
        """One consumer per session. Re-read each prefix after the preceding CAS."""
        queue = self._pending_gates.setdefault(sid, deque())
        queue.append((turn, raw, used, first_active))
        last_evaluated = 0
        while queue:
            target, raw, used, first_active = queue.popleft()
            try:
                async with self._get_session_lock(sid):
                    turns = [t for t in self.repo.get_active_turns(sid) if t.turn_id <= target.turn_id]
                    if not turns or turns[-1] != target:
                        continue
                    snapshot = self._snapshot(sid)
                # A concurrent fold can invalidate the previous prompt's footprint.
                kwargs = {}
                if used is not None and first_active == turns[0].turn_id:
                    kwargs["context_tokens"] = used
                decision = await self.gatekeeper.evaluate(active_turns=turns, latest_assistant_raw=raw, **kwargs)
                self.repo.record_audit_event(sid, "gate_decision", decision.model_dump(mode="json"),
                                             turn_id=target.turn_id)
                # A replacement of the disputed turn may be re-evaluated, but
                # cannot immediately refreeze that same prefix after a failed CAS.
                if target.turn_id <= last_evaluated:
                    self.repo.record_audit_event(sid, "gate_deferred", {"reason": "regenerated"},
                                                 turn_id=target.turn_id)
                    continue
                # Avoid closing a fresh singleton immediately after a concurrent fold.
                if (last_evaluated and len(turns) == 1 and turns[0].turn_id > 1 and
                        decision.trigger_source == "llm_gatekeeper" and not decision.draft_invalidated):
                    continue
                if decision.should_fold:
                    dependencies = turns
                    cue = None
                    if len(turns) >= 2 and not decision.is_close and (decision.draft_invalidated or decision.topic_shift):
                        if decision.draft_invalidated:
                            cue = turns[-1].user_content
                        turns = turns[:-1]
                    await self._fold_turns(sid, turns, decision, snapshot, invalidation_cue=cue,
                                           dependencies=dependencies)
            except Exception as exc:
                logger.warning("Background evaluation failed for %s: %s", sid, exc)
                self.repo.record_audit_event(sid, "fallback_error",
                                             {"stage": "background_post_turn", "error": str(exc)})
            finally:
                last_evaluated = target.turn_id

    async def manual_fold(
        self,
        session_id: str,
        *,
        topic_hint: str | None = None,
        topic_shift: bool = False,
    ) -> EpisodeCard | None:
        """Immediately fold the current Active Working Buffer via explicit `/fold` or CLI/admin API."""
        async with self._get_session_lock(session_id):
            active_turns = self.repo.get_active_turns(session_id)
            if not active_turns:
                return None

            decision = GateDecision(
                should_fold=True,
                is_close=True,
                topic_shift=topic_shift,
                complexity="high"
                if len(active_turns) >= self.config.orchestration.high_complexity_turn_threshold
                else "low",
                trigger_source="manual_cmd",
                reason=f"Manual fold requested{f' ({topic_hint})' if topic_hint else ''}",
            )
            snapshot = self._snapshot(session_id)
        return await self._fold_turns(session_id, active_turns, decision, snapshot, topic_hint=topic_hint)

    def _revision_waiting(self, sid, turns):
        # Let the next queued denial supply the cue before its draft is frozen.
        queue = self._pending_gates.get(sid)
        if not queue:
            return False
        next_turn = queue[0][0]
        return (next_turn.turn_id == turns[-1].turn_id + 1
                and self.guardrails.has_detox_pre_trigger([*turns, next_turn]))

    async def _fold_turns(
        self, sid: str, turns: list[Turn], decision: GateDecision, snapshot: str,
        *, topic_hint: str | None = None, invalidation_cue: str | None = None,
        dependencies: list[Turn] | None = None, publish_branch: Callable[[EpisodeCard], None] | None = None,
        session_snapshot: str | None = None,
        prefix_snapshot: Any | None = None,
        branch_manager: Any | None = None,
        branch_scope: Any | None = None,
        allow_head_publish: bool = True,
        allow_replace_tasks: bool = True,
        backup_head_getter: Callable[[], Any] | None = None,
        enforce_safe_prefix: bool = False,
        enhanced: bool = False,
        host_model: str | None = None,
    ) -> EpisodeCard | None:
        from episodic_ctx.storage.prefix_commit import capture_prefix_snapshot, commit_folded_prefix

        cfg = self.config.orchestration
        meta_before = self.repo.get_session(sid)
        spec = PROFILE_SPECS.get(meta_before.profile, PROFILE_SPECS["engineering"])
        automatic = decision.trigger_source != "manual_cmd" and not decision.draft_invalidated
        if automatic and self._revision_waiting(sid, turns):
            return None
        dependencies = dependencies or turns
        baseline = snapshot if session_snapshot is None else session_snapshot
        if prefix_snapshot is None:
            prefix_snapshot = capture_prefix_snapshot(
                self.repo,
                sid,
                archive_turns=turns,
                dependency_turns=dependencies,
                manager=branch_manager,
                scope=branch_scope,
                session_snapshot=baseline,
            )
        started = time.perf_counter()
        # Temporary schema-valid ID only. Allocate the real ID under CAS.
        resolved_host_model = host_model
        if resolved_host_model is None:
            resolved_host_model = (self.repo.session_context_meter(sid).get("host_model") or "") or None
        from episodic_ctx.storage.corrections import context
        evidence = context(branch_manager,branch_scope,turns)
        outcome = await self.consolidator.consolidate_episode(
            session_id=sid, episode_id="ep_000", turns=turns,
            decision=decision, topic_hint=topic_hint, invalidation_cue=invalidation_cue,
            profile_instruction=spec.consolidator_focus + ("\n"+evidence if evidence else "") + (spec.snapshot_focus if cfg.enable_state_snapshot else ""),
            previous_state_snapshot=file_ledger.model_snapshot(snapshot), enable_state_snapshot=cfg.enable_state_snapshot,
            enhanced=enhanced,
            host_model=resolved_host_model,
        )
        ids = [t.turn_id for t in turns]
        required = [t.turn_id for t in dependencies]

        def _build_card(eid: str, current_archive: list[Turn]) -> EpisodeCard:
            card = outcome.card.model_copy(
                update={
                    "episode_id": eid,
                    "turn_range": (current_archive[0].turn_id, current_archive[-1].turn_id),
                    "raw_pointer": f"archive/{eid}_raw.jsonl",
                }
            )
            meta = self.repo.get_session(sid)
            if meta and meta.project_id:
                card.project_id, card.git_branch, card.source_harness = (
                    meta.project_id, meta.git_branch, meta.source_harness,
                )
            if not card.entities:
                card.entities = extract_fallback_entities(current_archive)
            return card

        def _update_session_head(saved: EpisodeCard, current_archive: list[Turn], has_newer: bool) -> None:
            if has_newer or not allow_head_publish:
                return
            if cfg.enable_state_snapshot and self._snapshot(sid) == baseline:
                if branch_manager is not None or publish_branch is not None:
                    prior_head, prior_tasks = self.ledger.parse_structured_snapshot(snapshot)
                    tasks = outcome.pending_tasks if outcome.pending_tasks is not None else prior_tasks
                    if len(prior_tasks) > file_ledger.MODEL_TASK_LIMIT:
                        tasks = file_ledger.merge_fold_tasks(prior_tasks, tasks)
                    structured = self.ledger.render_structured_snapshot(outcome.state_snapshot or prior_head, tasks)
                    self.ledger.save_state_snapshot(sid, structured, max_chars=cfg.state_snapshot_max_chars)
                elif outcome.pending_tasks is not None:
                    head = outcome.state_snapshot or self.ledger.parse_structured_snapshot(snapshot)[0]
                    previous = self.ledger.load_pending_tasks(sid)
                    if sum(t.status == "open" for t in previous) > file_ledger.MODEL_TASK_LIMIT:
                        self.ledger.save_pending_tasks(sid, file_ledger.merge_fold_tasks(previous, outcome.pending_tasks))
                        self.ledger.save_state_snapshot(sid, head, max_chars=cfg.state_snapshot_max_chars)
                    else:
                        structured = self.ledger.render_structured_snapshot(head, outcome.pending_tasks)
                        self.ledger.save_state_snapshot(sid, structured, max_chars=cfg.state_snapshot_max_chars)
                elif (outcome.state_snapshot or "").strip():
                    self.ledger.save_state_snapshot(sid, outcome.state_snapshot, max_chars=cfg.state_snapshot_max_chars)

        def _post_archive(saved: EpisodeCard, current_archive: list[Turn], head_published: bool) -> None:
            eid = saved.episode_id
            report = outcome.integrity_report
            if report and report.issues:
                self.repo.record_audit_event(sid, "integrity_warning", {"episode_id": eid, "issues": report.issues})
            if cfg.rhythm_enabled and decision.reason != "bootstrap":
                normal_count = sum(1 for t in current_archive if t.source_kind != "late_continuation")
                if normal_count > 0:
                    kind = ("emergency" if decision.reason == "precompact" else
                            "detox" if decision.draft_invalidated else
                            "emergency" if decision.trigger_source == "safety_guardrail" else
                            "manual_fold" if decision.trigger_source == "manual_cmd" else
                            "milestone" if decision.milestone_prefix else
                            "auto_rollover" if decision.reason == "auto_rollover_autofold" else
                            "topic_shift" if decision.topic_shift else "is_close" if decision.is_close else "")
                    self.rhythm_estimator.record_natural_closure(
                        task_type=self.repo.get_session(sid).profile,
                        turns_count=normal_count,
                        prose_tokens=saved.prose_token_estimate,
                        session_id=sid,
                        trigger_kind=kind,
                    )
            self.repo.save_episode_source(sid, eid, {
                "dependency_ids": required, "draft_invalidated": decision.draft_invalidated,
                "invalidation_target": decision.invalidation_target,
                "invalidation_cue": invalidation_cue,
                "cue_turn_id": required[-1] if invalidation_cue is not None else None,
                "snapshot": self._snapshot(sid),
            })
            if publish_branch is not None and branch_manager is None:
                publish_branch(saved)
            self.repo.record_audit_event(sid, "consolidation", {
                "episode_id": eid, "turn_range": list(saved.turn_range),
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "tier": outcome.routing.tier, "model": saved.consolidator_model,
                "routing_reason": outcome.routing.reason, "trigger_source": decision.trigger_source,
                "topic_shift": decision.topic_shift, "escalated": outcome.escalated,
                "draft_invalidated": decision.draft_invalidated,
                "milestone_prefix": decision.milestone_prefix,
                "head_published": head_published,
            }, turn_id=ids[-1])

        def _pre_check(current_archive: list[Turn]) -> str | None:
            if automatic and self._revision_waiting(sid, current_archive):
                return "revision_waiting"
            return None

        async with self._get_session_lock(sid):
            backup_state = backup_head_getter() if backup_head_getter is not None else None
            proposed_head = (outcome.state_snapshot or "").strip() or None
            result = commit_folded_prefix(
                repo=self.repo,
                ledger=self.ledger,
                snapshot=prefix_snapshot,
                card_builder=_build_card,
                manager=branch_manager,
                scope=branch_scope,
                boundary_damping_next=decision.topic_shift,
                allow_head_publish=allow_head_publish,
                allow_replace_tasks=allow_replace_tasks,
                replace_tasks=False,
                allow_model_pruning=(branch_manager is not None),
                proposed_head_text=proposed_head,
                proposed_tasks=outcome.pending_tasks, corrections=outcome.corrections,
                integrity_issues=outcome.integrity_report.issues if outcome.integrity_report else (),
                session_head_updater=_update_session_head,
                post_archive_hook=_post_archive,
                backup_head_state=backup_state,
                enforce_safe_prefix=enforce_safe_prefix,
                harness=meta_before.source_harness,
                pre_commit_check=_pre_check,
            )
            return result.card if result.status == "committed" else None

    def _health(self, sid):
        folds = self.repo.list_audit_events(sid, event_type="consolidation", limit=1)
        alerts = {}
        for kind in ("fallback_error", "generation_aborted", "integrity_warning", "cas_discarded",
                     "pinned_canon_warning", "gate_deferred"):
            rows = self.repo.list_audit_events(sid, event_type=kind, limit=1)
            if rows:
                alerts[kind] = rows[0]["created_at"]
        return {"last_fold": folds[0]["payload"] if folds else None, "latest_alerts": alerts,
                "metrics": dict(self._last_metrics.get(sid, {}))}

    def get_quota_summary(self, session_id=None, project_id=None):
        return self.repo.get_quota_summary(session_id, project_id)

    def get_session_status(self, session_id: str) -> dict[str, Any] | None:
        meta = self.repo.get_session(session_id)
        if meta is None:
            return None
        cards = self.ledger.load_cards(session_id)
        active_turns = self.repo.get_active_turns(session_id)
        events = self.repo.list_audit_events(session_id, limit=25)
        return {
            **self._health(session_id),
            "quota": self.get_quota_summary(session_id).model_dump(),
            "session": meta.model_dump(mode="json"),
            "active_turn_count": len(active_turns),
            "active_token_estimate": sum(t.token_estimate for t in active_turns),
            "active_turns": [
                {
                    "turn_id": t.turn_id,
                    "user_preview": t.user_content[:120],
                    "token_estimate": t.token_estimate,
                }
                for t in active_turns
            ],
            "cards": [c.model_dump(mode="json") for c in cards],
            "recent_audit_events": events,
        }

    def list_sessions_summary(self) -> list[dict[str, Any]]:
        sessions = self.repo.list_sessions()
        out: list[dict[str, Any]] = []
        for meta in sessions:
            active_turns = self.repo.get_active_turns(meta.session_id)
            out.append(
                {
                    "session_id": meta.session_id,
                    "turn_count": meta.turn_count,
                    "episode_count": meta.episode_count,
                    "active_turn_count": len(active_turns),
                    "active_token_estimate": sum(t.token_estimate for t in active_turns),
                    "boundary_damping_active": meta.boundary_damping_active,
                    "updated_at": meta.updated_at,
                }
            )
        return out

    @staticmethod
    def _format_cards_command_reply(
        session_id: str,
        cards: list[EpisodeCard],
        active_turns: list[Turn],
        filter_ids: list[str],
    ) -> str:
        filtered = [c for c in cards if not filter_ids or c.episode_id in filter_ids]
        lines = [
            f"### 会话记忆账本 `{session_id}`",
            f"- 已冻结回合卡：`{len(cards)}` 张",
            f"- 当前活跃回合：`{len(active_turns)}` 轮（约 `{sum(t.token_estimate for t in active_turns)}` tokens）",
            "",
        ]
        if not filtered:
            lines.append("（暂无匹配的已冻结回合卡。达到波谷收束后会自动封包，或可发送 `/fold` 手动封包。）")
            return "\n".join(lines)

        for card in filtered:
            tag = " [User Verified]" if card.user_verified else ""
            lines.append(
                f"#### {card.episode_id} (Turns {card.turn_range[0]}-{card.turn_range[1]}) | {card.topic}{tag}"
            )
            if card.confirmed:
                lines.append("- **Confirmed**: " + "；".join(card.confirmed))
            if card.constraints:
                lines.append("- **Constraints**: " + "；".join(card.constraints))
            if card.rejected:
                lines.append("- **Rejected (DO NOT REVIVE)**: " + "；".join(card.rejected))
            if card.open_questions:
                lines.append("- **Open Questions**: " + "；".join(card.open_questions))
            lines.append(f"- **Raw Archive**: `{card.raw_pointer}`（可使用 `/unfold {card.episode_id}` 临时回溯原文）")
            lines.append("")
        return "\n".join(lines).rstrip()
