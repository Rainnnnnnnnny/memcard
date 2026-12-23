"""Reserved DriftAuditor skeleton (FRAMEWORK_BLUEPRINT.md §5.4).

Decoupled from the live request hot-path in v0.1; provides clean contracts for future
offline binary-search drift-origin attribution and domain-specific high-risk constraint checklists.
"""

from __future__ import annotations

from episodic_ctx.models import CorrectionAnchor
from episodic_ctx.storage.sqlite_repo import SQLiteRepository

_DEFAULT_DOMAIN_CHECKLISTS: dict[str, list[str]] = {
    "general": [
        "确认未复活任何 Rejected 槽位中已否决的旧方案/旧假设",
        "核对所有精确数字、硬性阈值与边界条件是否发生静默漂移",
        "核对全局 Constraints 中的禁止项是否全部被严格遵守",
    ],
    "fiction": [
        "核对人物核心设定（年龄、性格、能力边界、关系）与已定稿一致",
        "核对故事时间线与地点连续性，避免已废除支线复活",
        "核对世界观硬规则（如是否禁止超自然元素）未被违背",
    ],
    "engineering": [
        "核对架构硬约束（如零 Docker、协议兼容性、存储选型）未被悄悄替换",
        "核对已明确否决的技术栈或旧方案未重新出现",
        "核对接口契约、字段命名与阈值参数与定稿一致",
    ],
}


class DriftAuditor:
    """Extension stub for capturing explicit user correction anchors and future drift analysis."""

    def __init__(self, repo: SQLiteRepository | None = None) -> None:
        self.repo = repo
        self._memory_anchors: list[CorrectionAnchor] = []

    def record_correction_anchor(
        self,
        session_id: str,
        turn_id: int,
        violated_rule_hint: str,
        *,
        domain: str = "general",
    ) -> CorrectionAnchor:
        """Record an explicit user correction event as a ground-truth anchor for offline audit."""
        anchor = CorrectionAnchor(
            session_id=session_id,
            turn_id=turn_id,
            violated_rule_hint=violated_rule_hint.strip(),
            domain=domain.strip().lower() or "general",
        )
        if self.repo is not None:
            anchor_id = self.repo.record_audit_event(
                session_id,
                "correction_anchor",
                {
                    "violated_rule_hint": anchor.violated_rule_hint,
                    "domain": anchor.domain,
                },
                turn_id=turn_id,
            )
            anchor = anchor.model_copy(update={"anchor_id": anchor_id})
        self._memory_anchors.append(anchor)
        return anchor

    def get_high_risk_constraint_checklist(
        self,
        domain: str = "general",
        *,
        session_id: str | None = None,
    ) -> list[str]:
        """Return high-risk constraint categories for a domain (optionally augmented by past anchors)."""
        key = (domain or "general").strip().lower()
        checklist = list(_DEFAULT_DOMAIN_CHECKLISTS.get(key, _DEFAULT_DOMAIN_CHECKLISTS["general"]))

        # Include previously recorded correction hints for this session if available
        if session_id and self.repo is not None:
            events = self.repo.list_audit_events(session_id, event_type="correction_anchor", limit=20)
            for evt in events:
                hint = str(evt.get("payload", {}).get("violated_rule_hint", "")).strip()
                if hint and hint not in checklist:
                    checklist.append(f"[历史纠错锚点] {hint}")
        return checklist

    async def binary_search_drift_origin(
        self,
        session_id: str,
        violated_rule_hint: str,
        *,
        end_turn: int,
        start_turn: int = 1,
    ) -> int:
        """Stub signature for offline binary-search replay to pinpoint the first silent-drift turn."""
        raise NotImplementedError(
            "Offline binary_search_drift_origin replay is reserved for the evaluation phase "
            f"(session_id={session_id}, turns={start_turn}..{end_turn}, rule={violated_rule_hint!r})."
        )
