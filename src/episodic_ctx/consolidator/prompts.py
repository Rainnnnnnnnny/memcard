"""Strict JSON prompt templates for Gatekeeper ([When]) and Consolidator ([What])."""

from __future__ import annotations

import json
import re

from .error_stub import REJECTION_RULE, error_summary
from .router import ConsolidationRouter
from episodic_ctx.models import Turn, extract_text_content

PREFLIGHT_SYSTEM_INSTRUCTION = (
    "正文前输出 <episodic_preflight>核对高危红线与当前状态</episodic_preflight>，"
    "限 30–50 Token，仅写简短事实清单，正文不要提及这个标签。"
)

GATEKEEPER_SYSTEM_PROMPT = """你是一个极其克制、保守的对话语义边界检测器（Online Gatekeeper）。
你的唯一职责：根据当前活跃回合中最近 2-3 轮对话（以及可选的前序未折叠轮次概要），判断当前阶段是否已经自然收束（is_close）、已切换话题/技术路线（topic_shift）或推翻了既有整稿/试验路线（draft_invalidated）。

核心判定原则（必须严格遵守）：
1. 【保守切分铁律】宁可晚 1 轮折叠，绝不腰斩正在展开的逻辑推演、头脑风暴或细节追问。
2. 只有当**用户明确**满足以下任一条件时，才将 `should_fold` 设为 `true`：
   - 给出定稿确认或共识收尾（如“就这么定了”“同意这个方案”“这一段先这样”“按这个质感继续推进”）→ 设 `is_close: true`（系统会将本轮一并封入旧回合）；
   - 开启无关新议题，或在**同一大目标下淘汰/结束前一种技术或创作路线，明确切入完全不同的新方案或下一大阶段**（如放弃 2D 变形改用 3D 模拟、结束低清试拍/原型验证转入正式版生产、完成模块 A 转入模块 B）→ 设 `is_close: false, topic_shift: true`（系统将仅封包本轮之前的旧回合，并把本轮完整保留为新回合的第 1 轮）；
   - 推翻既有整稿或淘汰刚试跑的整条路线 → 设 `draft_invalidated: true`。
   - **【防误判红线】`is_close: true` 必须由 User 侧的明确拍板/确认/收尾意图驱动；Assistant 单方面做阶段总结、给建议或反问，绝对不能单独触发 `is_close: true`！**
3. 仅仅是追问细节、补充条件、同路线内的参数微调/局部修改、让助手展开写，一律判定为 `should_fold: false`。
4. 复杂度评估 `complexity`：若本段包含多轮推翻修改、严密逻辑推导或大量精确约束，设为 `"high"`，否则设为 `"low"`。

5. 仅当用户推翻助手刚输出的大段示范稿、失败补丁、完整方案，或明确否定并终止刚试跑的整条试验/试拍路线时设 draft_invalidated=true；局部措辞润色或同路线微调置 false。

严格只输出一个 JSON 对象，不要输出任何额外文字或解释，字段必须精确为：
{
  "should_fold": boolean,
  "draft_invalidated": boolean,
  "invalidation_target": "被推翻的草稿/补丁简述，无则为空字符串",
  "is_close": boolean,
  "topic_shift": boolean,
  "complexity": "low" | "high",
  "reason": "不超过 30 字的简短判定依据"
}"""

CONSOLIDATOR_SYSTEM_PROMPT = """你是一个高保真、固定 4 槽位的单次回合记忆封包器（Single-Pass Episode Consolidator）。
你会收到一个刚刚闭合的完整对话回合原文。你必须只做这一次高保真结构化提取，结果将永久冻结并供后续几十轮对话直接参考。

严格遵守以下 11 条抽取铁律：
1. 【固定 Schema 不可增删】除推荐的可选元数据 entities（最多10个核心人名、实体、文件名或模块名的字符串数组）外，卡片只允许如下 5 个 JSON 键：`topic`、`confirmed`、`constraints`、`rejected`、`open_questions`。绝对禁止发明、改名或新增任何其他键。
2. 【废稿隔离（`rejected` 一等公民）】凡是在讨论过程中被明确否决、推翻、废弃的方案、旧假设或被删掉的设定，必须清晰写入 `rejected` 并注明为何废弃，专防后期模型复活废稿。
   """ + REJECTION_RULE + """
3. 【严防毒丸污染】仅暂时搁置、留待后续讨论的待定项，必须放入 `open_questions`，严禁误标为 `rejected`！
4. 【高保真保留精确信息】保留所有精确数字、阈值、具体技术部件/模块/文件专名、人名/角色属性、架构边界条件与硬规则；禁止抽象磨平成空泛套话（例如保留具体器件或模块名而非泛称“某模块失效”）。
   - 同时保留关键施工/因果先后顺序（如“先修 X 再改 Y”）、同一次尝试中耦合出现的效果与残留副作用、以及否决/逆向决策的理由。
5. 【去重与收敛】同一要点若被反复修正，只把最终定稿写入 `confirmed`/`constraints`，把被推翻的旧版本写入 `rejected`。
6. 【推荐信息密度预算】整张卡片控制在约 600–1,000 字的紧凑条目（宁精勿滥、不抄录过程废话），但**严禁为了省字数挤压删减 `constraints` 或 `rejected` 槽位**。

7. 反例黑名单：反常识或高危 constraints 必须列出具体禁用词或禁止行为，如永不说谎（禁用：刚好顺路/碰巧路过/本来就约好）。
8. 隐式推翻：后轮新设定与前轮长示范稿或既有草稿实质冲突时，即使未明确否决也必须把旧稿冲突点写入 rejected。
9. 高危 constraints、rejected 和关键单场景事实必须附带 [T<轮次>] "<原文锚点>" 锚点（中文 ≤15 字；纯英文/代码标识符 ≤4 词且 ≤26 字符，必须直接摘自对话原文不可翻译）。
10. 【语言跟随原则】默认严格跟随用户对话的主语言书写 topic、四槽条目、state_snapshot 与 pending_tasks（用户用英文对话则用英文输出，用中文对话则用中文输出；代码标识符与 [T#] 原文引用锚点始终保留原样不翻译）。
11. 【反提前定稿红线】Agent 单方面提议、用户尚未明确拍板或仍在对比的方案，只能写进 `open_questions`（或省略），严禁写入 `confirmed`。

卡片 JSON 格式：
{
  "topic": "一句话精准概括本回合核心议题",
  "confirmed": ["已定稿的事实、最终方案、精确参数"],
  "constraints": ["后续绝不可违背的硬约束、边界条件与规则"],
  "rejected": ["已明确否决/推翻的废案与旧假设"],
  "open_questions": ["明确留待后续讨论的未决项"]
}"""


def _format_turns_transcript(turns: list[Turn], *, max_tool_output_chars: int = 400,
                             max_turn_io_chars: int = 4000) -> str:
    blocks = []
    for t in turns:
        blocks.append(f"--- Turn {t.turn_id} ---\n[User]:\n{t.user_content}")
        raw_messages = t.raw_messages or []
        # Reserve turn I/O budget for failed tool results while preserving chronological causality.
        error_entries: dict[int, tuple[str, str]] = {}
        reserved_for_errors = 0
        for index, message in enumerate(raw_messages):
            if message.get("role") == "tool":
                summary = error_summary(message, max_tool_output_chars)
                if summary:
                    label = f"[Result {message.get('tool_call_id')}] "
                    error_entries[index] = (label, summary)
                    slot = min(max_tool_output_chars, max(0, max_turn_io_chars - reserved_for_errors - len(label) - 2))
                    if slot > 0:
                        reserved_for_errors += len(label) + min(len(summary), slot) + 2

        non_error_remaining = max(0, max_turn_io_chars - reserved_for_errors)
        error_remaining = min(max_turn_io_chars, reserved_for_errors)
        truncated = False

        def add_io(label, text, *, is_error=False):
            nonlocal non_error_remaining, error_remaining, truncated
            budget = error_remaining if is_error else non_error_remaining
            size = min(max_tool_output_chars, budget - len(label) - 2)
            if size <= 0:
                truncated = True
                return
            if len(text) > size:
                text = text[:size - 83] + " … " + text[-80:] if size >= 100 else text[:size]
                truncated = True
            blocks.append(label + text)
            spent = len(blocks[-1]) + 2
            if is_error:
                error_remaining = max(0, error_remaining - spent)
            else:
                non_error_remaining = max(0, non_error_remaining - spent)

        for index, message in enumerate(raw_messages):
            if message.get("tool_calls"):
                prose = extract_text_content(message.get("content"))
                if prose:
                    blocks.append("[Assistant intermediate]: " + prose)
            for call in message.get("tool_calls") or []:
                fn = call["function"]
                add_io(f"[Tool {fn['name']}] ", str(fn.get("arguments", "")))
            if index in error_entries:
                label, summary = error_entries[index]
                add_io(label, summary, is_error=True)
            elif message.get("role") == "tool":
                add_io(f"[Result {message.get('tool_call_id')}] ", extract_text_content(message.get("content")))
            for field in ("content", "following_content"):
                parts = message.get(field)
                if isinstance(parts, list):
                    for part in parts:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            add_io("[Image] ", "original in raw archive")
            if message.get("following_content"):
                blocks.append("[User follow-up]: " + extract_text_content(message["following_content"]))
        if truncated:
            blocks.append("[Tool I/O truncated; full data in raw archive]")
        blocks.append(f"[Assistant]:\n{t.assistant_content}")
    return "\n\n".join(blocks)


def build_gatekeeper_messages(
    window_turns: list[Turn],
    *,
    total_active_turns: int,
    earlier_turns: list[Turn] | None = None,
) -> list[dict[str, str]]:
    """Build strict JSON prompt messages for the Online Gatekeeper (trailing window + compact prior user index)."""
    transcript = _format_turns_transcript(window_turns)
    earlier_block = ""
    if earlier_turns:
        sample = earlier_turns if len(earlier_turns) <= 6 else [*earlier_turns[:2], *earlier_turns[-4:]]
        lines = []
        for turn in sample:
            preview = " ".join((turn.user_content or "").split())[:70]
            if preview:
                lines.append(f"- [T{turn.turn_id}] {preview}")
        if lines:
            earlier_block = (
                "此前未折叠的前序轮次概要（仅用户指令，供判断是否已跨越多个试验阶段或切换路线）：\n"
                + "\n".join(lines)
                + "\n\n"
            )
    user_prompt = (
        f"当前活跃回合累计轮数：{total_active_turns} 轮。\n"
        f"{earlier_block}"
        f"以下为最近 {len(window_turns)} 轮对话原文（按时间顺序）：\n\n"
        f"{transcript}\n\n"
        "请严格按照 JSON 格式输出边界判定结果。"
    )
    return [
        {"role": "system", "content": GATEKEEPER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


_FILE_EDIT_TOOLS = frozenset({
    "edit_file", "write_file", "replace_file_content", "multi_replace_file_content",
    "write_to_file", "apply_patch", "str_replace", "str_replace_editor", "patch_file",
    "delete_file", "edit", "write", "notebookedit",
})
_PATH_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[/\\])?(?:[\w.-]+[/\\])+[\w.-]+\.[A-Za-z0-9]{1,10}\b")


def extract_decision_signals(turns: list[Turn], *, max_chars: int = 380) -> str:
    """Pure-local 0-LLM R30 signal extractor: tool errors, user overturns, and repeated file churn."""
    error_lines: list[str] = []
    revision_lines: list[str] = []
    file_touches: dict[str, list[int]] = {}

    for t in turns:
        if ConsolidationRouter.has_revision_cue(t.user_content) and len(revision_lines) < 3:
            preview = " ".join(t.user_content.split())[:70]
            revision_lines.append(f'- [T{t.turn_id}] user_revision: "{preview}"')

        call_names: dict[str, str] = {}
        for msg in t.raw_messages or ():
            if not isinstance(msg, dict):
                continue
            for call in msg.get("tool_calls") or ():
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") or {}
                name = str(fn.get("name") or "")
                cid = call.get("id")
                if cid and name:
                    call_names[str(cid)] = name
                lname = name.lower()
                raw_args = fn.get("arguments", "")
                if any(tok in lname for tok in ("edit", "write", "replace", "patch", "delete")) or lname in _FILE_EDIT_TOOLS:
                    paths: list[str] = []
                    if isinstance(raw_args, dict):
                        for k in ("Path", "path", "TargetFile", "target_file", "file_path", "file"):
                            val = raw_args.get(k)
                            if isinstance(val, str) and val.strip():
                                paths.append(val.strip())
                    else:
                        text_args = str(raw_args)
                        try:
                            parsed = json.loads(text_args)
                            if isinstance(parsed, dict):
                                for k in ("Path", "path", "TargetFile", "target_file", "file_path", "file"):
                                    val = parsed.get(k)
                                    if isinstance(val, str) and val.strip():
                                        paths.append(val.strip())
                        except (ValueError, TypeError):
                            pass
                        if not paths:
                            paths.extend(_PATH_TOKEN_RE.findall(text_args[:1500]))
                    for p in dict.fromkeys(paths):
                        norm = p.replace("\\", "/")
                        short = "/".join(norm.split("/")[-3:])
                        file_touches.setdefault(short, []).append(t.turn_id)
            if msg.get("role") == "tool" and len(error_lines) < 3:
                summary = error_summary(msg, limit=120)
                if summary:
                    first_ln = next((ln.strip() for ln in summary.splitlines() if ln.strip()), summary[:90])[:90]
                    tname = call_names.get(str(msg.get("tool_call_id") or ""), str(msg.get("name") or "tool"))[:32]
                    error_lines.append(f"- [T{t.turn_id}] tool_err({tname}): {first_ln}")

    churn_lines = [
        f"- file_churn: {path} (x{len(tids)} across T{min(tids)}-T{max(tids)})"
        for path, tids in sorted(file_touches.items(), key=lambda item: (-len(item[1]), item[0]))
        if len(tids) >= 2
    ][:3]

    entries = [*error_lines, *revision_lines, *churn_lines]
    if not entries:
        return ""
    header = "[Auto-Extracted Decision Signals]"
    out = [header]
    total = len(header)
    for line in entries:
        if total + len(line) + 1 > max_chars:
            break
        out.append(line)
        total += len(line) + 1
    return "\n".join(out) if len(out) > 1 else ""


def build_consolidator_messages(
    turns: list[Turn],
    *,
    episode_id: str,
    topic_hint: str | None = None,
    invalidation_cue: str | None = None,
    previous_state_snapshot: str | None = None,
    enable_state_snapshot: bool = False,
    integrity_feedback: list[str] | None = None,
    profile_instruction: str | None = None,
    card_language: str = "auto",
    decision_signals: str | None = None,
) -> list[dict[str, str]]:
    """Build strict fixed-slot JSON extraction prompt for a full closed episode."""
    transcript = _format_turns_transcript(turns)
    start_turn = turns[0].turn_id
    end_turn = turns[-1].turn_id
    system = CONSOLIDATOR_SYSTEM_PROMPT
    if profile_instruction:
        system += "\n" + profile_instruction
    if card_language == "en":
        system += (
            "\nOutput language override: Write topic, all 4 slots, state_snapshot, and pending_tasks "
            "strictly in English (keep code identifiers and verbatim [T#] quote anchors untranslated)."
        )
    elif card_language == "zh":
        system += (
            "\n输出语言覆盖：topic、全部 4 个槽位、state_snapshot 与 pending_tasks 统一使用简体中文书写"
            "（代码标识符与 [T#] 原文引用锚点保持原样不翻译）。"
        )
    if enable_state_snapshot:
        system += ('\n只输出 JSON {"episode": <上述卡片>, "state_snapshot": "≤400字当前最新状态快照", "pending_tasks": ["最多5条高优未完成待办，保留旧快照中未完成项"]}。'
                   '记录道具、位置、信息差或工程性能基线、生效配置，无变化沿用旧快照。旧快照只用于更新当前态。')
    hint_line = f"用户指定的主题提示：{topic_hint}\n" if topic_hint else ""
    if enable_state_snapshot and previous_state_snapshot:
        hint_line += f"旧快照：{previous_state_snapshot}\n"
    if invalidation_cue:
        hint_line += f"后续推翻依据 (invalidation_cue)，仅用于标记 rejected，不归档新轮：{invalidation_cue}\n"
    if integrity_feedback:
        hint_line += f"请从原文重新抽取，修复：{', '.join(integrity_feedback)}\n"
    signals_block = f"{decision_signals}\n\n" if decision_signals else ""
    user_prompt = (
        f"待封包回合编号：{episode_id}（Turns {start_turn}-{end_turn}，共 {len(turns)} 轮）。\n"
        f"{hint_line}"
        f"{signals_block}"
        f"以下为本回合 100% 完整原始对话记录：\n\n"
        f"{transcript}\n\n"
        "请严格按照固定 4 槽位 JSON Schema 提取并输出最终记忆卡内容。"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]
