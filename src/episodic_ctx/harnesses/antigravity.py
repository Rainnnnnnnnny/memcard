"""Google Antigravity native plugin & lifecycle hook adapter (Stage 2).

LOCKED ANTIGRAVITY PROTOCOL INVARIANTS (verified against official runtime specs):
1. Native plugin directory: `~/.gemini/config/plugins/memcard/` (or `<workspace>/.agents/plugins/memcard/`).
   NEVER read or hand-edit `~/.gemini/config/config.json`.
2. `plugin.json` MUST only include allowed top-level keys (`ANTIGRAVITY_ALLOWED_PLUGIN_KEYS`).
3. `hooks.json` MUST sit at the plugin root with a top-level hook name (`"memcard"`), and
   `SessionStart`, `PreInvocation`, `Stop` MUST be flat arrays of handler objects (NOT wrapped in `{"hooks": [...]}`).
4. Hook stdout MUST follow strict protojson:
   - `SessionStart`: `{"injectSteps": [{"systemMessage": {"systemMessage": "..."}}]}` or `{}`
   - `PreInvocation`: `{"injectSteps": [...], "terminationBehavior": ""}` or `{}`
   - `Stop`: `{"decision": "allow"}`
   NEVER emit Claude/Codex `hookSpecificOutput.additionalContext` for Antigravity.
5. `rules/AGENTS.md` MUST be plain Markdown with NO YAML frontmatter.
6. `mcp_config.json` launches `memcard mcp --app` to enable the native MCP App (`aux_pane` + `global`).
"""

from __future__ import annotations

import json
import os
from contextlib import suppress
from episodic_ctx.harnesses.base import parse_log, update_files
from episodic_ctx.llm.backends.base import resolve_cli_binary
from pathlib import Path
from typing import Any

from episodic_ctx import __version__
from episodic_ctx.harnesses.base import HarnessAdapter, IncrementalParseResult, InstallResult
from episodic_ctx.models import HarnessKind

ANTIGRAVITY_PLUGIN_NAME = "memcard"

ANTIGRAVITY_ALLOWED_PLUGIN_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "displayName",
        "version",
        "description",
        "suggestedPrompts",
        "logo",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
)

ANTIGRAVITY_HOOK_COMMANDS: dict[str, str] = {
    "SessionStart": "memcard hook antigravity session-start",
    "PreInvocation": "memcard hook antigravity pre-invocation",
    "Stop": "memcard hook antigravity stop",
}


class AntigravityAdapter(HarnessAdapter):
    """Incremental transcript parser, strict protojson hook adapter, and native plugin installer for Antigravity."""

    harness: HarnessKind = "antigravity"

    def __init__(self, *, home_dir: Path | None = None, workspace_dir: Path | None = None) -> None:
        self.home_dir = (home_dir or Path.home()).resolve()
        self.workspace_dir = workspace_dir.resolve() if workspace_dir is not None else None

    @property
    def plugin_dir(self) -> Path:
        if self.workspace_dir is not None:
            return self.workspace_dir / ".agents" / "plugins" / ANTIGRAVITY_PLUGIN_NAME
        return self.home_dir / ".gemini" / "config" / "plugins" / ANTIGRAVITY_PLUGIN_NAME

    @property
    def plugin_json_path(self) -> Path:
        return self.plugin_dir / "plugin.json"

    @property
    def hooks_path(self) -> Path:
        return self.plugin_dir / "hooks.json"

    @property
    def mcp_config_path(self) -> Path:
        return self.plugin_dir / "mcp_config.json"

    @property
    def rules_path(self) -> Path:
        return self.plugin_dir / "rules" / "AGENTS.md"

    @property
    def skill_path(self) -> Path:
        return self.plugin_dir / "skills" / "memcard" / "SKILL.md"

    def detect(self) -> tuple[bool, str]:
        """Detect local Antigravity installation (`agy` binary or `~/.gemini/antigravity` / `~/.gemini/config`)."""
        if resolve_cli_binary("agy"):
            return True, "agy"
        found = any((self.home_dir/".gemini"/d).is_dir() for d in ("antigravity","config"))
        return found, "Gemini directory" if found else "not detected"

    def parse_incremental_turns(
        self,
        transcript_path: Path,
        *,
        session_id: str,
        start_offset: int = 0,
        start_turn_id: int = 1,
        cjk_factor: float = 0.75,
    ) -> IncrementalParseResult:
        """Parse newly appended Antigravity `transcript.jsonl` lines (`USER_INPUT`, `PLANNER_RESPONSE`, `GENERIC`, etc.)."""
        return parse_log(transcript_path, session_id, start_offset, start_turn_id, cjk_factor)

    def format_session_start_stdout(self, inject_text: str) -> str:
        """Format strict Antigravity `SessionStart` protojson output."""
        if not inject_text.strip():
            return "{}"
        return json.dumps(
            {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": inject_text,
                        }
                    }
                ]
            },
            ensure_ascii=False,
        )

    def format_pre_invocation_stdout(self, inject_text: str) -> str:
        """Format strict Antigravity `PreInvocation` protojson output."""
        if not inject_text.strip():
            return "{}"
        return json.dumps(
            {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": inject_text,
                        }
                    }
                ],
                "terminationBehavior": "",
            },
            ensure_ascii=False,
        )

    def format_stop_stdout(self) -> str:
        """Format strict Antigravity `Stop` protojson output allowing normal stop."""
        return json.dumps({"decision": "allow"}, ensure_ascii=False)

    def install(
        self,
        *,
        dry_run: bool = False,
        memcard_command: str | None = None,
        memcard_home: str | None = None,
        lang: str = "en",
        **options: Any,
    ) -> InstallResult:
        """Idempotently install the native Antigravity plugin bundle (`plugin.json`, `hooks.json`, `mcp_config.json`, `rules/AGENTS.md`, `skills/memcard/SKILL.md`)."""
        if options.get("workspace_dir"):
            return AntigravityAdapter(workspace_dir=Path(options["workspace_dir"])).install(
                dry_run=dry_run, memcard_command=memcard_command, memcard_home=memcard_home, lang=lang)
        if lang not in ("bilingual", "zh", "en"):
            raise ValueError("lang must be bilingual | zh | en")
        command = str(memcard_command or "memcard")
        prefix = f'"{command}"' if " " in command else command
        hooks = {event: [dict(type="command", command=cmd.replace("memcard",prefix,1),
                              timeout=15 if event=="SessionStart" else 10)]
                 for event,cmd in ANTIGRAVITY_HOOK_COMMANDS.items()}
        server = dict(command=command, args=["mcp","--app"])
        if memcard_home:
            server["env"] = {"MEMCARD_HOME":str(memcard_home)}
        def encode(obj):
            return json.dumps(obj, indent=2, ensure_ascii=False)+"\n"

        bundles = {
            "bilingual": (
                "Shared white-box episodic memory across Antigravity, Codex, and Claude Code / 跨宿主白盒抗失忆记忆引擎",
                [
                    "Open MemCard white-box panel / 打开 MemCard 记忆面板",
                    "Recall decisions & rejected approaches on this branch / 召回本分支决策与废案",
                    "Freeze a 4-slot handoff card & review open tasks / 冻结交接卡片并整理待办",
                ],
                """# MemCard
Follow Pinned Canon, continue from Branch HEAD & Open Tasks, and NEVER revive Rejected (DO NOT REVIVE) approaches.
Use `memcard_recall` to check past decisions and `memcard_unfold` for lossless raw turns. Before milestone handoff or switching to Codex/Claude Code, commit a frozen 4-slot card via `memcard_commit_card` (zero extra API key) or `memcard_fold`, and sync `memcard_tasks`.

遵守 Pinned Canon，按 Branch HEAD 与 Open Tasks 续写，严禁复活 Rejected (DO NOT REVIVE) 废案。
优先用 `memcard_recall` 核对历史、`memcard_unfold` 查无损原文；里程碑收束或换工具交接前，优先调用 `memcard_commit_card`（原生免 Key 冻结 4 槽卡片并同步 HEAD/待办）或 `memcard_fold`，并用 `memcard_tasks` 核对待办。
""",
                """---
name: memcard
description: Inspect project memory, freeze 4-slot cards natively, manage open tasks, and hand off across coding harnesses / 核对项目记忆、原生冻结卡片、管理待办并跨工具交接
---
# MemCard Workflow / 工作流指南

1. **White-Box Panel / 白盒面板**: Call `memcard_panel` to open the side-pane UI (`中 / EN` toggle supported) and verify the active project and Git branch.
2. **Recall & Unfold / 召回与展开**: Use `memcard_recall` to search cold cards and rejected tombstones, then `memcard_unfold` to inspect lossless archived turns.
3. **Pinned Canon & Tasks / 锁红线与待办**: Pin recurring invariants via `memcard_pin` and keep up to 300 open tasks via `memcard_tasks`.
4. **Native Zero-Key Handoff / 原生免 Key 交接**: Before finishing a milestone or switching to Codex / Claude Code, call `memcard_commit_card` (`confirmed` / `constraints` / `rejected` / `open_questions` + `state_snapshot` + `pending_tasks`) in the user's conversation language to freeze an immutable card locally without any extra API key (or `memcard_fold` when `agy`/BYOK is configured).
5. **Offline Audit / 离线失忆体检**: Run `memcard audit --help` to inspect authorized local transcripts offline.
""",
            ),
            "en": (
                "Shared white-box episodic memory across Antigravity, Codex, and Claude Code.",
                [
                    "Open the MemCard white-box memory panel",
                    "Recall key decisions and rejected approaches on this branch",
                    "Freeze a 4-slot handoff card and review open tasks",
                ],
                """# MemCard
Follow Pinned Canon, continue from Branch HEAD and Open Tasks, and NEVER revive Rejected (DO NOT REVIVE) approaches.
Use `memcard_recall` to verify history and `memcard_unfold` for lossless raw turns. Before milestone handoff or switching to Codex/Claude Code, commit a frozen 4-slot card via `memcard_commit_card` (zero extra API key) or `memcard_fold`, and update `memcard_tasks`.
""",
                """---
name: memcard
description: Inspect project memory, freeze 4-slot cards natively, manage open tasks, and hand off across coding harnesses
---
# MemCard Workflow

1. Call `memcard_panel` to open the side-pane UI and confirm the active project and branch.
2. Use `memcard_recall` to retrieve cold cards and rejected tombstones, and `memcard_unfold` to read lossless raw transcripts.
3. Promote recurring invariants with `memcard_pin`, and track up to 300 open tasks with `memcard_tasks`.
4. Before switching harnesses (Codex / Claude Code) or closing a milestone, call `memcard_commit_card` (writing slot values in the user's conversation language) to validate and freeze a 4-slot card + Branch HEAD natively without any extra API key (or `memcard_fold` if `agy`/BYOK is configured).
5. For offline amnesia diagnostics, run `memcard audit --help` against an authorized local transcript.
""",
            ),
            "zh": (
                "跨 Antigravity、Codex 与 Claude Code 的白盒抗失忆情景记忆引擎。",
                [
                    "打开 MemCard 白盒记忆面板",
                    "召回本分支历史决策与废案墓碑",
                    "冻结 4 槽交接卡片并整理未闭环待办",
                ],
                """# MemCard
遵守 Pinned Canon，按 Branch HEAD 和 Open Tasks 继续。禁止复活 Rejected (DO NOT REVIVE) 废案。
先用 memcard_recall 核对历史，再用 memcard_unfold 查原文。里程碑收束、方案推翻或换工具交接前，优先调用 memcard_commit_card（原生免 Key 冻结 4 槽卡片并同步 HEAD/待办）或 memcard_fold，并用 memcard_tasks 核对待办。
""",
                """---
name: memcard
description: 核对项目记忆、原生冻结卡片、管理待办并在开发工具间交接
---
用 memcard_panel 打开右侧面板，确认项目和分支。用 memcard_recall 按关键词找冷卡，再用 memcard_unfold 展开相关归档。
在卡片约束旁锁定红线，确认后检查 Pinned Canon。用 memcard_tasks 管理最多 300 条未完成待办，交接摘要最多展示前 5 条。
里程碑收束或换工具交接前，可直接调用 memcard_commit_card 提交 4 槽记忆（confirmed / constraints / rejected / open_questions，跟随用户对话语言书写）与 HEAD / 待办（无需额外 API Key，经本地校验后永久冻结）；若已配置 `agy` CLI 或 BYOK 也可调用 memcard_fold。在同一分支启动下一宿主（Codex / Claude Code）并核对交接摘要。
离线审计请运行 memcard audit --help，按提示指定获授权的本地日志。
""",
            ),
        }
        desc, prompts, rules_md, skill_md = bundles[lang]
        en = "On a cross-host check-in with open tasks, confirm receipt and ask Yes / No before edits unless explicitly instructed"
        zh = "跨宿主交接有待办时，简短问候须先确认收到并询问是否执行首项（是 / 否），明确指令直接执行"
        rules_md += "\n" + {"en": en + ".", "zh": zh + "。", "bilingual": en + " / " + zh + "。"}[lang] + "\n"
        milestone_en = ("Before handoff, use memcard_commit_card and sync HEAD and tasks for a single-turn "
                        "milestone with lasting results (audit, fix, decision or rejected approach). "
                        "Skip cards for conceptual questions or quick lookups. Keep Open Tasks live with "
                        "memcard_tasks (add/done/remove) whenever a plan is agreed or a task closes—even in "
                        "Enhanced Mode where background memcard_folder only archives cards.")
        milestone_zh = ("单轮独立任务产出持久结论（审计验收、修复、决策或废案）时，收尾交接前主动调用 "
                        "memcard_commit_card 封卡并同步 HEAD 和待办。纯概念问答和临时查询不封卡；"
                        "计划定稿或阶段任务闭环时，主代理应主动用 memcard_tasks（add/done/remove）实时维护待办，"
                        "即便在增强模式下也不依赖后台只归档子代理更新待办。")
        milestone = {"en": milestone_en, "zh": milestone_zh, "bilingual": milestone_en + "\n\n" + milestone_zh}[lang]
        delta_en = (
            "When continuing in an existing Codex or Claude Code window after work in another host, "
            "call memcard_status and check cross_host_delta (plus recovery_token if needed) to pull recent updates."
        )
        delta_zh = (
            "在已有 Codex 或 Claude Code 旧窗口继续其他宿主的进展时，"
            "按需调用 memcard_status 查看 cross_host_delta（必要时用 recovery_token 展开尾轮）拉取最新增量。"
        )
        delta_rule = {"en": delta_en, "zh": delta_zh, "bilingual": delta_en + " / " + delta_zh}[lang]
        rules_md += "\n" + milestone + "\n\n" + delta_rule + "\n"
        skill_md += "\n" + milestone + "\n"
        files = {
            self.plugin_json_path: encode(dict(name=ANTIGRAVITY_PLUGIN_NAME, displayName="MemCard",
                version=__version__, description=desc, suggestedPrompts=prompts)),
            self.hooks_path: encode({"memcard":hooks}),
            self.mcp_config_path: encode({"mcpServers":{"memcard":server}}),
            self.rules_path: rules_md,
            self.skill_path: skill_md,
        }
        return update_files(self.harness, files, True, dry_run)

    def uninstall(self, *, dry_run: bool = False, workspace_dir: Path | None = None) -> InstallResult:
        """Cleanly remove MemCard's managed plugin files/directory without touching other plugins or config.json."""
        if workspace_dir is not None:
            return AntigravityAdapter(workspace_dir=workspace_dir).uninstall(dry_run=dry_run)
        files = [self.plugin_json_path,self.hooks_path,self.mcp_config_path,self.rules_path,self.skill_path]
        changed = []
        for path in files:
            if path.is_file() and path.resolve().is_relative_to(self.plugin_dir.resolve()):
                changed.append(str(path))
                if not dry_run:
                    path.unlink()
        if not dry_run:
            for folder in (self.skill_path.parent,self.skill_path.parent.parent,self.rules_path.parent,self.plugin_dir):
                with suppress(OSError):
                    folder.rmdir()
        return InstallResult(self.harness,False,changed,message="preview" if dry_run else "removed")
