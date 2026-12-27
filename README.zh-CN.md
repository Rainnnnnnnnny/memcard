# MemCard (`v0.4.0`)

[![CI](https://github.com/Rainnnnnnnnny/memcard/actions/workflows/ci.yml/badge.svg)](https://github.com/Rainnnnnnnnny/memcard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/memcard-ctx.svg)](https://pypi.org/project/memcard-ctx/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

面向 **Google Antigravity**、**OpenAI Codex** 与 **Claude Code** 的**白盒抗失忆情景记忆引擎**——支持 **Enhanced（增强 / Pro）模式**、**定向无损换舱**、**零点击跨宿主增量回传**、**跨卡纠错与红线一键同步**、**全局记忆中心（Global Memory Hub）**，并向下兼容 **BYOK / Ollama** 本地透明代理模式。

[English](README.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/memcard-demo.gif" alt="MemCard v0.4.0 白盒 /ui 面板交互演示：增强模式与换舱、跨卡纠错与红线同步、全局记忆中心、全账本高亮检索、无损原文回溯与一键自检排障" width="960" />
</p>

<p align="center">
  <em>基于 100% 隔离合成项目（<code>acme-billing-api</code> / <code>feat/idempotent-webhooks</code>）录制：增强模式与定向换舱 &rarr; 跨卡纠错与一键同步红线 &rarr; 全局记忆中心 &rarr; 全账本 <code>&lt;mark&gt;</code> 即时检索 &rarr; 100% 无损原文展开 &rarr; 一键自检排障（界面支持右上角一键切换中英文）。</em>
</p>

---

## 为什么做 MemCard？

在长对话工程协作中，AI 往往还没撞到物理上下文上限，就已经因为 4 个结构性问题开始“失忆漂移”：

1. **红线静默蒸发**：第 3 轮反复强调的架构禁令，经过几十轮工具日志或一次 `/compact` 压缩后悄然失效。
2. **废案死灰复燃**：前面明确推翻的旧方案，压缩或换新窗口后被模型重新翻出来写进代码。
3. **单窗口压缩失真**：宿主原生压缩把多轮排错、定稿与待办拍扁成模糊摘要，关键约束丢失且无法无损回看原文。
4. **跨工具记忆断层**：上午在 Antigravity 聊完方案，下午切到 Codex 或 Claude Code 改大仓库，不仅要从零重写交接，切回老窗口时老窗口也不知道另一端刚刚改了什么。

**MemCard** 用一套纯本地、零 Docker、完全白盒的本地情景账本（`~/.memcard/`）解决以上痛点：

- **项目红线 + 全局红线永不蒸发**：项目级永久红线（`pinned_canon.md`）与跨项目个人偏好（`global_canon.md`，按 `all / engineering / creative / general` 精准过滤）跨压缩、跨会话、跨工具始终在场，且项目红线始终优先。
- **废案墓碑永不复活（Rejected Tombstones）**：每个阶段单次封包为永久冻结的 **4 槽卡片**（`confirmed / constraints / rejected / open_questions`），把否决方案隔离为一等公民墓碑。
- **轻量跨卡纠错，绝不篡改历史卡**：20 轮后决定推翻旧结论？通过只追加的纠错覆盖层（`replace / invalidate / restore`）在交接、召回、原文展开与全局提炼 5 处自动拦截旧错回流，同时检测红线冲突并提供带严格 CAS 校验的**一键同步红线**。
- **压缩前抢救 + 定向无损换舱 + 100% 原文回溯**：在 Codex / Claude Code 上通过原生 `PreCompact` 抢救，在 Antigravity 上支持 `Stop` 增量捕获与异步 `memcard_folder` / 原生 `[MEMCARD FOLD REQUIRED]`；长会话变重时一键签发**定向换舱票据**（附 Hot Working Set 与只读 `recovery_token`），并 100% 无损归档原始对话供 `memcard_unfold` 按需回溯。
- **零点击跨宿主无缝续命（“拔卡换脑子”）**：按 `(repo_hash, git_branch)` 精确隔离与绑定。在 **Antigravity ↔ Codex ↔ Claude Code** 间自由切换，新窗口自动继承全套上下文，**已打开的老窗口也会在下一次发消息时自动收到 `[MEMCARD CROSS-HOST DELTA]` 增量同步**。
- **完全白盒可编辑**：本机纯 Markdown + JSON + JSONL + SQLite 存储，配套零外链单文件 `/ui` 白盒面板（支持 `中 / EN` 一键切换），手工编辑本地卡片或红线立即热加载。

> **定位说明**：MemCard 的核心定位是**白盒抗失忆情景记忆引擎**（保真度与跨宿主连续性优先），而非“滚动摘要”或“单纯省 Token 工具”。物理删除废稿、工具大输出存根与 Prompt Cache 前缀稳定带来的**省 Token 收益**，仅作为可选 **BYOK Proxy 模式**（`episodic-ctx serve`）的附带能力提供。

---

## `v0.4.0` 核心新特性

### 1. Standard vs. Enhanced（增强 / Pro）模式与双轨协同
可在 `/ui` 顶栏按宿主或按 `(项目, 宿主)` 一键切换 **Standard（标准）** 与 **Enhanced（增强 / Pro）** 模式，支持优雅排空降级（`drain` / `cancel`）与后端不可用自动回退：
- **Google Antigravity（`subagent_inherit`）**：通过持久化 **Fold Lease（折叠租约）**（300 秒 TTL、全局最多 2 并发、单母会话最多 1 张、母会话结束后 60 秒认领宽限期）异步派发只归档、无写盘权限的同源子代理 `memcard_folder`（`Model="inherit"`），自动继承并动态读取当前会话模型（如 `gemini-4-neon-xhigh`），后台归档期间对会话数、共享 HEAD、待办与个人节奏零污染；待母会话单宿主安静落稳且无改口/冲突纠错时安全自动同步 Branch HEAD（绝不误改待办），面板同时提供未同步新卡白盒折叠预览与一键 **「同步到 HEAD」**，并自动清扫跨会话历史未封尾轮。
- **OpenAI Codex & Claude Code（`silent_cli_primary`）**：在 `Stop` 阶段由同宿主未修改官方 CLI 后台执行主档安全前缀封卡，配合 0-LLM 确定性预筛、R30 `[Author Intent Notes]` 意图延续块以及变更驱动的红线同步（`[MEMCARD CANON UPDATED]`）。
- **统一前缀提交内核 & R29 报错保真存根**：全部封卡路径收敛至单一同步零 `await` 事务内核（内容摘要 CAS + 安全闭合前缀检测），报错存根在预算内优先保留真实非零退出码与堆栈，同时杜绝 `read_file` 只读预览与 `0 failed` 误报。

**核对未同步记忆。** 展开 Branch HEAD 下方的卡片预览，核对即将写入的摘要。归档期间手工修改了 HEAD、旧窗口继续工作或旧卡缺少发布记录时，自动同步会暂停。面板保存时会核对 HEAD 和卡片版本。遇到冲突请刷新后复核。完整性校验失败的卡片不能一键发布。若摘要无法容纳全部未同步卡片，请核对时间轴并手工保存 HEAD。

### 2. 定向无损换舱与零点击跨宿主增量回传
- **定向无损换舱（Clean Rollover）**：会话接近压力阈值（`120k` Token，对 Antigravity `512k` 等 `>260k` 大窗口按 `50%` 即 `256k` 缩放）时，可在 `/ui` 一键签发 15 分钟有效期的定向换舱票据，打包 **Hot Working Set**（近期涉及文件、Git 脏文件、近期报错、当前目标与下一步）、Stale-HEAD 自动补齐以及**只读 `recovery_token`**，新窗口可直接 `memcard_unfold(episode_id="active", recovery_token=...)` 无损回读母窗口尾轮而不越权写账本。
- **零点击跨宿主增量回传**：在 Codex / Claude Code 推进完代码后直接切回早就开着的 Antigravity 窗口（或反向切换），下一次发消息即通过 `PreInvocation`（Antigravity）或 `UserPromptSubmit`（Codex / Claude Code）自动收到精简 `[MEMCARD CROSS-HOST DELTA]`，无需手动粘贴交接。

### 3. 轻量跨卡纠错覆盖层与红线冲突一键同步
- **只追加真相层**：永不改写历史冻结卡与无损原文。支持 `session / branch / project` 三级作用域的 `replace / invalidate / restore` 纠错记录、Hook 捕获未确认纠错词的 10 分钟短 TTL 暂存区、极性反转门禁校验，以及并发同基线冲突高亮裁决（`采纳此项 / 撤回`）。
- **5 处防旧错回流 & 一键同步红线**：在交接包、BM25 召回排序（`superseded_by` 标记）、原文展开批注、过期 HEAD 发布拦截和全局提炼 5 处全链路生效。当现行纠错与 `Pinned Canon` 冲突时，`/ui` 直接高亮冲突横幅并提供带 `expected_sha256` + `base_seq` CAS 守卫的**一键同步红线**（遇复合句或歧义安全返回 `409` 引导手工编辑，绝不暗改磁盘）。

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-corrections-en.png" alt="MemCard 跨卡纠错覆盖层与红线冲突一键同步" width="960" />
</p>

### 4. 全局记忆中心（Global Memory Hub）与项目 Profile
在 `/ui` 顶部一键切换 **项目记忆（Project）** 与 **全局空间（Global Hub）**，并为每个项目绑定独立 **Profile**（`engineering` 工程 / `creative` 创作 / `general` 通用）：
- **全局红线（`~/.memcard/global_canon.md`）**：按 `all / engineering / creative / general` 精准匹配当前项目 Profile 注入（最高 10 万字符存储 / 32K Token 注入上限；冲突时项目级 `Pinned Canon` 始终优先）。
- **全局待办与跨项目提醒（`~/.memcard/global/pending_tasks.json`）**：最多管理 1,000 条跨项目全局待办，支持勾选跨项目提醒（最多 20 条自动随上下文在场）。
- **全局 4 槽冷卡（`~/.memcard/global/cards/gc_XXX.{json,md}`）**：默认 **0 Prompt Token 开销**，通过 `memcard_recall(include_global=True)` 按需 BM25 召回，支持基于严格 **“6 个月无关项目测试”** 从项目卡提炼可迁移经验。
- **零 LLM 跨项目偏好提议器（`auto_learning.json`）**：当某条通用个人偏好在 ≥ 2 个不同项目中反复出现时生成待审批提议（绝不静默修改 `global_canon.md`），支持永久拒绝黑名单。

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-global-hub-en.png" alt="MemCard 全局记忆中心：全局红线、跨项目提醒、偏好提议与全局冷卡" width="960" />
</p>

---

## 整体架构一览

```mermaid
flowchart TB
    subgraph Hosts["三大官方编码宿主（严格同宿主隔离）"]
        AG["Google Antigravity · 原生插件 + MCP App + memcard_folder (subagent_inherit)"]
        CX["OpenAI Codex · 4 条不可变 Hooks + MCP + silent_cli_primary"]
        CC["Claude Code · Command/HTTP Hooks + MCP + silent_cli_primary"]
    end

    subgraph Daemon["本机单写者守护进程（127.0.0.1:8787 · 零 Docker）"]
        HK["Hook 与 MCP 网关（MEMCARD_INTERNAL=1 递归熔断 + 增量回传）"]
        ENG["情景记忆引擎（前缀提交内核 · 折叠租约 · 定向换舱 · 跨卡纠错 · BM25）"]
        UI["白盒 /ui 工作台（项目 + 全局中心 · Pro 模式 · 零外链 · 中英切换）"]
    end

    subgraph Ledger["本机白盒账本（~/.memcard/）"]
        GLOBAL["全局空间 · global_canon.md + global/（全局提醒 · 冷卡 · 偏好提议）"]
        CANON["pinned_canon.md · 项目永久红线（始终优先于全局红线）"]
        BRANCH["Branch HEAD、待办与纠错层 · 按 (repo_hash, git_branch) 隔离"]
        CARDS["不可变 4 槽卡片 · confirmed / constraints / rejected / open_questions"]
        RAW["100% 无损原文归档 · ep_NNN_raw.jsonl -> memcard_unfold"]
        DB["SQLite WAL 索引（index.db · 租约 · 换舱票据 · 纠错记录）"]
    end

    AG <-->|"官方 Hooks 与 MCP"| HK
    CX <-->|"官方 Hooks 与 MCP"| HK
    CC <-->|"官方 Hooks 与 MCP"| HK
    HK <--> ENG
    UI <-->|"同源 CSRF 令牌"| ENG
    ENG <--> GLOBAL
    ENG <--> CANON
    ENG <--> BRANCH
    ENG <--> CARDS
    ENG <--> RAW
    ENG <--> DB
```

---

## 模式对照：免 Key 伴生模式（Standard / Enhanced）vs. BYOK / Ollama

| 维度 | **免 Key 伴生 · Standard（默认）** | **免 Key 伴生 · Enhanced（Pro 模式）** | **BYOK / Ollama 模式（可选进阶）** |
|---|---|---|---|
| **核心定位** | 红线守护、防废案复活、PreCompact 抢救、定向换舱、零点击增量回传、跨卡纠错、全局记忆中心 | 在 Standard 基础上开启**后台异步封卡**（`memcard_folder` / `silent_cli_primary`）、R30 意图延续与变更驱动红线同步 | 具备全部抗失忆能力，**并支持**自定义外部 API / 本机 Ollama 后台封包或 `/v1/*` 全接管透明代理 |
| **是否需要额外 API Key** | **不需要**（复用原生 `memcard_commit_card` 或同宿主未修改 CLI） | **不需要**（Antigravity 通过 `memcard_folder` 继承当前会话模型；Codex/Claude 复用同宿主官方 CLI） | 远端 BYOK 需填 `PRIMARY_API_KEY` / `GATEKEEPER_API_KEY`；本机 Ollama（`127.0.0.1:11434/v1`）免 Key |
| **接入方式** | 一键安装官方 Hook + MCP（`memcard install`） | 在 `/ui` 顶栏切换 **Pro**（按宿主或按项目）或在 `~/.memcard/config.yaml` 配置 `modes:` | 伴生模式配置 `backend.provider: byok_http \| ollama`，或启动透明代理 `episodic-ctx serve` |
| **宿主流量与合规边界** | 绝不劫持宿主 OAuth 凭据，绝不篡改宿主原始 `messages[]` | 严格同宿主官方子代理 / 未修改 CLI，零凭据中继 | 代理模式仅处理用户显式指向 `127.0.0.1:8787` 的 `/v1/chat/completions`、`/v1/responses`、`/v1/messages` |
| **省 Token 效果** | 非核心目标（后台开销极低或为 0，在 `/ui` 全透明） | 让长对话在换舱与交接前保持高纯度上下文，额度按宿主透明计量 | **代理模式附带收益**：物理清废稿、工具大输出存根、Prompt Cache 前缀断点 |

---

## 30 秒快速上手

环境要求：**Python 3.11+**，无需 Docker，无需外部向量数据库。

```bash
# 1. 安装（或升级）
pip install -U memcard-ctx
# 或从源码目录安装：
# pip install -e .

# 2. （可选，零风险）纯离线扫描一份本地旧日志，2 秒看清上下文蒸发情况（0 API 调用）
memcard audit path/to/transcript.jsonl

# 3. 自动为本机已安装的宿主挂载官方 Hook 与 MCP（支持 Antigravity / Codex / Claude Code）
memcard install
# 也可单独指定宿主：
# memcard install --target antigravity --lang bilingual
# memcard install --target codex
# memcard install --target claude

# 4. 运行一键自检排障（可选 --fix 自动修复安全项）
memcard doctor
# memcard doctor --fix --dry-run

# 5. 打开本地白盒面板
memcard ui
```

> **从 `v0.3.x` 升级到 `v0.4.0` 提示**：请依次执行 `pip install -U memcard-ctx && memcard install && memcard daemon restart`，随后在 Antigravity 中重载 MemCard 插件（或在 Codex / Claude Code 中新开会话），以刷新宿主托管的 MCP 工具 Schema 及 Codex 新增的第 4 条 `UserPromptSubmit` Hook。

---

## 三大宿主安装与能力边界

| 能力维度 | **Google Antigravity** | **OpenAI Codex** | **Claude Code** |
|---|---|---|---|
| **一键安装** | `memcard install --target antigravity [--lang bilingual\|zh\|en]` | `memcard install --target codex` | `memcard install --target claude` |
| **官方扩展落点** | 原生插件目录（`~/.gemini/config/plugins/memcard/` 或 `<项目>/.agents/plugins/memcard/`）：`plugin.json`、`hooks.json`、`mcp_config.json`、`rules/AGENTS.md`、`skills/memcard/SKILL.md` | `~/.codex/hooks.json`（**4 条**固定不可变 `CODEX_HOOK_COMMANDS`）+ `~/.codex/config.toml`（开启 `[features] hooks = true` 与 `[mcp_servers.memcard]`） | `~/.claude/settings.json`（默认命令 Hook，可选 `--claude-http-hook`）+ `~/.claude.json`（`mcpServers.memcard`） |
| **压缩前与异步抢救** | `Stop` 增量采集 + 标准模式 `[MEMCARD FOLD REQUIRED]` 或增强模式持久租约异步 `memcard_folder` | 原生 `PreCompact` 限时同步抢救 + 增强模式 `Stop` 安全前缀主档封卡 | 原生 `PreCompact` 限时同步抢救 + 增强模式 `Stop` 安全前缀主档封卡 |
| **压缩后 / 零点击增量回传** | `SessionStart` + `PreInvocation`（换舱认领、`[MEMCARD CROSS-HOST DELTA]`、`[MEMCARD CANON UPDATED]`） | `SessionStart`（`startup`/`resume`/`compact`/`fork`）+ `UserPromptSubmit`（`[MEMCARD CROSS-HOST DELTA]`） | `SessionStart`（`startup`/`resume`/`compact`）+ `UserPromptSubmit`（`[MEMCARD CROSS-HOST DELTA]`） |
| **免 Key 封卡驱动** | 标准模式原生 `memcard_commit_card`；增强模式 `subagent_inherit`（`memcard_folder` 实时继承当前对话模型，**无需安装 `agy` CLI**） | 未修改官方 `codex exec`（`silent_cli_primary`，自动跟随 `~/.codex/config.toml`、兼容 Windows 11 MSIX 发现）或 `memcard_commit_card` | 未修改官方 `claude -p`（`silent_cli_primary`，`haiku`/`sonnet` + `--json-schema`）或 `memcard_commit_card` |
| **白盒面板 UI** | 本地 `/ui` **+ 原生右侧边栏 MCP App（`ui://memcard/panel.html`）** | 本地 `/ui`（`memcard ui`）+ 可选 `--app` | 本地 `/ui`（`memcard ui`）+ 可选 `--app` |
| **首次启用 / 升级提示** | 如已打开 Antigravity 重载插件即可；绝不触碰 `~/.gemini/config/config.json` | 首次安装或升级后在 Codex 内执行一次 `/hooks`（或 Settings → Hooks）确认信任 **4** 条固定命令 | 安装完即生效 |

### 官方合规与隐私硬红线

- **只用官方未修改扩展点**：Plugins、Hooks、Rules、Skills、MCP / SEP-1865 MCP App 与未修改官方 CLI。
- **零凭据窃取/中继**：绝不读取或转发任何宿主 OAuth / CSRF Token、`auth.json`、`state.vscdb`；全部子进程剥离宿主内部凭据环境变量，并注入 `MEMCARD_INTERNAL=1` 防递归死循环熔断。
- **严格同宿主隔离**：绝不跨宿主借用别家订阅 CLI（例如 Codex 会话绝不会后台调用 `claude -p` 或 `agy -p`）。
- **绝不静默扫盘**：启动、安装、打开面板时绝不自动扫描用户历史聊天目录。
- **零静默外网发包**：免 Key 模式或 `byok_http` 未配 API Key 时，严禁向远端大模型域名发包。

---

## `/ui` 白盒面板与「从历史学习」冷启动

执行 `memcard ui` 打开 `http://127.0.0.1:8787/ui`（在 Antigravity 内调用 `memcard_panel` 可在右侧边栏打开同一套单文件界面）：

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-overview-en.png" alt="MemCard v0.4.0 白盒记忆面板总览" width="960" />
</p>

| 全账本即时检索（纯 DOM `<mark>` 高亮） | 100% 无损原文展开与增强模式遥测 |
|---|---|
| ![全账本即时检索](https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-search-en.png) | ![无损原文展开与增强模式遥测](https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-unfold-en.png) |

- **项目工作台 + 全局空间双视图**：支持工程 / 创作 / 通用 Profile 切换、项目槽位安全删除、多宿主前台会话独立视图，以及一键切换跨项目 **全局空间（Global Hub）**。
- **红线、跨卡纠错、定向换舱与待办**：红线冲突一键同步、只追加跨卡纠错与短 TTL 暂存管理、定向无损换舱签票，以及最多 300 条 Branch HEAD 待办（支持 **20 步 `Ctrl+Z` 工作区级撤销** 与已完成待办恢复）。
- **4 槽冻结卡时间轴**：按宿主（`Antigravity` / `Codex` / `Claude Code`）清晰标注，支持展开/收起 100% 无损原文归档、在线修改热加载（自动标 `user_verified: true`）、一键升格红线或提炼至全局冷卡。
- **全账本秒搜（Universal Ledger Search）**：实时检索红线、HEAD、未完成/已完成待办、卡片 6 字段与未折叠活跃对话，纯 DOM `<mark>` 高亮并一键滚动定位。
- **双语切换、安全重启与零外链离线运行**：右上角一键切换 `中文 / EN`，卡片内容语言默认跟随当前对话主语言（`auto / zh / en`），内置真实 PID 校验的一键重启服务与 MCP 漂移提醒，无任何外部 CDN 依赖。
- **「从历史学习」（`memcard bootstrap`）半路安装冷启动**：
  - 项目做到一半才装 MemCard、账本空白且个人节奏样本 `n = 0`？
  - 点击节奏面板标题栏的 **「从历史学习 / Import History」**（或终端运行 `memcard bootstrap --cwd .` 只读预览、加 `--apply` 生效）。
  - **严格显式授权、仅匹配当前项目精确 `cwd`**：零 LLM 离线拟合你的个人折叠节奏基线（`weight = 0.6` 幂等写入，不重复灌权），可选导入最近 1 段未导入会话的末 20 轮上下文（0 费用），后台历史封卡默认关闭、按需勾选。

---

## 一键自检排障与安全自愈（`memcard doctor` + `/ui` 诊断抽屉）

遇到虚拟环境变动、代码升级忘重启 Daemon、Claude HTTP Hook 端口漂移或配置语法写错时，直接运行自检：

```bash
# 人话分级体检报告（后台服务、命令行、三端宿主、配置与算力、递归熔断、SQLite 账本）
memcard doctor --lang zh

# 先预演可自动修复动作（严格 0 磁盘写入、0 进程操作）
memcard doctor --fix --dry-run

# 一键安全自愈（清理僵尸 daemon.json、启停/漂移重启 Daemon、修复已安装宿主的失效路径或过期端口）
memcard doctor --fix

# 导出 100% 脱敏排障包（自动打码用户名、路径、Token、API Key，不含任何对话/卡片正文，可直接贴 GitHub Issue）
memcard doctor --bundle -o memcard-diagnostics.json

# 机器可读输出
memcard doctor --json         # 严格锁定 6 键兼容契约
memcard doctor --report-json  # 完整结构化诊断报告
```

在 `/ui` 面板顶栏点击 **「自检排障 / Diagnostics」** 同样可按需刷新体检、执行 HTTP 安全修复、一键重启后台服务、查看需终端执行的命令或一键复制脱敏排障包。

<p align="center">
  <img src="https://raw.githubusercontent.com/Rainnnnnnnnny/memcard/main/docs/assets/ui-diagnostics-en.png" alt="MemCard 一键自检排障抽屉" width="960" />
</p>

**自动修复安全边界**：**绝不**替用户新装未安装过的宿主，**绝不**改动 `CODEX_HOOK_COMMANDS`，**绝不**修改任何记忆卡/原文归档/红线/待办/纠错数据，也**绝不**在 HTTP 响应中途杀死自身 Daemon。

---

## 可选 BYOK / Ollama 透明代理模式

如果你的客户端支持自定义 OpenAI / Anthropic `base_url`（如 Cherry Studio、Cursor、Open WebUI、LobeChat 或自有 SDK），希望获得物理清理废稿 + 工具大输出存根 + Prompt Cache 前缀断点省流：

```bash
cp config.example.yaml config.yaml
cp .env.example .env
# 在 .env 中填入 PRIMARY_API_KEY 与 GATEKEEPER_API_KEY（本机 Ollama 填任意非空占位如 ollama）

episodic-ctx serve --config config.yaml
```

将客户端 Base URL 指向 `http://127.0.0.1:8787/v1`（支持 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`）。对话内支持 `/cards`、`/fold [主题]`、`/unfold ep_001 [追问]`、`/refold ep_001 [提示]`、`/pin show|add|remove`、`/snapshot`、`/status`。

---

## 本地白盒目录结构

默认所有记忆落在 `~/.memcard/` 下，零污染你的 Git 仓库（如需团队共享红线与卡片，可在项目内执行 `memcard init --local`）：

```text
~/.memcard/
├── config.yaml                          # 可选伴生与 modes/handoff 覆盖配置
├── global_canon.md                      # 跨项目全局红线（all/engineering/creative/general）
├── index.db                             # 轻量 SQLite 索引（WAL 模式：租约、换舱票据、纠错记录）
├── daemon.json / local.token            # 本地服务发现与 CSRF 令牌
├── global/
│   ├── pending_tasks.json               # 跨项目全局待办与提醒（最多 1,000 条）
│   ├── auto_learning.json               # 零 LLM 跨项目偏好提议与拒绝黑名单
│   └── cards/
│       └── gc_001.{json,md}             # 全局 4 槽冷卡（默认 0 Prompt 占用）
└── projects/
    └── <repo_slug>_<hash8>/
        ├── pinned_canon.md              # 项目级永久红线（跨分支，始终优先于全局红线）
        ├── branches/
        │   └── <branch>_<hash6>/
        │       ├── state_snapshot.md    # 分支当前态 HEAD 与待办
        │       ├── pending_tasks.json
        │       └── handoff_meta.json    # 跨宿主交接元数据
        └── sessions/
            └── <session_id>/
                ├── cards/
                │   ├── ep_001.json      # 权威 4 槽冻结卡（手工编辑后自动热加载）
                │   ├── ep_001.md        # 易读 Markdown 视图
                │   └── history/         # /refold 时保留的历史版本
                └── archive/
                    ├── ep_001_raw.jsonl # 100% 无损原始对话归档
                    └── blobs/           # 外部化存储的大段工具输出
```

---

## 常用 CLI 速查

| 命令 | 作用 |
|---|---|
| `memcard install [--target auto\|antigravity\|codex\|claude] [--uninstall]` | 幂等安装或干净卸载三端官方 Hook 与 MCP |
| `memcard doctor [--fix] [--dry-run] [--bundle -o 文件] [--json] [--report-json]` | 一键自检排障、安全自愈或导出脱敏排障包 |
| `memcard ui [--no-open]` | 拉起本地 Daemon 并打开 `http://127.0.0.1:8787/ui` 白盒面板 |
| `memcard audit <transcript.jsonl\|.md> [--format rich\|json\|html]` | 零 API 离线失忆与双悬崖日志体检 |
| `memcard bootstrap [--apply] [--fold] [--cwd 路径]` | 显式授权的项目历史发现与零 LLM 节奏基线冷启动 |
| `memcard status` / `cards` / `pin` / `tasks` / `fold` / `unfold` / `refold` | 终端查看与管理项目状态、卡片、红线与待办 |
| `memcard daemon start\|stop\|restart\|status` | 管理本地单写者后台服务 |
| `memcard rhythm show\|lock\|unlock\|reset` | 查看、锁定或重置个人折叠节奏基线 `(T_hat, K_hat)` |

---

## 本地测试与可复现基准

全部单元测试均使用纯本地合成数据与 Mock，**不发起任何外网 API 请求，不触碰本机真实配置**：

```bash
pip install -e ".[dev]"
pytest -q
```

仓库附带两套零隐私可复现基准：
- `benchmarks/p2_offline.py`：纯合成数据离线延迟基准（冷卡 BM25 召回、SQLite 读取、45 卡账本加载与后台折叠并发前台响应耗时）。
- `benchmarks/codex_ab_kit/`：零过拟合独立 `taskpulse` 对照盲测套件，用于公平对比原生 Codex 与 Codex + MemCard 在 `/compact` 前后的抗失忆表现。

---

## 持续维护与反馈交流

MemCard 正在持续迭代更新中，会长期跟进 Google Antigravity、OpenAI Codex 与 Claude Code 的新特性与体验打磨。

- **问题反馈 / 功能建议**：欢迎通过结构化模板直接提 [GitHub Issue](https://github.com/Rainnnnnnnnny/memcard/issues)（提交 Bug 时推荐先运行 `memcard doctor --bundle -o report.json`，一键附上 100% 脱敏排障包）。
- **日常问答 / 交流想法**：欢迎在 [GitHub Discussions](https://github.com/Rainnnnnnnnny/memcard/discussions) 提问、讨论用法或提出后续版本建议。
- **参与共建**：欢迎阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 了解开发环境配置、6 项锁定兼容性门禁与 PR 检查清单。
- **安全漏洞披露**：请勿公开披露未修复漏洞，通过 GitHub Security Advisories 私密上报，详见 [SECURITY.md](SECURITY.md)。

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
