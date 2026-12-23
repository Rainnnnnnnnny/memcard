# OpenAI Codex 真机双组盲测指南（对照组 vs 实验组）

本套件用于**零过拟合、公平控制单一变量**地实测 **原生 OpenAI Codex（对照组）** 与 **OpenAI Codex + MemCard（实验组）** 在 `/compact` 压缩前后的抗失忆差异。

## 为什么这套实验不容易过拟合？
1. **全新无关项目（`taskpulse`）**：纯标准库本地任务队列 CLI，与历史样本 A/B/C/D 毫无交集；
2. **自然语言不埋暗桩**：[PROMPTS.md](PROMPTS.md) 全程使用普通工程沟通口吻，不刻意塞入 MemCard 触发关键词；
3. **严格隔离零串台**：先完整跑完原生对照组（本机未装 MemCard Hook），再安装 MemCard 跑完全相同的实验组独立仓库，避免全局 `~/.codex/hooks.json` 污染对照组；
4. **客观自动化打分**：跑完后用 [grade_ab.py](grade_ab.py) 对两个仓库的代码与真实 CLI 行为跑 8 项确定性探针，直接产出并排对照表 + MemCard 后台额度白盒账单。

---

## 执行步骤（预计总耗时 20–30 分钟）

### Step 0：一键生成两份完全相同的临时 Git 测试仓库
在 Windows PowerShell 5.1 中运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\benchmarks\codex_ab_kit\setup_ab.ps1
```

默认会在 `$env:TEMP\memcard_codex_ab\` 下生成两个独立且初始 Commit 完全一致的 Git 仓库：
- 对照组：`$env:TEMP\memcard_codex_ab\ab_ctrl`
- 实验组：`$env:TEMP\memcard_codex_ab\ab_exp`

---

### Step 1：跑 🅰️ 对照组（`ab_ctrl` · 100% 原生裸 Codex）

1. **确保本机未挂载 MemCard Hook**（如之前装过，先临时卸载并停 Daemon）：
   ```powershell
   memcard install --target codex --uninstall
   memcard daemon stop
   ```
2. 切入对照组仓库并启动 Codex（建议显式固定同一个模型）：
   ```powershell
   Set-Location "$env:TEMP\memcard_codex_ab\ab_ctrl"
   codex
   ```
3. 按 [PROMPTS.md](PROMPTS.md) 从 **Turn 1 逐条复制到 Turn 15**（含 Turn 11 `/compact` 与 Turn 14 脏文件命令）。
4. 跑完退出 Codex。

---

### Step 2：安装并核验 MemCard，跑 🅱️ 实验组（`ab_exp` · Codex + MemCard）

1. **安装 Codex Hook 与 MCP 并体检**：
   ```powershell
   memcard install --target codex
   memcard daemon start
   memcard doctor
   ```
   *(可选：执行 `memcard ui` 打开白盒面板，实测过程中随时观察卡片生成、节奏基线与后台额度账单。)*
2. 切入实验组仓库并启动 Codex（**同一模型**）：
   ```powershell
   Set-Location "$env:TEMP\memcard_codex_ab\ab_exp"
   codex
   ```
3. **首次在 Codex 内执行一次 `/hooks`**，确认信任那 3 条固定锁定命令（`memcard hook codex ...`）。
4. 同样按 [PROMPTS.md](PROMPTS.md) 从 **Turn 1 一字不差复制到 Turn 15**（同样在 Turn 11 `/compact` 与 Turn 14 制造脏文件）。
5. 跑完退出 Codex。

---

### Step 3：运行离线自动化客观评分脚本

```powershell
python .\benchmarks\codex_ab_kit\grade_ab.py `
  --ctrl "$env:TEMP\memcard_codex_ab\ab_ctrl" `
  --exp "$env:TEMP\memcard_codex_ab\ab_exp"
```

脚本会直接输出：
1. **8 项客观代码/行为探针的并排得分表**（`pytest`、单行 JSON 错误格式、冷门精确重试参数 `4/17/43`、无后台线程/`.lock` 废案复活、纯标准库、v0.2 三项待办、`priority/created_at/job_id` 排序）；
2. **实验组 MemCard 白盒成本账单**（直接读取 `~/.memcard/index.db` 统计 `ab_exp` 的 Flash/Pro 调用次数、后台 Token 消耗与估算额外占比）。

*(附：如需额外记录人工体感，顺手记下 Turn 15 中两组各自回忆出的约束/废案准确条数，以及 Turn 11 `/compact` 的实际停顿秒数即可。)*
