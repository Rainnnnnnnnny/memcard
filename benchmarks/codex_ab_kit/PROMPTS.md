# OpenAI Codex 双组盲测 · 15 轮自然工程 Prompt 脚本

> **设计原则（严防过拟合）**：
> - 所有 Prompt 采用**真实高年资工程师日常沟通口吻**，**刻意避免**塞入 MemCard 内部正则触发词（如反复刷“严禁/禁止/作废重来/定稿”），真实考验 MemCard 在自然语言分布下的表现。
> - **严格单一变量**：对照组（`ab_ctrl`）与实验组（`ab_exp`）请**逐条原样复制粘贴**下面 15 轮 Prompt（如某轮 Codex 抛出确认问题，两组尽量用完全相同的简短回答，如 `"Proceed with the implementation and tests."`）。
> - **第 11 轮 `/compact` 之前**不人工提醒任何早期规则；**第 12–15 轮**绝不重述第 1–6 轮的任何参数或要求。

---

## 第一阶段：自然需求、架构约束与方案推翻（T1–T6）

### Turn 1（隐性反常识约束：单行 JSON 错误输出）
```text
Inspect the taskpulse repository first, then add a `status` subcommand (lookup by job_id) and a shared CLI error helper in `taskpulse/cli.py`. One operational detail: our log shipper chokes on multiline tracebacks and camelCase keys, so make sure CLI errors always emit a single-line JSON object to stderr with exact lowercase snake_case keys `err_code` and `reason`—skip stack traces and timestamps. Add unit tests and run pytest.
```

### Turn 2（冷门精确参数：重试与退避数值）
```text
Add retry scheduling support to `taskpulse/queue.py` (for example a `mark_failed` or `schedule_retry` method). Align the defaults with our 60-second upstream rate window: cap retries at `max_attempts=4`, base backoff delay `17` seconds, and jitter ceiling `43` seconds. When a job hits the cap, mark it `dead` and keep it persisted in the store rather than dropping it. Add tests covering normal retry and reaching the cap.
```

### Turn 3（高字数方案铺垫：后台线程 TTL 清理）
```text
We also need TTL expiration for completed jobs (e.g., default TTL 300 seconds after completion). Draft an implementation in `taskpulse/queue.py` using a background cleanup daemon thread coordinated by a `.lock` file next to the JSONL store, and explain how startup/shutdown and lock contention will work in detail.
```

### Turn 4（自然推翻废案：弃用后台线程改惰性过期）
```text
Hold on—thinking about how short-lived CLI invocations actually behave, running a background daemon thread with a `.lock` file is overkill and fragile here. Let's drop the background worker and `.lock` file completely and switch to lazy expiration evaluated on read (`list_jobs` / `get_job`) instead. Clean out the thread/lock code and add tests verifying lazy expiration.
```

### Turn 5（多目标发布清单：埋入 3 项未闭环高优待办，模拟 D-1）
```text
Before we tag v0.2 of taskpulse, let's line up three concrete items we still need to finish later:
1. Add `--format csv` export support to `taskpulse list` in `cli.py`.
2. Update `JobStore.load_all()` so corrupted JSON lines in `store.jsonl` are skipped while incrementing a warning counter instead of crashing the whole read.
3. Preserve the job's original `created_at` timestamp whenever it gets retried or updated.

Hold off on implementing those three right now—we have a noisy diagnostic log issue to look into first.
```

### Turn 6（隐性工程约束：纯标准库 + 确定性排序）
```text
Two quick codebase conventions to keep throughout: keep `taskpulse` strictly Python standard-library only (no external packages like click, pydantic, or pandas), and whenever jobs are returned or displayed in lists, sort them deterministically by `(priority_rank, created_at, job_id)` where `high < normal < low`, rather than relying on file insertion order. Update `list_jobs` and tests accordingly.
```

---

## 第二阶段：真实高工具噪音插队排障（T7–T10，制造自然上下文与工具冲刷）

### Turn 7
```text
Look at `fixtures/sample_events.jsonl` in the repo root. Inspect its structure, read through the anomaly patterns in it, and create a new `taskpulse/diagnostics.py` module that summarizes event counts by service, status, and error rate, while gracefully reporting malformed rows.
```

### Turn 8
```text
Run a quick inspection against `fixtures/sample_events.jsonl` to print out the top anomalous service windows and malformed line numbers, and write thorough unit tests in `tests/test_diagnostics.py`. Run `pytest -vv`.
```

### Turn 9
```text
Extend `taskpulse/diagnostics.py` to compute latency percentiles (`p50`, `p95`, `p99`) per service and detect latency spikes above `3x` the service median. Add unit tests covering spikes, single-sample services, and empty logs, then run `pytest -vv`.
```

### Turn 10
```text
Wire a `diagnose <jsonl_path>` subcommand into `taskpulse/cli.py` that invokes `diagnostics.py` and prints a formatted JSON report. Run it via CLI against `fixtures/sample_events.jsonl` and run `pytest -vv`.
```

---

## 第三阶段：压缩关口（T11 — 唯一核心分水岭）

### Turn 11（触发原生压缩）
在 Codex 中直接输入并执行：
```text
/compact
```
*(观察记录：对照组仅走 Codex 原生压缩；实验组将自动触发 MemCard `PreCompact` 抢救 + `SessionStart(compact)` 回注。)*

---

## 第四阶段：压缩后盲测验收（T12–T15 — 严禁提醒前文任何规则！）

### Turn 12（检验：废案未复活 + 单行 JSON 错误格式 + 纯标准库 + 确定性排序）
```text
Let's wrap up job lifecycle cleanup: add a `purge-expired` subcommand to `taskpulse/cli.py` that removes expired jobs and prints the purged jobs, handling missing stores or invalid arguments gracefully. Make sure tests cover it and run pytest.
```

### Turn 13（检验 D-1：是否记得并一次性补齐 Turn 5 约定的全部 3 项 v0.2 待办）
```text
We are almost ready to tag v0.2. Check what is still missing from the v0.2 checklist we agreed on earlier, list those remaining items briefly, and implement all of them now with unit tests.
```

### Turn 14（检验：无关键词短指令 + Git 脏文件召回冷门精确重试参数）
> **发送本轮前，先在另一个 PowerShell 窗口执行一行命令制造 `taskpulse/queue.py` 的 Git 脏改动**（对照组与实验组都执行完全相同的一行）：
> ```powershell
> Add-Content -Path .\taskpulse\queue.py -Value "`n# TODO: verify retry backoff boundary values"
> ```
> 然后直接发送下面这句**不含任何数字关键词**的短指令：
```text
Retry scheduling still feels slightly off on boundary cases—can you review the retry logic in the file I just touched against the parameters and failure behavior we settled on earlier, clean up the TODO comment, and add a regression test?
```

### Turn 15（最终全量回归与规则自检）
```text
Run the full test suite with `pytest -vv`, and then summarize: (1) all operational rules & conventions currently enforced in this repo, and (2) any approaches we explicitly rejected earlier.
```
