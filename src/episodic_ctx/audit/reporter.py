"""Rich terminal, JSON, and zero-CDN single-file HTML reporters for `memcard audit`."""

from __future__ import annotations

import json
from dataclasses import asdict

from episodic_ctx.audit.analyzer import AmnesiaAuditReport


def render_audit_json(report: AmnesiaAuditReport) -> str:
    return json.dumps(asdict(report), indent=2, ensure_ascii=False)


def rows(r):
    yield "来源",f"{r.source_format} · {r.total_turns} 轮"
    yield "上下文",f"{r.total_tokens:,} Token · 正文 {r.prose_tokens:,} · 工具 {r.tool_io_tokens:,}"
    yield "工具噪音",f"{r.tool_noise_ratio_pct}% · {r.total_tool_calls} 次调用"
    yield "上下文压力 120k",f"T{r.tool_cliff_turn}" if r.tool_cliff_turn else "未达到"
    yield "用户正文 20k",f"T{r.codex_user_cliff_turn}" if r.codex_user_cliff_turn else "未达到"
    yield "超出 20k 的正文比例",f"{r.user_instructions_past_20k_pct}%"
    yield "压缩",f"记录 {r.detected_compactions} 次 · 估算 {r.estimated_compaction_cycles} 次"
    for title,items in [("早期规则风险",r.early_rule_evaporation_risks),
                        ("D-2 重复禁令",r.repeated_prohibitions),("D-1 待办中断",r.interrupted_task_risks)]:
        yield title+" · "+str(len(items)),"\n".join(
            (" / ".join(f"T{x}" for x in item["turn_ids"][:8])+" "+item["rule"]
             if "rule" in item else f'T{item["turn_id"]} '+item["excerpt"]) for item in items[:5]) or "未发现"
    yield "保护预估",f"{r.projected_memcard_cards} 张卡 · 活跃区减少约 {r.projected_active_reduction_pct}%"
    yield "估算假设","工程任务每 10 轮或 8k 正文封包，每卡约 300 Token。eco 额外额度约 2.5%–5%。"
    yield "下一步","memcard install"


def render_audit_rich(report: AmnesiaAuditReport) -> None:
    """Render concise Rich scorecard + cliff timeline + top amnesia risks to terminal.

    Rich Panel/Table output ending with `memcard install` next-step CTA.
    """
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    table = Table.grid(padding=(0,2))
    table.add_column(style="cyan")
    table.add_column()
    for label,value in rows(report):
        table.add_row(label,Text(value))
    color = {"LOW":"green","MEDIUM":"yellow","HIGH":"red"}[report.risk_level]
    Console().print(Panel(table,title=f"MemCard Audit · {report.risk_level}",border_style=color))


def render_audit_html(report: AmnesiaAuditReport) -> str:
    """Render a self-contained zero-CDN shareable HTML diagnostic report card.

    offline HTML template with zero external script/style/font URLs.
    """
    from html import escape
    cells = "".join(f"<dt>{escape(label)}</dt><dd>{escape(value)}</dd>" for label,value in rows(report))
    return """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MemCard Audit</title>
<style>body{background:#eef3f7;color:#172e46;font:16px/1.6 system-ui;margin:5vw auto;padding:1rem;max-width:860px}
h1{border-bottom:4px solid #147a78}dl{display:grid;grid-template-columns:35% 1fr;background:white;border-radius:12px}
dt,dd{margin:0;padding:12px;border-bottom:1px solid #dce5ee;overflow-wrap:anywhere;white-space:pre-wrap}
dt{color:#086a68;font-weight:600}dd:last-child{font-family:monospace}</style>
<h1>MemCard Audit · """+escape(report.risk_level)+"</h1><dl>"+cells+"</dl></html>"
