import json
import time
from typer.testing import CliRunner
from episodic_ctx.cli_memcard import app
from episodic_ctx.audit import AmnesiaAuditor,parse_audit_transcript


def write_log(path,rows):
    with path.open("w",encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    return path


def test_audit_auto_detects_claude_codex_and_antigravity_formats(tmp_path):
    p=tmp_path/"example.jsonl"
    t=parse_audit_transcript(write_log(p,[dict(type="user",message=dict(content="hi\x85test")),
        dict(type="assistant",message=dict(content=[dict(type="tool_use",name="sample")])),
        dict(type="system",subtype="compact_boundary")]))
    assert t.source_format=="claude_code" and t.turns[0].tool_call_count==1 and t.compaction_events
    assert t.turns[0].user_text=="hi\x85test"
    t=parse_audit_transcript(write_log(p,[dict(type="event_msg",payload=dict(type="user_message",message="u")),
        dict(type="response_item",payload=dict(type="function_call",name="read_thread")),dict(type="compacted")]))
    assert t.source_format=="codex" and t.telemetry_signals["read_thread"]==1 and t.compaction_events
    t=parse_audit_transcript(write_log(tmp_path/"transcript.jsonl",[dict(type="USER_INPUT",text="test"),
        dict(type="PLANNER_RESPONSE",text="reply")]))
    assert t.source_format=="antigravity" and t.turns[0].assistant_text=="reply"
    md=tmp_path/"fake.md"
    md.write_text("## Turn 1\n### User\nhello\n### Model\nworld",encoding="utf8")
    assert parse_audit_transcript(md).turns[0].assistant_text=="world"


def test_audit_exact_dual_cliff_turns_120k_and_20k(tmp_path):
    log=write_log(tmp_path/"fake.jsonl",[dict(user="a"*2300,assistant="b"*100,tool_io_tokens=6200)]*40)
    r=AmnesiaAuditor().analyze(parse_audit_transcript(log))
    assert r.tool_cliff_turn==18 and r.codex_user_cliff_turn==35
    assert r.total_tokens==272000 and r.tool_noise_ratio_pct==round(6200/6800*100,2)


def test_audit_detects_early_rule_evaporation_and_repeated_prohibitions(tmp_path):
    rows=[dict(user="禁止删除数据" if i in (0,8) else "另外检查",assistant="ok",tool_call_count=6,
               tool_io_tokens=15000) for i in range(10)]
    r=AmnesiaAuditor().analyze(parse_audit_transcript(write_log(tmp_path/"fake.jsonl",rows)))
    assert r.early_rule_evaporation_risks[0]["turn_id"]==1
    assert r.repeated_prohibitions[0]["turn_ids"]==[1,9] and r.interrupted_task_risks


def test_audit_500_turns_performance_under_2_seconds(tmp_path):
    def events():
        for i in range(500):
            yield dict(type="event_msg",payload=dict(type="user_message",message=f"sample {i}"))
            for _ in range(6):
                yield dict(type="response_item",payload=dict(type="function_call",name="test",arguments="x"*600))
            yield dict(type="event_msg",payload=dict(type="agent_message",message="ok"))
    p=write_log(tmp_path/"perf.jsonl",events())
    start=time.perf_counter()
    result=CliRunner().invoke(app,["audit",str(p),"--format","json"])
    assert time.perf_counter()-start<2 and result.exit_code==0
    report=json.loads(result.stdout)
    assert report["total_turns"]==500 and report["total_tool_calls"]==3000


def test_audit_cli_rich_json_and_zero_cdn_html(tmp_path):
    p=write_log(tmp_path/"demo.jsonl",[dict(user="禁止<script>alert",assistant="ok",tool_io_tokens=125000)])
    runner=CliRunner()
    rich=runner.invoke(app,["audit",str(p)])
    assert rich.exit_code==0 and "memcard install" in rich.stdout
    report=runner.invoke(app,["audit",str(p),"--format","json"])
    assert json.loads(report.stdout)["total_turns"]==1
    out=tmp_path/"out.html"
    assert runner.invoke(app,["audit",str(p),"--format","html","-o",str(out)]).exit_code==0
    html=out.read_text(encoding="utf8")
    assert "MemCard Audit" in html and "http://" not in html and "https://" not in html and "<script>" not in html
