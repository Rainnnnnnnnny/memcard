"""Offline Slice A regression matrix (R31-R40) for V04_ENHANCED_POLISH_SPEC.md."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import time
import urllib.request
from unittest.mock import Mock

import pytest

from episodic_ctx import hook_entry
from episodic_ctx.config import BackendConfig, build_memcard_default_config
from episodic_ctx.consolidator.prompts import CONSOLIDATOR_SYSTEM_PROMPT, extract_decision_signals
from episodic_ctx.daemon.lifecycle import compute_code_build_id
from episodic_ctx.harnesses.antigravity import AntigravityAdapter
from episodic_ctx.harnesses.base import IncrementalParseResult, strip_memcard_context
from episodic_ctx.harnesses.claude_code import ClaudeCodeAdapter
from episodic_ctx.llm.backends import BackendJSONResult, ClaudeCliBackend, CodexCliBackend
from episodic_ctx.llm.backends.base import BackendProbeResult, clear_cli_flag_cache
from episodic_ctx.models import GateDecision, Turn
from episodic_ctx.modes import active_folds, resolve_mode
from episodic_ctx.storage import fold_lease, rollover
from test_v04_m2_rollover import Case, env, isolated
from test_v04_m3_fold_lease_and_error_stub import COMMIT, UNFOLD, seed, status
from test_v04_m4_pro_mode_and_canon_sync import AG, URL, pre, pressured, switch


# ---------------------------------------------------------------------------
# R31: P0-1 Standard vs Enhanced tier layering + 3B Smart Pre-Gate, Auto R30
#      decision signals, adaptive medium effort, Claude host_model alignment,
#      and Codex lightweight 35s timeout / independent fast model fallback.
# ---------------------------------------------------------------------------

async def test_r31_standard_vs_enhanced_layering_smart_pre_gate_and_3b_enhancements(env, isolated, monkeypatch, tmp_path):
    x = Case(env)
    monkeypatch.setattr(
        "episodic_ctx.harnesses.codex.CodexAdapter.parse_incremental_turns",
        ClaudeCodeAdapter.parse_incremental_turns,
    )
    recorded: list[dict] = []

    async def capture(messages, *, tier, json_schema=None, effort_override=None, model_override=None, **kwargs):
        props = (json_schema or {}).get("properties") or {}
        is_gate = "should_fold" in props
        recorded.append(dict(
            role="gate" if is_gate else "consolidator",
            tier=tier,
            effort_override=effort_override,
            model_override=model_override,
            user_prompt=messages[-1]["content"],
        ))
        if is_gate:
            return BackendJSONResult(dict(is_close=True, should_fold=True, complexity="low"), "mock", "stub")
        return BackendJSONResult(
            dict(
                episode=dict(
                    topic="layering test",
                    confirmed=['[T1] "Try plan A" confirmed'],
                    constraints=['[T1] "Try plan A" keep'],
                    rejected=['[T2] "推翻方案A" old plan'],
                    open_questions=[],
                ),
                state_snapshot="snapshot",
                pending_tasks=[],
            ),
            "mock",
            "stub",
        )

    monkeypatch.setattr(x.e.backend, "complete_json", capture)

    # 1) Standard mode: routine 3-turn episode consolidates on lightweight (no R30 block, no medium effort)
    # Note: fake turns have user_content "raw-1..3"; temporarily return matching anchor for clean 1-pass check.
    std_turns_override = [True]
    orig_capture = capture

    async def capture_dispatch(messages, *, tier, json_schema=None, effort_override=None, model_override=None, **kwargs):
        res = await orig_capture(
            messages, tier=tier, json_schema=json_schema,
            effort_override=effort_override, model_override=model_override, **kwargs,
        )
        if std_turns_override[0] and "episode" in res.data:
            res.data["episode"]["confirmed"] = ['[T1] "raw-1" confirmed']
            res.data["episode"]["constraints"] = ['[T1] "raw-1" keep']
            res.data["episode"]["rejected"] = []
        return res

    monkeypatch.setattr(x.e.backend, "complete_json", capture_dispatch)
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness="claude_code", external_session_id="std"))
    await x.e.wait_for_background_tasks()
    std_turns_override[0] = False
    cons_std = [r for r in recorded if r["role"] == "consolidator"]
    assert len(cons_std) == 1
    assert cons_std[0]["tier"] == "lightweight"
    assert cons_std[0]["effort_override"] is None
    assert "[Auto-Extracted Decision Signals]" not in cons_std[0]["user_prompt"]

    # 2) Enhanced mode + Smart Pre-Gate: low-pressure 3 turns (< 0.75 * t_hat=10) without break-ice -> 0 LLM calls!
    recorded.clear()
    await switch(x, mode="enhanced", host="claude_code")
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness="claude_code", external_session_id="enh_skip"))
    await x.e.wait_for_background_tasks()
    assert recorded == []
    skip_sid = x.session("enh_skip", "claude_code")
    skips = x.repo.list_audit_events(skip_sid, event_type="silent_fold_skipped")
    assert any(ev["payload"]["reason"] == "smart_pre_gate" for ev in skips)

    # 3) Enhanced mode wake via BREAK_ICE_KEYWORDS + tool errors + >=2 revisions + file churn ->
    #    Primary + adaptive medium effort + [Auto-Extracted Decision Signals] + Claude host_model alignment!
    def parse_rich(self, path, session_id, start_offset, **kw):
        if start_offset:
            return IncrementalParseResult([], start_offset)
        t1 = Turn(
            session_id=session_id, turn_id=1,
            user_content="Try plan A in src/auth.py",
            assistant_content="attempted plan A",
            raw_messages=[
                dict(role="assistant", tool_calls=[dict(id="c1", function=dict(name="edit_file", arguments='{"Path":"src/auth.py"}'))]),
                dict(role="tool", tool_call_id="c1", content="ValueError: plan A broken"),
            ],
        )
        t2 = Turn(
            session_id=session_id, turn_id=2,
            user_content="推翻方案A，重写 src/auth.py",
            assistant_content="switched to B",
            raw_messages=[
                dict(role="assistant", tool_calls=[dict(id="c2", function=dict(name="edit_file", arguments='{"Path":"src/auth.py"}'))]),
                dict(role="tool", tool_call_id="c2", content="ok"),
            ],
        )
        t3 = Turn(
            session_id=session_id, turn_id=3,
            user_content="不对，再改一下，现在搞定了",
            assistant_content="finalized B",
        )
        return IncrementalParseResult([t1, t2, t3], 200, host_model="claude-opus-4-6")

    monkeypatch.setattr("episodic_ctx.harnesses.claude_code.ClaudeCodeAdapter.parse_incremental_turns", parse_rich)
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness="claude_code", external_session_id="enh_go"))
    await x.e.wait_for_background_tasks()
    cons_enh = [r for r in recorded if r["role"] == "consolidator"]
    assert len(cons_enh) == 1
    assert cons_enh[0]["tier"] == "primary"
    assert cons_enh[0]["effort_override"] == "medium"
    assert cons_enh[0]["model_override"] == "claude-opus-4-6"
    assert "[Auto-Extracted Decision Signals]" in cons_enh[0]["user_prompt"]
    assert "tool_err" in cons_enh[0]["user_prompt"]
    assert "user_revision" in cons_enh[0]["user_prompt"]
    assert "file_churn: src/auth.py" in cons_enh[0]["user_prompt"]

    # 4) Claude model alignment unit check: unlocked "auto" aligns opus -> opus; explicit lock stays locked
    clear_cli_flag_cache()
    claude_auto = ClaudeCliBackend(BackendConfig())
    assert claude_auto.model_for("primary") == "sonnet"
    assert claude_auto.model_for("primary", model_override="claude-opus-4-6") == "opus"
    assert claude_auto.effort_for("primary", effort_override="medium") == "medium"
    assert "MAX_THINKING_TOKENS" not in claude_auto.env_overrides_for("primary", effort_override="medium")
    claude_locked = ClaudeCliBackend(BackendConfig(claude_primary_model="sonnet", claude_primary_effort="low"))
    assert claude_locked.model_for("primary", model_override="claude-opus-4-6") == "sonnet"
    assert claude_locked.effort_for("primary", effort_override="medium") == "low"

    # 5) Codex default lightweight timeout 35s + independent lightweight model config & adaptive medium
    codex_default = CodexCliBackend(BackendConfig(neutral_cwd=tmp_path / "nc"))
    assert codex_default.DEFAULT_LIGHTWEIGHT_TIMEOUT_SECONDS == 35.0
    assert build_memcard_default_config(memcard_home=tmp_path / "mh").backend.timeout_lightweight_seconds == 35.0
    assert codex_default.effort_for("primary", effort_override="medium") == "medium"
    codex_fast = CodexCliBackend(BackendConfig(codex_lightweight_model="gpt-5-mini", codex_primary_model="gpt-5.4"))
    assert codex_fast.model_for("lightweight") == "gpt-5-mini"
    assert codex_fast.model_for("primary") == "gpt-5.4"


# ---------------------------------------------------------------------------
# R32: P0-2 BYOK/Ollama/agy never short-circuits Antigravity subagent_inherit,
#      explicit silent_cli_primary puts Antigravity in Stop enhanced lane,
#      and 3A.1 hook_entry lastUserInput pre-check (defer on revision, early
#      trigger on break-ice).
# ---------------------------------------------------------------------------

async def test_r32_byok_no_short_circuit_ag_subagent_and_last_user_input(env, isolated, monkeypatch):
    x = Case(env)

    async def probe_available():
        return BackendProbeResult(backend_name="byok_http", available=True, detail="byok active")

    x.e.backend.probe = probe_available
    gate_called = False
    orig_complete = x.e.backend.complete_json

    async def spy_complete(messages, *, tier, **kwargs):
        nonlocal gate_called
        gate_called = True
        return await orig_complete(messages, tier=tier, **kwargs)

    monkeypatch.setattr(x.e.backend, "complete_json", spy_complete)
    await switch(x, mode="enhanced", host=AG)
    sid = await pressured(x, "ag_byok")

    # 3A.1: lastUserInput with revision/negation cue defers 1 turn (0 injection, no lease!)
    resp_rev = (await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness=AG, external_session_id="ag_byok",
        last_user_input="不对，推翻刚才的方案重写",
    ))).raise_for_status().json()["inject_text"]
    assert resp_rev == "" and not fold_lease.active_id(x.repo, sid)

    # P0-2: even with BYOK probe available=True, subagent_inherit STILL issues lease & reuses memcard_folder!
    prompt = (await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness=AG, external_session_id="ag_byok",
        last_user_input="继续下一步",
    ))).raise_for_status().json()["inject_text"]
    assert "FOLD REQUIRED" in prompt
    assert 'TypeName="memcard_folder"' in prompt
    assert 'Name="memcard_folder"' in prompt
    assert fold_lease.active_id(x.repo, sid)

    # P0-2: Antigravity Stop MUST NOT race external BYOK/CLI when subagent_inherit is active!
    monkeypatch.setattr(
        "episodic_ctx.harnesses.antigravity.AntigravityAdapter.parse_incremental_turns",
        ClaudeCodeAdapter.parse_incremental_turns,
    )
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness=AG, external_session_id="ag_byok"))
    await x.e.wait_for_background_tasks()
    assert gate_called is False

    # 3A.1: hook_entry forwards lastUserInput on pre-invocation (in-memory only) & break-ice triggers early!
    home = x.m.memcard_home
    home.mkdir(parents=True, exist_ok=True)
    (home / "daemon.json").write_text(json.dumps(dict(pid=77, port=8787, token="tok")), encoding="utf8")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(dict(
        conversationId="cid_bi", cwd=x.cwd, lastUserInput="搞定了，下一个任务",
    ))))
    opener = Mock()
    opener.open.side_effect = [io.BytesIO(b'{"pid":77}'), io.BytesIO(b'{}')]
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: opener)
    assert hook_entry.run_hook_cli([AG, "pre-invocation"]) == 0
    sent = json.loads(opener.open.call_args_list[1].args[0].data)
    assert sent["last_user_input"] == "搞定了，下一个任务"

    # Low pressure (2 turns < t_hat=10) + break-ice last_user_input -> relaxes threshold & issues lease!
    x.e.rhythm_estimator.lock("engineering", t_hat=10., k_hat=10000.)
    await x.start("ag_early", AG)
    early_sid = x.session("ag_early", AG)
    x.repo.append_turn(early_sid, "step 1", "ok")
    x.repo.append_turn(early_sid, "step 2", "ok")
    # Clear existing lease from ag_byok so global capacity has room
    with x.repo._connect() as db:
        db.execute("UPDATE fold_leases SET status='COMMITTED'")
    early_prompt = (await x.c.post("/internal/hook/pre-invocation", json=dict(
        cwd=x.cwd, harness=AG, external_session_id="ag_early",
        last_user_input="搞定了，下一个",
    ))).raise_for_status().json()["inject_text"]
    assert "FOLD REQUIRED" in early_prompt and fold_lease.active_id(x.repo, early_sid)

    # P0-2: explicit silent_cli_primary puts Antigravity into Stop enhanced lane
    with x.repo._connect() as db:
        db.execute("UPDATE fold_leases SET status='COMMITTED'")
    x.e.config.modes.enhanced.executors.antigravity = "silent_cli_primary"
    x.e.rhythm_estimator.lock("engineering", t_hat=4., k_hat=4000.)
    await x.c.post("/internal/hook/stop", json=env[3] | dict(harness=AG, external_session_id="ag_cli"))
    await x.e.wait_for_background_tasks()
    assert gate_called is True
    assert x.repo.get_session(x.session("ag_cli", AG)).episode_count == 1


# ---------------------------------------------------------------------------
# R33: P0-3 Two-hop rollover (A has card -> B unfolded -> C) preserves A's
#      frozen cards and project Rejected tombstones in tiered priority order.
# ---------------------------------------------------------------------------

async def test_r33_two_hop_rollover_preserves_upstream_cards_and_rejected(env, isolated):
    from episodic_ctx.mcp_server.app_bridge import commit_card_direct
    x = Case(env)
    a = x.session("hopA", "codex")
    x.repo.append_turn(a, "design A", "done A")
    await commit_card_direct(
        x.e,
        x.m,
        dict(
            cwd=x.cwd,
            source_harness="codex",
            session_id=a,
            topic="Hop A milestone",
            confirmed=["Hop A finalized protocol"],
            rejected=["DO NOT revive legacy XML parser"],
            state_snapshot="HEAD after A",
        ),
    )
    # Rollover A -> B
    await x.prepare(a, target_harness="claude_code")
    pkt_b = await x.start("hopB", "claude_code")
    b = pkt_b["session_id"]
    assert pkt_b["rollover_ticket_id"]
    await x.c.post("/internal/hook/stop", json=dict(cwd=x.cwd, harness="claude_code", external_session_id="hopB"))
    await x.e.wait_for_background_tasks()

    # B does 2 turns without folding, then prepares rollover B -> C
    x.repo.append_turn(b, "continue in B", "working on B step 1")
    x.repo.append_turn(b, "almost ready in B", "working on B step 2")
    await x.prepare(b, target_harness="antigravity")
    pkt_c = await x.start("hopC", "antigravity")
    text_c = pkt_c["inject_text"]
    assert pkt_c["rollover_ticket_id"]
    assert "Hot Working Set" in text_c
    assert "almost ready in B" in text_c
    assert "Hop A finalized protocol" in text_c
    assert "DO NOT revive legacy XML parser" in text_c


# ---------------------------------------------------------------------------
# R34: P1-4 Process-level CLI flag cache survives driver rebuilds.
# ---------------------------------------------------------------------------

async def test_r34_process_level_cli_flag_cache_survives_rebuild(tmp_path, monkeypatch):
    clear_cli_flag_cache()
    counter_codex = tmp_path / "codex_calls.txt"
    stub_codex = tmp_path / "fake_codex.py"
    stub_codex.write_text(
        "import json, pathlib, sys\n"
        f"c = pathlib.Path({str(counter_codex)!r})\n"
        "c.write_text(str(int(c.read_text()) + 1 if c.exists() else 1))\n"
        "args = sys.argv[1:]\n"
        "for bad in ('--ignore-user-config', '--ignore-rules'):\n"
        "    if bad in args:\n"
        "        print('error: unexpected argument ' + bad, file=sys.stderr)\n"
        "        raise SystemExit(2)\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "out.write_text(json.dumps({'ok': True}), encoding='utf8')\n",
        encoding="utf8",
    )
    monkeypatch.setattr(
        "episodic_ctx.llm.backends.base.resolve_cli_argv",
        lambda binary, args: [sys.executable, str(stub_codex), *args],
    )
    cfg = BackendConfig(codex_binary="codex_r34_test", neutral_cwd=tmp_path / "nc1")
    d1 = CodexCliBackend(cfg)
    r1 = await d1.complete_json([{"role": "user", "content": "hi"}], tier="lightweight")
    assert r1.data == {"ok": True}
    calls_after_first = int(counter_codex.read_text())
    assert calls_after_first == 3  # 2 rejected flags + 1 success

    # Brand new instance (simulating bind_engine_harness rebuild) must hit in 1 call!
    d2 = CodexCliBackend(cfg)
    assert "--ignore-user-config" in d2._unsupported_flags
    assert "--ignore-rules" in d2._unsupported_flags
    r2 = await d2.complete_json([{"role": "user", "content": "hi2"}], tier="lightweight")
    assert r2.data == {"ok": True}
    assert int(counter_codex.read_text()) == calls_after_first + 1

    # Same for ClaudeCliBackend
    counter_claude = tmp_path / "claude_calls.txt"
    stub_claude = tmp_path / "fake_claude.py"
    stub_claude.write_text(
        "import json, pathlib, sys\n"
        f"c = pathlib.Path({str(counter_claude)!r})\n"
        "c.write_text(str(int(c.read_text()) + 1 if c.exists() else 1))\n"
        "if '--effort' in sys.argv:\n"
        "    print('unknown option --effort', file=sys.stderr)\n"
        "    raise SystemExit(2)\n"
        "print(json.dumps({'structured_output': {'ok': True}}))\n",
        encoding="utf8",
    )
    monkeypatch.setattr(
        "episodic_ctx.llm.backends.base.resolve_cli_argv",
        lambda binary, args: [sys.executable, str(stub_claude), *args],
    )
    cfg_c = BackendConfig(claude_binary="claude_r34_test", neutral_cwd=tmp_path / "nc2")
    c1 = ClaudeCliBackend(cfg_c)
    assert (await c1.complete_json([{"role": "user", "content": "hi"}], tier="lightweight")).data == {"ok": True}
    claude_first = int(counter_claude.read_text())
    assert claude_first == 2
    c2 = ClaudeCliBackend(cfg_c)
    assert (await c2.complete_json([{"role": "user", "content": "hi2"}], tier="lightweight")).data == {"ok": True}
    assert int(counter_claude.read_text()) == claude_first + 1
    clear_cli_flag_cache()


# ---------------------------------------------------------------------------
# R35: P1-5 Harness-scope mode switch clears conflicting per_project_harness
#      override for current project (no "won't turn off" bug).
# ---------------------------------------------------------------------------

async def test_r35_harness_switch_clears_conflicting_project_override(env, isolated):
    x = Case(env)
    x.e.config.handoff.on_downgrade = "cancel"
    # Set project-level enhanced override for current project + another project
    await switch(x, mode="enhanced", host=AG, scope="project_harness")
    x.e.config.modes.per_project_harness[f"other_proj::{AG}"] = "enhanced"
    assert resolve_mode(x.e.config, AG, x.s.project_id).effective_mode == "enhanced"
    assert resolve_mode(x.e.config, AG, x.s.project_id).source == "project_harness"

    lease = fold_lease.issue_lease(x.m, x.s, seed(x, "ag_ov", AG))["lease_id"]
    # Switch harness-wide to standard while passing current project_id
    res = await switch(x, mode="standard", host=AG, scope="harness")
    assert res["harnesses"][AG]["effective_mode"] == "standard"
    assert res["harnesses"][AG]["source"] == "harness"
    assert f"{x.s.project_id}::{AG}" not in x.e.config.modes.per_project_harness
    assert status(x, lease) == "FAILED"


# ---------------------------------------------------------------------------
# R36: P1-6 Two-stage ISSUED/CLAIMED TTL: unclaimed ISSUED closes as SKIPPED
#      (zero failure backoff), and rollover rendezvous never stalls 4.5s on
#      unclaimed ISSUED leases.
# ---------------------------------------------------------------------------

async def test_r36_two_stage_issued_fast_skip_and_rollover_no_stall(env, isolated):
    x = Case(env)
    sid = seed(x, "ag_ttl", AG)
    now = datetime.now(timezone.utc)
    lease = fold_lease.issue_lease(x.m, x.s, sid, ttl_seconds=300, now=now)["lease_id"]

    # 1) Unclaimed ISSUED lease does NOT stall rollover rendezvous (returns immediately << 4.5s!)
    await x.prepare(sid, target_harness="codex")
    t0 = time.monotonic()
    pkt = await x.start("fast_dst", "codex", request_budget_seconds=10.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5
    assert pkt["rollover_ticket_id"]

    # 2) Mother Stop arms claim_deadline_at = Stop + 10s; once past 10s -> SKIPPED with 0 failure backoff!
    past_stop = now - timedelta(seconds=15)
    fold_lease.mark_mother_stopped(x.repo, sid, grace_seconds=10, now=past_stop)
    assert fold_lease.active_id(x.repo, sid) == ""
    assert sid not in active_folds(x.e)
    reissued = fold_lease.issue_lease(x.m, x.s, sid, ttl_seconds=300, now=now)
    assert reissued["status"] == "ISSUED" and reissued["lease_id"] != lease
    assert status(x, lease) == "SKIPPED"


# ---------------------------------------------------------------------------
# R37: P1-7 Severe integrity error on lease commit returns structured 422
#      with anchor_samples, keeps lease CLAIMED for in-place fix, and caps
#      validation_attempts at 2.
# ---------------------------------------------------------------------------

async def test_r37_lease_bad_card_rejected_422_retry_and_attempt_cap(env, isolated):
    x = Case(env)
    sid = seed(x, "ag_val", AG)
    key = fold_lease.issue_lease(x.m, x.s, sid)["lease_id"]
    (await x.c.post(UNFOLD, json=dict(cwd=x.cwd, episode_id="active", lease=key))).raise_for_status()

    # Attempt 1: bad turn anchor -> HTTP 422 with anchor_samples, lease stays CLAIMED, card NOT frozen!
    bad = await x.c.post(COMMIT, json=dict(
        cwd=x.cwd, lease=key, topic="bad card",
        confirmed=['[T99] "fabricated quote"'],
    ))
    assert bad.status_code == 422
    detail = bad.json()["detail"]
    assert detail["code"] == "lease_integrity_rejected"
    assert "invalid_turn_anchor" in detail["issues"]
    assert detail["validation_attempts"] == 1
    assert detail["lease_status"] == "CLAIMED"
    assert len(detail["anchor_samples"]) == 3
    assert status(x, key) == "CLAIMED"
    assert x.repo.get_session(sid).episode_count == 0

    # In-place retry with valid anchor succeeds on same lease!
    good = await x.c.post(COMMIT, json=dict(
        cwd=x.cwd, lease=key, topic="fixed card",
        confirmed=['[T1] "raw-0" verified'],
    ))
    assert good.status_code == 200
    assert good.json()["card"]["episode_id"] == "ep_001"
    assert status(x, key) == "COMMITTED"

    # Second lease: 2 consecutive bad submits hit validation_attempts cap (2) -> FAILED!
    x.repo.append_turn(sid, "turn 4", "ok")
    x.repo.append_turn(sid, "turn 5", "ok")
    key2 = fold_lease.issue_lease(x.m, x.s, sid)["lease_id"]
    for attempt in (1, 2):
        r = await x.c.post(COMMIT, json=dict(cwd=x.cwd, lease=key2, topic="empty"))
        assert r.status_code == 422
        d = r.json()["detail"]
        assert "all_empty" in d["issues"] and d["validation_attempts"] == attempt
        assert d["lease_status"] == ("CLAIMED" if attempt == 1 else "FAILED")
    assert status(x, key2) == "FAILED"
    # 3rd submit even if valid is rejected because lease is terminal FAILED
    r3 = await x.c.post(COMMIT, json=dict(cwd=x.cwd, lease=key2, topic="late", confirmed=["ok"]))
    assert r3.status_code == 422


# ---------------------------------------------------------------------------
# R38: Section 4.1 & 4.3 Antigravity existing window zero-click Cross-Host
#      Delta Sync (monotonic watermark, no Canon resend, anti-recursion,
#      multi-source 1-line index, heavy-window hint) + memcard_status
#      cross_host_delta + AGENTS.md rule.
# ---------------------------------------------------------------------------

async def test_r38_existing_window_cross_host_delta_sync_and_status_delta(env, isolated, tmp_path):
    x = Case(env)
    x.m.add_pinned_rule(x.s, "CANON_SECRET_RULE_DO_NOT_RESEND")
    await switch(x, mode="enhanced", host=AG)
    await x.start("ag_old", AG)
    ag_sid = x.session("ag_old", AG)
    assert await pre(x, "ag_old") == ""

    # Wait a tiny beat so timestamps strictly advance after A.last_seen_at
    await asyncio.sleep(0.02)
    from episodic_ctx.mcp_server.app_bridge import commit_card_direct
    codex_sid = x.session("codex_work", "codex")
    x.repo.append_turn(codex_sid, "codex step 1", "implemented delta feature")
    await commit_card_direct(
        x.e,
        x.m,
        dict(
            cwd=x.cwd,
            source_harness="codex",
            session_id=codex_sid,
            topic="Codex delta milestone",
            confirmed=["Delta feature shipped"],
            rejected=["Rejected polling hack"],
            state_snapshot="HEAD updated by Codex",
            pending_tasks=["Run acceptance"],
        ),
    )
    x.repo.append_turn(codex_sid, "codex latest tail", "waiting on AG review")
    # Make AG window heavy (>120k) to verify gentle rollover suggestion
    x.repo.update_session_host_tokens(ag_sid, context_tokens=130_000)

    delta = await pre(x, "ag_old")
    assert "[MEMCARD CROSS-HOST DELTA" in delta
    assert "Codex delta milestone" in delta
    assert "HEAD updated by Codex" in delta
    assert "codex latest tail" in delta
    assert 'memcard_unfold(episode_id="active", recovery_token="rtok_' in delta
    assert "CANON_SECRET_RULE_DO_NOT_RESEND" not in delta
    assert "fresh clean chat window" in delta
    assert not strip_memcard_context(delta)  # Anti-self-echo stripped cleanly!
    assert rollover.tickets(x.repo, x.s) == []  # Unidirectional: no reverse ticket!

    # Monotonic watermark: immediate second PreInvocation with no new progress pushes NOTHING!
    assert await pre(x, "ag_old") == ""

    # Multi-source anti-cross-talk: >=2 external sessions update after last_seen_at -> 1-line index!
    await asyncio.sleep(0.02)
    x.repo.append_turn(codex_sid, "codex extra", "ok")
    claude_sid = x.session("claude_work", "claude_code")
    x.repo.append_turn(claude_sid, "claude extra", "ok")
    multi = await pre(x, "ag_old")
    assert "[MEMCARD CROSS-HOST DELTA] Multiple external sessions" in multi
    assert "codex extra" not in multi and "claude extra" not in multi
    assert await pre(x, "ag_old") == ""  # Deduplicated too!

    # Section 4.3: memcard_status returns structured cross_host_delta + AGENTS.md pull rule
    st = (await x.c.post("/api/v1/tools/memcard_status", json=dict(cwd=x.cwd))).raise_for_status().json()
    chd = st["cross_host_delta"]
    assert chd["has_updates"] is True
    assert any(s["session_id"] == codex_sid and s["recovery_token"] for s in chd["source_sessions"])

    for lang, marker in (("en", "cross_host_delta"), ("zh", "cross_host_delta"), ("bilingual", "cross_host_delta")):
        adp = AntigravityAdapter(home_dir=tmp_path, workspace_dir=tmp_path / f"ws_{lang}")
        adp.install(lang=lang)
        assert marker in adp.rules_path.read_text("utf8")


# ---------------------------------------------------------------------------
# R39: Section 4.2 & 3A.3 Fresh window zero-click auto-relay + non-blocking
#      background CLI auto-fold + same-host Antigravity sweeper lease +
#      strict R25 preservation.
# ---------------------------------------------------------------------------

async def test_r39_fresh_window_zero_click_auto_relay_autofold_sweeper_and_r25(env, isolated):
    x = Case(env)

    # 1) R25 guard: explicit unconsumed ticket bound to codex MUST NOT be stolen by claude_code via auto-relay!
    m1 = x.session("src_r25", "antigravity")
    x.repo.append_turn(m1, "secret for codex only", "ok")
    tk = (await x.prepare(m1, target_harness="codex"))["ticket"]["ticket_id"]
    unrelated = await x.start("intruder_claude", "claude_code")
    assert "secret for codex only" not in unrelated["inject_text"]
    assert rollover.cancel(x.repo, x.s, tk)

    # 2) Fresh clean window with 0 explicit tickets + unique recent Codex session M ->
    #    zero-click auto-relay + non-blocking background CLI auto-fold!
    x.repo.rollback_active_turns(m1, 0)
    codex_m = x.session("codex_m", "codex")
    x.repo.append_turn(codex_m, "codex task part 1", "done part 1")
    x.repo.append_turn(codex_m, "codex task part 2", "done part 2")
    x.e.backend.delay = 0.02
    fresh_ag = await x.start("fresh_ag", AG)
    await x.e.wait_for_background_tasks()
    # Background CLI auto-fold finished cleanly within 4.5s rendezvous -> clean card frozen & surfaced!
    assert x.repo.get_session(codex_m).episode_count == 1
    assert "auth.py" in fresh_ag["inject_text"] or "landed" in fresh_ag["inject_text"]
    assert x.repo.list_audit_events(codex_m, event_type="auto_relay_autofold")

    # 3) Slow CLI auto-fold (> rendezvous budget): fresh window does NOT block; brings tail + rtok while
    #    background CLI finishes committing the card to disk!
    x.repo.append_turn(codex_m, "slow turn 3", "reply 3")
    x.repo.append_turn(codex_m, "slow turn 4", "reply 4")
    x.e.backend.delay = 0.25
    fast_open = await x.start("fresh_fast", "claude_code", request_budget_seconds=3.05)
    assert "Hot Working Set" in fast_open["inject_text"]
    assert "slow turn 4" in fast_open["inject_text"]
    assert fast_open["recovery_token"] and fast_open["recovery_token"].startswith("rtok_")
    await x.e.wait_for_background_tasks()
    assert x.repo.get_session(codex_m).episode_count == 2  # Background fold finished!

    # 4) Same-host Antigravity Enhanced sweeper lease (3A.3 / 4.2): abandoned AG A -> new AG B
    # Sync HEAD cursor past codex_m's finished cards so ag_a is the sole active source.
    x.m.update_handoff_meta(
        x.s,
        last_harness="codex",
        last_session_id=codex_m,
        head_synced_session_id=codex_m,
        head_synced_up_to_episode="ep_002",
    )
    await switch(x, mode="enhanced", host=AG)
    ag_a = x.session("ag_abandoned", AG)
    x.repo.append_turn(ag_a, "ag work 1", "ag reply 1")
    x.repo.append_turn(ag_a, "ag work 2", "ag reply 2")
    ag_b_pkt = await x.start("ag_sweeper_b", AG)
    sweeper_key = fold_lease.active_id(x.repo, ag_a)
    assert sweeper_key and sweeper_key.startswith("fls_")
    assert f"lease={sweeper_key}" in ag_b_pkt["inject_text"]
    assert 'TypeName="memcard_folder"' in ag_b_pkt["inject_text"]
    assert x.repo.list_audit_events(ag_a, event_type="sweeper_lease_issued")


# ---------------------------------------------------------------------------
# R40: Section 1 pressure-gated T-1 milestone lookback + double deterministic
#      hard veto + write isolation + Consolidator anti-premature-confirmation
#      rule + P2-8 non-blocking Stop lock release & stale Stop coalescing.
# ---------------------------------------------------------------------------

async def test_r40_milestone_lookback_veto_isolation_and_p2_8_stop_lock(env, isolated, monkeypatch):
    assert "反提前定稿红线" in CONSOLIDATOR_SYSTEM_PROMPT

    x = Case(env)
    await switch(x, mode="enhanced", host="codex")
    x.e.rhythm_estimator.lock("engineering", t_hat=4., k_hat=4000.)
    sid = x.session("ms_test", "codex")
    x.m.save_branch_state(x.s, head_text="LOCKED_HEAD", tasks=["LOCKED_TASK"])

    # 1) Low pressure (3 turns < max(4, t_hat=4)): milestone_prefix is NOT unlocked!
    low_turns = [
        Turn(session_id=sid, turn_id=1, user_content="build step 1", assistant_content="done 1"),
        Turn(session_id=sid, turn_id=2, user_content="build step 2", assistant_content="tests pass"),
        Turn(session_id=sid, turn_id=3, user_content="start next task", assistant_content="starting"),
    ]
    seen_schemas = []

    async def gate_milestone(messages, *, tier, json_schema=None, **kwargs):
        seen_schemas.append(json_schema)
        props = (json_schema or {}).get("properties") or {}
        if "should_fold" in props:
            return BackendJSONResult(
                dict(should_fold=True, is_close=False, topic_shift=False,
                     draft_invalidated=False, invalidation_target="",
                     milestone_prefix=True, complexity="low", reason="stage done"),
                "mock", "stub",
            )
        return BackendJSONResult(
            dict(
                episode=dict(topic="Stage 1", confirmed=["[T1] \"build\" ok"]),
                state_snapshot="SHOULD_NOT_OVERWRITE_HEAD",
                pending_tasks=["SHOULD_NOT_REPLACE_TASK"],
            ),
            "mock", "stub",
        )

    monkeypatch.setattr(x.e.backend, "complete_json", gate_milestone)
    d_low = await x.e.gatekeeper.evaluate(
        active_turns=low_turns, context_tokens=1000, context_window_tokens=200_000,
        allow_milestone_prefix=True, harness="codex",
    )
    assert not d_low.should_fold and not d_low.milestone_prefix
    assert "milestone_prefix" not in seen_schemas[-1]["properties"]

    # 2) Pressure unlocked (4 turns >= t_hat=4), BUT latest turn has revision cue -> HARD VETOED!
    rev_turns = [
        *low_turns,
        Turn(session_id=sid, turn_id=4, user_content="不对，刚才的测试漏了边界，改一下", assistant_content="fixing"),
    ]
    d_veto_rev = await x.e.gatekeeper.evaluate(
        active_turns=rev_turns, context_tokens=1000, context_window_tokens=200_000,
        allow_milestone_prefix=True, harness="codex",
    )
    assert not d_veto_rev.should_fold and not d_veto_rev.milestone_prefix
    assert "milestone_prefix" in seen_schemas[-1]["properties"]

    # 3) Pressure unlocked, BUT turns[:-1] has an unclosed tool call -> HARD VETOED!
    unclosed_turns = [
        low_turns[0],
        Turn(
            session_id=sid, turn_id=2, user_content="run tool", assistant_content="running",
            raw_messages=[dict(role="assistant", tool_calls=[dict(id="open1", function=dict(name="run"))])],
        ),
        low_turns[2],
        Turn(session_id=sid, turn_id=4, user_content="proceed to next sub-task", assistant_content="on it"),
    ]
    d_veto_unsafe = await x.e.gatekeeper.evaluate(
        active_turns=unclosed_turns, context_tokens=1000, context_window_tokens=200_000,
        allow_milestone_prefix=True, harness="codex",
    )
    assert not d_veto_unsafe.should_fold and not d_veto_unsafe.milestone_prefix

    # 4) Pressure unlocked + safe prefix >= 2 + clean next sub-task -> archives ONLY turns[:-1],
    #    keeps latest turn active, preserves HEAD/Tasks, and does NOT pollute rhythm!
    for idx, (u, a) in enumerate([
        ("build step 1", "done 1"),
        ("build step 2", "all 686 tests passed"),
        ("build step 3", "spec landed"),
        ("now let us begin Slice B", "starting Slice B"),
    ], start=1):
        x.repo.append_turn(sid, u, a)
    before_head, before_tasks = x.m.load_branch_state(x.s)
    before_samples = x.e.rhythm_estimator.get_baseline("engineering").sample_count
    live_turns = x.repo.get_active_turns(sid)
    d_ok = await x.e.gatekeeper.evaluate(
        active_turns=live_turns, context_tokens=1000, context_window_tokens=200_000,
        allow_milestone_prefix=True, harness="codex",
    )
    assert d_ok.should_fold and d_ok.milestone_prefix and not d_ok.is_close
    from episodic_ctx.daemon.routes_hooks import fold_branch, scoped_engine
    card = await fold_branch(scoped_engine(x.e, x.m, x.s, "codex"), x.m, x.s, sid, d_ok, live_turns, enhanced=True)
    assert card is not None and card.turn_range == (1, 3)
    assert [t.turn_id for t in x.repo.get_active_turns(sid)] == [4]
    after_head, after_tasks = x.m.load_branch_state(x.s)
    assert after_head == before_head == "LOCKED_HEAD"
    assert [t.text for t in after_tasks] == [t.text for t in before_tasks] == ["LOCKED_TASK"]
    assert x.e.rhythm_estimator.get_baseline("engineering").sample_count == before_samples

    # 5) P2-8: consume() releases _stop_locks before awaiting slow fold, coalesces stale Stop & audits race skip
    fold_started, fold_release = asyncio.Event(), asyncio.Event()
    parse_step = {"n": 0}

    def parse_two_stops(self, path, session_id, start_offset, start_turn_id=1, **kw):
        parse_step["n"] += 1
        if parse_step["n"] == 1:
            return IncrementalParseResult(
                [Turn(session_id=session_id, turn_id=i, user_content=f"s{i}", assistant_content="ok") for i in range(1, 5)],
                100,
            )
        if parse_step["n"] == 2:
            return IncrementalParseResult(
                [Turn(session_id=session_id, turn_id=5, user_content="s5", assistant_content="ok")],
                200,
            )
        return IncrementalParseResult([], start_offset)

    monkeypatch.setattr("episodic_ctx.harnesses.codex.CodexAdapter.parse_incremental_turns", parse_two_stops)

    async def slow_backend(messages, *, tier, json_schema=None, **kwargs):
        props = (json_schema or {}).get("properties") or {}
        if "should_fold" in props:
            return BackendJSONResult(dict(should_fold=True, is_close=True, topic_shift=False), "mock", "stub")
        fold_started.set()
        await fold_release.wait()
        return BackendJSONResult(
            dict(episode=dict(topic="slow", confirmed=["ok"]), state_snapshot="h", pending_tasks=[]),
            "mock", "stub",
        )

    monkeypatch.setattr(x.e.backend, "complete_json", slow_backend)
    p_stop = env[3] | dict(harness="codex", external_session_id="p28_sess")
    await x.c.post("/internal/hook/stop", json=p_stop)
    await asyncio.wait_for(fold_started.wait(), 3.0)
    # Second Stop arrives while first fold is still blocked -> MUST NOT hang on _stop_locks[sid]!
    t_second = time.monotonic()
    await x.c.post("/internal/hook/stop", json=p_stop)
    await asyncio.sleep(0.08)
    assert time.monotonic() - t_second < 1.0
    p28_sid = x.session("p28_sess", "codex")
    skips = x.repo.list_audit_events(p28_sid, event_type="silent_fold_skipped")
    assert any(ev["payload"]["reason"] in ("capacity", "in_flight") for ev in skips)
    fold_release.set()
    await x.e.wait_for_background_tasks()
    assert x.repo.get_session(p28_sid).episode_count == 1
    assert compute_code_build_id()  # fingerprint builds cleanly
