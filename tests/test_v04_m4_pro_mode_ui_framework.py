"""Pure-DOM frontend contract & static gate tests for v0.4.0 M4 Pro Mode UI framework."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH


def _run_panel_node(test_js: str, *, embedded: bool = False) -> None:
    html = UI_PANEL_PATH.read_text("utf-8")
    script = html.split("<script>")[1].split("</script>")[0]
    mode_attr = "mcp-app" if embedded else "http"
    harness_js = f"""
const assert = require('node:assert/strict');
const nodes = new Map();
function makeNode(id) {{
  return {{
    id, style:{{}}, children:[], options:[], hidden:false, value:'', textContent:'',
    disabled:false, checked:false, title:'', className:'',
    append(...xs){{ this.children.push(...xs); }},
    replaceChildren(...xs){{ this.children=[...xs]; this.options=[]; }},
    add(o){{ this.options.push(o); if(!this.value) this.value=o.value; }},
    querySelector(){{ return null; }},
  }};
}}
const listeners = new Map();
let keydown = () => {{}};
global.document = {{
  visibilityState: 'visible',
  documentElement: {{ lang: 'en', dataset: {{ memcardMode: {json.dumps(mode_attr)} }} }},
  getElementById(id) {{ if (!nodes.has(id)) nodes.set(id, makeNode(id)); return nodes.get(id); }},
  createElement(tag) {{ return makeNode(tag); }},
  querySelectorAll() {{ return [...nodes.values()]; }},
  addEventListener(ev, fn) {{ listeners.set(ev, fn); if (ev === 'keydown') keydown = fn; }},
}};
global.Option = function(text, value) {{ this.text = text; this.value = value ?? text; }};
const storage = new Map([['memcard_lang', 'en']]);
global.localStorage = {{
  getItem(k) {{ return storage.has(k) ? storage.get(k) : null; }},
  setItem(k, v) {{ storage.set(k, String(v)); }},
}};
global.navigator = {{ language: 'en-US' }};
global.window = {{
  document: global.document,
  parent: {'{ postMessage() {} }' if embedded else 'null'},
  addEventListener() {{}},
  postMessage() {{}},
  setInterval() {{}},
  MEMCARD_BRIDGE: {{
    mode: {json.dumps(mode_attr)},
    async request(path) {{
      if (path === '/api/v1/projects') return {{ projects: [] }};
      return {{}};
    }},
  }},
}};
if (!{str(embedded).lower()}) global.window.parent = global.window;
global.fetch = async () => ({{ ok: true, json: async () => ({{ projects: [] }}), text: async () => '' }});
{script}
(async () => {{
  const baseOverview = {{
    project_id: 'proj_1',
    display_name: 'Demo',
    canonical_root: 'D:\\\\Demo',
    git_branch: 'default',
    branch_dir: 'default',
    budget_tier: 'balanced',
    pinned_canon: '',
    pinned_sha256: 'p0',
    global_canon: '',
    global_canon_sha256: 'g0',
    head_text: '',
    head_sha256: 'h0',
    tasks: [],
    cards: [],
    proposals: [],
    rhythm: [{{ task_type: 'engineering', sample_count: 0, wake_ratio: 0.35, locked: false, t_hat: 10.0, k_hat: 8000.0 }}],
    quota: {{ main_session_tokens: 0, flash_calls: 0, pro_calls: 0, refold_calls: 0, bg_input_tokens: 0, bg_output_tokens: 0 }},
    in_flight_folds: [],
    branch_context: {{
      current_context_tokens: 0, context_window_tokens: 200000, context_usage_pct: 0,
      current_active_turns: 0, total_active_turns: 0, active_sessions: [],
    }},
  }};
  {test_js}
}})().catch(err => {{ console.error(err); process.exit(1); }});
"""
    res = subprocess.run(["node", "-"], input=harness_js, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"Node test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_m4_panel_html_six_gates_and_markup():
    html = UI_PANEL_PATH.read_text("utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html, f"Banned token found in panel.html: {banned}"
    assert html.count("setInterval(") == 1
    assert html.count("window.setInterval(pollOverview,5000)") == 1
    for dom_id in (
        'id="mode-toggle-btn"',
        'id="mode-switch-modal"',
        'id="mode-modal-title"',
        'id="mode-modal-question"',
        'id="mode-modal-harness"',
        'id="mode-modal-project-only"',
        'id="mode-modal-degraded-hint"',
        'id="mode-modal-drain-hint"',
        'id="mode-modal-confirm"',
        'id="mode-modal-cancel"',
        'id="mcp-drift-warning"',
        'id="stale-head-badge"',
        'id="rollover-recommend-pill"',
        'id="bg-activity-box"',
        'id="bg-activity-list"',
    ):
        assert dom_id in html


def test_m4_pro_mode_modal_browser_ui_flow():
    _run_panel_node(
        r"""
        // 1. Pre-M4 backend (no mode_state): button gracefully hidden
        project.value = 'proj_1';
        branch.value = 'default';
        renderOverview(structuredClone(baseOverview));
        assert.equal($('mode-toggle-btn').hidden, true);

        // 2. Standard mode -> button shows Pro; clicking opens centered confirmation modal
        const calls = [];
        let serverModeState = {
          active: 'standard',
          current_harness: 'antigravity',
          project_id: 'proj_1',
          active_folds_count: 0,
          harnesses: {
            antigravity: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', downgrade_reason: '' },
            claude_code: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', downgrade_reason: '' },
            codex: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', downgrade_reason: '' },
          },
        };
        window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
          const body = opt.body ? JSON.parse(opt.body) : null;
          calls.push({path, method: opt.method || 'GET', body});
          if (path === '/api/v1/modes' && opt.method === 'PUT') {
            serverModeState = {
              active: 'standard',
              current_harness: body.harness,
              project_id: body.project_id || 'proj_1',
              active_folds_count: 1,
              harnesses: {
                ...serverModeState.harnesses,
                [body.harness]: {
                  configured_mode: body.mode,
                  effective_mode: body.mode,
                  source: body.scope,
                  downgrade_reason: '',
                },
              },
            };
            return structuredClone(serverModeState);
          }
          return { ...structuredClone(baseOverview), mode_state: structuredClone(serverModeState) };
        };

        const dStd = { ...structuredClone(baseOverview), mode_state: structuredClone(serverModeState) };
        renderOverview(dStd);
        assert.equal($('mode-toggle-btn').hidden, false);
        assert.equal($('mode-toggle-btn').textContent, 'Pro');
        assert.equal($('mode-switch-modal').hidden, true);

        // Open modal in browser /ui: harness selector visible, project checkbox unchecked
        follow.checked = true;
        $('mode-toggle-btn').onclick();
        assert.equal($('mode-switch-modal').hidden, false);
        assert.equal(canFollow(), false);
        assert.equal($('mode-modal-harness').hidden, false);
        assert.equal($('mode-modal-project-only').checked, false);
        assert.equal($('mode-modal-title').textContent, 'Warning: Pro mode may cost more tokens.');
        assert.equal($('mode-modal-question').textContent, 'Are you sure?');
        assert.equal($('mode-modal-confirm').textContent, 'Yes');
        assert.equal($('mode-modal-cancel').textContent, 'Cancel');
        assert.equal($('mode-modal-drain-hint').hidden, true);

        // Live bilingual toggle while modal is open
        $('lang-toggle').onclick();
        assert.equal($('mode-toggle-btn').textContent, '增强模式');
        assert.equal($('mode-modal-title').textContent, '警告：增强模式可能消耗更多 Token。');
        assert.equal($('mode-modal-question').textContent, '确认开启吗？');
        assert.equal($('mode-modal-confirm').textContent, '确认');
        assert.equal($('mode-modal-cancel').textContent, '取消');
        assert.equal($('mode-modal-project-text').textContent, '仅当前项目');

        // Escape closes modal cleanly
        keydown({ key: 'Escape', preventDefault() {} });
        assert.equal($('mode-switch-modal').hidden, true);

        // Reopen, check Only this project, switch to Pro for Antigravity
        $('mode-toggle-btn').onclick();
        $('mode-modal-project-only').checked = true;
        await $('mode-modal-confirm').onclick();
        assert.equal($('mode-switch-modal').hidden, true);
        const enableCall = calls.find(c => c.path === '/api/v1/modes' && c.method === 'PUT');
        assert.deepEqual(enableCall.body, {
          mode: 'enhanced',
          harness: 'antigravity',
          scope: 'project_harness',
          project_id: 'proj_1',
        });
        assert.equal($('mode-toggle-btn').textContent, '普通模式');
        assert.ok($('mode-toggle-btn').className.includes('mode-toggle-active'));

        // 3. Pro -> Standard: anti-"can't turn off" auto-checks Only this project + shows drain hint
        $('mode-toggle-btn').onclick();
        assert.equal($('mode-modal-project-only').checked, true);
        assert.equal($('mode-modal-title').textContent, '切回后将不再自动深度整理记忆，也不再提醒换新对话。');
        assert.equal($('mode-modal-question').textContent, '确定切回普通模式吗？');
        assert.equal($('mode-modal-drain-hint').hidden, false);
        assert.equal($('mode-modal-drain-hint').textContent, '1 个在途封卡将安全完成后收口。');

        // Switch back to English while downgrade modal is open
        $('lang-toggle').onclick();
        assert.equal($('mode-modal-title').textContent, "You'll lose smarter background memory & new-chat reminders.");
        assert.equal($('mode-modal-question').textContent, 'Switch back to Standard?');
        assert.equal($('mode-modal-drain-hint').textContent, '1 active fold will finish safely.');

        // Switching harness selector to Codex (which is still Standard) flips modal to Enable Pro + hides drain hint
        $('mode-modal-harness').value = 'codex';
        $('mode-modal-harness').onchange();
        assert.equal($('mode-modal-title').textContent, 'Warning: Pro mode may cost more tokens.');
        assert.equal($('mode-modal-project-only').checked, false);
        assert.equal($('mode-modal-drain-hint').hidden, true);

        // Confirm Codex -> Pro (harness scope)
        await $('mode-modal-confirm').onclick();
        const codexCall = calls.filter(c => c.path === '/api/v1/modes' && c.method === 'PUT').at(-1);
        assert.deepEqual(codexCall.body, {
          mode: 'enhanced',
          harness: 'codex',
          scope: 'harness',
          project_id: 'proj_1',
        });
        """,
        embedded=False,
    )


def test_m4_pro_mode_modal_embedded_mcp_app_hides_harness_select():
    _run_panel_node(
        r"""
        project.value = 'proj_1';
        branch.value = 'default';
        const d = structuredClone(baseOverview);
        d.mode_state = {
          active: 'standard',
          current_harness: 'antigravity',
          project_id: 'proj_1',
          active_folds_count: 0,
          harnesses: {
            antigravity: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', downgrade_reason: '' },
            claude_code: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', downgrade_reason: '' },
            codex: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', downgrade_reason: '' },
          },
        };
        renderOverview(d);
        $('mode-toggle-btn').onclick();
        assert.equal($('mode-switch-modal').hidden, false);
        assert.equal($('mode-modal-harness').hidden, true);
        assert.equal($('mode-modal-project-label').hidden, false);
        assert.equal($('mode-modal-scope-row').hidden, false);
        """,
        embedded=True,
    )


def test_slice_b_degraded_amber_button_modal_and_notice():
    _run_panel_node(
        r"""
        project.value = 'proj_1';
        branch.value = 'default';
        const degradedState = {
          active: 'standard',
          current_harness: 'codex',
          project_id: 'proj_1',
          active_folds_count: 0,
          harnesses: {
            antigravity: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', downgrade_reason: '' },
            claude_code: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', downgrade_reason: '' },
            codex: { configured_mode: 'enhanced', effective_mode: 'standard', source: 'harness', downgrade_reason: 'backend_unavailable' },
          },
        };
        const d = { ...structuredClone(baseOverview), mode_state: structuredClone(degradedState) };
        renderOverview(d);

        // P1-5: degraded Pro shows amber class (NOT green mode-toggle-active!)
        const btn = $('mode-toggle-btn');
        assert.equal(btn.hidden, false);
        assert.ok(btn.className.includes('mode-toggle-degraded'));
        assert.ok(!btn.className.includes('mode-toggle-active'));
        assert.equal(btn.textContent, 'Pro (Degraded)');
        assert.ok(btn.title.includes('memcard doctor'));

        // Opening modal shows explicit degradation reason + fix instruction
        btn.onclick();
        assert.equal($('mode-modal-degraded-hint').hidden, false);
        assert.ok($('mode-modal-degraded-hint').textContent.includes('background CLI / BYOK unavailable'));
        assert.ok($('mode-modal-degraded-hint').textContent.includes('memcard doctor'));

        // Live zh toggle translates both button & modal degraded hint
        $('lang-toggle').onclick();
        assert.equal(btn.textContent, '增强(降级)');
        assert.ok($('mode-modal-degraded-hint').textContent.includes('已降级'));
        assert.ok($('mode-modal-degraded-hint').textContent.includes('memcard doctor'));

        // Switching to a host that returns degraded Pro shows degraded notice instead of fake green success
        $('mode-modal-harness').value = 'claude_code';
        $('mode-modal-harness').onchange();
        assert.equal($('mode-modal-degraded-hint').hidden, true);
        window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
          if (path === '/api/v1/modes' && opt.method === 'PUT') {
            return {
              ...structuredClone(degradedState),
              harnesses: {
                ...degradedState.harnesses,
                claude_code: { configured_mode: 'enhanced', effective_mode: 'standard', source: 'harness', downgrade_reason: 'gate0_unverified' },
              },
            };
          }
          return d;
        };
        await $('mode-modal-confirm').onclick();
        assert.ok($('notice').textContent.includes('已降级'));
        assert.ok($('notice').textContent.includes('silent_cli_primary'));
        """,
        embedded=False,
    )


def test_slice_b_whitebox_mcp_drift_stale_head_rollover_pill_and_activity_stream():
    for embedded in (False, True):
        _run_panel_node(
            r"""
            project.value = 'proj_1';
            branch.value = 'default';
            const d = structuredClone(baseOverview);
            d.daemon_build_id = 'newbuild1234';
            d.mcp_build_id = 'oldbuild0000';
            d.mcp_build_drift = true;
            d.stale_head_count = 2;
            d.rollover_tickets = [];
            d.branch_context.rollover_recommended = true;
            d.branch_context.rollover_recommended_harness = 'codex';
            d.recent_activity = [
              { event_type: 'silent_fold_skipped', source_harness: 'codex', created_at: '2026-12-26T16:00:00+00:00', status: 'skip', detail: 'smart_pre_gate' },
              { event_type: 'lease_committed', source_harness: 'antigravity', created_at: '2026-12-26T15:59:00+00:00', status: 'ok', detail: 'ep_001' },
              { event_type: 'silent_fold_error', source_harness: 'claude_code', created_at: '2026-12-26T15:58:00+00:00', status: 'error', detail: 'TimeoutError' },
            ];
            renderOverview(d);

            // 1. MCP process drift banner visible in BOTH browser /ui and embedded MCP App!
            assert.equal($('mcp-drift-warning').hidden, false);
            assert.ok($('mcp-drift-warning').textContent.includes('oldbuild0000'));
            assert.ok($('mcp-drift-warning').textContent.includes('newbuild1234'));

            // 2. Stale-HEAD badge visible with unsynced count
            assert.equal($('stale-head-badge').hidden, false);
            assert.equal($('stale-head-badge').textContent, 'Stale-HEAD · 2 unsynced');

            // 3. Rollover 120K / 65% recommendation green pill visible
            assert.equal($('rollover-recommend-pill').hidden, false);
            assert.ok($('rollover-recommend-pill').textContent.includes('120K'));

            // 4. Compact white-box background activity stream shows 3 rows
            assert.equal($('bg-activity-box').hidden, false);
            assert.equal($('bg-activity-list').children.length, 3);
            assert.equal($('bg-activity-title').textContent, 'Recent Background Activity');

            // Live zh toggle updates all four white-box widgets
            $('lang-toggle').onclick();
            assert.ok($('mcp-drift-warning').textContent.includes('MCP 进程版本落后'));
            assert.equal($('stale-head-badge').textContent, 'Stale-HEAD · 2 未同步');
            assert.ok($('rollover-recommend-pill').textContent.includes('建议无损换舱'));
            assert.ok($('bg-activity-title').textContent.includes('最近后台活动'));

            // Clearing drift, stale count, rollover hint, and activity cleanly hides all four
            const clean = structuredClone(d);
            clean.mcp_build_id = 'newbuild1234';
            clean.mcp_build_drift = false;
            clean.stale_head_count = 0;
            clean.branch_context.rollover_recommended = false;
            clean.recent_activity = [];
            renderOverview(clean);
            assert.equal($('mcp-drift-warning').hidden, true);
            assert.equal($('stale-head-badge').hidden, true);
            assert.equal($('rollover-recommend-pill').hidden, true);
            assert.equal($('bg-activity-box').hidden, true);
            """,
            embedded=embedded,
        )


def test_antigravity_enhanced_subagent_inherit_displays_inherited_model():
    for embedded in (False, True):
        _run_panel_node(
            r"""
            project.value = 'proj_1';
            branch.value = 'default';
            const quotaText = () => $('quota-status').children.map(c => c.textContent).join('\n');

            // 1. Antigravity Enhanced (subagent_inherit) with captured host_model (even if BYOK exists)
            const d = structuredClone(baseOverview);
            d.can_auto_fold = false;
            d.backend_info = {
              provider: 'auto',
              active_backend: 'native_mcp',
              primary_model: 'host_native',
              primary_effort: 'follows_conversation',
              lightweight_model: 'none',
              lightweight_effort: 'none',
              available: false,
              scoped_harness: 'antigravity',
            };
            d.branch_context.current_harness = 'antigravity';
            d.branch_context.host_model = 'gemini-4-neon-xhigh';
            d.mode_state = {
              active: 'standard',
              current_harness: 'antigravity',
              project_id: 'proj_1',
              active_folds_count: 0,
              harnesses: {
                antigravity: {
                  configured_mode: 'enhanced',
                  effective_mode: 'enhanced',
                  source: 'project_harness',
                  executor: 'subagent_inherit',
                  downgrade_reason: '',
                },
                claude_code: { configured_mode: 'standard', effective_mode: 'standard', source: 'default', executor: 'silent_cli_primary', downgrade_reason: '' },
                codex: { configured_mode: 'enhanced', effective_mode: 'enhanced', source: 'project_harness', executor: 'silent_cli_primary', downgrade_reason: '' },
              },
            };
            renderOverview(d);
            assert.ok(quotaText().includes('Same-host async subagent'));
            assert.ok(quotaText().includes('memcard_folder'));
            assert.ok(quotaText().includes('inherits gemini-4-neon-xhigh'));
            assert.ok(!quotaText().includes('Host-native zero-key commit'));

            // Live ZH toggle updates fold mode line immediately
            $('lang-toggle').onclick();
            assert.ok(quotaText().includes('增强模式 · 同源异步子代理'));
            assert.ok(quotaText().includes('继承当前模型: gemini-4-neon-xhigh'));
            assert.ok(!quotaText().includes('未启用后台外调模型'));

            // Even when external BYOK is configured, Antigravity subagent_inherit still shows inherited subagent
            const byokD = structuredClone(d);
            byokD.can_auto_fold = true;
            byokD.backend_info = {
              provider: 'auto',
              active_backend: 'byok_http',
              primary_model: 'deepseek-chat',
              primary_effort: 'provider_default',
              lightweight_model: 'deepseek-chat',
              lightweight_effort: 'provider_default',
              available: true,
              scoped_harness: 'antigravity',
            };
            renderOverview(byokD);
            assert.ok(quotaText().includes('继承当前模型: gemini-4-neon-xhigh'));
            assert.ok(!quotaText().includes('deepseek-chat'));

            // 2. Fresh 0-turn Antigravity window with empty host_model falls back cleanly
            const emptyModelD = structuredClone(d);
            emptyModelD.branch_context.host_model = '';
            renderOverview(emptyModelD);
            assert.ok(quotaText().includes('继承当前会话模型'));
            assert.ok(!quotaText().includes('继承当前模型:'));

            // 3. Antigravity Standard mode shows Host-native zero-key + captured model
            const stdD = structuredClone(d);
            stdD.mode_state.harnesses.antigravity.configured_mode = 'standard';
            stdD.mode_state.harnesses.antigravity.effective_mode = 'standard';
            renderOverview(stdD);
            assert.ok(quotaText().includes('宿主原生免 Key 封包'));
            assert.ok(quotaText().includes('当前模型: gemini-4-neon-xhigh'));

            // 4. Codex Enhanced (silent_cli_primary) keeps external CLI driver line intact
            const codexD = structuredClone(d);
            codexD.can_auto_fold = true;
            codexD.branch_context.current_harness = 'codex';
            codexD.branch_context.host_model = 'gpt-6.3-astra';
            codexD.mode_state.current_harness = 'codex';
            codexD.backend_info = {
              provider: 'auto',
              active_backend: 'codex_cli',
              primary_model: 'gpt-6.3-astra',
              primary_effort: 'low',
              lightweight_model: 'gpt-6.3-astra',
              lightweight_effort: 'low',
              available: true,
              scoped_harness: 'codex',
            };
            renderOverview(codexD);
            assert.ok(quotaText().includes('codex_cli'));
            assert.ok(quotaText().includes('Pro: gpt-6.3-astra (low)'));
            """,
            embedded=embedded,
        )
