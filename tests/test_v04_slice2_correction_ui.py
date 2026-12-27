"""Pure-DOM frontend contract & Node sandbox tests for v0.4.0 Slice 2 Corrections & Canon Sync UI."""

from __future__ import annotations

import json
import subprocess

from episodic_ctx.daemon.routes_ui import UI_PANEL_PATH


def _run_panel_node(test_js: str, *, embedded: bool = False, initial_lang: str = "en") -> None:
    html = UI_PANEL_PATH.read_text("utf-8")
    script = html.split("<script>")[1].split("</script>")[0]
    mode_attr = "mcp-app" if embedded else "http"
    harness_js = f"""
const assert = require('node:assert/strict');
const nodes = new Map();
function makeNode(id) {{
  return {{
    id, tagName: id, style:{{}}, children:[], options:[], hidden:false, value:'', textContent:'',
    disabled:false, checked:false, title:'', className:'', placeholder:'',
    append(...xs){{ this.children.push(...xs); }},
    replaceChildren(...xs){{ this.children=[...xs]; this.options=[]; }},
    add(o){{ this.options.push(o); if(!this.value) this.value=o.value; }},
    querySelector(){{ return null; }},
  }};
}}
function walk(node, out = []) {{
  out.push(node);
  for (const ch of node.children || []) walk(ch, out);
  return out;
}}
function findBtn(root, label) {{
  return walk(root).find(n => n.tagName === 'button' && n.textContent === label);
}}
function allText(root) {{
  return walk(root).map(n => n.textContent || '').filter(Boolean).join(' | ');
}}
const listeners = new Map();
global.document = {{
  visibilityState: 'visible',
  documentElement: {{ lang: {json.dumps(initial_lang)}, dataset: {{ memcardMode: {json.dumps(mode_attr)} }} }},
  getElementById(id) {{ if (!nodes.has(id)) nodes.set(id, makeNode(id)); return nodes.get(id); }},
  createElement(tag) {{ return makeNode(tag); }},
  querySelectorAll() {{ return [...nodes.values()]; }},
  addEventListener(ev, fn) {{ listeners.set(ev, fn); }},
}};
for (const hiddenId of ['rename-controls', 'bootstrap-panel', 'delete-project-modal', 'mode-switch-modal']) {{
  global.document.getElementById(hiddenId).hidden = true;
}}
global.Option = function(text, value) {{ this.text = text; this.value = value ?? text; }};
const storage = new Map([['memcard_lang', {json.dumps(initial_lang)}]]);
global.localStorage = {{
  getItem(k) {{ return storage.has(k) ? storage.get(k) : null; }},
  setItem(k, v) {{ storage.set(k, String(v)); }},
}};
global.navigator = {{ language: {json.dumps("zh-CN" if initial_lang == "zh" else "en-US")} }};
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
  // Flush initial boot request('/projects') before each scenario sets up its mocks.
  await new Promise(r => setTimeout(r, 5));
  const baseOverview = {{
    project_id: 'proj_1',
    display_name: 'Demo',
    canonical_root: 'D:\\\\Demo',
    git_branch: 'default',
    branch_dir: 'default_abc123',
    budget_tier: 'balanced',
    pinned_canon: '- Use Alpha for cache',
    pinned_sha256: 'p0',
    global_canon: '',
    global_canon_sha256: 'g0',
    head_text: 'Working on demo',
    head_sha256: 'h0',
    tasks_sha256: 't0',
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


def test_slice2_panel_six_gates_and_dom_structure():
    html = UI_PANEL_PATH.read_text("utf-8")
    for banned in ("innerHTML", "http://", "https://", "prompt(", ".classList", ".setAttribute("):
        assert banned not in html, f"Banned token found in panel.html: {banned}"
    assert html.count("setInterval(") == 1
    assert html.count("window.setInterval(pollOverview,5000)") == 1
    for dom_id in (
        'id="canon-conflicts-banner"',
        'id="corrections-section"',
        'id="title-corrections"',
        'id="corr-active-badge"',
        'id="corr-conflict-badge"',
        'id="corr-pending-badge"',
        'id="corr-toggle-composer"',
        'id="correction-composer"',
        'id="corr-action"',
        'id="corr-scope"',
        'id="corr-old"',
        'id="corr-new"',
        'id="corr-quote"',
        'id="corr-pending-link"',
        'id="corr-submit-btn"',
        'id="corr-cancel-btn"',
        'id="corrections-pending-box"',
        'id="corrections-list"',
        'id="corrections-blocked-hint"',
        'id="corrections-history-details"',
    ):
        assert dom_id in html
    assert (
        html.index('id="pinned-canon-panel"')
        < html.index('id="corrections-section"')
        < html.index('id="rollover-section"')
        < html.index('id="branch-head-panel"')
    )


def test_slice2_graceful_fallback_and_composer_validation_and_actions():
    _run_panel_node(
        r"""
        const calls = [];
        let corrPayload = {
          correction_seq: 0,
          active: [],
          history: [],
          pending_inputs: [],
          canon_conflicts: [],
          canon_sync_proposals: [],
          active_corrections_count: 0,
          conflicted_corrections_count: 0,
          canon_conflicts_count: 0,
          pending_inputs_count: 0,
          stale_publish_blocked_count: 0,
        };
        const makeOverview = () => ({
          ...structuredClone(baseOverview),
          correction_seq: corrPayload.correction_seq,
          active_corrections_count: corrPayload.active_corrections_count,
          conflicted_corrections_count: corrPayload.conflicted_corrections_count,
          canon_conflicts_count: corrPayload.canon_conflicts_count,
          pending_inputs_count: corrPayload.pending_inputs_count,
          stale_publish_blocked_count: corrPayload.stale_publish_blocked_count,
          canon_sync_proposals: corrPayload.canon_sync_proposals,
        });
        window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
          const body = opt.body ? JSON.parse(opt.body) : null;
          calls.push({ path, method: opt.method || 'GET', body });
          if (path.endsWith('/corrections') && (!opt.method || opt.method === 'GET')) {
            return structuredClone(corrPayload);
          }
          if (path.endsWith('/corrections') && opt.method === 'POST') {
            corrPayload = {
              ...corrPayload,
              correction_seq: corrPayload.correction_seq + 1,
              active_corrections_count: 1,
              active: [{
                correction_id: 'corr_001',
                seq: corrPayload.correction_seq + 1,
                scope: body.scope,
                action: body.action,
                status: 'active',
                invalidated_claim: body.invalidated_claim,
                replacement_claim: body.replacement_claim,
                verbatim_quote: body.verbatim_quote || '',
                canon_conflict: 0,
              }],
              history: [{
                correction_id: 'corr_001',
                seq: corrPayload.correction_seq + 1,
                scope: body.scope,
                action: body.action,
                status: 'active',
                invalidated_claim: body.invalidated_claim,
                replacement_claim: body.replacement_claim,
                verbatim_quote: body.verbatim_quote || '',
                canon_conflict: 0,
              }],
            };
            return { correction: corrPayload.active[0], ...structuredClone(corrPayload) };
          }
          if (path.includes('/overview')) return makeOverview();
          return {};
        };

        // 1. Pre-Slice1 backend (no correction_seq): gracefully hidden, 0 extra requests
        project.value = 'proj_1';
        branch.value = 'default';
        base = '/projects/proj_1';
        renderOverview(structuredClone(baseOverview));
        await Promise.resolve();
        assert.equal($('corrections-section').hidden, true);
        assert.equal(calls.length, 0);

        // 2. Slice1+ backend: section visible, composer toggle pauses auto-follow
        follow.checked = true;
        renderOverview(makeOverview());
        await new Promise(r => setTimeout(r, 10));
        assert.equal($('corrections-section').hidden, false);
        assert.equal(canFollow(), true);
        $('corr-toggle-composer').onclick();
        assert.equal($('correction-composer').hidden, false);
        assert.equal(canFollow(), false);

        // 3. Replace validation requires old & new; Invalidate hides new & sends null
        $('corr-action').value = 'replace';
        $('corr-action').onchange();
        $('corr-old').value = 'alpha';
        $('corr-new').value = '';
        await $('corr-submit-btn').onclick();
        assert.ok($('notice').textContent.includes('Replacement claim is required'));
        assert.equal(calls.filter(c => c.method === 'POST').length, 0);

        $('corr-action').value = 'invalidate';
        $('corr-action').onchange();
        assert.equal($('corr-new').hidden, true);
        assert.equal($('corr-new').disabled, true);
        $('corr-old').value = 'alpha';
        $('corr-quote').value = 'alpha is wrong';
        await $('corr-submit-btn').onclick();
        const postCall = calls.find(c => c.method === 'POST' && c.path.endsWith('/corrections'));
        assert.deepEqual(postCall.body, {
          action: 'invalidate',
          invalidated_claim: 'alpha',
          replacement_claim: null,
          scope: 'branch',
          base_seq: 0,
          verbatim_quote: 'alpha is wrong',
        });
        assert.equal($('correction-composer').hidden, true);
        assert.ok(allText($('corrections-list')).includes('Invalidated (no replacement confirmed yet)'));
        """,
        embedded=False,
    )


def test_slice2_conflicts_canon_sync_pending_inputs_and_bilingual_switch():
    _run_panel_node(
        r"""
        const calls = [];
        let canonText = '- Use Alpha for cache';
        let canonSha = 'sha_v1';
        let corrPayload = {
          correction_seq: 4,
          active: [
            {
              correction_id: 'corr_active',
              seq: 2,
              scope: 'branch',
              action: 'replace',
              status: 'active',
              invalidated_claim: 'Alpha',
              replacement_claim: 'Beta',
              verbatim_quote: 'Replace Alpha with Beta',
              canon_conflict: 1,
            },
            {
              correction_id: 'corr_c1',
              seq: 3,
              scope: 'branch',
              action: 'replace',
              status: 'conflicted',
              invalidated_claim: 'cache_ttl',
              replacement_claim: '60s',
              verbatim_quote: 'Window 1 says 60s',
              canon_conflict: 0,
            },
            {
              correction_id: 'corr_c2',
              seq: 4,
              scope: 'branch',
              action: 'replace',
              status: 'conflicted',
              invalidated_claim: 'cache_ttl',
              replacement_claim: '300s',
              verbatim_quote: 'Window 2 says 300s',
              canon_conflict: 1,
            },
          ],
          history: [
            {
              correction_id: 'corr_old',
              seq: 1,
              scope: 'branch',
              action: 'replace',
              status: 'superseded',
              invalidated_claim: 'Legacy',
              replacement_claim: 'Alpha',
              verbatim_quote: 'Legacy -> Alpha',
              canon_conflict: 0,
            },
          ],
          pending_inputs: [
            {
              pending_id: 'pend_abcdef1234',
              input_text: 'Wait, do not use Alpha anymore',
            },
          ],
          canon_conflicts: [
            { correction_id: 'corr_active', invalidated_claim: 'Alpha', status: 'active' },
            { correction_id: 'corr_c2', invalidated_claim: 'cache_ttl', status: 'conflicted' },
          ],
          canon_sync_proposals: [
            { correction_id: 'corr_active', old: 'Alpha', new: 'Beta', expected_sha256: 'sha_v1' },
          ],
          active_corrections_count: 1,
          conflicted_corrections_count: 2,
          canon_conflicts_count: 2,
          pending_inputs_count: 1,
          stale_publish_blocked_count: 2,
        };
        const makeOverview = () => ({
          ...structuredClone(baseOverview),
          pinned_canon: canonText,
          pinned_sha256: canonSha,
          correction_seq: corrPayload.correction_seq,
          active_corrections_count: corrPayload.active_corrections_count,
          conflicted_corrections_count: corrPayload.conflicted_corrections_count,
          canon_conflicts_count: corrPayload.canon_conflicts_count,
          pending_inputs_count: corrPayload.pending_inputs_count,
          stale_publish_blocked_count: corrPayload.stale_publish_blocked_count,
          canon_sync_proposals: corrPayload.canon_sync_proposals,
        });

        let forceSync409 = false;
        window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
          const body = opt.body ? JSON.parse(opt.body) : null;
          calls.push({ path, method: opt.method || 'GET', body });
          if (path.endsWith('/corrections') && (!opt.method || opt.method === 'GET')) {
            return structuredClone(corrPayload);
          }
          if (path.endsWith('/sync-canon') && opt.method === 'POST') {
            if (forceSync409) throw new Error('HTTP 409: {"detail":"Edit the compound rule manually"}');
            canonText = '- Use Beta for cache';
            canonSha = 'sha_v2';
            corrPayload.canon_sync_proposals = [];
            corrPayload.canon_conflicts = corrPayload.canon_conflicts.filter(x => x.correction_id !== 'corr_active');
            corrPayload.canon_conflicts_count = corrPayload.canon_conflicts.length;
            return structuredClone(corrPayload);
          }
          if (path.endsWith('/confirm') && opt.method === 'POST') {
            corrPayload.correction_seq += 1;
            corrPayload.active = corrPayload.active.filter(x => x.correction_id !== 'corr_c2');
            const chosen = corrPayload.active.find(x => x.correction_id === 'corr_c1');
            chosen.status = 'active';
            corrPayload.conflicted_corrections_count = 0;
            corrPayload.active_corrections_count = 2;
            return structuredClone(corrPayload);
          }
          if (path.endsWith('/retract') && opt.method === 'POST') {
            corrPayload.correction_seq += 1;
            corrPayload.active = corrPayload.active.filter(x => x.correction_id !== 'corr_active');
            corrPayload.active_corrections_count = corrPayload.active.length;
            return structuredClone(corrPayload);
          }
          if (path.endsWith('/pending-inputs') && opt.method === 'DELETE') {
            corrPayload.pending_inputs = [];
            corrPayload.pending_inputs_count = 0;
            return { cleared: 1 };
          }
          if (path.includes('/overview')) return makeOverview();
          return {};
        };

        project.value = 'proj_1';
        branch.value = 'default';
        base = '/projects/proj_1';
        renderOverview(makeOverview());
        await new Promise(r => setTimeout(r, 10));

        // Conflicted items sorted first and highlighted; badges & blocked hint & history visible
        assert.equal($('corr-active-badge').textContent, '1 active');
        assert.equal($('corr-conflict-badge').textContent, '2 conflict');
        assert.equal($('corr-pending-badge').textContent, '1 pending');
        assert.equal($('corrections-list').children[0].className, 'corr-item corr-item-conflicted');
        assert.equal($('corrections-blocked-hint').hidden, false);
        assert.ok($('corrections-blocked-hint').textContent.includes('2'));
        assert.equal($('corrections-history-details').hidden, false);

        // Canon conflict banner shows Sync Canon for active proposal AND unresolved warning for conflicted item
        const bannerText = allText($('canon-conflicts-banner'));
        assert.ok(bannerText.includes('Alpha') && bannerText.includes('Beta'));
        assert.ok(bannerText.includes('cache_ttl'));

        // Prefill from pending input links pending_id cleanly, then Clear Pending calls DELETE
        const prefillBtn = findBtn($('corrections-pending-box'), 'Prefill Form');
        assert.ok(prefillBtn);
        prefillBtn.onclick();
        assert.equal($('correction-composer').hidden, false);
        assert.equal($('corr-pending-link').hidden, false);
        assert.ok($('corr-quote').value.includes('do not use Alpha'));
        $('corr-cancel-btn').onclick();

        const clearBtn = findBtn($('corrections-pending-box'), 'Clear Pending');
        await clearBtn.onclick();
        assert.ok(calls.some(c => c.method === 'DELETE' && c.path.endsWith('/pending-inputs')));
        assert.equal($('corrections-pending-box').hidden, true);

        // 409 compound rule shows friendly manual edit guidance
        forceSync409 = true;
        const syncBtn1 = findBtn($('canon-conflicts-banner'), 'Sync Canon');
        await syncBtn1.onclick();
        assert.ok($('notice').textContent.includes('pinned_canon.md manually'));

        // Successful one-click Sync Canon sends expected_sha256 + base_seq
        forceSync409 = false;
        const syncBtn2 = findBtn($('canon-conflicts-banner'), 'Sync Canon');
        await syncBtn2.onclick();
        const syncCall = calls.filter(c => c.path.endsWith('/sync-canon')).at(-1);
        assert.deepEqual(syncCall.body, { expected_sha256: 'sha_v1', base_seq: 4 });
        assert.equal($('pinned-canon-editor').value, '- Use Beta for cache');

        // Confirm conflicted item
        const confirmBtn = findBtn($('corrections-list'), 'Confirm This');
        assert.ok(confirmBtn);
        await confirmBtn.onclick();
        assert.ok(calls.some(c => c.path.endsWith('/confirm') && c.method === 'POST'));
        assert.equal($('corr-conflict-badge').hidden, true);

        // Retract active item
        const retractBtn = findBtn($('corrections-list'), 'Retract');
        assert.ok(retractBtn);
        await retractBtn.onclick();
        assert.ok(calls.some(c => c.path.endsWith('/retract') && c.method === 'POST'));

        // Bilingual toggle zh <-> en updates all correction headings & labels immediately
        $('lang-toggle').onclick();
        assert.equal($('title-corrections').textContent, '跨卡纠错管理');
        assert.equal($('corr-opt-invalidate').textContent, '仅作废（无替代值）');
        assert.equal($('corr-submit-btn').textContent, '提交纠错');
        """,
        embedded=False,
    )


def test_slice2_snapshot_tasks_digest_and_global_card_instance_identity():
    _run_panel_node(
        r"""
        const calls = [];
        window.MEMCARD_BRIDGE.request = async (path, opt = {}) => {
          const body = opt.body ? JSON.parse(opt.body) : null;
          calls.push({ path, method: opt.method || 'GET', body });
          if (path.startsWith('/api/v1/global/overview')) return {
            canon: { text: '', sha256: 'g0' },
            tasks: [],
            auto_events: [],
            cards: [{
              card_id: 'gc_007',
              instance_id: 'inst-uuid-77',
              revision: 4,
              scope: 'engineering',
              topic: 'Demo global',
              confirmed: ['fact'],
              constraints: [],
              rejected: [],
              open_questions: [],
              entities: [],
            }],
          };
          if (path.includes('/overview')) return structuredClone(baseOverview);
          return { head_text: 'updated', head_sha256: 'h1', tasks: [], tasks_sha256: 't1', removed: true };
        };
        project.value = 'proj_1';
        branch.value = 'default';
        base = '/projects/proj_1';
        renderOverview(structuredClone(baseOverview));

        // PUT /snapshot with tasks sends both expected_sha256 and expected_tasks_sha256
        await save(br + '/snapshot', { head_text: 'next', tasks: ['t1'] }, 'PUT');
        const snapCall = calls.find(c => c.path.endsWith('/snapshot') && c.method === 'PUT');
        assert.equal(snapCall.body.expected_sha256, 'h0');
        assert.equal(snapCall.body.expected_tasks_sha256, 't0');

        // Global card PUT/DELETE pass expected_instance_id & expected_revision
        renderGlobalHub({
          canon: { text: '', sha256: 'g0' },
          tasks: [],
          auto_events: [],
          cards: [{
            card_id: 'gc_007',
            instance_id: 'inst-uuid-77',
            revision: 3,
            scope: 'engineering',
            topic: 'Demo global',
            confirmed: ['fact'],
            constraints: [],
            rejected: [],
            open_questions: [],
            entities: [],
          }],
        });
        const saveGlobalBtn = findBtn($('gh-cards-list'), 'Save Card');
        assert.ok(saveGlobalBtn);
        await saveGlobalBtn.onclick();
        const putGlobal = calls.find(c => c.path === '/api/v1/global/cards/gc_007' && c.method === 'PUT');
        assert.equal(putGlobal.body.expected_revision, 3);
        assert.equal(putGlobal.body.expected_instance_id, 'inst-uuid-77');

        const delGlobalBtn = findBtn($('gh-cards-list'), 'Erase Card');
        assert.ok(delGlobalBtn);
        await delGlobalBtn.onclick();
        const delGlobal = calls.find(c => c.path.startsWith('/api/v1/global/cards/gc_007?') && c.method === 'DELETE');
        assert.ok(delGlobal.path.includes('expected_revision=4'));
        assert.ok(delGlobal.path.includes('expected_instance_id=inst-uuid-77'));
        """,
        embedded=True,
    )
