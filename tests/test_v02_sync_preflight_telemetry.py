import json
import random
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from episodic_ctx.builder.stream_filter import HiddenTagStreamFilter, GATE, preflight_spec
from episodic_ctx.cli import app
from episodic_ctx.config import AppConfig, StorageConfig
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.proxy.server import create_app
from episodic_ctx.replay import read_pairs
from episodic_ctx.sync import denoise_system_prompt


def msg(text, role="user"):
    return {"role": role, "content": text}


@pytest.fixture
async def proxy(tmp_path):
    seen = []

    def respond(req):
        payload = json.loads(req.content)
        seen.append(payload)
        system = payload["messages"][0]["content"]
        if "Single-Pass Episode" in system:
            text = json.dumps({"topic": "card", "confirmed": ["fact"]})
        elif "episodic_preflight" in system:
            text = "<episodic_preflight>check</episodic_preflight>  answer"
        else:
            text = "answer"
        if payload.get("stream"):
            chunks = [json.dumps({"choices": [{"delta": {"content": c}}]}) for c in text]
            return httpx.Response(200, text="".join(f"data: {c}\n\n" for c in chunks + ["[DONE]"]))
        return httpx.Response(200, json={"choices": [{"message": msg(text, "assistant")}]})

    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path, sqlite_path=tmp_path / "index.db"))
    cfg.orchestration.gatekeeper_mode = "manual_only"
    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(respond))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(cfg, engine=engine)),
                                 base_url="http://test") as client:
        async def send(messages, headers=None, stream=False):
            result = await client.post("/v1/chat/completions", headers=headers,
                                       json={"messages": messages, "stream": stream})
            await engine.wait_for_background_tasks()
            assert result.status_code == 200 and "X-Episodic-Fallback" not in result.headers
            return result

        yield engine, send, seen
    await engine.aclose()


async def test_dynamic_system_timestamp_fingerprint_stability(proxy):
    _, send, _ = proxy
    history, ids = [], set()
    for i in range(5):
        history.append(msg(str(i)))
        result = await send([msg(f"base 2025-01-0{i+1}T05:00:00Z\nRequest-ID: {i}", "system"), *history])
        ids.add(result.headers["X-Episodic-Session-Id"])
        history.append(msg("answer", "assistant"))
    assert len(ids) == 1
    assert denoise_system_prompt("a 2025/01/10 10:25 00000000-aaaa-bbbb-1111-123456789abc") == "a"


async def test_prefix_diff_regenerate_rollback_and_synthetic_command_filter(proxy):
    engine, send, _ = proxy
    history = [msg("first"), msg("answer", "assistant")]
    sid = (await send(history + [msg("second")])).headers["X-Episodic-Session-Id"]
    regen = await send(history + [msg("second")])
    assert regen.headers["X-Episodic-Sync-Action"] == "rollback_active"
    history += [msg("second"), msg("answer", "assistant")]
    for command in ("/cards", "/status"):
        response = await send(history + [msg(command)])
        history += [msg(command), response.json()["choices"][0]["message"]]
    result = await send(history + [msg("third")])
    assert "X-Episodic-Sync-Action" not in result.headers
    assert [t.user_content for t in engine.repo.get_all_turns(sid)] == ["first", "second", "third"]


async def test_prefix_diff_edit_and_branch_forks_and_reattaches_cleanly(proxy):
    engine, send, _ = proxy
    history = []
    for user in ("a", "b", "c"):
        response = await send(history + [msg(user)])
        parent = response.headers["X-Episodic-Session-Id"]
        history.extend([msg(user), msg("answer", "assistant")])
        if user != "b":
            await engine.manual_fold(parent)
    before = engine.ledger.load_cards(parent)
    engine.ledger.save_pinned_canon(parent, "rule")
    history = history[:4]
    for i in range(3):
        response = await send(history + [msg(f"edit{i}")])
        if not i:
            child = response.headers["X-Episodic-Session-Id"]
            assert child.startswith(parent + "__b") and response.headers["X-Episodic-Sync-Action"] == "forked_branch"
        assert response.headers["X-Episodic-Session-Id"] == child
        history.extend([msg(f"edit{i}"), msg("answer", "assistant")])
    assert len(engine.repo.list_sessions()) == 2 and engine.ledger.load_cards(parent) == before
    assert engine.ledger.load_pinned_canon(child) == "rule"
    assert engine.ledger.load_raw_archive(child, "ep_001")[0].session_id == child
    assert [t.turn_id for t in engine.repo.get_active_turns(child)] == [2, 3, 4, 5]


async def test_hidden_tag_stream_filter_preflight_gate_and_fail_open(proxy):
    engine, send, _ = proxy
    f = HiddenTagStreamFilter([preflight_spec(500), GATE])
    text = "<episodic_preflight>rules</episodic_preflight>\n answer<episodic_gate>{}</episodic_gate>"
    rng = random.Random(10)
    result = ""
    while text:
        n = rng.randint(1, 3)
        result += f.feed(text[:n])
        text = text[n:]
    assert result + f.finalize() == "answer" and f.extracted_tags == {"preflight": "rules", "gate": "{}"}
    invalid = "<episodic_preflight>" + "x"*501
    assert f.feed(invalid) == invalid
    engine.config.orchestration.preflight_mode = "on"
    response = await send([msg("hello")], {"X-Episodic-Session-Id": "test"}, stream=True)
    assert "check" not in response.text
    assert engine.repo.get_all_turns("test")[0].assistant_content == "answer"
    assert engine.repo.list_audit_events("test", event_type="preflight_audit")[0]["payload"]["text"] == "check"


async def test_profile_switching_telemetry_headers_and_status_command(proxy):
    engine, send, seen = proxy
    headers = {"X-Episodic-Session-Id": "test", "X-Episodic-Profile": "creative"}
    await send([msg("/pin add rule")], headers)
    result = await send([msg("hello")], headers)
    assert "episodic_preflight" in seen[-1]["messages"][0]["content"]
    assert result.json()["choices"][0]["message"]["content"] == "answer"
    for key in ("Session-Id", "Profile", "Cards-Count", "Active-Turns", "Prompt-Tokens", "Saved-Pct",
                "Cache-Prefix-Hit", "In-Flight-Fold"):
        assert "X-Episodic-" + key in result.headers
    assert (await send([msg("next")], headers)).headers["X-Episodic-Cache-Prefix-Hit"] == "true"
    assert "creative" in (await send([msg("/status")], headers)).text
    headers["X-Episodic-Profile"] = "engineering"
    assert (await send([msg("code")], headers)).headers["X-Episodic-Profile"] == "engineering"
    assert len(engine.repo.get_all_turns("test")) == 3


def test_cli_dry_run_replay_on_real_dialogue_b(replay_72: Path, engineering_transcript: Path):
    result = CliRunner().invoke(app, ["replay", str(replay_72), "--profile", "general", "--dry-run"])
    assert result.exit_code == 0, result.exception
    assert "72" in result.output and "Saved" in result.output
    assert next(read_pairs(engineering_transcript))[0]

async def test_engineering_replay_sample_includes_tool_outputs(tmp_path, engineering_transcript: Path):
    from episodic_ctx.replay import _records, run_offline_replay
    transcript = engineering_transcript
    _, _, tools = next(_records(transcript))
    assert len(tools) >= 2 and sum(len(m.get("content") or "") for m in tools) > 1500
    assert tools[0]["tool_calls"][0]["id"] == tools[1]["tool_call_id"]
    report = await run_offline_replay(transcript, profile="engineering", max_turns=5)
    assert report.total_turns == 5 and report.token_reduction_pct > 0
    path = tmp_path / "repeat.jsonl"
    path.write_text((json.dumps({"user": "again", "assistant": "reply"}) + "\n") * 12, encoding="utf-8")
    report = await run_offline_replay(path)
    assert report.total_turns == 12 and report.episodes_folded == 1


async def test_default_profile_applies_to_backfill_and_unfold_preserves_history(proxy):
    engine, send, _ = proxy
    engine.config.orchestration.default_profile = "creative"
    history = [msg("first"), msg("answer", "assistant")]
    result = await send(history + [msg("second")])
    assert result.headers["X-Episodic-Profile"] == "creative"
    sid = result.headers["X-Episodic-Session-Id"]
    await engine.manual_fold(sid)
    history.extend([msg("second"), msg("answer", "assistant"), msg("/unfold ep_001 check")])
    response = await send(history)
    history.append(response.json()["choices"][0]["message"])
    followup = await send(history + [msg("next")])
    assert "X-Episodic-Sync-Action" not in followup.headers
    assert engine.repo.get_active_turns(sid)[0].user_content == "check"
