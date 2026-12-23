"""Offline semantic gate and primary packing regressions."""
from unittest.mock import AsyncMock
import json

import httpx
import pytest

from episodic_ctx.config import AppConfig, OrchestrationConfig, StorageConfig, load_config
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.gatekeeper.async_llm import AsyncLLMGatekeeper
from episodic_ctx.models import Turn
from episodic_ctx.replay import run_offline_replay


def gate(**kwargs):
    cfg = OrchestrationConfig(gatekeeper_mode="semantic_llm", **kwargs)
    client = AsyncMock()
    client.chat_json.return_value = {"is_close": False}
    return AsyncLLMGatekeeper(llm_client=client, endpoint=AppConfig().models.gatekeeper, orchestration=cfg)


def turns(n, tokens=50, io=0):
    return [Turn(session_id="s", turn_id=i, user_content=f"issue{i}", assistant_content="pending",
                 prose_token_estimate=tokens, io_token_estimate=io) for i in range(1, n+1)]


@pytest.mark.parametrize("n,tokens", [(3, 50), (4, 50), (3, 200), (6, 200)])
async def test_continuous_pressure(n, tokens):
    g = gate(safety_turn_limit=4, safety_token_limit=500)
    d = await g.evaluate(active_turns=turns(n, tokens))
    assert not d.should_fold
    system, prompt = g.llm_client.chat_json.await_args.args[1]
    assert f"轮数压力={n/4:.4f}" in system["content"]
    assert f"正文压力={n*tokens/500:.4f}" in system["content"]
    assert prompt["content"].count("--- Turn") == 3


async def test_compacted_tools_do_not_force_a_cut():
    g = gate(context_window_tokens=2000)
    active = turns(3, io=5000)
    assert not (await g.evaluate(active_turns=active, context_tokens=1799)).should_fold
    assert "正文 150 Token" in g.llm_client.chat_json.await_args.args[1][0]["content"]
    assert (await g.evaluate(active_turns=active)).trigger_source == "safety_guardrail"
    assert (await g.evaluate(active_turns=turns(1), context_tokens=1800)).should_fold
    assert g.llm_client.chat_json.await_count == 1


async def test_shift_and_malformed_flags():
    g = gate()
    g.llm_client.chat_json.return_value = {"topic_shift": True}
    d = await g.evaluate(active_turns=turns(3))
    assert d.should_fold and d.topic_shift and not d.is_close
    g.llm_client.chat_json.return_value = {"is_close": "false"}
    with pytest.raises(ValueError):
        await g.evaluate(active_turns=turns(3))


async def test_emergency_detox():
    g = gate(context_window_tokens=2000)
    active = turns(2)
    active[0].assistant_content = "x" * 900
    active[1].user_content = "作废重来"
    g.llm_client.chat_json.side_effect = TimeoutError
    d = await g.evaluate(active_turns=active, context_tokens=1900)
    assert d.should_fold and d.draft_invalidated and not d.is_close


@pytest.mark.parametrize("emergency", [True, False])
async def test_engine_semantic_route(tmp_path, emergency):
    cfg = AppConfig(storage=StorageConfig(root_dir=tmp_path, sqlite_path=tmp_path/"index.db"))
    cfg.orchestration = OrchestrationConfig(gatekeeper_mode="semantic_llm", context_window_tokens=2000)
    cfg.models.primary.model = "packer"
    cfg.models.gatekeeper.model = "judge"
    calls = []

    def mock(request):
        body = json.loads(request.content)
        calls.append(body["model"])
        if body["model"] == "judge":
            data = {"topic_shift": True}
        else:
            assert "副作用" in body["messages"][0]["content"]
            data = {"topic": "test", "confirmed": ["ok"]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(mock))
    try:
        if emergency:
            payload = {"messages": [{"role": "system", "content": "x"*7300},
                                    {"role": "user", "content": "go"}]}
            req = await engine.prepare_request(payload, explicit_session_header="s")
            await engine.schedule_post_turn(session_id="s", user_content="go", assistant_content_raw="ok", prepared=req)
            assert calls == ["packer"]
            assert not engine.repo.get_active_turns("s")
        else:
            for i in range(3):
                req = await engine.prepare_request({"messages": [{"role": "user", "content": str(i)}]},
                                                   explicit_session_header="s")
                await engine.schedule_post_turn(session_id="s", user_content=str(i), assistant_content_raw="ok", prepared=req)
            assert calls == ["judge", "packer"]
            assert [t.turn_id for t in engine.repo.get_active_turns("s")] == [3]
    finally:
        await engine.aclose()


async def test_offline_semantic_replay(tmp_path):
    path = tmp_path/"mock.jsonl"
    path.write_text("\n".join(json.dumps(dict(user=u, assistant="ok")) for u in
                                ["a"]*14 + ["定稿"]), encoding="utf8")
    report = await run_offline_replay(path, semantic=True)
    assert report.routing == {"primary": 1}
    assert report.errors == 0 and report.archive_matches == 15


def test_compatibility():
    from pathlib import Path
    assert OrchestrationConfig().gatekeeper_mode == "async_llm"
    cfg = load_config(Path(__file__).resolve().parents[1]/"config.example.yaml", env_file=None)
    assert cfg.orchestration.gatekeeper_mode == "semantic_llm"
