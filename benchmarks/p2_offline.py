"""Reproducible offline P2 benchmark. Run with the project's virtualenv."""
import asyncio
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import httpx

from episodic_ctx.builder.recall import recall_cold_cards
from episodic_ctx.config import AppConfig, StorageConfig
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.models import EpisodeCard, Turn
from episodic_ctx.proxy.server import create_app


def cards():
    return [EpisodeCard(session_id="dense", episode_id=f"ep_{i:03}", turn_range=(i, i),
                        topic=f"phase {i}", confirmed=["确认采用独立事务" * 96],
                        entities=["CacheRouter"] if i == 2 else [], raw_pointer="archive",
                        token_estimate=600, consolidator_model="mock") for i in range(1, 46)]


def summary(samples):
    samples = sorted(samples)
    return dict(n=len(samples), median_ms=round(median(samples), 4),
                p95_ms=round(samples[(len(samples)*95-1)//100], 4), max_ms=round(samples[-1], 4))


def measure(fn, n):
    fn()
    samples = []
    for _ in range(n):
        start = perf_counter_ns()
        fn()
        samples.append((perf_counter_ns()-start)/1e6)
    return summary(samples)


async def overlap(engine, client, started, sid):
    started.clear()
    engine.repo.append_turn(sid, "first", "answer")
    pending = asyncio.create_task(engine.manual_fold(sid))
    await asyncio.wait_for(started.wait(), 3)
    samples = []
    for i in range(3):
        start = perf_counter_ns()
        response = await client.post("/v1/chat/completions", headers={"X-Episodic-Session-Id": sid},
                                     json={"messages": [{"role": "user", "content": f"next {i}"}]})
        samples.append(round((perf_counter_ns()-start)/1e6, 4))
        assert response.status_code == 200 and "X-Episodic-Fallback" not in response.headers
        assert not pending.done()
    await pending
    await engine.wait_for_background_tasks()
    assert [t.turn_id for t in engine.repo.get_active_turns(sid)] == [2, 3, 4]
    return samples


async def benchmark(root):
    started = asyncio.Event()

    async def upstream(request):
        messages = json.loads(request.content)["messages"]
        if "Single-Pass Episode" in messages[0]["content"]:
            started.set()
            await asyncio.sleep(0.5)
            text = json.dumps({"episode": {"topic": "benchmark", "confirmed": ['answer [T1] "answer"']}})
        else:
            text = "ok"
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}]})

    cfg = AppConfig(storage=StorageConfig(root_dir=root/"sessions", sqlite_path=root/"db"))
    cfg.orchestration.min_turns_before_fold = 10
    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(upstream))
    try:
        corpus = cards()
        cold = corpus[:30]
        def search():
            result = recall_cold_cards("CacheRouter", cold)
            assert result == [cold[1]]
        out = {"bm25": measure(search, 31)}
        engine.repo.get_or_create_session("dense")
        out["session_read"] = measure(lambda: engine.repo.get_session("dense"), 101)
        for card in corpus:
            turn = Turn(session_id="dense", turn_id=card.turn_range[0], user_content="q", assistant_content="a")
            engine.ledger.save_episode(card, [turn])
        def load():
            assert len(engine.ledger.load_cards("dense")) == 45
        out["ledger45"] = measure(load, 31)
        async def prepare():
            result = await engine.prepare_request({"messages": [{"role": "user", "content": "CacheRouter"}]},
                                                  explicit_session_header="dense")
            assert result.built_context.recalled_card_ids == ["ep_002"]
        await prepare()
        times = []
        for _ in range(21):
            start = perf_counter_ns()
            await prepare()
            times.append((perf_counter_ns()-start)/1e6)
        out["prepare45"] = summary(times)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(cfg, engine=engine)),
                                     base_url="http://local") as client:
            groups = [await overlap(engine, client, started, f"run{i}") for i in range(5)]
        out["overlap"] = summary([v for g in groups for v in g])
        out["overlap_groups_ms"] = groups
        print(json.dumps(out))
    finally:
        await engine.aclose()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(benchmark(Path(directory)))
