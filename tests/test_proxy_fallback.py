"""Integration tests for Step 5: FastAPI proxy SSE streaming, auto-fold, hot-reload, /unfold, and seamless fallback."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from episodic_ctx.config import (
    AppConfig,
    ModelEndpointConfig,
    ModelsConfig,
    OrchestrationConfig,
    StorageConfig,
)
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.proxy.server import create_app


def _make_config(tmp_path: Path, **orch_overrides: Any) -> AppConfig:
    orch_kwargs = {
        "gatekeeper_mode": "async_llm",
        "min_turns_before_fold": 3,
        "safety_turn_limit": 12,
        "safety_token_limit": 16000,
        "high_complexity_turn_threshold": 6,
        "fallback_passthrough_on_error": True,
    }
    orch_kwargs.update(orch_overrides)
    return AppConfig(
        models=ModelsConfig(
            primary=ModelEndpointConfig(
                base_url="http://mock-primary.local/v1",
                model="mock-primary",
                api_key_override="sk-primary",
            ),
            gatekeeper=ModelEndpointConfig(
                base_url="http://mock-gate.local/v1",
                model="mock-gate",
                api_key_override="sk-gate",
            ),
        ),
        orchestration=OrchestrationConfig(**orch_kwargs),
        storage=StorageConfig(
            root_dir=tmp_path / "sessions",
            sqlite_path=tmp_path / "sessions" / "index.db",
        ),
    )


def _sse_body(model: str, tokens: list[str]) -> bytes:
    lines: list[str] = []
    for tok in tokens:
        chunk = {
            "id": "chatcmpl-mock-sse",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
        }
        lines.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
    done_chunk = {
        "id": "chatcmpl-mock-sse",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    lines.append(f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


async def test_proxy_end_to_end_sse_fold_hotreload_and_unfold(tmp_path: Path) -> None:
    """Full local lifecycle: 3-turn SSE chat -> async fold -> manual JSON edit hot-reload -> /unfold -> retract."""
    cfg = _make_config(tmp_path, min_turns_before_fold=3)
    primary_seen_messages: list[list[dict[str, Any]]] = []
    state = {"turn": 0}

    def upstream_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        url = str(request.url)

        # Gatekeeper & lightweight consolidator mock
        if "mock-gate.local" in url:
            sys_txt = body["messages"][0]["content"]
            if "Online Gatekeeper" in sys_txt:
                # Close on turn 3 with topic_shift=True
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "should_fold": True,
                                            "is_close": True,
                                            "topic_shift": True,
                                            "complexity": "low",
                                            "reason": "三轮讨论已定稿并准备切换话题",
                                        },
                                        ensure_ascii=False,
                                    ),
                                }
                            }
                        ]
                    },
                )
            # Consolidator call
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "topic": "存储与部署架构定稿",
                                        "confirmed": ["采用 SQLite + 本地文件账本"],
                                        "constraints": ["严禁依赖 Docker"],
                                        "rejected": ["Neo4j 图数据库（已否决）"],
                                        "open_questions": ["后续再评估多语言客户端"],
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        }
                    ]
                },
            )

        # Primary LLM mock
        primary_seen_messages.append(body["messages"])
        state["turn"] += 1
        reply_tokens = [f"回复第{state['turn']}轮：", "收到并已记录。"]
        if body.get("stream"):
            return httpx.Response(
                200,
                content=_sse_body("mock-primary", reply_tokens),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{state['turn']}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mock-primary",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(reply_tokens)},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(upstream_handler))
    app = create_app(cfg, engine=engine)

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # Simulate a standard OpenAI client sending full history WITHOUT X-Episodic-Session-Id header
            history: list[dict[str, str]] = [
                {"role": "system", "content": "你是架构顾问。"},
            ]

            user_prompts = [
                "第1轮：我们不要 Neo4j，也不要 Docker。",
                "第2轮：明确否决 Neo4j，确定用本地 SQLite + JSON/MD 白盒账本。",
                "第3轮：好，架构选型就这么定稿了！下面聊前端。",
            ]

            resolved_sid: str | None = None
            for idx, prompt in enumerate(user_prompts, start=1):
                history.append({"role": "user", "content": prompt})
                resp = await client.post(
                    "/v1/chat/completions",
                    json={"model": "mock-primary", "messages": list(history), "stream": True},
                )
                assert resp.status_code == 200
                sid = resp.headers["X-Episodic-Session-Id"]
                if resolved_sid is None:
                    resolved_sid = sid
                else:
                    # Fingerprint matching must stay stable across turns without explicit header!
                    assert sid == resolved_sid

                # Verify SSE streamed tokens
                assert "回复第" in resp.text
                assert "data: [DONE]" in resp.text
                history.append({"role": "assistant", "content": f"回复第{idx}轮：收到并已记录。"})
                await engine.wait_for_background_tasks()

            assert resolved_sid is not None

            # Turns 1 & 2 prefix check: Turn 2 messages[:2] == Turn 1 messages (byte-level cache stability!)
            assert primary_seen_messages[1][:2] == primary_seen_messages[0]
            assert primary_seen_messages[2][:4] == primary_seen_messages[1]

            # After Turn 3, background async Gatekeeper + Consolidator MUST have frozen ep_001
            admin_resp = await client.get(f"/admin/sessions/{resolved_sid}")
            assert admin_resp.status_code == 200
            status_data = admin_resp.json()
            assert status_data["active_turn_count"] == 0
            assert len(status_data["cards"]) == 1
            assert status_data["cards"][0]["episode_id"] == "ep_001"
            assert status_data["session"]["boundary_damping_active"] is True

            # Manually edit white-box ep_001.json on disk to test live hot-reload on Turn 4!
            ep1_json = engine.ledger.card_json_path(resolved_sid, "ep_001")
            card_data = json.loads(ep1_json.read_text(encoding="utf-8"))
            card_data["constraints"].append("端口锁定为 8787（人工热编辑）")
            ep1_json.write_text(json.dumps(card_data, indent=2, ensure_ascii=False), encoding="utf-8")
            st = ep1_json.stat()
            os.utime(ep1_json, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

            # Turn 4: hot-reloaded Frozen Card + Boundary Reset should be injected; old raw drafts evicted!
            history.append({"role": "user", "content": "第4轮：前端用极简 CLI + FastAPI 吧。"})
            r4 = await client.post(
                "/v1/chat/completions",
                json={"model": "mock-primary", "messages": list(history), "stream": False},
            )
            assert r4.status_code == 200
            await engine.wait_for_background_tasks()

            t4_msgs = primary_seen_messages[3]
            t4_blob = json.dumps(t4_msgs, ensure_ascii=False)
            assert "[EPISODIC MEMORY LEDGER - READ ONLY]" in t4_blob
            assert "端口锁定为 8787（人工热编辑）" in t4_blob
            assert "[User Verified]" in t4_blob
            assert "[TOPIC BOUNDARY RESET]" in t4_blob
            # Old raw turns 1-3 MUST NOT be in active buffer anymore
            assert "第1轮：我们不要 Neo4j" not in t4_blob

            # Turn 5: /unfold ep_001 injects raw transcript ONLY for Turn 5
            history.append({"role": "assistant", "content": "回复第4轮：收到并已记录。"})
            history.append({"role": "user", "content": "/unfold ep_001 请核对第1轮原话"})
            r5 = await client.post(
                "/v1/chat/completions",
                json={"model": "mock-primary", "messages": list(history), "stream": False},
            )
            assert r5.status_code == 200
            assert r5.headers.get("X-Episodic-Unfolded") == "ep_001"
            await engine.wait_for_background_tasks()

            t5_blob = json.dumps(primary_seen_messages[4], ensure_ascii=False)
            assert "[EPHEMERAL ARCHIVE UNFOLD - CURRENT TURN ONLY]" in t5_blob
            assert "第1轮：我们不要 Neo4j，也不要 Docker。" in t5_blob

            # Turn 6: next turn automatically retracts ephemeral unfold!
            history.append({"role": "assistant", "content": "回复第5轮：收到并已记录。"})
            history.append({"role": "user", "content": "第6轮：继续下一步。"})
            r6 = await client.post(
                "/v1/chat/completions",
                json={"model": "mock-primary", "messages": list(history), "stream": False},
            )
            assert r6.status_code == 200
            await engine.wait_for_background_tasks()

            t6_blob = json.dumps(primary_seen_messages[5], ensure_ascii=False)
            assert "[EPHEMERAL ARCHIVE UNFOLD" not in t6_blob
            assert "第1轮：我们不要 Neo4j，也不要 Docker。" not in t6_blob

            # /cards command returns synthetic response immediately without calling upstream primary LLM
            before_calls = len(primary_seen_messages)
            r_cards = await client.post(
                "/v1/chat/completions",
                headers={"X-Episodic-Session-Id": resolved_sid},
                json={"model": "mock-primary", "messages": [{"role": "user", "content": "/cards"}], "stream": False},
            )
            assert r_cards.status_code == 200
            assert len(primary_seen_messages) == before_calls
            assert "ep_001" in r_cards.json()["choices"][0]["message"]["content"]
    finally:
        await engine.aclose()


async def test_proxy_fallback_when_gatekeeper_or_consolidator_fails(tmp_path: Path) -> None:
    """Hard Invariant 7: Gatekeeper timeout/500 must NEVER block or break the primary conversation."""
    cfg = _make_config(tmp_path, min_turns_before_fold=1)

    def failing_gate_handler(request: httpx.Request) -> httpx.Response:
        if "mock-gate.local" in str(request.url):
            raise httpx.ReadTimeout("Simulated gatekeeper timeout")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ok",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mock-primary",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "主回复完全不受影响"}, "finish_reason": "stop"}],
            },
        )

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(failing_gate_handler))
    app = create_app(cfg, engine=engine)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"X-Episodic-Session-Id": "sess_gate_fail"},
                json={
                    "model": "mock-primary",
                    "messages": [{"role": "user", "content": "你好，测试降级"}],
                    "stream": False,
                },
            )
            assert resp.status_code == 200
            assert resp.json()["choices"][0]["message"]["content"] == "主回复完全不受影响"
            await engine.wait_for_background_tasks()

            # Turn is safely preserved in Active Buffer AND fallback error was audited
            assert len(engine.repo.get_active_turns("sess_gate_fail")) == 1
            err_events = engine.repo.list_audit_events("sess_gate_fail", event_type="fallback_error")
            assert len(err_events) == 1
            assert "timeout" in err_events[0]["payload"]["error"].lower()
    finally:
        await engine.aclose()


async def test_proxy_fallback_passthrough_when_storage_or_ledger_breaks(tmp_path: Path) -> None:
    """Hard Invariant 7: Corrupted ledger / prepare_request failure seamlessly passes raw messages to Primary."""
    cfg = _make_config(tmp_path, fallback_passthrough_on_error=True)
    received_by_primary: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        received_by_primary.append(body)
        if body.get("stream"):
            return httpx.Response(
                200,
                content=_sse_body("mock-primary", ["无感降级", "透传成功"]),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-fb",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mock-primary",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "无感降级透传成功"}, "finish_reason": "stop"}],
            },
        )

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(handler))
    app = create_app(cfg, engine=engine)

    # Plant a corrupt ep_001.json on disk (with no valid cache) to trigger CardReloadError during prepare_request
    cards_dir = engine.ledger.cards_dir("sess_corrupt")
    cards_dir.mkdir(parents=True, exist_ok=True)
    (cards_dir / "ep_001.json").write_text("{ broken json !!!", encoding="utf-8")

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            raw_msgs = [
                {"role": "system", "content": "原始系统提示"},
                {"role": "user", "content": "哪怕记忆文件损坏也不能中断对话"},
            ]
            # Non-streaming fallback
            resp = await client.post(
                "/v1/chat/completions",
                headers={"X-Episodic-Session-Id": "sess_corrupt"},
                json={"model": "mock-primary", "messages": raw_msgs, "stream": False},
            )
            assert resp.status_code == 200
            assert resp.headers.get("X-Episodic-Fallback") == "passthrough"
            assert resp.json()["choices"][0]["message"]["content"] == "无感降级透传成功"
            assert received_by_primary[0]["messages"] == raw_msgs

            # Streaming SSE fallback
            resp_sse = await client.post(
                "/v1/chat/completions",
                headers={"X-Episodic-Session-Id": "sess_corrupt"},
                json={"model": "mock-primary", "messages": raw_msgs, "stream": True},
            )
            assert resp_sse.status_code == 200
            assert resp_sse.headers.get("X-Episodic-Fallback") == "passthrough"
            assert "无感降级" in resp_sse.text
            assert "透传成功" in resp_sse.text
    finally:
        await engine.aclose()


async def test_proxy_piggyback_mode_strips_hidden_tag_from_sse(tmp_path: Path) -> None:
    """Verify piggyback mode hides `<episodic_gate>` from SSE client while triggering consolidation."""
    cfg = _make_config(tmp_path, gatekeeper_mode="piggyback", min_turns_before_fold=1)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "mock-gate.local" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "topic": "搭便车模式封包测试",
                                        "confirmed": ["成功剥离隐藏标签"],
                                        "constraints": [],
                                        "rejected": [],
                                        "open_questions": [],
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        }
                    ]
                },
            )
        # Primary replies with a split hidden piggyback tag
        tokens = [
            "这是正文内容。",
            "\n<episo",
            'dic_gate>{"is_close": true, "topic_shift": false, "complexity": "low", "reason": "done"}</epi',
            "sodic_gate>",
        ]
        return httpx.Response(
            200,
            content=_sse_body("mock-primary", tokens),
            headers={"content-type": "text/event-stream"},
        )

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(handler))
    app = create_app(cfg, engine=engine)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"X-Episodic-Session-Id": "sess_pb"},
                json={
                    "model": "mock-primary",
                    "messages": [{"role": "user", "content": "确认定稿"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            assert "这是正文内容。" in resp.text
            assert "episodic_gate" not in resp.text
            await engine.wait_for_background_tasks()

            cards = engine.ledger.load_cards("sess_pb")
            assert len(cards) == 1
            assert cards[0].topic == "搭便车模式封包测试"
    finally:
        await engine.aclose()


async def test_proxy_manual_fold_admin_endpoints_and_cli(tmp_path: Path) -> None:
    """Verify /fold chat command, /health, /v1/models fallback, /admin/* endpoints, and Typer CLI."""
    from typer.testing import CliRunner

    from episodic_ctx.cli import app as cli_app

    cfg = _make_config(tmp_path, gatekeeper_mode="manual_only", min_turns_before_fold=5)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(503, text="upstream models unavailable")
        if "mock-gate.local" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "topic": "手动折叠定稿",
                                        "confirmed": ["完成 CLI 与管理端点验证"],
                                        "constraints": ["必须零外网调用"],
                                        "rejected": ["旧脚本方案"],
                                        "open_questions": [],
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-m",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mock-primary",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "已收到"}, "finish_reason": "stop"}],
            },
        )

    engine = EpisodicEngine(cfg, transport=httpx.MockTransport(handler))
    app = create_app(cfg, engine=engine)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # /health and /v1/models fallback
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            m = await client.get("/v1/models")
            assert m.status_code == 200
            assert m.json()["data"][0]["id"] == "mock-primary"

            # Send 1 turn, then manually fold via chat `/fold` command
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"X-Episodic-Session-Id": "sess_cli"},
                json={"model": "mock-primary", "messages": [{"role": "user", "content": "否决旧脚本方案，用 CLI。"}]},
            )
            assert r1.status_code == 200
            await engine.wait_for_background_tasks()

            # Bare /unfold without ID gives helpful usage hint
            r_bad_unfold = await client.post(
                "/v1/chat/completions",
                headers={"X-Episodic-Session-Id": "sess_cli"},
                json={"model": "mock-primary", "messages": [{"role": "user", "content": "/unfold"}]},
            )
            assert r_bad_unfold.status_code == 200
            assert "/unfold <episode_id>" in r_bad_unfold.json()["choices"][0]["message"]["content"]

            # Chat `/fold` freezes ep_001 immediately even below min_turns_before_fold
            r_fold = await client.post(
                "/v1/chat/completions",
                headers={"X-Episodic-Session-Id": "sess_cli"},
                json={"model": "mock-primary", "messages": [{"role": "user", "content": "/fold 手动定稿"}]},
            )
            assert r_fold.status_code == 200
            assert "ep_001" in r_fold.json()["choices"][0]["message"]["content"]

            # Admin list & archive read
            r_list = await client.get("/admin/sessions")
            assert r_list.status_code == 200
            assert any(s["session_id"] == "sess_cli" for s in r_list.json()["sessions"])

            r_arch = await client.get("/admin/sessions/sess_cli/archive/ep_001")
            assert r_arch.status_code == 200
            assert len(r_arch.json()["turns"]) == 1

            # Verify CLI inspect & unfold against this temp YAML config
            cfg_file = tmp_path / "cli_config.yaml"
            cfg_file.write_text(
                f"""
storage:
  root_dir: "{(tmp_path / 'sessions').as_posix()}"
  sqlite_path: "{(tmp_path / 'sessions' / 'index.db').as_posix()}"
""",
                encoding="utf-8",
            )
            runner = CliRunner()
            res_list = runner.invoke(cli_app, ["inspect", "--config", str(cfg_file)])
            assert res_list.exit_code == 0, res_list.output
            assert "sess_cli" in res_list.output

            res_detail = runner.invoke(cli_app, ["inspect", "sess_cli", "--events", "--config", str(cfg_file)])
            assert res_detail.exit_code == 0, res_detail.output
            assert "ep_001" in res_detail.output
            assert "手动折叠定稿" in res_detail.output

            res_unfold = runner.invoke(cli_app, ["unfold", "sess_cli", "ep_001", "--config", str(cfg_file)])
            assert res_unfold.exit_code == 0, res_unfold.output
            assert "否决旧脚本方案" in res_unfold.output
    finally:
        await engine.aclose()

