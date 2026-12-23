"""FastAPI local OpenAI-compatible transparent proxy server.

Exposes:
- POST /v1/chat/completions   (SSE streaming + non-streaming, zero-latency passthrough, graceful fallback)
- GET  /v1/models             (Upstream discovery with resilient local fallback)
- GET  /health                (Liveness check)
- GET  /admin/sessions        (List all orchestrated sessions)
- GET  /admin/sessions/{id}   (Inspect hot-reloaded frozen cards, active buffer & audit events)
- POST /admin/sessions/{id}/fold (Trigger immediate manual episode consolidation)
- GET  /admin/sessions/{id}/archive/{ep_id} (Inspect 100% lossless archived raw turns)
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from episodic_ctx import __version__
from episodic_ctx.proxy.unfold import final_lines, native_tools, next_payload
from episodic_ctx.adapters import AnthropicMessagesAdapter, OpenAIChatAdapter, OpenAIResponsesAdapter
from episodic_ctx.config import AppConfig, load_config
from episodic_ctx.engine import EpisodicEngine, PreparedRequest
from episodic_ctx.builder.stream_filter import HiddenTagStreamFilter, strip_hidden_tags
from episodic_ctx.llm.client import UpstreamLLMError

logger = logging.getLogger(__name__)


def _observe_cache(prepared, data, headers=None):
    """Only explicit upstream usage is evidence of provider cache reads."""
    if not isinstance(data, dict):
        return
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return
    sources = (usage, usage.get("prompt_tokens_details"), usage.get("input_tokens_details"))
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in ("cached_tokens", "cache_read_input_tokens", "prompt_cache_hit_tokens"):
            count = source.get(key)
            if type(count) is int and count >= 0:
                prepared.cached_tokens = count
                name = "X-Episodic-Provider-Cache"
                prepared.telemetry[name] = "hit" if count else "miss"
                if headers is not None:
                    headers[name] = prepared.telemetry[name]
                return


class _GenerationGuard:
    """Release every reserved turn, including cancellations before the first SSE byte."""

    def __init__(self, app, engine):
        self.app = app
        self.engine = engine

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        delivered = False
        successful = False

        async def track(message):
            nonlocal delivered, successful
            await send(message)
            if message["type"] == "http.response.start":
                successful = 200 <= message["status"] < 300
            elif message["type"] == "http.response.body" and not message.get("more_body"):
                delivered = successful

        try:
            await self.app(scope, receive, track)
        finally:
            prepared = scope.pop("episodic.generation", None)
            if prepared is not None:
                self.engine.finish_generation(prepared, delivered)


def create_app(
    config: AppConfig | None = None,
    *,
    engine: EpisodicEngine | None = None,
    scope_manager=None, hook_router=None, ui_router=None, local_token=None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create and configure the local transparent proxy FastAPI app."""
    cfg = config or (engine.config if engine else load_config())
    owns_engine = engine is None
    owned_engine = engine or EpisodicEngine(
        cfg,
        transport=transport,
        preferred_harness="proxy" if scope_manager is None else None,
    )
    active_engine = owned_engine

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = owned_engine
        app.state.config = cfg
        try:
            yield
        finally:
            if owns_engine:
                await owned_engine.aclose()

    app = FastAPI(
        title="Episodic Context Orchestration Proxy",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.engine = owned_engine
    app.state.config = cfg

    app.add_middleware(_GenerationGuard, engine=owned_engine)

    if scope_manager:
        from episodic_ctx.daemon.routes_hooks import create_hook_router
        from episodic_ctx.daemon.routes_ui import create_ui_router
        from starlette.middleware.trustedhost import TrustedHostMiddleware
        app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","testserver","test"])
        options = dict(engine=owned_engine,scope_manager=scope_manager,local_token=local_token)
        hook_router = hook_router or create_hook_router(**options)
        ui_router = ui_router or create_ui_router(**options)
    for router in (hook_router,ui_router):
        if router:
            app.include_router(router)

    from episodic_ctx.daemon.lifecycle import PROCESS_BUILD_ID

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok", "build_id": PROCESS_BUILD_ID,
            **({"pid": __import__("os").getpid()} if scope_manager else {}),
            "version": __version__,
            "gatekeeper_mode": cfg.orchestration.gatekeeper_mode,
            "primary_model": cfg.models.primary.model,
        }

    if scope_manager and not cfg.daemon.enable_byok_proxy:
        return app
    if scope_manager and not getattr(owned_engine, "_custom_backend", False):
        from episodic_ctx.daemon.routes_hooks import bind_engine_harness
        active_engine = bind_engine_harness(owned_engine, "proxy")

    @app.get("/v1/models")
    async def list_models(request: Request) -> JSONResponse:
        auth_header = request.headers.get("authorization")
        try:
            upstream = await active_engine.llm_client.list_models(
                cfg.models.primary,
                fallback_auth_header=auth_header,
            )
            return JSONResponse(content=upstream)
        except UpstreamLLMError:
            now = int(time.time())
            return JSONResponse(
                content={
                    "object": "list",
                    "data": [
                        {
                            "id": cfg.models.primary.model,
                            "object": "model",
                            "created": now,
                            "owned_by": "episodic-ctx-proxy",
                        }
                    ],
                }
            )

    adapters = {adapter.path: adapter for adapter in
                (OpenAIChatAdapter(), AnthropicMessagesAdapter(), OpenAIResponsesAdapter())}

    @app.post("/v1/chat/completions")
    @app.post("/v1/messages")
    @app.post("/v1/responses")
    async def chat_completions(request: Request):
        adapter = adapters[request.url.path.split("/v1/")[-1]]
        try:
            raw_payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON request body: {exc}") from exc

        if not isinstance(raw_payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        session_header_name = cfg.server.default_session_header
        explicit_sid = request.headers.get(session_header_name)
        auth_header = request.headers.get("authorization")
        is_stream = bool(raw_payload.get("stream", False))
        requested_model = str(raw_payload.get("model") or cfg.models.primary.model)

        chat = isinstance(adapter, OpenAIChatAdapter)
        try:
            canonical = adapter.parse_request(raw_payload)
            internal = dict(raw_payload, messages=canonical.messages)
            prepared = await active_engine.prepare_request(
                internal, explicit_session_header=explicit_sid, profile=request.headers.get("X-Episodic-Profile"))
            if prepared.action == "forward":
                base = prepared.forwarded_payload if chat else native_tools(adapter.path, prepared, raw_payload)
                prepared.forwarded_payload = adapter.render_upstream_payload(base, prepared.built_context)
                prepared.forwarded_payload.setdefault("model", requested_model)
            elif prepared.action == "passthrough":
                prepared.forwarded_payload = raw_payload
        except Exception as exc:
            logger.warning("Adapter fallback for %s: %s", adapter.path, exc)
            prepared = PreparedRequest("passthrough", explicit_sid or "fallback", raw_payload, fallback_reason=str(exc))

        response_headers: dict[str, str] = {
            session_header_name: prepared.session_id, **prepared.telemetry,
        }
        if prepared.action == "passthrough":
            response_headers["X-Episodic-Fallback"] = "passthrough"
        if prepared.unfolded_episode_ids:
            response_headers["X-Episodic-Unfolded"] = ",".join(prepared.unfolded_episode_ids)

        # 1. Synthetic immediate responses (/cards, standalone /fold, missing /unfold ID)
        if prepared.action == "synthetic_reply":
            text = prepared.synthetic_text or ""
            if is_stream:
                return StreamingResponse(
                    adapter.build_synthetic_stream(requested_model, text),
                    media_type="text/event-stream",
                    headers={**response_headers, "Cache-Control": "no-cache"},
                )
            return JSONResponse(
                content=adapter.build_synthetic_response(requested_model, text),
                headers=response_headers,
            )

        if prepared.action == "forward":
            active_engine.begin_generation(prepared)
            request.scope["episodic.generation"] = prepared

        if not chat or prepared.action == "passthrough":
            try:
                return await _native_response(active_engine, cfg, adapter, prepared, request.headers, response_headers)
            except UpstreamLLMError as exc:
                raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

        # 2. Streaming SSE forward/passthrough
        if is_stream:
            return await _handle_streaming_chat(
                active_engine=active_engine,
                cfg=cfg,
                prepared=prepared,
                auth_header=auth_header,
                response_headers=response_headers,
            )

        # 3. Non-streaming forward/passthrough
        try:
            payload = prepared.forwarded_payload
            for hop in range(cfg.orchestration.max_auto_unfold_hops + 1):
                completion = await active_engine.llm_client.chat_completion(
                    cfg.models.primary, payload, fallback_auth_header=auth_header)
                payload = next_payload(active_engine, prepared, adapter.path, payload, hop, data=completion)
                if payload is None:
                    break
        except UpstreamLLMError as exc:
            status = exc.status_code if exc.status_code and 400 <= exc.status_code < 600 else 502
            raise HTTPException(status_code=status, detail=str(exc)) from exc

        _observe_cache(prepared, completion, response_headers)
        choices = completion.get("choices") or []
        primary = next((c for i, c in enumerate(choices) if c.get("index", i) == 0), {})
        assistant_raw = adapter.extract_assistant_text({"choices": [primary]})
        for choice in choices:
            message = choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = strip_hidden_tags(content, prepared.tags)[0]
            elif isinstance(content, list):
                _clean_blocks(message, prepared.tags)
        prepared.tool_pending = (bool((primary.get("message") or {}).get("tool_calls"))
                                 or primary.get("finish_reason") == "tool_calls")
        if (not prepared.tool_pending and assistant_raw and "error" not in completion
                and primary.get("finish_reason") in (None, "stop")):
            prepared.answer = assistant_raw

        return JSONResponse(content=completion, headers=response_headers)

    @app.get("/admin/sessions")
    async def admin_list_sessions() -> dict[str, Any]:
        return {"sessions": active_engine.list_sessions_summary()}

    @app.get("/admin/sessions/{session_id}")
    async def admin_get_session(session_id: str) -> dict[str, Any]:
        status = active_engine.get_session_status(session_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        return status

    def require_session(session_id: str) -> None:
        if active_engine.repo.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")

    @app.get("/admin/sessions/{session_id}/pinned")
    async def get_pinned(session_id: str) -> dict[str, Any]:
        require_session(session_id)
        text = active_engine.ledger.load_pinned_canon(session_id)
        return {"text": text, "chars": len(text)}

    @app.put("/admin/sessions/{session_id}/pinned")
    async def put_pinned(session_id: str, body: dict[str, str]) -> dict[str, Any]:
        require_session(session_id)
        if "text" not in body:
            raise HTTPException(status_code=422, detail="Missing text")
        active_engine.ledger.save_pinned_canon(session_id, body["text"])
        return await get_pinned(session_id)

    @app.get("/admin/sessions/{session_id}/snapshot")
    async def get_snapshot(session_id: str) -> dict[str, Any]:
        require_session(session_id)
        text = active_engine.ledger.load_state_snapshot(session_id)
        return {"text": text, "chars": len(text)}

    @app.post("/admin/sessions/{session_id}/refold/{episode_id}")
    async def admin_refold(session_id: str, episode_id: str, body: dict[str, str] | None = None) -> dict[str, Any]:
        require_session(session_id)
        try:
            hint = (body or {}).get("hint") or (body or {}).get("user_hint")
            card = await active_engine.refold_episode(session_id, episode_id, hint)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"refolded": True, "card": card.model_dump(mode="json")}

    @app.post("/admin/sessions/{session_id}/fold")
    async def admin_manual_fold(session_id: str, request: Request) -> dict[str, Any]:
        topic_hint: str | None = None
        topic_shift = False
        try:
            body = await request.json()
            if isinstance(body, dict):
                topic_hint = body.get("topic_hint")
                topic_shift = bool(body.get("topic_shift", False))
        except Exception:
            pass

        if active_engine.repo.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

        try:
            card = await active_engine.manual_fold(
                session_id,
                topic_hint=topic_hint,
                topic_shift=topic_shift,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Manual fold failed: {exc}") from exc

        if card is None:
            return {"folded": False, "message": "Active buffer is empty", "card": None}
        return {"folded": True, "card": card.model_dump(mode="json")}

    @app.get("/admin/sessions/{session_id}/archive/{episode_id}")
    async def admin_get_archive(session_id: str, episode_id: str) -> dict[str, Any]:
        turns = active_engine.ledger.load_raw_archive(session_id, episode_id)
        if not turns:
            raise HTTPException(
                status_code=404,
                detail=f"Archive not found for session={session_id}, episode_id={episode_id}",
            )
        return {
            "session_id": session_id,
            "episode_id": episode_id,
            "turns": [t.model_dump(mode="json") for t in turns],
        }

    return app


async def _handle_streaming_chat(
    *,
    active_engine: EpisodicEngine,
    cfg: AppConfig,
    prepared: PreparedRequest,
    auth_header: str | None,
    response_headers: dict[str, str],
) -> StreamingResponse:
    """Stream SSE lines immediately from upstream while collecting raw assistant text for post-turn commit."""
    stream_iter = final_lines(active_engine, prepared, "chat/completions",
                              lambda body: active_engine.llm_client.stream_chat_completion(
                                  cfg.models.primary, body, fallback_auth_header=auth_header))

    async def event_generator() -> AsyncIterator[bytes]:
        collected_raw_parts: list[str] = []
        filters = {}
        last_chunk_template: dict[str, Any] | None = None
        terminal = failed = False
        tool_pending = False

        try:
            async for line in stream_iter:
                if not line:
                    continue

                if not line.startswith("data:"):
                    yield (line + "\n").encode("utf-8")
                    continue

                data_str = line[5:].strip()
                if terminal:
                    failed = True
                if data_str == "[DONE]":
                    for index, stream in filters.items():
                        tail = stream.finalize()
                        if tail:
                            tail_chunk = dict(last_chunk_template or {}, choices=[
                                {"index": index, "delta": {"content": tail}, "finish_reason": None}])
                            yield f"data: {json.dumps(tail_chunk, ensure_ascii=False)}\n\n".encode()
                    yield b"data: [DONE]\n\n"
                    terminal = True
                    continue

                try:
                    chunk_obj = json.loads(data_str)
                except json.JSONDecodeError:
                    failed = True
                    yield f"{line}\n\n".encode("utf-8")
                    continue

                if not isinstance(chunk_obj, dict) or "error" in chunk_obj or chunk_obj.get("type") == "error":
                    failed = True
                _observe_cache(prepared, chunk_obj)
                last_chunk_template = chunk_obj if isinstance(chunk_obj, dict) else last_chunk_template
                choices = chunk_obj.get("choices") if isinstance(chunk_obj, dict) else None
                for position, choice in enumerate(choices or []):
                    if not isinstance(choice, dict):
                        failed = True
                        continue
                    index = choice.get("index", position)
                    delta = choice.get("delta") or {}
                    if not isinstance(delta, dict):
                        failed = True
                        continue
                    if index == 0:
                        if choice.get("finish_reason") not in (None, "stop", "tool_calls"):
                            failed = True
                        tool_pending |= bool(delta.get("tool_calls")) or choice.get("finish_reason") == "tool_calls"
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        if index == 0:
                            collected_raw_parts.append(content)
                        if prepared.tags:
                            if index not in filters:
                                filters[index] = HiddenTagStreamFilter(prepared.tags)
                            delta["content"] = filters[index].feed(content)

                yield f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8")
            prepared.tool_pending = tool_pending and terminal and not failed
            # Some compatible endpoints omit finish_reason and only emit [DONE].
            if terminal and not failed and not tool_pending and collected_raw_parts:
                prepared.answer = "".join(collected_raw_parts)
        except UpstreamLLMError as exc:
            logger.error("Upstream SSE stream failed: %s", exc)
            err_payload = {"error": {"message": str(exc), "type": "upstream_error"}}
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={**response_headers, "Cache-Control": "no-cache"},
    )


def _has_calls(data):
    return (data.get("stop_reason") == "tool_use"
            or any(b.get("type") == "tool_use" for b in data.get("content", []))
            or any(item.get("type") == "function_call" for item in data.get("output", [])))


def _clean_blocks(data, tags):
    """Responses repeats text in done events, output items and the full response."""
    if not tags:
        return
    if isinstance(data.get("output_text"), str):
        data["output_text"] = strip_hidden_tags(data["output_text"], tags)[0]
    groups = [data, *data.get("output", [])]
    blocks = [b for group in groups for b in group.get("content", [])
              if b.get("type") in ("text", "output_text")]
    if blocks:
        stream = HiddenTagStreamFilter(tags)
        for b in blocks:
            b["text"] = stream.feed(b["text"])
        blocks[-1]["text"] += stream.finalize()


async def _native_response(engine, cfg, adapter, prepared, incoming, headers):
    payload = prepared.forwarded_payload
    passthrough = prepared.action == "passthrough"
    if not payload.get("stream"):
        for hop in range(cfg.orchestration.max_auto_unfold_hops + 1):
            data = await engine.llm_client.native_completion(cfg.models.primary, adapter.path, payload, incoming)
            payload = next_payload(engine, prepared, adapter.path, payload, hop, data=data)
            if payload is None:
                break
        if not passthrough:
            try:
                _observe_cache(prepared, data, headers)
                text = adapter.extract_assistant_text(data)
                prepared.tool_pending = _has_calls(data)
                _clean_blocks(data, prepared.tags)
                if (text and not prepared.tool_pending and not data.get("error")
                        and data.get("status", "completed") == "completed"
                        and data.get("stop_reason") in (None, "end_turn", "stop_sequence")):
                    prepared.answer = text
            except (KeyError, TypeError, AttributeError, ValueError):
                headers["X-Episodic-Fallback"] = "passthrough"
        return JSONResponse(content=data, headers=headers)

    async def events():
        raw = []
        pending_tool = False
        failed = terminal = False
        stream = HiddenTagStreamFilter(prepared.tags)
        held = []
        visible = {}
        last_key = (0, 0)
        last_text = None

        def clean_text(obj, field, key):
            nonlocal last_key, last_text
            last_key, last_text = key, (obj, field)
            raw.append(obj[field])
            obj[field] = stream.feed(obj[field])
            visible.setdefault(key, []).append(obj[field])

        def mirror(obj, key):
            if key not in visible:
                clean_text(obj, "text", key)
            else:
                obj["text"] = "".join(visible[key])

        def flush():
            for item in held:
                if isinstance(item, dict):
                    item = "data: " + json.dumps(item, ensure_ascii=False)
                yield (item + "\n").encode()
            held.clear()

        try:
            lines = final_lines(engine, prepared, adapter.path, lambda body:
                                engine.llm_client.stream_native_completion(cfg.models.primary, adapter.path,
                                                                           body, incoming))
            async for line in lines:
                if passthrough or not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    held.append(line)
                    if not stream.active and not stream.pending:
                        for packet in flush():
                            yield packet
                    continue
                try:
                    data = json.loads(line[5:])
                except ValueError:
                    failed = True
                    yield (line + "\n").encode()
                    continue
                if not isinstance(data, dict):
                    failed = True
                    yield (line + "\n").encode()
                    continue
                kind = data.get("type")
                _observe_cache(prepared, data)
                _observe_cache(prepared, data.get("message"))
                _observe_cache(prepared, data.get("response"))
                if terminal or "error" in data:
                    failed = True
                delta = data.get("delta")
                if ((kind in ("message_delta", "content_block_delta") and not isinstance(delta, dict))
                        or (kind == "response.output_text.delta" and not isinstance(delta, str))
                        or (kind == "response.completed" and not isinstance(data.get("response"), dict))
                        or (kind == "content_block_delta" and delta.get("type") == "text_delta"
                            and not isinstance(delta.get("text"), str))):
                    failed = True
                    yield (line + "\n").encode()
                    continue
                if kind == "message_stop" and adapter.path == "messages":
                    terminal = True
                if kind == "response.completed" and adapter.path == "responses":
                    response = data.get("response") or {}
                    terminal = bool(response) and response.get("status", "completed") == "completed"
                    failed |= bool(response.get("error") or response.get("incomplete_details"))
                if kind == "message_delta" and (delta or {}).get("stop_reason") not in (
                        None, "end_turn", "stop_sequence", "tool_use"):
                    failed = True
                if kind in ("error", "response.failed", "response.incomplete"):
                    failed = True
                if (data.get("content_block", {}).get("type") == "tool_use"
                        or data.get("item", {}).get("type") == "function_call"
                        or kind == "response.function_call_arguments.delta"
                        or (kind == "message_delta" and delta.get("stop_reason") == "tool_use")):
                    pending_tool = True
                key = (data.get("output_index", 0), data.get("content_index", data.get("index", 0)))
                if kind == "content_block_start" and data["content_block"].get("type") == "text":
                    if data["content_block"].get("text"):
                        clean_text(data["content_block"], "text", key)
                elif kind == "content_block_delta" and delta.get("type") == "text_delta":
                    clean_text(delta, "text", key)
                elif kind == "response.output_text.delta":
                    clean_text(data, "delta", key)
                elif kind == "response.output_text.done":
                    mirror(data, key)
                elif kind == "response.content_part.done" and "text" in data["part"]:
                    mirror(data["part"], key if "content_index" in data else last_key)
                elif kind == "response.output_item.done":
                    for i, block in enumerate(data["item"].get("content", [])):
                        if "text" in block:
                            mirror(block, (key[0], i))
                elif kind == "response.completed":
                    response = data["response"]
                    pending_tool |= _has_calls(response)
                    if not raw:
                        raw.append(adapter.extract_assistant_text(response))
                    _clean_blocks(response, prepared.tags)
                # A block boundary does not end a logical response. Hold only
                # events spanning an undecided tag, including their SSE framing.
                held.append(data)
                if terminal:
                    tail = stream.finalize()
                    if last_text and tail:
                        obj, field = last_text
                        obj[field] += tail
                        for item in held:
                            if isinstance(item, dict) and item.get("type") == "response.output_text.done" and item is not obj:
                                item["text"] += tail
                if not stream.active and not stream.pending:
                    for packet in flush():
                        yield packet
        except UpstreamLLMError as exc:
            yield ("event: error\ndata: " + json.dumps({"type": "error", "error": {"message": str(exc)}}) + "\n\n").encode()
            return
        prepared.tool_pending = pending_tool and terminal and not failed
        if not passthrough and terminal and not failed and not pending_tool and any(raw):
            prepared.answer = "".join(raw)

    return StreamingResponse(events(), media_type="text/event-stream", headers={**headers, "Cache-Control": "no-cache"})
