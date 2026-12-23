"""Streaming transcript reader and deterministic offline orchestration exercise."""
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from episodic_ctx.builder.tool_compactor import measure
from episodic_ctx.config import AppConfig, StorageConfig, PROFILE_SPECS
from episodic_ctx.engine import EpisodicEngine
from episodic_ctx.models import estimate_tokens


def read_pairs(path: Path):
    for user, answer, _ in _records(path):
        yield user, answer


def _tool_messages(tools):
    for i, tool in enumerate(tools):
        args = "".join(tool["args"]).strip() or "{}"
        yield {"role": "assistant", "content": None, "tool_calls": [
            {"id": str(i), "type": "function", "function": {"name": tool["name"], "arguments": args}}]}
        yield {"role": "tool", "tool_call_id": str(i), "content": "".join(tool["output"]).rstrip("\n")}


def _records(path: Path):
    """Read one turn at a time. Only explicit argument and output fences become tool data."""
    tools, fence, section = [], False, None
    with path.open(encoding="utf-8-sig") as source:
        if path.suffix.lower() == ".jsonl":
            for line in source:
                if line.strip():
                    row = json.loads(line)
                    yield row["user"], row["assistant"], []
            return
        user, reply, target = [], [], None
        transcript = False
        for line in source:
            heading = line.strip()
            if fence:
                if heading == "```":
                    fence, section = False, None
                else:
                    tools[-1][section].append(line)
                continue
            if heading.startswith("## 👤 用户") or re.fullmatch(r"## Turn \d+", heading):
                if user:
                    yield "".join(user).strip(), "".join(reply).strip(), list(_tool_messages(tools))
                user, reply = [], []
                tools, section, fence = [], None, False
                transcript = heading.startswith("## 👤")
                target = user if transcript else None
            elif transcript:
                if heading.startswith("### 🔧"):
                    name = re.search(r"`([^`]+)`", heading)
                    tools.append({"name": name[1] if name else "tool", "args": [], "output": []})
                    target, section = None, None
                elif tools and heading.startswith("**调用参数**"):
                    section = "args"
                elif tools and heading.startswith("**实际输出**"):
                    section = "output"
                elif section and heading.startswith("```"):
                    fence = True
                elif heading.startswith("## 🤖 助手"):
                    target = reply
                elif heading.startswith(("### 🔧", "### 📤", "## 🧠", "<details", "# 20")):
                    target = None
                elif target is user and line.startswith(">"):
                    user.append(line.removeprefix(">").lstrip(" "))
                elif target is reply and heading != "---":
                    reply.append(line)
            elif heading == "### User":
                target = user
            elif heading == "### Model":
                target = reply
            elif target is not None and heading != "---":
                target.append(line)
        if user:
            yield "".join(user).strip(), "".join(reply).strip(), list(_tool_messages(tools))


@dataclass(frozen=True)
class OfflineReplayReport:
    total_turns: int
    episodes_folded: int
    token_reduction_pct: float
    peak_reduction_pct: float
    prefix_stability_pct: float | None
    routing: dict[str, int]
    prefix_checks: int
    history_checks: int
    history_mismatches: int
    archive_turns: int
    archive_matches: int
    memory_probes: int
    memory_matches: int
    errors: int
    warnings: int
    warning_reasons: dict[str, int]
    sync_checks: int


def _digest(messages):
    raw = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).digest()


def _messages(turn):
    return turn.raw_messages or [{"role": "user", "content": turn.user_content},
                                 {"role": "assistant", "content": turn.assistant_content}]


def _history_matches(engine, built, current, sources):
    """Verify the effective active suffix, not just the static ledger hash."""
    active = engine.repo.get_active_turns("offline")
    if built.active_turn_ids != [t.turn_id for t in active]:
        return False
    length = sum(len(_messages(t)) for t in active) + len(current)
    suffix = built.messages[-length:]
    if suffix[-len(current):] != current or len(suffix) != length:
        return False
    offset = 0
    for turn in active:
        width = len(_messages(turn))
        restored = []
        for msg in suffix[offset:offset + width]:
            content = msg.get("content")
            if msg["role"] == "tool" and isinstance(content, str):
                match = re.match(r"\[ARCHIVED TOOL OUTPUT: (blob_[a-f0-9]+) \|", content)
                if match:
                    blob = engine.ledger.load_blob("offline", match[1])
                    if not blob:
                        return False
                    msg = dict(msg, content=blob["content"])
            restored.append(msg)
        if turn.turn_id not in sources or _digest(restored) != sources[turn.turn_id][0]:
            return False
        offset += width
    return True


def _verify_frozen(engine, sources, folds):
    cards = {card.episode_id: card for card in engine.ledger.load_cards("offline")}
    expected = matches = probes = retained = errors = 0
    for event in folds:
        info = event["payload"]
        eid = info["episode_id"]
        start, end = info["turn_range"]
        try:
            archive = engine.ledger.load_raw_archive("offline", eid)
        except (ValueError, OSError):
            archive = []
        card = cards.get(eid)
        if len(archive) != end - start + 1 or not card:
            errors += 1
        for pos, tid in enumerate(range(start, end + 1)):
            expected += 1
            if tid not in sources:
                continue
            digest, excerpts = sources[tid]
            if pos < len(archive) and archive[pos].turn_id == tid and _digest(_messages(archive[pos])) == digest:
                matches += 1
            elif pos < len(archive):
                errors += 1
            if excerpts:
                probes += 1
                if card and any(all(part in fact for part in excerpts) for fact in card.confirmed):
                    retained += 1
    return expected, matches, probes, retained, errors


async def run_offline_replay(path: Path, *, profile: str = "general", max_turns: int | None = None,
                             semantic: bool = False) -> OfflineReplayReport:
    if profile not in PROFILE_SPECS:
        raise ValueError("Unknown profile")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        cfg = AppConfig(storage=StorageConfig(root_dir=root, sqlite_path=root / "index.db"))
        cfg.orchestration.default_profile = profile
        if semantic:
            cfg.orchestration.gatekeeper_mode = "semantic_llm"
        # Replay client history through Prefix-Diff within a bounded window.
        # After the cap the append-only reader uses thin requests, never a partial prefix.
        history, sources = [], {}
        mismatches = sync_checks = 0

        def mock(request):
            body = json.loads(request.content)
            system, prompt = [m["content"] for m in body["messages"]]
            if "Online Gatekeeper" in system:
                close = any(k in user for k in ("就这么定", "定稿", "换个话题", "先这样", "聊点别的"))
                data = {"is_close": close}
            else:
                # Extractive stand-in. Only raw turns from this episode enter the card.
                parts = re.findall(r"\[User\]:\n(.*?)\n\n\[Assistant\]:\n(.*?)(?=\n\n--- Turn|\n\n请严格)", prompt, re.S)
                data = {"topic": parts[0][0][:40].strip() or "对话",
                        "confirmed": [u[:60] + " / " + a[:80] for u, a in parts]}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})

        engine = EpisodicEngine(cfg, transport=httpx.MockTransport(mock))
        full_total = count = baseline = total = peak = full_peak = hits = eligible = 0
        previous = None
        routes = Counter()
        try:
            for user, answer, tools in islice(_records(Path(path)), max_turns):
                current = [{"role": "user", "content": user}, *tools]
                if baseline > 64000:
                    history.clear()
                    cfg.orchestration.enable_prefix_diff_sync = False
                if history:
                    sync_checks += 1
                prepared = await engine.prepare_request({"messages": [*history, *current]},
                                                        explicit_session_header="offline", profile=profile)
                built = prepared.built_context
                if not built:
                    raise ValueError(prepared.fallback_reason or "Expected conversation text")
                baseline += sum(measure(current))
                full_peak = max(full_peak, baseline)
                total += built.estimated_prompt_tokens
                peak = max(peak, built.estimated_prompt_tokens)
                if (prepared.session_id != "offline" or
                        not _history_matches(engine, built, current, sources)):
                    mismatches += 1
                if (previous and previous.cache_breakpoint_index is not None
                        and built.cache_breakpoint_index is not None
                        and previous.card_ids_used == built.card_ids_used
                        and previous.cold_index_card_ids == built.cold_index_card_ids):
                    eligible += 1
                    hits += previous.static_prefix_sha256 == built.static_prefix_sha256
                previous = built
                full_total += baseline
                baseline += estimate_tokens(answer)
                count += 1
                original = [*current, {"role": "assistant", "content": answer}]
                sources[count] = (_digest(original), tuple(s[:24].strip() for s in (user, answer) if s.strip()))
                if cfg.orchestration.enable_prefix_diff_sync:
                    history.extend(original)
                await engine.schedule_post_turn(session_id=prepared.session_id, user_content=user,
                                                assistant_content_raw=answer, prepared=prepared,
                                                in_progress_messages=current if tools else None)
            if not count:
                raise ValueError("No turns found")
            events = engine.repo.list_audit_events("offline", limit=-1)
            counts = Counter(ev["event_type"] for ev in events)
            reasons = Counter(issue for ev in events if ev["event_type"] == "integrity_warning"
                              for issue in ev["payload"].get("issues", []))
            if counts["cas_discarded"]:
                reasons["cas_discarded"] = counts["cas_discarded"]
            folds = [ev for ev in events if ev["event_type"] == "consolidation"]
            routes.update(ev["payload"]["tier"] for ev in folds)
            expected, matches, probes, retained, invalid = _verify_frozen(engine, sources, folds)
            errors = counts["fallback_error"] + counts["generation_aborted"] + invalid + mismatches
            if expected + len(engine.repo.get_active_turns("offline")) != count:
                errors += 1
            return OfflineReplayReport(
                total_turns=count, episodes_folded=len(folds), routing=dict(routes),
                token_reduction_pct=100 * (1 - total / max(full_total, 1)),
                peak_reduction_pct=100 * (1 - peak / max(full_peak, 1)),
                prefix_checks=eligible, prefix_stability_pct=100 * hits / eligible if eligible else None,
                history_checks=count, history_mismatches=mismatches, archive_turns=expected,
                archive_matches=matches, memory_probes=probes, memory_matches=retained,
                errors=errors, warnings=counts["integrity_warning"] + counts["cas_discarded"],
                warning_reasons=dict(reasons), sync_checks=sync_checks)
        finally:
            await engine.aclose()
