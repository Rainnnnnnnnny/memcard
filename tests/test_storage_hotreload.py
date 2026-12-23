"""Unit tests for Step 2: SQLite repository, JSON/MD dual-persistence, immutability, and hot-reload."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from episodic_ctx.models import EpisodeCard, Turn
from episodic_ctx.storage.file_ledger import FileLedger, ImmutableEpisodeError
from episodic_ctx.storage.sqlite_repo import SQLiteRepository


def _make_sample_turns(session_id: str) -> list[Turn]:
    return [
        Turn(
            turn_id=1,
            session_id=session_id,
            user_content="主角设定为30岁女法医，不使用超自然设定。",
            assistant_content="收到，已锁定现实主义法医主角设定。",
        ),
        Turn(
            turn_id=2,
            session_id=session_id,
            user_content="之前提过的双胞胎妹妹线太狗血，彻底否决掉。",
            assistant_content="明白，双胞胎妹妹线已废除，不再提及。",
        ),
    ]


def _make_sample_card(session_id: str, episode_id: str = "ep_001") -> EpisodeCard:
    return EpisodeCard(
        episode_id=episode_id,
        session_id=session_id,
        turn_range=(1, 2),
        topic="主角核心设定与废稿排除",
        confirmed=["主角为30岁女法医"],
        constraints=["严禁引入任何超自然元素"],
        rejected=["双胞胎妹妹支线（过于狗血，已彻底废除）"],
        open_questions=["第一案的发生城市待定"],
        raw_pointer=f"archive/{episode_id}_raw.jsonl",
        token_estimate=128,
        consolidator_model="mock-flash",
    )


def test_sqlite_turns_and_folding(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "index.db")
    meta = repo.get_or_create_session("sess_001", fingerprint="fp_abc")
    assert meta.turn_count == 0
    assert repo.find_session_by_fingerprint("fp_abc") is not None

    t1 = repo.append_turn("sess_001", "hello 1", "reply 1")
    t2 = repo.append_turn("sess_001", "hello 2", "reply 2")
    assert [t.turn_id for t in repo.get_active_turns("sess_001")] == [1, 2]
    assert t1.token_estimate > 0 and t2.char_count > 0

    ledger = FileLedger(tmp_path / "sessions", repo=repo)
    card = _make_sample_card("sess_001", "ep_001")
    saved = ledger.save_episode(card, [t1, t2])
    repo.mark_turns_folded("sess_001", [t1.turn_id, t2.turn_id], saved.episode_id, boundary_damping_next=True)

    assert repo.get_active_turns("sess_001") == []
    updated = repo.get_session("sess_001")
    assert updated is not None
    assert updated.episode_count == 1
    assert updated.active_start_turn == 3
    assert updated.boundary_damping_active is True
    assert repo.next_episode_id("sess_001") == "ep_002"


def test_dual_write_raw_archive_and_immutability(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "index.db")
    repo.get_or_create_session("sess_immut")
    ledger = FileLedger(tmp_path / "sessions", repo=repo)

    turns = _make_sample_turns("sess_immut")
    card = _make_sample_card("sess_immut", "ep_001")
    saved = ledger.save_episode(card, turns)

    json_file = ledger.card_json_path("sess_immut", "ep_001")
    md_file = ledger.card_md_path("sess_immut", "ep_001")
    raw_file = ledger.archive_path("sess_immut", "ep_001")

    assert json_file.exists()
    assert md_file.exists()
    assert raw_file.exists()
    assert saved.frozen is True
    assert saved.user_verified is False

    # Verify MD contains all 4 semantic slots
    md_text = md_file.read_text(encoding="utf-8")
    assert "## Confirmed" in md_text
    assert "## Constraints" in md_text
    assert "## Rejected (DO NOT REVIVE)" in md_text
    assert "## Open Questions" in md_text
    assert "双胞胎妹妹支线" in md_text

    # Verify lossless JSONL round-trip
    archived_turns = ledger.load_raw_archive("sess_immut", "ep_001")
    assert len(archived_turns) == 2
    assert archived_turns[0].user_content == turns[0].user_content
    assert archived_turns[1].assistant_content == turns[1].assistant_content

    # Hard Invariant 3: automated overwrite of an existing frozen episode MUST fail
    with pytest.raises(ImmutableEpisodeError):
        ledger.save_episode(card, turns)


def test_hot_reload_on_manual_json_edit(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "index.db")
    repo.get_or_create_session("sess_edit")
    ledger = FileLedger(tmp_path / "sessions", repo=repo)

    turns = _make_sample_turns("sess_edit")
    card = _make_sample_card("sess_edit", "ep_001")
    ledger.save_episode(card, turns)

    # First load should stay user_verified=False
    loaded_before = ledger.load_cards("sess_edit")
    assert len(loaded_before) == 1
    assert loaded_before[0].user_verified is False

    # Simulate user manually editing ep_001.json (fixing an extracted constraint & adding a rejected item)
    json_path = ledger.card_json_path("sess_edit", "ep_001")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["constraints"].append("主角左撇子（人工补充）")
    data["rejected"].append("时间旅行设定")
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    # Bump mtime explicitly to simulate distinct filesystem timestamp
    st = json_path.stat()
    os.utime(json_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    # Next turn hot-reload should pick up edits, flip user_verified=True, and re-sync MD & SQLite
    loaded_after = ledger.load_cards("sess_edit")
    assert len(loaded_after) == 1
    reloaded = loaded_after[0]
    assert reloaded.user_verified is True
    assert reloaded.frozen is True
    assert "主角左撇子（人工补充）" in reloaded.constraints
    assert "时间旅行设定" in reloaded.rejected

    # Markdown sibling view must be synced automatically
    md_text = ledger.card_md_path("sess_edit", "ep_001").read_text(encoding="utf-8")
    assert "主角左撇子（人工补充）" in md_text
    assert "**User Verified**: `true`" in md_text

    # SQLite index and audit log must reflect the hot reload
    idx = repo.get_episode_index("sess_edit")["ep_001"]
    assert idx["user_verified"] == 1
    events = repo.list_audit_events("sess_edit", event_type="hot_reload")
    assert len(events) == 1

    # Fresh FileLedger instance (simulating process restart) should still recognize persisted edit cleanly
    ledger2 = FileLedger(tmp_path / "sessions", repo=repo)
    reloaded_restart = ledger2.load_cards("sess_edit")[0]
    assert reloaded_restart.user_verified is True
    assert "主角左撇子（人工补充）" in reloaded_restart.constraints


def test_hot_reload_on_manual_markdown_edit(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "index.db")
    repo.get_or_create_session("sess_md_edit")
    ledger = FileLedger(tmp_path / "sessions", repo=repo)

    ledger.save_episode(_make_sample_card("sess_md_edit", "ep_001"), _make_sample_turns("sess_md_edit"))

    md_path = ledger.card_md_path("sess_md_edit", "ep_001")
    md_text = md_path.read_text(encoding="utf-8")
    md_text = md_text.replace("- 主角为30岁女法医", "- 主角为32岁资深女法医（Markdown 手改）")
    md_path.write_text(md_text, encoding="utf-8")
    st = md_path.stat()
    os.utime(md_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    reloaded = ledger.load_cards("sess_md_edit")[0]
    assert reloaded.user_verified is True
    assert "主角为32岁资深女法医（Markdown 手改）" in reloaded.confirmed

    # Authoritative JSON must now contain the synced edit
    synced_json = json.loads(ledger.card_json_path("sess_md_edit", "ep_001").read_text(encoding="utf-8"))
    assert "主角为32岁资深女法医（Markdown 手改）" in synced_json["confirmed"]
    assert synced_json["user_verified"] is True
