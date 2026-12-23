import subprocess
import pytest
from episodic_ctx.storage.scope import ScopeManager
from episodic_ctx.storage.sqlite_repo import SQLiteRepository
from episodic_ctx.builder.handoff_renderer import render_handoff_context
from episodic_ctx.harnesses.base import strip_memcard_context
from episodic_ctx.models import EpisodeCard


@pytest.fixture
def project(tmp_path):
    work=tmp_path/"work"
    work.mkdir()
    manager=ScopeManager(SQLiteRepository(tmp_path/"index.db"),memcard_home=tmp_path/"home")
    return manager,work


def git(path,*args):
    subprocess.run(["git",*args],cwd=path,check=True)


def init(path):
    git(path,"init","-b","main")
    git(path,"-c","user.name=test","-c","user.email=test@example.invalid","commit","--allow-empty","-m","init")


def test_scope_resolution_git_repo_worktree_detached_and_non_git(project):
    m,p=project
    assert m.resolve_scope(p).git_branch=="default"
    init(p)
    main=m.resolve_scope(p)
    other=p.parent/"other"
    git(p,"worktree","add","-b","feature",str(other))
    assert m.resolve_scope(other).project_id==main.project_id
    assert m.resolve_scope(other).git_branch=="feature"
    git(p,"checkout","--detach")
    assert m.resolve_scope(p).git_branch=="detached_"+main.head_commit_sha


def test_init_local_mode_creates_gitignore_and_takes_precedence(project):
    m,p=project
    m.init_project(p)
    local=m.init_project(p,local=True)
    assert m.resolve_scope(p)==local and local.storage_mode=="local"
    text=(p/".memcard"/".gitignore").read_text()
    assert "index.db*" in text and "sessions/*/archive/" in text


def test_cross_harness_same_branch_handoff_packet_and_sentinels(project):
    m,p=project
    scope=m.init_project(p)
    m.update_handoff_meta(scope,last_harness="claude_code",last_session_id="s")
    m.save_branch_state(scope,head_text="latest",tasks=["verify"])
    head,tasks=m.load_branch_state(scope)
    packet=render_handoff_context(project_slug=scope.repo_slug,git_branch=scope.git_branch,
        current_harness="codex",previous_harness=m.load_handoff_meta(scope).last_harness,
        branch_head_state=head,open_tasks=tasks,pinned_canon="rule")
    assert packet.mode=="handoff" and packet.open_tasks_count==1 and packet.estimated_tokens<=2200
    assert all(x in packet.inject_text for x in ["latest","verify","rule","claude_code","codex"])
    assert not strip_memcard_context(packet.inject_text)


def test_branch_isolation_never_leaks_other_branch_head_or_tasks(project):
    m,p=project
    init(p)
    git(p,"checkout","-b","feat/auth")
    a=m.init_project(p)
    m.save_branch_state(a,head_text="auth",tasks=["a"])
    m.add_pinned_rule(a,"shared")
    git(p,"checkout","-b","feat/ui")
    b=m.resolve_scope(p)
    assert m.load_branch_state(b)==("",[]) and "shared" in m.load_project_pinned_canon(b)
    m.save_branch_state(b,head_text="ui",tasks=["b"])
    assert m.load_branch_state(a)[1][0].text=="a"


def test_parallel_sessions_same_branch_isolated_buffers_shared_timeline(project):
    m,p=project
    scope=m.init_project(p)
    ledger=m.get_session_ledger(scope)
    for key in ["one","two"]:
        s=m.repo.find_or_create_harness_session(scope.project_id,scope.git_branch,"codex",key)
        turn=m.repo.append_turn(s.session_id,key,"test")
        assert turn.turn_id==1
        card=EpisodeCard(session_id=s.session_id,episode_id="ep_001",turn_range=(1,1),topic=key,
            raw_pointer="archive/ep_001_raw.jsonl",token_estimate=1,consolidator_model="mock")
        ledger.save_episode(card,[turn])
    assert {c.topic for c in m.list_project_cards(scope,branch=scope.git_branch)}=={"one","two"}


def test_schema_upgrade_reopen_preserves_turns_and_cursor(project):
    m,p=project
    scope=m.init_project(p)
    meta=m.repo.find_or_create_harness_session(scope.project_id,"default","codex","abc")
    m.repo.append_turn(meta.session_id,"test","reply")
    m.repo.update_transcript_offset(meta.session_id,128)
    path=m.repo.db_path
    m.repo.close()
    repo=SQLiteRepository(path)
    assert repo.get_session(meta.session_id).transcript_offset==128
    assert repo.get_active_turns(meta.session_id)[0].user_content=="test"
    with repo._connect() as c:
        assert c.execute("PRAGMA user_version").fetchone()[0]==3
        assert c.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
    repo.close()


async def test_stage11_project_recall_and_list_allow_explicit_branch(project):
    from episodic_ctx.mcp_server.server import dispatch

    manager, cwd = project
    init(cwd)
    scope = manager.init_project(cwd)
    ledger = manager.get_session_ledger(scope)
    for branch in ("main", "old"):
        meta = manager.repo.find_or_create_harness_session(scope.project_id, branch, "codex", branch)
        sid = meta.session_id
        turn = manager.repo.append_turn(sid, "u", "a")
        card = EpisodeCard(session_id=sid, episode_id="ep_001", topic=branch,
                           rejected=["legacy.py unstable_codec corrupt_frame"] if branch == "old" else [],
                           turn_range=(1, 1), raw_pointer="raw", token_estimate=1, consolidator_model="fake")
        ledger.save_episode(card, [turn])

    async def branches(tool, **filters):
        args = dict(cwd=str(cwd), query="legacy.py unstable_codec corrupt_frame", include_git_diff=False, **filters)
        result = await dispatch(None, manager, tool, args)
        return {c.git_branch for c in result["cards"]}

    assert await branches("memcard_list_cards") == {"main", "old"}
    assert await branches("memcard_list_cards", branch="main") == {"main"}
    assert await branches("memcard_recall") == {"old"}
    assert await branches("memcard_recall", branch="old") == {"old"}
    assert not await branches("memcard_recall", branch="main")


def test_stage11_head_keeps_prefix_raw_keeps_suffix_and_tasks_heading():
    from episodic_ctx.models import Turn, PendingTask

    args = dict(project_slug="p", git_branch="main", current_harness="codex", source="compact")
    head = render_handoff_context(**args, branch_head_state="FIRST"+"中"*380+"LAST", max_tokens=100)
    assert "FIRST" in head.inject_text and "LAST" not in head.inject_text
    raw = Turn(session_id="s", turn_id=1, user_content="EARLY", assistant_content="文"*500+"ENDMARK")
    packet = render_handoff_context(**args, raw_tail_fallback_turns=[raw],
                                    open_tasks=[PendingTask(id="one", text="check")], max_tokens=130)
    assert "## Open Tasks\n- [ ] [P1] check" in packet.inject_text
    assert "ENDMARK" in packet.inject_text and "EARLY" not in packet.inject_text
    assert packet.estimated_tokens <= 130
