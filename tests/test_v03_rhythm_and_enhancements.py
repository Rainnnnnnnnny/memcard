import subprocess
from episodic_ctx.rhythm.estimator import AdaptiveRhythmEstimator
from episodic_ctx.rhythm.wake_policy import WakePolicy
from episodic_ctx.storage.sqlite_repo import SQLiteRepository
from episodic_ctx.storage.file_ledger import FileLedger
from episodic_ctx.storage.pin_proposals import PinProposalDetector
from episodic_ctx.models import Turn,EpisodeCard
from episodic_ctx.harnesses.git_context import get_git_dirty_files
from episodic_ctx.builder.context_builder import ContextBuilder
from episodic_ctx.builder.recall import recall_cold_cards


def test_rhythm_priors_bayesian_convergence_clamp_and_exclusions(tmp_path):
    r=AdaptiveRhythmEstimator(SQLiteRepository(tmp_path/"i"))
    for name,t,k in [("engineering",10,8000),("creative",9,16000),("general",10,12000)]:
        b=r.get_baseline(name)
        assert (b.t_hat,b.k_hat)==(t,k)
    def sample(kind,t=16,k=18000):
        return r.record_natural_closure(task_type="general",trigger_kind=kind,turns_count=t,prose_tokens=k)
    assert not sample("detox") and not sample("emergency")
    assert sample("is_close") and r.get_baseline().t_hat==11
    r.record_unfold_feedback(task_type="general",folded_turns=3,folded_prose_tokens=100)
    assert r.get_baseline().t_hat>11
    sample("topic_shift",1000,1000000)
    assert r.get_baseline().k_hat==32000
    assert r.lock("general",t_hat=6,k_hat=6000).locked
    assert r.unlock("general").t_hat==24
    assert r.reset("general").sample_count==0
    for _ in range(30):
        sample("manual_fold",1,1)
    assert r.get_baseline().t_hat==4 and r.get_baseline().k_hat==3000


def test_wake_policy_balanced_default_vs_eco_silent_and_break_ice(tmp_path):
    b=AdaptiveRhythmEstimator(SQLiteRepository(tmp_path/"i")).get_baseline()
    turns=[Turn(turn_id=i,session_id="s",user_content="x",assistant_content="y") for i in range(1,9)]
    for i in range(1,9):
        assert WakePolicy().evaluate(turns[:i],b).should_call_gatekeeper==(i>=3)
    eco=WakePolicy(budget_tier="eco")
    assert not eco.evaluate(turns[:3],b).should_call_gatekeeper
    assert eco.evaluate(turns[:4],b).should_call_gatekeeper
    assert eco.evaluate(turns[:1],b,has_detox_pre_trigger=True).should_call_gatekeeper
    assert eco.has_break_ice_signal(turns,previous_dirty_files={"x"},current_dirty_files={"y"})
    turns[2].user_content="就这么定"
    assert eco.evaluate(turns[:3],b,has_break_ice_signal=eco.has_break_ice_signal(turns[:3])).should_call_gatekeeper


def test_state_snapshot_five_open_tasks_cap_and_markdown_checkbox_hot_reload(tmp_path):
    l=FileLedger(tmp_path)
    assert l.save_state_snapshot("s","a"*600)=="a"*400
    import pytest
    l.save_pending_tasks("s",[f"t{i}" for i in range(300)])
    with pytest.raises(ValueError, match="300.*301"):
        l.save_pending_tasks("s",[f"other{i}" for i in range(301)])
    assert l.load_pending_tasks("s")[0].text == "t0"
    p=l.session_dir("s")/"state_snapshot.md"
    text=p.read_text(encoding="utf8")
    assert text.count("[ ]")==300 and "a"*400 in text
    p.write_text(text.replace("[ ]","[x]",1),encoding="utf8")
    assert sum(t.status=="open" for t in l.load_pending_tasks("s"))==299
    assert "done" in (p.parent/"pending_tasks.json").read_text(encoding="utf8")


def test_git_diff_aware_cold_card_recall_on_short_prompt_preserves_static_cache(tmp_path):
    def git(*args):
        subprocess.run(["git",*args],cwd=tmp_path,check=True)
    git("init")
    p=tmp_path/"auth_middleware.py"
    p.write_text("pass")
    git("add",".")
    git("-c","user.name=test","-c","user.email=test@example.invalid","commit","-m","init")
    p.write_text("pass\n")
    cards=[EpisodeCard(session_id="s",episode_id=f"ep_{i:03}",topic="sample",turn_range=(i,i),
        raw_pointer="raw",token_estimate=10,consolidator_model="mock") for i in range(1,27)]
    cards[0].rejected=["avoid auth_middleware.py"]
    q="还是报错，再修一下"
    hits=recall_cold_cards(q,cards[:-3],dirty_files=get_git_dirty_files(tmp_path))
    assert hits==cards[:1]
    def build(found):
        return ContextBuilder().build(system_messages=[],frozen_cards=cards,active_turns=[],
            current_user_message=q,recalled_cards=found,two_tier_trigger_cards=10,hot_card_window=3)
    assert build([]).static_prefix_sha256==build(hits).static_prefix_sha256


def test_repeated_prohibition_proposes_and_promotes_to_pinned_canon(tmp_path):
    d=PinProposalDetector(SQLiteRepository(tmp_path/"i"))
    ledger=FileLedger(tmp_path/"l")
    def hit(i):
        return d.observe_turn(project_id="p",turn_id=i,user_content="禁止把主角人设硬编码进通用框架",
                              existing_pinned_canon=ledger.load_pinned_canon("s"))
    assert not hit(2) and not hit(2)
    proposal,=hit(8)
    assert proposal.hit_count==2 and not ledger.load_pinned_canon("s")
    d.accept_proposal(proposal.id,lambda rule:ledger.add_pinned_rule("s",rule))
    assert "主角" in ledger.load_pinned_canon("s") and not hit(10) and not d.list_pending("p")


async def test_engine_semantic_wake_and_unfold_feedback(tmp_path):
    from episodic_ctx.engine import EpisodicEngine
    from episodic_ctx.config import build_memcard_default_config
    from episodic_ctx.llm.backends import BackendJSONResult

    class Recorder:
        def __init__(self):
            self.prompts=[]
        async def complete_json(self,messages,tier,**kw):
            self.prompts.append(messages[0]["content"])
            props = (kw.get("json_schema") or {}).get("properties") or {}
            is_gate = "should_fold" in props or (not props and tier=="lightweight")
            data={"is_close":False} if is_gate else {"topic":"demo"}
            return BackendJSONResult(data,"mock","stub")
        async def aclose(self):
            pass

    backend=Recorder()
    e=EpisodicEngine(build_memcard_default_config(memcard_home=tmp_path),backend=backend)
    try:
        turns=[e.repo.append_turn("sample","abc","def") for _ in range(4)]
        e.rhythm_estimator.lock("general",t_hat=12,k_hat=7500)
        for n in range(1,5):
            await e.gatekeeper.evaluate(active_turns=turns[:n])
        assert len(backend.prompts)==2 and "0.2500" in backend.prompts[0]
        e.config.orchestration.budget_tier="eco"
        await e.gatekeeper.evaluate(active_turns=turns[:3])
        assert len(backend.prompts)==2
        await e.gatekeeper.evaluate(active_turns=turns[:3],previous_dirty_files={"x"},current_dirty_files={"y"})
        assert len(backend.prompts)==3
        e.rhythm_estimator.unlock("general")
        card=await e.manual_fold("sample")
        b=e.rhythm_estimator.get_baseline()
        assert b.sample_count==1
        e.record_unfold("sample",e.ledger.load_raw_archive("sample",card.episode_id))
        assert e.rhythm_estimator.get_baseline().t_hat>b.t_hat
        await e.refold_episode("sample",card.episode_id)
        assert e.get_quota_summary().refold_calls==1
    finally:
        await e.aclose()


def test_stage11_eco_minimum_precedes_break_ice_and_pressure(tmp_path):
    baseline = AdaptiveRhythmEstimator(SQLiteRepository(tmp_path / "i")).get_baseline()
    policy = WakePolicy(budget_tier="eco")
    turns = [Turn(session_id="s", turn_id=n, user_content="就这么定", assistant_content="x",
                  prose_token_estimate=12000) for n in (1, 2)]
    for n in (1, 2):
        active = turns[:n]
        assert policy.has_break_ice_signal(active)
        assert not policy.evaluate(active, baseline, has_break_ice_signal=True).should_call_gatekeeper
        assert policy.evaluate(active, baseline, has_detox_pre_trigger=True).should_call_gatekeeper


def test_stage11_proposal_evidence_is_qualified_by_session(tmp_path):
    repo = SQLiteRepository(tmp_path / "pins.db")
    detector = PinProposalDetector(repo)
    args = dict(project_id="p", turn_id=1, user_content="不要删除备份")
    assert not detector.observe_turn(**args, session_id="first")
    assert not detector.observe_turn(**args, session_id="first")
    proposal, = detector.observe_turn(**args, session_id="second")
    assert proposal.hit_count == 2 and proposal.evidence_turns == [1, 1]
    assert not detector.observe_turn(**args, session_id="second")
    assert detector.observe_turn(**args)[0].hit_count == 3
    assert not detector.observe_turn(**args)
    assert detector.list_pending("p")[0].evidence_turns == [1, 1, 1]
