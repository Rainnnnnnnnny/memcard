"""Empirical Bayes personal attention rhythm estimator (<1ms local SQLite stats, 0 extra LLM calls).

Computes personalized `(T_hat, K_hat)` baselines per task type (`engineering`, `creative`, `general`)
to replace static `12 turns / 16k prose` pressure denominators fed into the Flash LLM Gatekeeper.
"""

from __future__ import annotations

from episodic_ctx.models import RhythmBaseline, TaskType, utc_now_iso
from episodic_ctx.storage.sqlite_repo import SQLiteRepository

TASK_PRIORS: dict[TaskType, tuple[float, float]] = {
    "engineering": (10.0, 8000.0),
    "creative": (9.0, 16000.0),
    "general": (10.0, 12000.0),
}
PRIOR_WEIGHT: float = 5.0
CLAMP_TURNS: tuple[float, float] = (4.0, 24.0)
CLAMP_TOKENS: tuple[float, float] = (3000.0, 32000.0)

# Only natural closures feed baseline estimation; detox/emergency are strictly excluded.
NATURAL_TRIGGERS: frozenset[str] = frozenset({"is_close", "topic_shift", "manual_fold", "feedback_unfold", "bootstrap"})
EXCLUDED_TRIGGERS: frozenset[str] = frozenset(
    {"detox", "emergency", "safety_guardrail", "single_turn_milestone", "milestone", "auto_rollover"}
)


def fold_pressure(turns, prose, context, folded, rhythm):
    """Shared fold pressure recommendation (enforces a two-turn floor for cliff alerts)."""
    if context >= 120_000 and turns >= (max(2, rhythm.t_hat * 0.5) if folded else 2):
        return "cliff"
    if turns >= rhythm.t_hat or prose >= rhythm.k_hat:
        return "pressure"
    return None


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class AdaptiveRhythmEstimator:
    """Persists natural episode closure statistics and computes clamped Empirical Bayes baselines.

    Behavior:
    - Implement SQLite persistence (`rhythm_observations` & `rhythm_overrides`, schema v2).
    - `record_natural_closure(...)`: ignore any trigger in `EXCLUDED_TRIGGERS`.
    - `record_unfold_feedback(...)`: nudge baseline gently upward (e.g., `prev * 1.15`, weight `0.5`)
      when a user unfolds a newly folded card within 2 turns.
    - `get_baseline(task_type, wake_ratio=0.35) -> RhythmBaseline`: apply lock override if set,
      otherwise compute `(m*T0 + sum(w_i*T_i)) / (m + sum(w_i))` clamped to `CLAMP_TURNS`/`CLAMP_TOKENS`.
    - `lock`, `unlock`, `reset` for white-box `/ui` & CLI control.
    """

    def __init__(self, repo: SQLiteRepository, *, wake_ratio: float = 0.35) -> None:
        self.repo = repo
        self.wake_ratio = wake_ratio

    def get_baseline(self, task_type: TaskType = "general") -> RhythmBaseline:
        t0, k0 = TASK_PRIORS[task_type]
        with self.repo._connect() as c:
            n,w,t,k = c.execute("""SELECT count(*),sum(weight),sum(weight*turns_count),
                sum(weight*prose_tokens) FROM rhythm_observations WHERE task_type=?
                AND trigger_kind IN ('is_close','topic_shift','manual_fold','feedback_unfold','bootstrap')""",
                (task_type,)).fetchone()
            lock = c.execute("SELECT locked_turns,locked_tokens FROM rhythm_overrides WHERE task_type=? AND locked",
                             (task_type,)).fetchone()
        if lock:
            t0,k0 = lock
        elif n:
            t0 = (PRIOR_WEIGHT*t0+t)/(PRIOR_WEIGHT+w)
            k0 = (PRIOR_WEIGHT*k0+k)/(PRIOR_WEIGHT+w)
        return RhythmBaseline(
            task_type=task_type,
            t_hat=clamp(t0,*CLAMP_TURNS),
            k_hat=clamp(k0,*CLAMP_TOKENS),
            sample_count=n,
            locked=bool(lock),
            wake_ratio=self.wake_ratio,
        )

    def record_natural_closure(
        self,
        *,
        task_type: TaskType,
        turns_count: float,
        prose_tokens: float,
        trigger_kind: str,
        project_id: str | None = None,
        session_id: str | None = None,
        weight: float = 1.0,
    ) -> bool:
        """Record a natural episode closure. Returns False if excluded (detox/emergency)."""
        if trigger_kind not in NATURAL_TRIGGERS or weight <= 0:
            return False
        with self.repo._connect() as c:
            c.execute("""INSERT INTO rhythm_observations(project_id,session_id,task_type,turns_count,
                    prose_tokens,trigger_kind,weight,created_at) VALUES(?,?,?,?,?,?,?,?)""",
                    (project_id,session_id,task_type,turns_count,prose_tokens,trigger_kind,weight,utc_now_iso()))
        return True

    def record_unfold_feedback(
        self,
        *,
        task_type: TaskType,
        folded_turns: float,
        folded_prose_tokens: float,
        project_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Gentle upward calibration when a card is unfolded right after folding."""
        prev = self.get_baseline(task_type)
        self.record_natural_closure(task_type=task_type, project_id=project_id, session_id=session_id,
            turns_count=min(24,prev.t_hat*1.15), prose_tokens=min(32000,prev.k_hat*1.15),
            trigger_kind="feedback_unfold",weight=.5)

    def lock(self, task_type: TaskType, *, t_hat: float, k_hat: float) -> RhythmBaseline:
        with self.repo._connect() as c:
            c.execute("INSERT OR REPLACE INTO rhythm_overrides VALUES(?,1,?,?,?)",
                      (task_type,t_hat,k_hat,utc_now_iso()))
        return self.get_baseline(task_type)

    def unlock(self, task_type: TaskType) -> RhythmBaseline:
        with self.repo._connect() as c:
            c.execute("DELETE FROM rhythm_overrides WHERE task_type=?", (task_type,))
        return self.get_baseline(task_type)

    def reset(self, task_type: TaskType) -> RhythmBaseline:
        with self.repo._connect() as c:
            c.execute("DELETE FROM rhythm_overrides WHERE task_type=?", (task_type,))
            c.execute("DELETE FROM rhythm_observations WHERE task_type=?", (task_type,))
        return self.get_baseline(task_type)
