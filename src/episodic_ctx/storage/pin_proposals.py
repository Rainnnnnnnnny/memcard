"""Deterministic repeated-prohibition detector proposing promotion to `pinned_canon.md` (cures D-2).

Zero extra LLM calls: normalizes prohibition sentences across turns, merges semantically similar
variants via bigram/token Jaccard similarity, and emits a pending `PinProposal` when hit_count >= 2.
Never silently mutates `pinned_canon.md` without explicit user approval (`accept_proposal`).
"""

from __future__ import annotations

import re
from functools import lru_cache
import json
from episodic_ctx.models import PinProposal, utc_now_iso
from episodic_ctx.storage.sqlite_repo import SQLiteRepository

PROHIBITION_CUES: tuple[str, ...] = (
    "不要",
    "禁止",
    "别再",
    "绝不",
    "严禁",
    "切勿",
    "不能再",
    "重申",
    "再说一遍",
    "never ",
    "don't ",
    "do not ",
    "must not ",
    "stop ",
    "forbid",
)


class PinProposalDetector:
    """Scans user turns for repeated prohibitions and manages `pin_proposals` lifecycle.

    Behavior:
    - `extract_prohibitions(text) -> list[str]`
    - `observe_turn(project_id, turn_id, user_content, existing_pinned_canon="") -> list[PinProposal]`
    - `list_pending(project_id) -> list[PinProposal]`
    - `accept_proposal(proposal_id, add_pinned_fn) -> PinProposal`
    - `dismiss_proposal(proposal_id) -> PinProposal`
    """

    def __init__(
        self,
        repo: SQLiteRepository,
        *,
        similarity_threshold: float = 0.55,
        min_hits_to_propose: int = 2,
    ) -> None:
        self.repo = repo
        self.similarity_threshold = similarity_threshold
        self.min_hits_to_propose = min_hits_to_propose

    def observe_turn(
        self,
        *,
        project_id: str,
        turn_id: int,
        user_content: str,
        existing_pinned_canon: str = "",
        session_id: str | None = None,
    ) -> list[PinProposal]:
        # Legacy evidence entries are bare turn numbers. New callers can
        # qualify a turn by session without changing the public list[int].
        marker = turn_id if session_id is None else [session_id, turn_id]
        hits = []
        with self.repo.fold_transaction(), self.repo._connect() as c:
            for rule in self.extract_prohibitions(user_content):
                key = self.normalize(rule)
                if not key or any(self.similar(key,self.normalize(line)) for line in existing_pinned_canon.split("\n")):
                    continue
                row = next((r for r in c.execute("SELECT * FROM pin_proposals WHERE project_id=?",(project_id,))
                            if self.similar(key,r["normalized_key"])),None)
                now = utc_now_iso()
                if row is None:
                    inserted = c.execute("""INSERT INTO pin_proposals(project_id,normalized_key,rule_text,
                        evidence_turns_json,created_at,updated_at) VALUES(?,?,?,?,?,?)
                        ON CONFLICT(project_id,normalized_key) DO NOTHING""",
                        (project_id,key,rule,json.dumps([marker]),now,now))
                    if inserted.rowcount:
                        continue
                    row = c.execute("SELECT * FROM pin_proposals WHERE project_id=? AND normalized_key=?",
                                    (project_id, key)).fetchone()
                if row:
                    evidence = json.loads(row["evidence_turns_json"])
                    if row["status"]!="pending" or marker in evidence:
                        continue
                    evidence.append(marker)
                    c.execute("UPDATE pin_proposals SET hit_count=?,evidence_turns_json=?,updated_at=? WHERE id=?",
                              (len(evidence),json.dumps(evidence),now,row["id"]))
                    if len(evidence)>=self.min_hits_to_propose:
                        hits.append(self._get(c,row["id"]))
        return hits

    @staticmethod
    def extract_prohibitions(text):
        return [s.strip() for s in re.split(r"[。！？!?；;\n]|\.(?=\s|$)",text)
                if any(k in s.lower() for k in PROHIBITION_CUES)]

    @staticmethod
    def normalize(rule):
        rule = rule.lower()
        for cue in PROHIBITION_CUES:
            rule = rule.replace(cue,"")
        return re.sub(r"[^\w]","",rule)

    @staticmethod
    @lru_cache(maxsize=512)
    def _grams(s):
        return {s[i:i+2] for i in range(len(s)-1)} | set(re.findall("[a-z0-9_]+",s))

    def similar(self,a,b):
        if a==b:
            return True
        x,y = self._grams(a),self._grams(b)
        return len(x & y) >= self.similarity_threshold * max(1,len(x | y))

    @staticmethod
    def _get(c,pid):
        row = c.execute("SELECT * FROM pin_proposals WHERE id=?",(pid,)).fetchone()
        if not row:
            raise KeyError(pid)
        data = dict(row)
        evidence = json.loads(data.pop("evidence_turns_json"))
        data["evidence_turns"] = [item[1] if isinstance(item, list) else item for item in evidence]
        return PinProposal(**data)

    def list_pending(self,project_id):
        with self.repo._connect() as c:
            return [self._get(c,r[0]) for r in c.execute("""SELECT id FROM pin_proposals
                WHERE project_id=? AND status='pending' AND hit_count>=?""",(project_id,self.min_hits_to_propose))]

    def _resolve(self,pid,callback=None):
        with self.repo.fold_transaction(), self.repo._connect() as c:
            proposal = self._get(c,pid)
            if proposal.status=="pending" and proposal.hit_count>=self.min_hits_to_propose:
                if callback:
                    callback(proposal.rule_text)
                c.execute("UPDATE pin_proposals SET status=?,updated_at=? WHERE id=?",
                          ("accepted" if callback else "dismissed",utc_now_iso(),pid))
            return self._get(c,pid)

    def accept_proposal(self,proposal_id,add_pinned_fn):
        return self._resolve(proposal_id,add_pinned_fn)

    def dismiss_proposal(self,proposal_id):
        return self._resolve(proposal_id)
