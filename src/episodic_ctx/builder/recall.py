"""Local lexical retrieval over original cards only."""
import math
import re
from functools import lru_cache
from collections import Counter

from episodic_ctx.models import EpisodeCard, Turn


def extract_fallback_entities(turns: list[Turn]) -> list[str]:
    pattern = re.compile(r"[\w.-]+/[\w./-]+|\b\w+\.(?:py|cs|ts|js|json|yaml|md)\b|"
                         r"\b(?:[A-Za-z]+[A-Z][a-z]\w*|[A-Za-z]\w*_\w+)\b")
    entities = {}
    for t in turns:
        for value in pattern.findall(t.user_content + "\n" + t.assistant_content):
            entities[value] = None
            if len(entities) == 12:
                return list(entities)
    return list(entities)


def _terms(text):
    for word in re.findall(r"[\u3400-\u9fff]+|[A-Za-z0-9_./-]{2,}", text.lower()):
        if ord(word[0]) > 127:
            for i in range(max(1, len(word) - 1)):
                yield word[i:i + 2]
        else:
            yield word


def _key(card):
    # Snapshot mutable slot values, never retain a live card in a shared index.
    return (card.session_id, card.episode_id, card.revision, card.topic, tuple(card.entities),
            tuple(card.confirmed), tuple(card.constraints), tuple(card.rejected), tuple(card.open_questions))


@lru_cache(maxsize=512)
def _document(key):
    _, _, _, topic, entities, *slots = key
    focus = frozenset(_terms(" ".join((topic, *entities))))
    counts = Counter(_terms(" ".join(value for slot in slots for value in slot)))
    counts.update(focus)
    return counts, focus, counts.total(), frozenset(_terms(" ".join(slots[1]+slots[2])))


@lru_cache(maxsize=16)
def _corpus(keys):
    docs = tuple(_document(key) for key in keys)
    df = Counter(term for counts, _, _, _ in docs for term in counts)
    average = max(1, sum(size for _, _, size, _ in docs) / len(docs))
    return docs, df, average


def recall_cold_cards(query: str, cold_cards: list[EpisodeCard], *, dirty_files=None, max_results: int = 3,
                      min_score: float = 0.8, explicit_query: bool = False) -> list[EpisodeCard]:
    if not cold_cards or max_results <= 0:
        return []
    docs, df, average = _corpus(tuple(map(_key, cold_cards)))
    query_terms = set(_terms(query))
    terms = query_terms.copy()
    files = {s.replace("\\","/").lower() for s in dirty_files or []}
    files.update(p.rsplit("/",1)[-1] for p in list(files))
    terms.update(files)
    scores = []
    for card, (counts, focus, size, important) in zip(cold_cards, docs):
        score = 0
        exact = {t for t in counts if t.rsplit("/",1)[-1] in files}
        for term in terms.intersection(counts) | exact:
            idf = math.log1p((len(docs) - df[term] + 0.5) / (df[term] + 0.5))
            tf = counts[term]
            boost = 1.35 if term in important or term in exact else 1
            score += boost * (2 if term in focus else 1) * idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * size / average))
        if exact:
            score += 1.35
        requested = explicit_query and not query_terms.isdisjoint(counts)
        if score >= min_score or requested:
            scores.append((requested, score, card))
    # Explicit text hits must not be displaced by unrelated Git-only boosts.
    ranked = sorted(scores, key=lambda item: (item[0], item[1]), reverse=True)
    return [card for _, _, card in ranked[:max_results]]


def corrected_recall(manager, scope, query, cards, *, limit, files=None, sid=None):
    from episodic_ctx.storage.corrections import affected, matches, state
    hits = recall_cold_cards(query,cards,dirty_files=files,explicit_query=True,max_results=max(limit,len(cards)))
    decisions = state(manager,scope,sid)["active"]
    def applies(record,card):
        return record["scope"]=="project" or record["git_branch"]==card.git_branch
    relevant = [r for r in decisions if any(matches(x,query) or matches(query,x)
                for x in [*r["invalidated_claims"],r["replacement_claim"]]) or
                any(applies(r,c) and affected([r]," ".join(c.confirmed)) for c in hits[:limit])]
    if not relevant:
        return {"cards":hits[:limit]}
    def current(card):
        return any(applies(r,card) and r["status"]=="active" and matches(r["replacement_claim"]," ".join(card.confirmed))
                   for r in relevant)
    ranked = [c for c in reversed(cards) if current(c)]
    ranked.extend(c for c in hits if not current(c))
    result = []
    for c in ranked[:limit]:
        hit = affected([r for r in decisions if applies(r,c)]," ".join(c.confirmed))
        result.append(dict(c.model_dump(),superseded_by=hit["correction_id"]) if hit else c)
    return {"cards":result,"active_corrections":relevant}
