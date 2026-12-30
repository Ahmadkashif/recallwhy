"""Find the step where a document was lost, by repairing one step at a time and ranking it again."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .index import Doc, Entry, Question, Ranks, only, passes

SAME_VECTOR = 0.98

STEPS = {
    "not indexed": "The index has no entry for this document",
    "filter": "The filter removed it",
    "passages missing": "Only part of the document was indexed",
    "words damaged": "The stored words are not the words in the document",
    "vector stale": "The stored vector does not belong to this text",
    "split": "The answer was split between two passages",
    "word score": "The word score held it back",
    "meaning score": "The meaning score held it back",
    "cut-off": "It ranked just below the cut-off",
    "weak on both": "Neither score ranked it high enough",
    "returned": "It was returned",
}
FIXES = {
    "not indexed": "Index the document again and look for an import error.",
    "filter": "Correct the document's label, or loosen the filter.",
    "passages missing": "Index the document again. Some passages were never stored.",
    "words damaged": "Check text extraction and index the document again.",
    "vector stale": "Embed the document again with the model that embeds the queries.",
    "split": "Use longer passages or more overlap.",
    "word score": "The query uses other words than the document. Add synonyms, or give the meaning score more weight.",
    "meaning score": "The vectors do not see the match that the words do. Give the word score more weight, or try another embedding model.",
    "cut-off": "Show more results, or add a reranking step.",
    "weak on both": "The query and the document share too little for this setup. Rewrite the query or use a stronger model.",
    "returned": "Nothing to fix.",
}


@dataclass
class Trial:
    step: str           # the step that was repaired
    rank: int | None    # where the document lands then
    returned: bool


@dataclass
class Report:
    verdict: str
    also: list[str]             # other faults found on the way
    now: Ranks
    trials: list[Trial] = field(default_factory=list)
    shared: list[str] = field(default_factory=list)     # query words the document has
    absent: list[str] = field(default_factory=list)     # query words it does not have, rarest first
    passage: str = ""           # stored passage that matches best


def faults(q: Question, fresh: Entry, stored: Entry | None) -> list[str]:
    """Compare what is stored with what the document should have given."""
    if stored is None or not stored.passages:
        return ["not indexed"]
    out = []
    if not passes(stored.meta, q.settings.where):
        out.append("filter")
    if len(stored.passages) < len(fresh.passages):
        out.append("passages missing")
        return out          # with parts missing, passages no longer line up one to one
    if any(a != b for a, b in zip(stored.counts, fresh.counts)):
        out.append("words damaged")
    if any(float(a @ b) < SAME_VECTOR for a, b in zip(stored.vectors, fresh.vectors)):
        out.append("vector stale")
    return out


def repair(q: Question, doc: Doc, fresh: Entry, stored: Entry | None, step: str) -> Entry:
    if step == "not indexed" or stored is None:
        return fresh
    if step == "filter":
        return replace(stored, meta={**stored.meta, **q.settings.where})
    if step == "passages missing":
        return replace(fresh, meta=stored.meta)
    if step == "words damaged":
        return replace(stored, passages=fresh.passages, counts=fresh.counts)
    if step == "vector stale":
        return replace(stored, vectors=fresh.vectors)
    if step == "split":
        p, cut = stored.passages, q.index.overlap
        joined = [a + " " + " ".join(b.split()[cut:]) for a, b in zip(p, p[1:])]
        more = q.index.make_entry(doc, joined)
        return replace(stored, passages=p + more.passages, counts=stored.counts + more.counts, vectors=np.vstack([stored.vectors, more.vectors]))
    raise ValueError(step)


def explain(q: Question, doc: Doc, stored: Entry | None) -> Report:
    s, k = q.settings, q.settings.k
    now = q.ranks(doc.id, stored)
    rep = Report("returned", [], now)
    fresh = q.index.make_entry(doc)
    _describe(q, fresh, stored, rep)
    found = faults(q, fresh, stored)
    if now.final and now.final <= k:
        rep.also = found
        return rep

    def attempt(step: str, entry: Entry | None) -> bool:
        r = q.ranks(doc.id, entry).final
        ok = bool(r and r <= k)
        rep.trials.append(Trial(step, r, ok))
        return ok

    # 1. Things that are simply wrong in the index: does one repair alone bring it back?
    cured = [f for f in found if attempt(f, repair(q, doc, fresh, stored, f))]
    entry = stored
    for f in found:
        entry = repair(q, doc, fresh, entry, f)
    if cured:
        rep.verdict, rep.also = cured[0], [f for f in found if f != cured[0]]
        return rep
    if len(found) > 1:
        r = q.ranks(doc.id, entry).final
        if r and r <= k:
            rep.trials.append(Trial(" + ".join(found), r, True))
            rep.verdict, rep.also = found[0], found[1:]
            return rep
    rep.also = found

    # 2. The index is right (or repaired): which design choice loses the document?
    if len(entry.passages) > 1 and attempt("split", repair(q, doc, fresh, entry, "split")):
        rep.verdict = "split"
        return rep
    alone = {}
    for name in ("words", "meaning"):
        q.change(only(s, name))
        alone[name] = attempt(f"{name} alone", entry)
    q.change(s)
    full = q.ranks(doc.id, entry).final
    if alone["words"] != alone["meaning"]:
        rep.verdict = "meaning score" if alone["words"] else "word score"
    elif full and full <= 2 * k:
        rep.verdict = "cut-off"
    else:
        rep.verdict = "weak on both"
    return rep


def _describe(q: Question, fresh: Entry, stored: Entry | None, rep: Report) -> None:
    has = set().union(*(c.keys() for c in fresh.counts))
    weight = {w: q.index.idf[q.index.column[w]] if w in q.index.column else 99.0 for w in q.words}
    order = sorted(dict.fromkeys(q.words), key=lambda w: (-weight[w], w))
    rep.shared, rep.absent = [w for w in order if w in has], [w for w in order if w not in has]
    if stored is not None and stored.passages:
        best = max(range(len(stored.passages)), key=lambda i: q.index.word_score(q.words, stored.counts[i]) / 10 + float(stored.vectors[i] @ q.vector))
        rep.passage = stored.passages[best]
