"""Real misses on SciFact, planted faults with a known answer, and a check that the advice helps."""
from __future__ import annotations

import gzip
import json
import random
from collections import Counter
from dataclasses import replace
from importlib import resources

import numpy as np

from .explain import explain
from .index import Doc, Entry, Index, Ranks, Settings, only, words

SEED = 11
LIVE = {"status": "current"}
PLANTS = ("not indexed", "filter", "passages missing", "words damaged", "vector stale")


def load() -> tuple[list[Doc], list[dict]]:
    here = resources.files("recallwhy.bundled")
    read = lambda n: [json.loads(x) for x in gzip.decompress(here.joinpath(n).read_bytes()).decode().splitlines()]
    docs = [Doc(d["id"], d["title"].rstrip(".") + ". " + d["text"], {"status": "current", "title": d["title"]}) for d in read("corpus.jsonl.gz")]
    return docs, read("claims.jsonl.gz")


def pairs(claims: list[dict], part: str) -> list[tuple[str, str]]:
    return [(c["claim"], d) for c in claims if c["set"] == part for d in c["docs"]]


def misses(index: Index, wanted: list[tuple[str, str]], settings: Settings = Settings()) -> list[dict]:
    """The verdict for every question and the document it should have found."""
    out = []
    for claim, doc_id in wanted:
        q = index.ask(claim, settings)
        rep = explain(q, index.docs[index.where[doc_id]], index.stored(doc_id))
        out.append({"claim": claim, "doc": doc_id, "report": rep})
    return out


def found(index: Index, wanted: list[tuple[str, str]], settings: Settings) -> list[bool]:
    out = []
    for claim, doc_id in wanted:
        r = index.ask(claim, settings).ranks(doc_id, index.stored(doc_id)).final
        out.append(bool(r and r <= settings.k))
    return out


# Planted faults


def other_model(index: Index) -> np.ndarray:
    """A second set of axes: the same kind of vectors, but not comparable with the first."""
    d = index.axes.shape[1]
    q, _ = np.linalg.qr(np.random.default_rng(SEED).standard_normal((d, d)))
    return q


def damage(index: Index, doc: Doc, claim: str, kind: str, turn: np.ndarray) -> Entry | None:
    good = index.stored(doc.id)
    if kind == "not indexed":
        return None
    if kind == "filter":
        return replace(good, meta={**good.meta, "status": "archived"})
    if kind == "passages missing":
        if len(good.passages) < 2:
            return good
        q = index.ask(claim)
        best = max(range(len(good.passages)), key=lambda i: index.word_score(q.words, good.counts[i]))
        keep = [i for i in range(len(good.passages)) if i != best]
        return Entry(tuple(good.passages[i] for i in keep), tuple(good.counts[i] for i in keep), good.vectors[keep], good.meta)
    if kind == "words damaged":     # text extraction lost every second space, and the vectors were made from that text
        glued = []
        for p in good.passages:
            w = p.split()
            glued.append(" ".join("".join(w[i:i + 2]) for i in range(0, len(w), 2)))
        return index.make_entry(doc, glued)
    if kind == "vector stale":
        return replace(good, vectors=good.vectors @ turn)
    raise ValueError(kind)


def from_ranks(r: Ranks, depth: int) -> str:
    """The baseline: what a careful reader would guess from the ranks in an ordinary search log."""
    w, m = r.words is not None and r.words <= depth, r.meaning is not None and r.meaning <= depth
    if r.words is None and r.meaning is None:
        return "not indexed"
    if w and not m:
        return "vector stale"
    if m and not w:
        return "words damaged"
    return "passages missing"


def planted(index: Index, wanted: list[tuple[str, str]], each: int = 100) -> dict:
    """Break one step for a document that was found, keep the cases where that loses it, and ask why."""
    rng, turn, out = random.Random(SEED), other_model(index), {}
    s = Settings(where=LIVE)
    pool = [p for p, ok in zip(wanted, found(index, wanted, s)) if ok]
    for kind in PLANTS:
        rng.shuffle(pool)
        tried = lost = right = named = guess = 0
        for claim, doc_id in pool:
            if lost == each:
                break
            doc = index.docs[index.where[doc_id]]
            bad, q = damage(index, doc, claim, kind, turn), index.ask(claim, s)
            r = q.ranks(doc_id, bad)
            tried += 1
            if r.final and r.final <= s.k:
                continue
            lost += 1
            rep = explain(q, doc, bad)
            right += rep.verdict == kind
            named += kind == rep.verdict or kind in rep.also
            guess += from_ranks(r, s.depth) == kind
        out[kind] = {"tried": tried, "lost": lost, "right": right, "named": named, "from_ranks": guess}
    return out


def advice_works(index: Index, train: list[dict], dev: list[tuple[str, str]]) -> dict:
    """Take the setting the training misses point to, and test it on questions not looked at."""
    counts = Counter(m["report"].verdict for m in train)
    options = {"meaning score": only(Settings(), "words"), "word score": only(Settings(), "meaning"), "cut-off": Settings(k=20)}
    pick = max(("meaning score", "word score"), key=lambda v: counts[v])
    before, after = found(index, dev, Settings()), found(index, dev, options[pick])
    rng, diffs = random.Random(SEED), []
    for _ in range(2000):
        i = rng.choices(range(len(dev)), k=len(dev))
        diffs.append(sum(after[j] - before[j] for j in i) / len(dev))
    diffs.sort()
    return {"pointed_to": pick, "before": sum(before) / len(dev), "after": sum(after) / len(dev), "range": [diffs[50], diffs[1949]],
            "meaning_alone": sum(found(index, dev, only(Settings(), "meaning"))) / len(dev)}


def evaluate() -> dict:
    docs, claims = load()
    index = Index(docs)
    train, dev = pairs(claims, "train"), pairs(claims, "dev")
    t = misses(index, train)
    return {"documents": len(docs), "passages": len(index.passages), "train_pairs": len(train), "dev_pairs": len(dev),
            "train": dict(Counter(m["report"].verdict for m in t)), "planted": planted(index, train), "advice": advice_works(index, t, dev)}
