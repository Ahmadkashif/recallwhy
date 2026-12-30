"""A small hybrid search: passages, a word score (BM25), a meaning score (vectors), a filter and a cut-off.

It is built so that one document's stored entry can be swapped out and its rank worked out again quickly.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.sparse import csr_matrix, diags

STOP = frozenset("a an and are as at be been but by for from had has have in into is it its not of on or that the their them then there these they this to was were which with".split())
K1, B = 1.2, 0.75
NOWHERE = -1e9


@dataclass(frozen=True)
class Doc:
    id: str
    text: str
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Settings:
    k: int = 10                                 # results shown
    depth: int = 100                            # candidates each score may put forward
    where: dict = field(default_factory=dict)   # filter: field must equal value
    use: tuple = ("words", "meaning")


@dataclass(frozen=True)
class Entry:
    """What the index holds for one document."""
    passages: tuple[str, ...]
    counts: tuple[dict, ...]        # words stored for each passage
    vectors: np.ndarray             # one stored vector for each passage
    meta: dict


@dataclass(frozen=True)
class Ranks:
    """Place of one document after each step. None means it was not in the running."""
    words: int | None
    meaning: int | None
    final: int | None


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w not in STOP:
            out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def main_axes(a, d: int, extra: int = 20, rounds: int = 3) -> np.ndarray:
    """Top right singular vectors of a sparse matrix by random projection and a few power rounds."""
    size = min(d + extra, *a.shape)
    q = np.random.default_rng(0).standard_normal((a.shape[1], size), dtype=np.float32)
    for _ in range(rounds):
        q = _upright(a.T @ _upright(a @ q))
    _, turn = np.linalg.eigh((y := a @ q).T @ y)
    return (q @ turn[:, ::-1])[:, :d]


def _upright(y: np.ndarray) -> np.ndarray:
    """Orthonormal columns spanning the same space, by two Cholesky passes (much faster than QR here)."""
    for _ in range(2):
        gram = (y.T @ y).astype(np.float64)
        gram[np.diag_indices_from(gram)] += 1e-7 * np.trace(gram) / len(gram)
        y = y @ np.linalg.inv(np.linalg.cholesky(gram)).T.astype(np.float32)
    return y


def split(text: str, size: int, overlap: int) -> list[str]:
    """Passages of `size` words, each starting `size - overlap` words after the last."""
    w = text.split()
    step = size - overlap
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - overlap), step)]


class Index:
    def __init__(self, docs: list[Doc], size: int = 120, overlap: int = 20, dims: int = 200):
        self.docs, self.size, self.overlap = docs, size, overlap
        self.where = {d.id: i for i, d in enumerate(docs)}
        self.passages, self.owner = [], []
        for i, d in enumerate(docs):
            for p in split(d.text, size, overlap):
                self.passages.append(p)
                self.owner.append(i)
        self.owner = np.array(self.owner)
        self.first = np.searchsorted(self.owner, np.arange(len(docs)))
        self.counts = [Counter(words(p)) for p in self.passages]
        vocabulary = sorted({w for c in self.counts for w in c})
        self.column = {w: j for j, w in enumerate(vocabulary)}
        rows = np.repeat(np.arange(len(self.counts)), [len(c) for c in self.counts])
        cols = np.array([self.column[w] for c in self.counts for w in c])
        tf = np.array([n for c in self.counts for n in c.values()], dtype=np.float64)
        n = len(self.counts)
        df = np.bincount(cols, minlength=len(vocabulary))
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        length = np.array([sum(c.values()) for c in self.counts], dtype=np.float64)
        self.mean_length = length.mean()
        weight = tf * (K1 + 1) / (tf + K1 * (1 - B + B * length[rows] / self.mean_length)) * self.idf[cols]
        self.bm25 = csr_matrix((weight, (rows, cols)), shape=(n, len(vocabulary))).tocsc()
        # Meaning vectors: latent semantic analysis, a classical stand-in for a neural embedding model.
        tfidf = csr_matrix(((1 + np.log(tf)) * self.idf[cols], (rows, cols)), shape=(n, len(vocabulary)))
        norm = np.sqrt(np.asarray(tfidf.multiply(tfidf).sum(1)).ravel())
        tfidf = diags(1 / np.maximum(norm, 1e-9)) @ tfidf
        common = np.flatnonzero(df >= (3 if n > 1000 else 1))      # a word seen once or twice says nothing about meaning
        self.axes = np.zeros((len(vocabulary), min(dims, n, len(common))), dtype=np.float32)
        self.axes[common] = main_axes(tfidf.tocsc()[:, common].tocsr().astype(np.float32), self.axes.shape[1])
        v = tfidf @ self.axes
        self.vectors = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    # Making entries

    def embed(self, counts: dict) -> np.ndarray:
        v = np.zeros(self.axes.shape[1])
        for w, c in sorted(counts.items()):
            j = self.column.get(w)
            if j is not None:
                v += (1 + np.log(c)) * self.idf[j] * self.axes[j]
        return v / max(np.linalg.norm(v), 1e-9)

    def make_entry(self, doc: Doc, passages: list[str] | None = None) -> Entry:
        passages = split(doc.text, self.size, self.overlap) if passages is None else passages
        counts = tuple(dict(Counter(words(p))) for p in passages)
        vectors = np.array([self.embed(c) for c in counts]).reshape(len(counts), -1)
        return Entry(tuple(passages), counts, vectors, doc.meta)

    def stored(self, doc_id: str) -> Entry | None:
        i = self.where.get(doc_id)
        if i is None:
            return None
        a = self.first[i]
        b = self.first[i + 1] if i + 1 < len(self.docs) else len(self.passages)
        return Entry(tuple(self.passages[a:b]), tuple(map(dict, self.counts[a:b])), self.vectors[a:b], self.docs[i].meta)

    # Scoring

    def word_score(self, query: list[str], counts: dict) -> float:
        length, out = sum(counts.values()), 0.0
        for w in query:
            tf, j = counts.get(w, 0), self.column.get(w)
            if tf and j is not None:
                out += self.idf[j] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / self.mean_length))
        return out

    def ask(self, text: str, settings: Settings = Settings()) -> "Question":
        return Question(self, text, settings)


class Question:
    """One query with every document's scores, so the rank of a changed entry is cheap to find."""

    def __init__(self, index: Index, text: str, settings: Settings):
        self.index, self.text = index, text
        self.words = words(text)
        cols = [index.column[w] for w in self.words if w in index.column]
        by_passage = np.asarray(index.bm25[:, cols].sum(1)).ravel() if cols else np.zeros(len(index.passages))
        self.vector = index.embed(Counter(self.words))
        self.by_words = np.maximum.reduceat(by_passage, index.first)
        self.by_meaning = np.maximum.reduceat(index.vectors @ self.vector, index.first)
        self.change(settings)

    def change(self, settings: Settings) -> "Question":
        self.settings = settings
        self.allowed = np.array([passes(d.meta, settings.where) for d in self.index.docs])
        return self

    def scores(self, entry: Entry) -> tuple[float, float]:
        if not entry.counts:
            return NOWHERE, NOWHERE
        return max(self.index.word_score(self.words, c) for c in entry.counts), float((entry.vectors @ self.vector).max())

    def _ranked(self, target: int | None, pair: tuple[float, float] | None):
        """Fused scores for all documents, with the target's own scores put in its place (or left out)."""
        w = np.where(self.allowed, self.by_words, NOWHERE)
        m = np.where(self.allowed, self.by_meaning, NOWHERE)
        if target is None:
            w, m = np.append(w, NOWHERE), np.append(m, NOWHERE)
            target = len(w) - 1
        w[target], m[target] = pair if pair else (NOWHERE, NOWHERE)
        w = np.where(w > 0, w, NOWHERE)         # no shared word, no word candidate
        s, places = self.settings, {}
        fused = np.zeros(len(w))
        for name, x in (("words", w), ("meaning", m)):
            order = np.argsort(-x, kind="stable")
            order = order[x[order] > NOWHERE / 2]
            place = np.zeros(len(x), dtype=int)
            place[order] = np.arange(1, len(order) + 1)
            places[name] = place
            if name in s.use:
                top = order[:s.depth]
                fused[top] += 1 / (60 + place[top])
        return target, places, fused

    def ranks(self, doc_id: str, entry: Entry | None) -> Ranks:
        """Where this document lands if the index held `entry` for it."""
        ok = entry is not None and passes(entry.meta, self.settings.where)
        t, places, fused = self._ranked(self.index.where.get(doc_id), self.scores(entry) if ok else None)
        final = int((fused > fused[t]).sum() + (fused[:t] == fused[t]).sum()) + 1 if fused[t] else None
        return Ranks(int(places["words"][t]) or None, int(places["meaning"][t]) or None, final)

    def results(self) -> list[str]:
        """The documents a user would see."""
        fused = np.zeros(len(self.by_words))
        w = np.where(self.allowed & (self.by_words > 0), self.by_words, NOWHERE)
        m = np.where(self.allowed, self.by_meaning, NOWHERE)
        for name, x in (("words", w), ("meaning", m)):
            if name in self.settings.use:
                order = np.argsort(-x, kind="stable")
                order = order[x[order] > NOWHERE / 2][:self.settings.depth]
                fused[order] += 1 / (60 + np.arange(1, len(order) + 1))
        order = np.argsort(-fused, kind="stable")[:self.settings.k]
        return [self.index.docs[i].id for i in order if fused[i] > 0]


def passes(meta: dict, where: dict) -> bool:
    return all(meta.get(f) == v for f, v in where.items())


def only(settings: Settings, name: str) -> Settings:
    return replace(settings, use=(name,))
