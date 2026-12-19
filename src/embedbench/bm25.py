"""Okapi BM25 implemented from scratch in pure Python + numpy.

No rank_bm25 dependency: the scoring is short enough to write directly,
and writing it out makes the formula auditable against the hand-checked
test in tests/test_bm25.py.

Formula per query term t and document d:

    score += idf(t) * f(t,d) * (k1 + 1) / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))

with the non-negative IDF variant

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

so terms appearing in more than half the corpus still contribute a
small positive weight instead of a negative one.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np


class BM25:
    """BM25 index over pre-tokenized documents."""

    def __init__(
        self,
        tokenized_docs: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_len = np.array([len(d) for d in tokenized_docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0

        self.term_freqs: list[Counter[str]] = []
        doc_freq: Counter[str] = Counter()
        for doc in tokenized_docs:
            counts = Counter(doc)
            self.term_freqs.append(counts)
            doc_freq.update(counts.keys())

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        """Return a BM25 score per document for the tokenized query."""
        out = np.zeros(self.n_docs, dtype=float)
        if self.avgdl == 0.0:
            return out
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, counts in enumerate(self.term_freqs):
                f = counts.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (
                    1.0 - self.b + self.b * self.doc_len[i] / self.avgdl
                )
                out[i] += idf * f * (self.k1 + 1.0) / denom
        return out
