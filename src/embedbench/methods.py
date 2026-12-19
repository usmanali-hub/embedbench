"""Retrieval methods benchmarked by embedbench.

Every method exposes the same interface:

    method.fit(corpus_texts)      # build the index
    method.scores(query_text)     # -> np.ndarray, one score per document

so the benchmark can swap methods without changing the evaluation code.
All methods see identical input: the document title plus body text,
tokenized the same way.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import (
    HashingVectorizer,
    TfidfTransformer,
    TfidfVectorizer,
)
from sklearn.preprocessing import normalize

from .bm25 import BM25

TOKEN_PATTERN = r"(?u)\b[a-z0-9]+\b"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class TfidfRetriever:
    """TF-IDF vectors with cosine similarity."""

    name = "tfidf"

    def fit(self, corpus_texts: list[str]) -> "TfidfRetriever":
        self.vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN)
        self.doc_matrix = self.vectorizer.fit_transform(corpus_texts)
        return self

    def scores(self, query: str) -> np.ndarray:
        q = self.vectorizer.transform([query])
        return np.asarray((self.doc_matrix @ q.T).todense()).ravel()


class LsaRetriever:
    """TF-IDF projected through TruncatedSVD (latent semantic analysis)."""

    name = "lsa"

    def __init__(self, n_components: int = 16) -> None:
        self.n_components = n_components

    def fit(self, corpus_texts: list[str]) -> "LsaRetriever":
        self.vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN)
        tfidf = self.vectorizer.fit_transform(corpus_texts)
        max_components = min(tfidf.shape) - 1
        n = max(1, min(self.n_components, max_components))
        self.svd = TruncatedSVD(n_components=n, random_state=0)
        self.doc_matrix = normalize(self.svd.fit_transform(tfidf))
        return self

    def scores(self, query: str) -> np.ndarray:
        q = self.svd.transform(self.vectorizer.transform([query]))
        q = normalize(q)
        return (self.doc_matrix @ q.T).ravel()


class HashingRetriever:
    """HashingVectorizer counts reweighted by a TF-IDF transformer."""

    name = "hashing"

    def __init__(self, n_features: int = 2**12) -> None:
        self.n_features = n_features

    def fit(self, corpus_texts: list[str]) -> "HashingRetriever":
        self.vectorizer = HashingVectorizer(
            n_features=self.n_features,
            token_pattern=TOKEN_PATTERN,
            alternate_sign=False,
            norm=None,
        )
        counts = self.vectorizer.transform(corpus_texts)
        self.tfidf = TfidfTransformer()
        self.doc_matrix = self.tfidf.fit_transform(counts)
        return self

    def scores(self, query: str) -> np.ndarray:
        q = self.tfidf.transform(self.vectorizer.transform([query]))
        return np.asarray((self.doc_matrix @ q.T).todense()).ravel()


class Bm25Retriever:
    """Hand-written Okapi BM25 (see bm25.py)."""

    name = "bm25"

    def fit(self, corpus_texts: list[str]) -> "Bm25Retriever":
        self.index = BM25([tokenize(t) for t in corpus_texts])
        return self

    def scores(self, query: str) -> np.ndarray:
        return self.index.scores(tokenize(query))


def _minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = float(values.min()), float(values.max())
    if hi == lo:
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


class HybridRetriever:
    """Score fusion: min-max normalized BM25 + TF-IDF, averaged 50/50."""

    name = "hybrid"

    def fit(self, corpus_texts: list[str]) -> "HybridRetriever":
        self.bm25 = Bm25Retriever().fit(corpus_texts)
        self.tfidf = TfidfRetriever().fit(corpus_texts)
        return self

    def scores(self, query: str) -> np.ndarray:
        return 0.5 * _minmax(self.bm25.scores(query)) + 0.5 * _minmax(
            self.tfidf.scores(query)
        )


def default_methods() -> list:
    return [
        TfidfRetriever(),
        LsaRetriever(),
        HashingRetriever(),
        Bm25Retriever(),
        HybridRetriever(),
    ]
