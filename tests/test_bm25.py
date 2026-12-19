"""BM25 correctness against a hand-computed example.

Corpus (pre-tokenized):
    d0 = ["cat", "sat", "mat"]   |d0| = 3
    d1 = ["cat", "dog"]          |d1| = 2
    d2 = ["dog", "dog", "bird"]  |d2| = 3

N = 3, avgdl = 8/3. Document frequencies: cat=2, sat=1, mat=1, dog=2, bird=1.

IDF (non-negative variant ln(1 + (N - df + 0.5) / (df + 0.5))):
    idf(cat) = ln(1 + 1.5/2.5) = ln(1.6)  = 0.4700036292
    idf(sat) = ln(1 + 2.5/1.5) = ln(8/3)  = 0.9808292530

Query ["cat", "sat"], k1 = 1.5, b = 0.75.
TF saturation factor for f=1: 2.5 / (1 + 1.5 * (0.25 + 0.75 * |d| / avgdl))
    d0 (|d|=3): 2.5 / 2.640625 = 0.9467455621
    d1 (|d|=2): 2.5 / 2.21875  = 1.1267605634

Expected scores:
    d0 = 0.9467455621 * (0.4700036292 + 0.9808292530) = 1.3735696...
    d1 = 1.1267605634 * 0.4700036292                  = 0.5295812...
    d2 = 0 (neither term present)
"""

import math

import pytest

from embedbench.bm25 import BM25

DOCS = [
    ["cat", "sat", "mat"],
    ["cat", "dog"],
    ["dog", "dog", "bird"],
]


def _expected_idf(df: int, n: int = 3) -> float:
    return math.log(1.0 + (n - df + 0.5) / (df + 0.5))


def _expected_tf_factor(f: int, doc_len: int, avgdl: float = 8 / 3) -> float:
    return f * 2.5 / (f + 1.5 * (0.25 + 0.75 * doc_len / avgdl))


def test_hand_computed_scores():
    index = BM25(DOCS)
    scores = index.scores(["cat", "sat"])

    expected_d0 = _expected_tf_factor(1, 3) * (_expected_idf(2) + _expected_idf(1))
    expected_d1 = _expected_tf_factor(1, 2) * _expected_idf(2)

    assert scores[0] == pytest.approx(expected_d0, rel=1e-9)
    assert scores[0] == pytest.approx(1.3735696, abs=1e-6)
    assert scores[1] == pytest.approx(expected_d1, rel=1e-9)
    assert scores[1] == pytest.approx(0.5295812, abs=1e-6)
    assert scores[2] == 0.0


def test_ranking_order():
    index = BM25(DOCS)
    scores = index.scores(["cat", "sat"])
    assert scores[0] > scores[1] > scores[2]


def test_unseen_term_scores_zero():
    index = BM25(DOCS)
    assert list(index.scores(["zebra"])) == [0.0, 0.0, 0.0]


def test_tf_saturation():
    # Same document length: doubling term frequency must less than
    # double the score (that is the point of the k1 saturation curve).
    index = BM25([["x", "a"], ["x", "x"], ["b", "c"]])
    scores = index.scores(["x"])
    assert scores[1] > scores[0]
    assert scores[1] < 2 * scores[0]


def test_length_normalization():
    # Same term frequency: the shorter document must score higher.
    index = BM25([["x", "a"], ["x", "a", "b", "c", "d"], ["e", "f"]])
    scores = index.scores(["x"])
    assert scores[0] > scores[1]


def test_idf_values():
    index = BM25(DOCS)
    assert index.idf["cat"] == pytest.approx(math.log(1.6), rel=1e-12)
    assert index.idf["sat"] == pytest.approx(math.log(8 / 3), rel=1e-12)
