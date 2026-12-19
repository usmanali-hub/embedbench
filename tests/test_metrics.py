"""Metric math on rankings with known answers."""

import pytest

from embedbench.metrics import aggregate, recall_at_k, reciprocal_rank

RANKED = ["a", "b", "c", "d", "e"]


def test_recall_single_gold():
    assert recall_at_k(RANKED, {"c"}, 1) == 0.0
    assert recall_at_k(RANKED, {"c"}, 2) == 0.0
    assert recall_at_k(RANKED, {"c"}, 3) == 1.0
    assert recall_at_k(RANKED, {"a"}, 1) == 1.0


def test_recall_multi_gold():
    # gold {b, d}: top2 catches b only -> 0.5; top4 catches both -> 1.0
    assert recall_at_k(RANKED, {"b", "d"}, 2) == pytest.approx(0.5)
    assert recall_at_k(RANKED, {"b", "d"}, 4) == pytest.approx(1.0)
    assert recall_at_k(RANKED, {"b", "d"}, 1) == 0.0


def test_recall_gold_absent():
    assert recall_at_k(RANKED, {"z"}, 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, {"a"}) == pytest.approx(1.0)
    assert reciprocal_rank(RANKED, {"c"}) == pytest.approx(1 / 3)
    # first gold is b at rank 2
    assert reciprocal_rank(RANKED, {"b", "d"}) == pytest.approx(0.5)
    assert reciprocal_rank(RANKED, {"z"}) == 0.0


def test_aggregate():
    rankings = [["a", "b", "c"], ["b", "a", "c"]]
    golds = [{"a"}, {"a"}]
    out = aggregate(rankings, golds, ks=(1, 3))
    # recall@1: 1 and 0 -> 0.5 ; recall@3: 1 and 1 -> 1.0 ; MRR: 1 and 1/2 -> 0.75
    assert out["recall@1"] == pytest.approx(0.5)
    assert out["recall@3"] == pytest.approx(1.0)
    assert out["mrr"] == pytest.approx(0.75)
