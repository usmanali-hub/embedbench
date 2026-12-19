"""Retrieval metrics: recall@k and MRR, computed from ranked doc ids."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def recall_at_k(ranked_ids: Sequence[str], gold_ids: Iterable[str], k: int) -> float:
    """Fraction of gold documents found in the top k of the ranking."""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    top_k = set(ranked_ids[:k])
    return len(top_k & gold) / len(gold)


def reciprocal_rank(ranked_ids: Sequence[str], gold_ids: Iterable[str]) -> float:
    """1 / rank of the first gold document in the ranking (0 if absent)."""
    gold = set(gold_ids)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


def aggregate(
    rankings: Sequence[Sequence[str]],
    gold_sets: Sequence[Iterable[str]],
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """Mean recall@k and MRR over a set of queries."""
    n = len(rankings)
    if n == 0:
        return {f"recall@{k}": 0.0 for k in ks} | {"mrr": 0.0}
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = (
            sum(recall_at_k(r, g, k) for r, g in zip(rankings, gold_sets)) / n
        )
    out["mrr"] = sum(reciprocal_rank(r, g) for r, g in zip(rankings, gold_sets)) / n
    return out
