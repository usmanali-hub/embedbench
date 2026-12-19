"""Benchmark runner: fit every method on the same corpus, score the
same labelled questions, and aggregate recall@k, MRR, and latency."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np

from .data import Document, Question
from .methods import default_methods
from .metrics import aggregate


def rank_documents(scores: np.ndarray, doc_ids: list[str]) -> list[str]:
    """Doc ids sorted by descending score; ties broken by corpus order."""
    order = np.argsort(-scores, kind="stable")
    return [doc_ids[i] for i in order]


def _mean_latency_ms(method, query: str, repeats: int) -> float:
    """Mean wall-clock time of one scores() call, in milliseconds."""
    method.scores(query)  # warm-up, excluded from timing
    start = time.perf_counter()
    for _ in range(repeats):
        method.scores(query)
    elapsed = time.perf_counter() - start
    return elapsed / repeats * 1000.0


def run_benchmark(
    docs: list[Document],
    questions: list[Question],
    methods: list | None = None,
    latency_repeats: int = 20,
) -> dict:
    methods = methods if methods is not None else default_methods()
    doc_ids = [d.id for d in docs]
    corpus_texts = [f"{d.title}. {d.text}" for d in docs]

    results: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_documents": len(docs),
        "n_questions": len(questions),
        "methods": {},
    }

    for method in methods:
        method.fit(corpus_texts)
        rankings: list[list[str]] = []
        latencies: list[float] = []
        for q in questions:
            rankings.append(rank_documents(method.scores(q.text), doc_ids))
            latencies.append(_mean_latency_ms(method, q.text, latency_repeats))

        entry: dict = {}
        entry["overall"] = aggregate(rankings, [q.gold for q in questions])
        for kind in ("lexical", "paraphrase"):
            idx = [i for i, q in enumerate(questions) if q.kind == kind]
            entry[kind] = aggregate(
                [rankings[i] for i in idx], [questions[i].gold for i in idx]
            )
        entry["mean_latency_ms"] = float(np.mean(latencies))
        results["methods"][method.name] = entry

    return results


def _table(rows: list[list[str]], header: list[str]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def format_results_markdown(results: dict) -> str:
    header = ["Method", "recall@1", "recall@3", "recall@5", "MRR", "latency ms/query"]

    def rows_for(split: str) -> list[list[str]]:
        rows = []
        for name, entry in results["methods"].items():
            m = entry[split]
            rows.append(
                [
                    name,
                    f"{m['recall@1']:.3f}",
                    f"{m['recall@3']:.3f}",
                    f"{m['recall@5']:.3f}",
                    f"{m['mrr']:.3f}",
                    f"{entry['mean_latency_ms']:.3f}",
                ]
            )
        return rows

    parts = [
        "# embedbench results",
        "",
        f"Corpus: {results['n_documents']} documents. "
        f"Questions: {results['n_questions']} labelled "
        f"({results['generated_at']}).",
        "",
        "## All questions",
        "",
        _table(rows_for("overall"), header),
        "",
        "## Lexical questions (share words with the document)",
        "",
        _table(rows_for("lexical"), header),
        "",
        "## Paraphrase questions (different words than the document)",
        "",
        _table(rows_for("paraphrase"), header),
        "",
        "Latency is the mean wall-clock time of one scoring call per query,",
        "measured on the machine that produced this file. It is a relative",
        "signal between methods, not an absolute production number.",
        "",
    ]
    return "\n".join(parts)


def format_results_text(results: dict) -> str:
    """Plain-text table for the terminal."""
    header = ("method", "r@1", "r@3", "r@5", "mrr", "ms/query")
    lines = []
    for split in ("overall", "lexical", "paraphrase"):
        lines.append(f"\n== {split} ==")
        lines.append(
            f"{header[0]:<10} {header[1]:>6} {header[2]:>6} {header[3]:>6} "
            f"{header[4]:>6} {header[5]:>9}"
        )
        for name, entry in results["methods"].items():
            m = entry[split]
            lines.append(
                f"{name:<10} {m['recall@1']:>6.3f} {m['recall@3']:>6.3f} "
                f"{m['recall@5']:>6.3f} {m['mrr']:>6.3f} "
                f"{entry['mean_latency_ms']:>9.3f}"
            )
    return "\n".join(lines)
