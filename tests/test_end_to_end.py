"""End-to-end: the benchmark runs on the real dataset and the CLI
writes its output files."""

import json

from embedbench.benchmark import run_benchmark
from embedbench.cli import main
from embedbench.data import load_dataset

EXPECTED_METHODS = {"tfidf", "lsa", "hashing", "bm25", "hybrid"}


def test_benchmark_produces_all_methods():
    docs, questions = load_dataset()
    results = run_benchmark(docs, questions, latency_repeats=2)

    assert results["n_documents"] == 24
    assert results["n_questions"] == 50
    assert set(results["methods"]) == EXPECTED_METHODS

    for name, entry in results["methods"].items():
        for split in ("overall", "lexical", "paraphrase"):
            m = entry[split]
            for key in ("recall@1", "recall@3", "recall@5", "mrr"):
                assert 0.0 <= m[key] <= 1.0, f"{name}/{split}/{key} out of range"
            assert m["recall@5"] >= m["recall@3"] >= m["recall@1"]
            assert m["mrr"] >= m["recall@1"]
        assert entry["mean_latency_ms"] > 0


def test_cli_writes_outputs(tmp_path):
    exit_code = main(["run", "--out-dir", str(tmp_path), "--latency-repeats", "2"])
    assert exit_code == 0

    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert set(results["methods"]) == EXPECTED_METHODS

    md = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    for name in EXPECTED_METHODS:
        assert name in md
    assert "recall@1" in md
