"""Command line interface: `python -m embedbench run`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import format_results_markdown, format_results_text, run_benchmark
from .data import load_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="embedbench",
        description="Benchmark retrieval methods on one labelled test set.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the benchmark and write results")
    run.add_argument("--data-dir", type=Path, default=None,
                     help="directory holding corpus.json and questions.json")
    run.add_argument("--out-dir", type=Path, default=Path("."),
                     help="where results.json and RESULTS.md are written")
    run.add_argument("--latency-repeats", type=int, default=20,
                     help="timing repeats per query for latency measurement")

    args = parser.parse_args(argv)

    if args.command == "run":
        docs, questions = load_dataset(args.data_dir)
        results = run_benchmark(docs, questions, latency_repeats=args.latency_repeats)
        print(format_results_text(results))

        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        (args.out_dir / "RESULTS.md").write_text(
            format_results_markdown(results), encoding="utf-8"
        )
        print(f"\nWrote {args.out_dir / 'results.json'} and "
              f"{args.out_dir / 'RESULTS.md'}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
