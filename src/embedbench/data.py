"""Dataset loading for the embedbench corpus and labelled questions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    kind: str  # "lexical" or "paraphrase"
    text: str
    gold: tuple[str, ...]


def default_data_dir() -> Path:
    """Find the data directory: ./data if present, else repo-root data/."""
    cwd_data = Path.cwd() / "data"
    if (cwd_data / "corpus.json").exists():
        return cwd_data
    # src/embedbench/data.py -> repo root is three levels up from this file.
    repo_data = Path(__file__).resolve().parents[2] / "data"
    return repo_data


def load_dataset(data_dir: Path | None = None) -> tuple[list[Document], list[Question]]:
    data_dir = data_dir or default_data_dir()
    corpus_raw = json.loads((data_dir / "corpus.json").read_text(encoding="utf-8"))
    questions_raw = json.loads(
        (data_dir / "questions.json").read_text(encoding="utf-8")
    )
    docs = [
        Document(id=d["id"], title=d["title"], text=d["text"]) for d in corpus_raw
    ]
    questions = [
        Question(
            id=q["id"], kind=q["kind"], text=q["text"], gold=tuple(q["gold"])
        )
        for q in questions_raw
    ]
    return docs, questions
