"""Dataset integrity: the labelled set must be internally consistent."""

from embedbench.data import load_dataset


def test_corpus_shape():
    docs, _ = load_dataset()
    assert len(docs) == 24
    ids = [d.id for d in docs]
    assert len(set(ids)) == len(ids), "document ids must be unique"
    for d in docs:
        assert d.title.strip()
        assert len(d.text.split()) >= 15, f"{d.id} is too short to be a document"


def test_questions_shape():
    _, questions = load_dataset()
    assert len(questions) == 50
    ids = [q.id for q in questions]
    assert len(set(ids)) == len(ids), "question ids must be unique"
    kinds = {q.kind for q in questions}
    assert kinds == {"lexical", "paraphrase"}
    lexical = [q for q in questions if q.kind == "lexical"]
    paraphrase = [q for q in questions if q.kind == "paraphrase"]
    assert len(lexical) == 25
    assert len(paraphrase) == 25


def test_every_gold_doc_exists():
    docs, questions = load_dataset()
    doc_ids = {d.id for d in docs}
    for q in questions:
        assert q.gold, f"{q.id} has no gold document"
        for gold_id in q.gold:
            assert gold_id in doc_ids, f"{q.id} references missing doc {gold_id}"


def test_every_doc_has_a_question():
    docs, questions = load_dataset()
    covered = {g for q in questions for g in q.gold}
    assert covered == {d.id for d in docs}
