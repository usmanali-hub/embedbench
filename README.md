# embedbench

Real embeddings vs baselines, same test set.

embedbench benchmarks five text retrieval methods — TF-IDF, LSA, hashing
vectors, hand-written BM25, and a BM25+TF-IDF hybrid — on one labelled
test set, so the numbers are comparable instead of anecdotal. It exists
because "we use embeddings" is not evidence. A method earns its place by
beating a baseline on questions with known answers.

## Why baselines matter

Every RAG system has a retrieval step, and retrieval quality caps
everything downstream. Teams routinely ship a vector database and a
hosted embedding model without ever checking whether plain TF-IDF or
BM25 would have scored the same. BM25 is free, runs in microseconds,
and is brutally hard to beat on questions that share words with the
document. If a fancier method cannot beat it on your own labelled
questions, the fancy method is cost without benefit. This repo measures
that on a small, fully inspectable dataset where every failure can be
read and understood.

## Dataset

- **24 documents** (`data/corpus.json`): short support, product, and
  policy pages for a fictional SaaS product — password resets, refunds,
  shipping, warranty, API limits, pricing, and similar.
- **50 labelled questions** (`data/questions.json`), each with the
  correct document id(s):
  - **25 lexical questions** share distinctive words with their document
    ("How do I reset my password if the reset link expired?").
  - **25 paraphrase questions** avoid the document's wording ("I forgot
    the secret I use to sign in and I am locked out.").
  - Two questions have two gold documents; the rest have one.

Honest limits: the corpus is small and author-written, one author wrote
both the documents and the questions, and 50 questions give wide
confidence intervals — a swing of two questions moves recall@1 by 0.04.
Treat the numbers as a method-comparison signal on this set, not as a
production estimate. The value is that every number below can be
reproduced and every miss can be inspected.

## Results

Measured with `python -m embedbench run` on this dataset (full output in
`RESULTS.md` / `results.json`):

| Method | recall@1 | recall@3 | recall@5 | MRR | latency ms/query |
| --- | --- | --- | --- | --- | --- |
| tfidf | 0.790 | 0.890 | 0.920 | 0.856 | 0.499 |
| lsa | 0.760 | 0.840 | 0.920 | 0.826 | 0.747 |
| hashing | 0.730 | 0.880 | 0.890 | 0.819 | 0.523 |
| bm25 | 0.790 | 0.870 | 0.900 | 0.851 | 0.054 |
| hybrid | 0.790 | 0.890 | 0.920 | 0.855 | 0.577 |

Split by question kind, the picture changes:

| Split | Best recall@1 | Worst recall@1 |
| --- | --- | --- |
| Lexical (25) | 0.960 (all five methods) | 0.960 |
| Paraphrase (25) | 0.620 (tfidf, bm25, hybrid) | 0.500 (hashing) |

What the numbers say, including where methods lose:

- **Lexical questions are solved by everything.** All five methods hit
  recall@1 0.960 and recall@5 at or near 1.000. When the question
  shares words with the document, method choice barely matters.
- **Paraphrase questions are where methods separate.** TF-IDF, BM25, and
  the hybrid tie at recall@1 0.620; the hybrid edges MRR (0.736 vs
  TF-IDF's 0.732) but does not beat plain TF-IDF overall — fusion added
  nothing measurable on this set.
- **LSA, the one "semantic" method here, loses on paraphrases**
  (recall@1 0.560, MRR 0.672). With only 24 documents, the SVD has too
  little co-occurrence signal to learn useful latent dimensions. This
  is the honest small-corpus result, not a claim about LSA at scale.
- **Hashing vectors are worst on paraphrases** (recall@1 0.500):
  collisions in 4096 buckets blur exactly the rare terms paraphrases
  depend on.
- **BM25 matches TF-IDF's recall@1 at roughly one tenth the latency**
  (0.054 ms vs 0.499 ms per query on the measuring machine; latency
  varies a little between runs, recall and MRR do not). On this
  set, BM25 is the baseline to beat, and nothing here beats it by a
  margin that matters.

Concrete failures every method shares (gold rank in brackets):

- P09 "I need a receipt document for last month's payment for my
  accountant" → billing-invoices ranked 19th by tfidf/bm25/hybrid,
  11th by lsa. "Receipt" and "accountant" appear in no document; the
  refund policy wins on payment-adjacent words. Pure vocabulary gap.
- P24 "We just signed up. What are the first setup steps for our team?"
  → onboarding-checklist ranked 15th–19th. "Setup steps" never meets
  "onboarding checklist" lexically.
- P04 "My device stopped working because of a factory fault. Will you
  fix it for free?" → warranty ranked 6th–10th.
- P19 "What do the different subscription tiers cost, and is there a
  discount for paying yearly?" → pricing-plans ranked 11th–16th.

These are the cases a trained embedding model is supposed to fix. The
next step for this repo is adding one (guarded, optional) and measuring
whether it actually closes the paraphrase gap against these baselines
instead of assuming it does.

## Design decisions

- **Identical input for every method.** All methods index
  `title + ". " + text` with the same lowercase alphanumeric tokenizer,
  so differences come from the method, not preprocessing.
- **BM25 is implemented by hand** (`src/embedbench/bm25.py`, k1=1.5,
  b=0.75, non-negative IDF variant) instead of depending on rank_bm25,
  and is verified against a hand-computed example in
  `tests/test_bm25.py`.
- **Hybrid = per-query min-max normalized BM25 and TF-IDF scores,
  averaged 50/50.** Simple, deterministic, and easy to ablate.
- **LSA uses 16 SVD components** (capped by corpus size) with a fixed
  random state, so runs are reproducible.
- **Latency is measured, not estimated**: each query's scoring call is
  timed over 20 repeats after a warm-up call. Absolute values depend
  on the machine; the ratios between methods are the signal.
- **Ties break by corpus order** (stable sort), keeping rankings
  deterministic across runs.

## How to run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

.venv/bin/python -m embedbench run     # prints tables, writes results.json + RESULTS.md
.venv/bin/python -m pytest             # 17 tests: BM25 hand-check, metric math,
                                       # dataset integrity, end-to-end
```

Requires Python 3.11+, numpy, and scikit-learn.

## Layout

```
data/corpus.json        24 documents
data/questions.json     50 labelled questions (25 lexical, 25 paraphrase)
src/embedbench/
  bm25.py               hand-written Okapi BM25
  methods.py            tfidf / lsa / hashing / bm25 / hybrid retrievers
  metrics.py            recall@k and MRR
  benchmark.py          runner, latency measurement, report formatting
  cli.py                `python -m embedbench run`
tests/                  hand-checked BM25, metric math, dataset, end-to-end
```

## License

MIT — see `LICENSE`.
