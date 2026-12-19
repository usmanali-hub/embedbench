# embedbench results

Corpus: 24 documents. Questions: 50 labelled (2026-12-19T16:55:53+00:00).

## All questions

| Method | recall@1 | recall@3 | recall@5 | MRR | latency ms/query |
| --- | --- | --- | --- | --- | --- |
| tfidf | 0.790 | 0.890 | 0.920 | 0.856 | 0.499 |
| lsa | 0.760 | 0.840 | 0.920 | 0.826 | 0.747 |
| hashing | 0.730 | 0.880 | 0.890 | 0.819 | 0.523 |
| bm25 | 0.790 | 0.870 | 0.900 | 0.851 | 0.054 |
| hybrid | 0.790 | 0.890 | 0.920 | 0.855 | 0.577 |

## Lexical questions (share words with the document)

| Method | recall@1 | recall@3 | recall@5 | MRR | latency ms/query |
| --- | --- | --- | --- | --- | --- |
| tfidf | 0.960 | 0.980 | 1.000 | 0.980 | 0.499 |
| lsa | 0.960 | 0.980 | 1.000 | 0.980 | 0.747 |
| hashing | 0.960 | 0.960 | 0.980 | 0.970 | 0.523 |
| bm25 | 0.960 | 0.980 | 1.000 | 0.973 | 0.054 |
| hybrid | 0.960 | 0.980 | 1.000 | 0.973 | 0.577 |

## Paraphrase questions (different words than the document)

| Method | recall@1 | recall@3 | recall@5 | MRR | latency ms/query |
| --- | --- | --- | --- | --- | --- |
| tfidf | 0.620 | 0.800 | 0.840 | 0.732 | 0.499 |
| lsa | 0.560 | 0.700 | 0.840 | 0.672 | 0.747 |
| hashing | 0.500 | 0.800 | 0.800 | 0.667 | 0.523 |
| bm25 | 0.620 | 0.760 | 0.800 | 0.728 | 0.054 |
| hybrid | 0.620 | 0.800 | 0.840 | 0.736 | 0.577 |

Latency is the mean wall-clock time of one scoring call per query,
measured on the machine that produced this file. It is a relative
signal between methods, not an absolute production number.
