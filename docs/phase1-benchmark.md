# Phase 1 retrieval benchmark

This is a small engineering smoke test, not evidence of general state-of-the-art quality.
It compares BM25, a local TF-IDF→SVD dense baseline, and RRF hybrid retrieval.

Evaluation cutoff: `k=3`. Dataset: 10 documents and 8 labelled queries.

| System | average_precision | ndcg@3 | precision@3 | recall@3 | reciprocal_rank | Mean latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 1.000 | 0.964 | 0.417 | 1.000 | 1.000 | 0.086 |
| TF-IDF→SVD dense | 1.000 | 0.964 | 0.417 | 1.000 | 1.000 | 0.604 |
| RRF hybrid | 1.000 | 0.964 | 0.417 | 1.000 | 1.000 | 1.244 |

## Interpretation constraints

- The dataset is intentionally tiny and cannot support broad product claims.
- The dense baseline learns only from this corpus and is not a pretrained semantic model.
- Neural embedding and cross-encoder experiments remain separate optional experiments.
- Latency values are local smoke-test measurements, not production benchmarks.
