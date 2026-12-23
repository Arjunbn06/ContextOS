# Phase 1 — Retrieval Foundations

## Learning outcomes

By the end of this phase, the developer must be able to:

1. Explain sparse and dense retrieval mathematically.
2. Implement cosine similarity, exact top-k search, and BM25 from scratch.
3. Explain bi-encoders, cross-encoders, vector indexes, and approximate nearest neighbours.
4. Combine sparse and dense rankings without mixing incomparable raw scores.
5. Evaluate retrieval using Precision@K, Recall@K, MRR, MAP, and NDCG.
6. Diagnose retrieval failures using a labelled query-document dataset.
7. Defend every implementation and architecture decision in ContextOS.

## Build checkpoints

| Checkpoint | Product output | Evidence required |
| --- | --- | --- |
| 1 | Exact dense retriever | Unit tests and worked numerical example |
| 2 | BM25 retriever | Unit tests covering term frequency and length normalization |
| 3 | Hybrid retriever | Comparison against sparse and dense baselines |
| 4 | Reranking pipeline | Quality/latency comparison |
| 5 | Evaluation harness | Reproducible labelled benchmark |

## Commit rule

Each checkpoint receives a focused commit only after its tests pass and its design note is updated.
