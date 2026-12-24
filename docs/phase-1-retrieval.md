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

## Implemented Phase 1 architecture

1. Exact cosine top-k provides the correctness baseline.
2. `TfidfSvdEmbedder` provides a fully local dense latent-semantic baseline.
3. `SentenceTransformerEmbedder` provides an optional pretrained bi-encoder integration.
4. `BM25Retriever` implements lexical ranking from the mathematical formula.
5. `reciprocal_rank_fusion` combines rankings without adding incomparable raw scores.
6. `CrossEncoderScorer` provides the optional pairwise reranking integration.
7. Retrieval metrics and the labelled benchmark compare the systems reproducibly.

The optional neural models and FAISS adapter are implemented but must not be described as evaluated
until their dependencies are installed and their experiments are actually run.

## Checkpoint 1 design note — exact dense retrieval

The first baseline compares a query vector with every document vector using cosine similarity:

\[
\operatorname{cosine}(q,d)=\frac{q\cdot d}{\lVert q\rVert_2\lVert d\rVert_2}
\]

For `n` documents with `d` dimensions, exhaustive retrieval takes `O(nd)` similarity work and
`O(n log n)` sorting work in the current implementation. This is intentionally simple and exact.
It gives later FAISS and approximate-nearest-neighbour implementations a trustworthy baseline.

The implementation rejects empty, non-finite, zero, multidimensional, and dimension-mismatched
vectors. Ranking is deterministic: equal scores preserve the original document order.

### Evidence

- 10 unit tests pass.
- Tests cover identical, orthogonal, and opposite vectors.
- Tests cover zero vectors, dimension mismatches, empty corpora, invalid `top_k`, oversized `top_k`,
  descending ranking, and deterministic ties.
