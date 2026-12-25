"""Rank fusion for sparse and dense retrieval results."""

from collections import defaultdict
from collections.abc import Sequence

from contextos.models import SearchResult


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[SearchResult]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[SearchResult]:
    """Combine rankings without mixing incomparable raw scores."""

    if k < 0:
        raise ValueError("k must be non-negative")
    if not rankings:
        return []
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights and rankings must have equal length")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must be non-negative")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    scores: dict[str, float] = defaultdict(float)
    first_seen: dict[str, int] = {}
    seen_counter = 0
    for weight, ranking in zip(weights, rankings, strict=True):
        for rank, result in enumerate(ranking, start=1):
            if result.document_id not in first_seen:
                first_seen[result.document_id] = seen_counter
                seen_counter += 1
            scores[result.document_id] += weight / (k + rank)

    fused = [SearchResult(document_id, score) for document_id, score in scores.items()]
    fused.sort(key=lambda result: (-result.score, first_seen[result.document_id]))
    return fused if top_k is None else fused[:top_k]


class HybridRetriever:
    """Retrieve sparse and dense candidates, then fuse their ranks."""

    def __init__(self, sparse_retriever, dense_retriever, *, rrf_k: int = 60) -> None:
        self.sparse_retriever = sparse_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int | None = None,
    ) -> list[SearchResult]:
        if candidate_k is None:
            candidate_k = max(20, top_k)
        if candidate_k < top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        sparse = self.sparse_retriever.search(query, top_k=candidate_k)
        dense = self.dense_retriever.search(query, top_k=candidate_k)
        return reciprocal_rank_fusion(
            [sparse, dense],
            k=self.rrf_k,
            top_k=top_k,
        )

