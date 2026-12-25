"""Standard information-retrieval metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence, Set


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be greater than zero")


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    _validate_k(k)
    retrieved = ranked_ids[:k]
    relevant_retrieved = len(set(retrieved) & relevant_ids)
    return relevant_retrieved / k


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    _validate_k(k)
    if not relevant_ids:
        return 0.0
    retrieved = ranked_ids[:k]
    relevant_retrieved = len(set(retrieved) & relevant_ids)
    return relevant_retrieved / len(relevant_ids)


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    for rank, document_id in enumerate(ranked_ids, start=1):
        if document_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def average_precision(ranked_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    if not relevant_ids:
        return 0.0
    hits = 0
    accumulated_precision = 0.0
    seen = set()
    for rank, document_id in enumerate(ranked_ids, start=1):
        if document_id in relevant_ids and document_id not in seen:
            hits += 1
            accumulated_precision += hits / rank
        seen.add(document_id)
    return accumulated_precision / len(relevant_ids)


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevance_by_id: Mapping[str, float],
    k: int,
) -> float:
    _validate_k(k)

    def dcg(relevances: Sequence[float]) -> float:
        return sum(
            (2**relevance - 1) / math.log2(rank + 1)
            for rank, relevance in enumerate(relevances, start=1)
        )

    seen = set()
    actual = []
    for document_id in ranked_ids[:k]:
        actual.append(0.0 if document_id in seen else relevance_by_id.get(document_id, 0.0))
        seen.add(document_id)
    ideal = sorted(relevance_by_id.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal)
    return 0.0 if ideal_dcg == 0 else dcg(actual) / ideal_dcg


def evaluate_ranking(
    ranked_ids: Sequence[str],
    relevance_by_id: Mapping[str, float],
    *,
    k: int,
) -> dict[str, float]:
    relevant_ids = {document_id for document_id, grade in relevance_by_id.items() if grade > 0}
    return {
        f"precision@{k}": precision_at_k(ranked_ids, relevant_ids, k),
        f"recall@{k}": recall_at_k(ranked_ids, relevant_ids, k),
        "reciprocal_rank": reciprocal_rank(ranked_ids, relevant_ids),
        "average_precision": average_precision(ranked_ids, relevant_ids),
        f"ndcg@{k}": ndcg_at_k(ranked_ids, relevance_by_id, k),
    }


def mean_metrics(per_query_metrics: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not per_query_metrics:
        raise ValueError("at least one query result is required")
    keys = set(per_query_metrics[0])
    if any(set(metrics) != keys for metrics in per_query_metrics):
        raise ValueError("all query metrics must contain the same keys")
    return {
        key: sum(metrics[key] for metrics in per_query_metrics) / len(per_query_metrics)
        for key in sorted(keys)
    }

