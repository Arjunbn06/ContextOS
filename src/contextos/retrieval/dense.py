"""Exact dense-retrieval primitives.

This module intentionally starts with brute-force search. It gives ContextOS a
correct, testable baseline before approximate vector indexes are introduced.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatVector = NDArray[np.float64]


@dataclass(frozen=True)
class SearchResult:
    """One document returned by exact vector search."""

    document_id: str
    score: float


def _as_vector(vector: ArrayLike, *, name: str) -> FloatVector:
    """Convert an input into a validated one-dimensional float vector."""

    converted = np.asarray(vector, dtype=np.float64)

    if converted.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if converted.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(converted)):
        raise ValueError(f"{name} must contain only finite values")
    if np.linalg.norm(converted) == 0.0:
        raise ValueError(f"{name} must not be a zero vector")

    return converted


def cosine_similarity(vector_a: ArrayLike, vector_b: ArrayLike) -> float:
    """Return cosine similarity between two non-zero vectors.

    Cosine similarity is the dot product divided by the product of the vector
    magnitudes. Its value lies between -1 and 1, apart from tiny floating-point
    error.
    """

    a = _as_vector(vector_a, name="vector_a")
    b = _as_vector(vector_b, name="vector_b")

    if a.shape != b.shape:
        raise ValueError("vectors must have the same dimensions")

    similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(similarity, -1.0, 1.0))


def rank_documents(
    query_vector: ArrayLike,
    document_vectors: Sequence[ArrayLike],
    document_ids: Sequence[str],
    *,
    top_k: int = 5,
) -> list[SearchResult]:
    """Rank document vectors by exact cosine similarity to a query.

    Ties are resolved by original document order, making results deterministic.
    If ``top_k`` exceeds the corpus size, every document is returned.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if len(document_vectors) != len(document_ids):
        raise ValueError("document_vectors and document_ids must have equal length")
    if len(document_vectors) == 0:
        return []

    query = _as_vector(query_vector, name="query_vector")
    scored_results: list[tuple[int, SearchResult]] = []

    for position, (document_id, document_vector) in enumerate(
        zip(document_ids, document_vectors, strict=True)
    ):
        document = _as_vector(document_vector, name=f"document_vectors[{position}]")
        if document.shape != query.shape:
            raise ValueError(
                f"document_vectors[{position}] must have the same dimensions as query_vector"
            )

        score = cosine_similarity(query, document)
        scored_results.append(
            (position, SearchResult(document_id=str(document_id), score=score))
        )

    scored_results.sort(key=lambda item: (-item[1].score, item[0]))
    limit = min(top_k, len(scored_results))
    return [result for _, result in scored_results[:limit]]

