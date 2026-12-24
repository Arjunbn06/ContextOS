"""Optional exact FAISS inner-product index."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from contextos.models import SearchResult


class FaissExactIndex:
    """Use normalized vectors with IndexFlatIP for exact cosine search."""

    def __init__(self) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("Install the 'faiss' extra to use FaissExactIndex") from exc
        self._faiss = faiss
        self._index = None
        self._document_ids: list[str] = []

    def add(self, vectors: ArrayLike, document_ids: Sequence[str]) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError("vectors must be a non-empty two-dimensional matrix")
        if matrix.shape[0] != len(document_ids):
            raise ValueError("vectors and document_ids must have equal length")
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("document IDs must be unique")

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("vectors must not contain zero vectors")
        normalized = matrix / norms
        self._index = self._faiss.IndexFlatIP(matrix.shape[1])
        self._index.add(normalized)
        self._document_ids = list(document_ids)

    def search(self, query_vector: ArrayLike, *, top_k: int = 5) -> list[SearchResult]:
        if self._index is None:
            raise RuntimeError("vectors must be added before search")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self._index.d:
            raise ValueError("query_vector has incorrect dimensions")
        norm = np.linalg.norm(query)
        if norm == 0:
            raise ValueError("query_vector must not be a zero vector")

        limit = min(top_k, len(self._document_ids))
        scores, positions = self._index.search((query / norm)[None, :], limit)
        return [
            SearchResult(self._document_ids[int(position)], float(score))
            for score, position in zip(scores[0], positions[0], strict=True)
            if position >= 0
        ]
