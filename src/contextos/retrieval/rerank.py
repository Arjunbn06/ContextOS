"""Optional pairwise reranking of retrieved candidates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np

from contextos.models import Document, SearchResult


class PairScorer(Protocol):
    def score_pairs(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        """Return one relevance score per document."""


class CrossEncoderScorer:
    """Optional Sentence Transformers cross-encoder adapter."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        *,
        local_files_only: bool = False,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("Install the 'neural' extra to use CrossEncoderScorer") from exc
        self._model = CrossEncoder(model_name, local_files_only=local_files_only)

    def score_pairs(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        pairs = [(query, document) for document in documents]
        return np.asarray(self._model.predict(pairs), dtype=np.float64).reshape(-1)


def rerank(
    query: str,
    candidates: Sequence[SearchResult],
    documents_by_id: Mapping[str, Document],
    scorer: PairScorer,
    *,
    top_k: int | None = None,
) -> list[SearchResult]:
    """Rerank a small candidate set using pairwise query-document scores."""

    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not candidates:
        return []
    try:
        texts = [documents_by_id[result.document_id].text for result in candidates]
    except KeyError as exc:
        raise KeyError(f"missing candidate document: {exc.args[0]}") from exc

    scores = list(scorer.score_pairs(query, texts))
    if len(scores) != len(candidates):
        raise ValueError("scorer must return one score per candidate")

    reranked = [
        SearchResult(candidate.document_id, float(score))
        for candidate, score in zip(candidates, scores, strict=True)
    ]
    reranked.sort(key=lambda result: result.score, reverse=True)
    return reranked if top_k is None else reranked[:top_k]
