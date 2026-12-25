"""Text-to-vector exact dense retrieval."""

from collections.abc import Sequence

import numpy as np

from contextos.models import Document, SearchResult
from contextos.retrieval.dense import rank_documents
from contextos.retrieval.embeddings import TextEmbedder


class DenseTextRetriever:
    """Index documents with an embedder and search by exact cosine similarity."""

    def __init__(self, embedder: TextEmbedder) -> None:
        self.embedder = embedder
        self._documents: list[Document] = []
        self._embeddings = None

    def index(self, documents: Sequence[Document]) -> None:
        if not documents:
            raise ValueError("at least one document is required")
        document_ids = [document.document_id for document in documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("document IDs must be unique")

        texts = [document.text for document in documents]
        self.embedder.fit(texts)
        embeddings = np.asarray(self.embedder.embed_documents(texts), dtype=float)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(documents) or not np.isfinite(embeddings).all():
            raise ValueError("invalid document embedding matrix")
        valid = np.linalg.norm(embeddings, axis=1) > 1e-12
        self._embeddings = embeddings[valid]
        self._documents = [doc for doc, keep in zip(documents, valid, strict=True) if keep]

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        if self._embeddings is None:
            raise RuntimeError("documents must be indexed before search")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not self._documents:
            return []
        query_embedding = np.asarray(self.embedder.embed_query(query), dtype=float)
        if not np.isfinite(query_embedding).all():
            raise ValueError("invalid query embedding")
        if np.linalg.norm(query_embedding) <= 1e-12:
            return []
        results = rank_documents(
            query_embedding,
            self._embeddings,
            [document.document_id for document in self._documents],
            top_k=top_k,
        )
        return [result for result in results if result.score > 1e-8]
