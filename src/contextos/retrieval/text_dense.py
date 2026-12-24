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
        self._embeddings = self.embedder.embed_documents(texts)
        self._documents = list(documents)

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        if self._embeddings is None:
            raise RuntimeError("documents must be indexed before search")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        query_embedding = self.embedder.embed_query(query)
        if np.linalg.norm(query_embedding) == 0.0:
            return []
        return rank_documents(
            query_embedding,
            self._embeddings,
            [document.document_id for document in self._documents],
            top_k=top_k,
        )
