"""Text embedding providers for dense retrieval."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
from numpy.typing import NDArray


EmbeddingMatrix = NDArray[np.float64]


class TextEmbedder(Protocol):
    """Interface required by the dense text retriever."""

    def fit(self, documents: Sequence[str]) -> None:
        """Learn corpus-specific state when required."""

    def embed_documents(self, documents: Sequence[str]) -> EmbeddingMatrix:
        """Encode documents into a two-dimensional matrix."""

    def embed_query(self, query: str) -> NDArray[np.float64]:
        """Encode one query into a one-dimensional vector."""


class TfidfSvdEmbedder:
    """Offline dense baseline using TF-IDF followed by truncated SVD.

    This is a corpus-trained latent-semantic baseline, not a replacement for a
    pretrained Sentence Transformer. It keeps Phase 1 reproducible without a
    model download.
    """

    def __init__(self, *, dimensions: int = 64) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero")
        self.dimensions = dimensions
        self._vectorizer = None
        self._svd = None
        self._fitted = False

    def fit(self, documents: Sequence[str]) -> None:
        if len(documents) < 2:
            raise ValueError("at least two documents are required")

        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
        sparse_matrix = vectorizer.fit_transform(documents)
        max_dimensions = min(sparse_matrix.shape) - 1
        if max_dimensions < 1:
            raise ValueError("the corpus does not contain enough variation for SVD")

        svd = TruncatedSVD(
            n_components=min(self.dimensions, max_dimensions),
            random_state=42,
        )
        svd.fit(sparse_matrix)

        self._vectorizer = vectorizer
        self._svd = svd
        self._fitted = True

    def _transform(self, texts: Sequence[str]) -> EmbeddingMatrix:
        if not self._fitted or self._vectorizer is None or self._svd is None:
            raise RuntimeError("embedder must be fitted before encoding")
        sparse_matrix = self._vectorizer.transform(texts)
        return np.asarray(self._svd.transform(sparse_matrix), dtype=np.float64)

    def embed_documents(self, documents: Sequence[str]) -> EmbeddingMatrix:
        return self._transform(documents)

    def embed_query(self, query: str) -> NDArray[np.float64]:
        return self._transform([query])[0]


class SentenceTransformerEmbedder:
    """Optional pretrained embedding adapter.

    The dependency and model are loaded lazily so the core package remains
    usable without downloading a neural model.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        local_files_only: bool = False,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install the 'neural' extra to use SentenceTransformerEmbedder"
            ) from exc

        self._model = SentenceTransformer(
            model_name,
            local_files_only=local_files_only,
        )

    def fit(self, documents: Sequence[str]) -> None:
        del documents  # Pretrained bi-encoders do not fit on the local corpus.

    def embed_documents(self, documents: Sequence[str]) -> EmbeddingMatrix:
        encoder = getattr(self._model, "encode_document", self._model.encode)
        encoded = encoder(list(documents), normalize_embeddings=True)
        return np.asarray(encoded, dtype=np.float64)

    def embed_query(self, query: str) -> NDArray[np.float64]:
        encoder = getattr(self._model, "encode_query", self._model.encode)
        encoded = encoder(query, normalize_embeddings=True)
        return np.asarray(encoded, dtype=np.float64)

