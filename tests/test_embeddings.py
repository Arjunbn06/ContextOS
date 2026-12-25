import numpy as np
import pytest
import sys

from contextos.models import Document
from contextos.retrieval.embeddings import SentenceTransformerEmbedder, TfidfSvdEmbedder
from contextos.retrieval.text_dense import DenseTextRetriever


def test_tfidf_svd_embedder_produces_dense_vectors() -> None:
    embedder = TfidfSvdEmbedder(dimensions=2)
    documents = [
        "semantic search uses embeddings",
        "bm25 performs keyword retrieval",
        "hybrid search combines dense and sparse retrieval",
    ]
    embedder.fit(documents)

    document_vectors = embedder.embed_documents(documents)
    query_vector = embedder.embed_query("keyword retrieval")

    assert document_vectors.shape == (3, 2)
    assert query_vector.shape == (2,)
    assert np.all(np.isfinite(document_vectors))


def test_dense_text_retriever_indexes_and_searches_text() -> None:
    retriever = DenseTextRetriever(TfidfSvdEmbedder(dimensions=2))
    retriever.index(
        [
            Document("dense", "dense semantic vector search embeddings"),
            Document("bm25", "sparse keyword search bm25"),
            Document("finance", "stock portfolio risk and return"),
        ]
    )

    results = retriever.search("semantic vector embeddings", top_k=2)

    assert results[0].document_id == "dense"


def test_embedder_must_be_fitted() -> None:
    with pytest.raises(RuntimeError, match="fitted"):
        TfidfSvdEmbedder().embed_query("query")


def test_dense_unknown_query_returns_no_results() -> None:
    retriever = DenseTextRetriever(TfidfSvdEmbedder(dimensions=2))
    retriever.index([Document("a", "vector search"), Document("b", "keyword retrieval")])
    assert retriever.search("unseenword") == []


def test_sentence_transformer_dependency_is_optional(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="neural"):
        SentenceTransformerEmbedder(local_files_only=True)


def test_zero_and_negative_document_vectors_are_not_returned():
    class Embedder:
        def fit(self, documents):
            pass
        def embed_documents(self, documents):
            return np.array([[0., 0.], [1., 0.], [-1., 0.]])
        def embed_query(self, query):
            return np.array([1., 0.])
    retriever = DenseTextRetriever(Embedder())
    retriever.index([Document(str(i), str(i)) for i in range(3)])
    assert [r.document_id for r in retriever.search("query")] == ["1"]

