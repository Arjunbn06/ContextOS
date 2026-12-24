"""Retrieval components used by ContextOS."""

from contextos.models import SearchResult
from contextos.retrieval.bm25 import BM25Retriever
from contextos.retrieval.dense import cosine_similarity, rank_documents
from contextos.retrieval.embeddings import SentenceTransformerEmbedder, TfidfSvdEmbedder
from contextos.retrieval.fusion import HybridRetriever, reciprocal_rank_fusion
from contextos.retrieval.text_dense import DenseTextRetriever

__all__ = [
    "BM25Retriever",
    "DenseTextRetriever",
    "HybridRetriever",
    "SearchResult",
    "SentenceTransformerEmbedder",
    "TfidfSvdEmbedder",
    "cosine_similarity",
    "rank_documents",
    "reciprocal_rank_fusion",
]

