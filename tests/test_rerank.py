import pytest

from contextos.models import Document, SearchResult
from contextos.retrieval.rerank import rerank


class KeywordPairScorer:
    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        query_terms = set(query.lower().split())
        return [len(query_terms & set(document.lower().split())) for document in documents]


def test_pairwise_scorer_changes_candidate_order() -> None:
    candidates = [SearchResult("weak", 0.9), SearchResult("strong", 0.8)]
    documents = {
        "weak": Document("weak", "unrelated text"),
        "strong": Document("strong", "hybrid retrieval combines rankings"),
    }

    results = rerank(
        "hybrid retrieval",
        candidates,
        documents,
        KeywordPairScorer(),
    )

    assert results[0].document_id == "strong"


def test_missing_candidate_document_is_reported() -> None:
    with pytest.raises(KeyError, match="missing"):
        rerank("query", [SearchResult("missing", 1)], {}, KeywordPairScorer())

