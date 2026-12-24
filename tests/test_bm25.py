import pytest

from contextos.models import Document
from contextos.retrieval.bm25 import BM25Retriever, default_tokenizer


@pytest.fixture
def documents() -> list[Document]:
    return [
        Document("python", "Python is a programming language"),
        Document("snake", "A python is a large snake"),
        Document("java", "Java is another programming language"),
    ]


def test_default_tokenizer_normalizes_case_and_punctuation() -> None:
    assert default_tokenizer("BM25, Retrieval!") == ["bm25", "retrieval"]


def test_rare_exact_term_ranks_matching_document_first(documents: list[Document]) -> None:
    retriever = BM25Retriever()
    retriever.index(documents)

    results = retriever.search("snake", top_k=3)

    assert results[0].document_id == "snake"
    assert results[0].score > 0
    assert len(results) == 1


def test_term_frequency_saturates() -> None:
    retriever = BM25Retriever(b=0)
    retriever.index(
        [
            Document("once", "retrieval filler filler filler"),
            Document("many", "retrieval retrieval retrieval filler"),
        ]
    )

    once = retriever.score("retrieval", 0)
    many = retriever.score("retrieval", 1)

    assert many > once
    assert many < 3 * once


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="k1"):
        BM25Retriever(k1=0)
    with pytest.raises(ValueError, match="between"):
        BM25Retriever(b=1.1)


def test_search_before_indexing_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="indexed"):
        BM25Retriever().search("query")


def test_query_without_matching_terms_returns_no_results(documents: list[Document]) -> None:
    retriever = BM25Retriever()
    retriever.index(documents)
    assert retriever.search("unseenword") == []

