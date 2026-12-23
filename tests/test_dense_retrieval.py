import numpy as np
import pytest

from contextos.retrieval import cosine_similarity, rank_documents


def test_identical_vectors_have_similarity_one() -> None:
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_orthogonal_vectors_have_similarity_zero() -> None:
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_opposite_vectors_have_similarity_negative_one() -> None:
    assert cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)


def test_zero_vector_is_rejected() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        cosine_similarity([0, 0], [1, 1])


def test_vectors_must_have_matching_dimensions() -> None:
    with pytest.raises(ValueError, match="same dimensions"):
        cosine_similarity([1, 2], [1, 2, 3])


def test_rank_documents_returns_descending_scores() -> None:
    results = rank_documents(
        query_vector=[1, 0],
        document_vectors=[[1, 0], [1, 1], [-1, 0]],
        document_ids=["exact", "related", "opposite"],
        top_k=3,
    )

    assert [result.document_id for result in results] == ["exact", "related", "opposite"]
    assert [result.score for result in results] == pytest.approx(
        [1.0, 1 / np.sqrt(2), -1.0]
    )


def test_top_k_larger_than_corpus_returns_all_documents() -> None:
    results = rank_documents(
        query_vector=[1, 0],
        document_vectors=[[1, 0], [0, 1]],
        document_ids=["first", "second"],
        top_k=20,
    )

    assert len(results) == 2


def test_numpy_matrix_can_be_used_as_document_collection() -> None:
    results = rank_documents(
        query_vector=np.array([1, 0]),
        document_vectors=np.array([[1, 0], [0, 1]]),
        document_ids=["first", "second"],
        top_k=1,
    )

    assert results[0].document_id == "first"


def test_empty_corpus_returns_empty_results() -> None:
    assert rank_documents([1, 0], [], [], top_k=3) == []


def test_non_positive_top_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        rank_documents([1, 0], [[1, 0]], ["doc"], top_k=0)


def test_ties_preserve_original_document_order() -> None:
    results = rank_documents(
        query_vector=[1, 0],
        document_vectors=[[1, 1], [1, -1]],
        document_ids=["first", "second"],
        top_k=2,
    )

    assert [result.document_id for result in results] == ["first", "second"]
