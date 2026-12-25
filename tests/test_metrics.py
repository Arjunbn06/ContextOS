import pytest

from contextos.evaluation.metrics import (
    average_precision,
    evaluate_ranking,
    mean_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_binary_retrieval_metrics() -> None:
    ranking = ["a", "b", "c", "d"]
    relevant = {"b", "d"}

    assert precision_at_k(ranking, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(ranking, relevant, 2) == pytest.approx(0.5)
    assert reciprocal_rank(ranking, relevant) == pytest.approx(0.5)
    assert average_precision(ranking, relevant) == pytest.approx(0.5)


def test_ndcg_is_one_for_ideal_order() -> None:
    relevance = {"a": 3, "b": 2, "c": 1}
    assert ndcg_at_k(["a", "b", "c"], relevance, 3) == pytest.approx(1.0)


def test_evaluate_ranking_returns_all_metrics() -> None:
    metrics = evaluate_ranking(["a", "b"], {"a": 2, "b": 1}, k=2)
    assert set(metrics) == {
        "precision@2",
        "recall@2",
        "reciprocal_rank",
        "average_precision",
        "ndcg@2",
    }


def test_mean_metrics_averages_queries() -> None:
    averaged = mean_metrics([{"mrr": 1.0}, {"mrr": 0.5}])
    assert averaged["mrr"] == pytest.approx(0.75)
def test_duplicate_results_do_not_inflate_metrics():
    from contextos.evaluation.metrics import evaluate_ranking
    metrics = evaluate_ranking(["a", "a", "a"], {"a": 1}, k=3)
    assert metrics["recall@3"] == 1
    assert metrics["average_precision"] == 1
    assert metrics["ndcg@3"] == 1
