import pytest

from contextos.models import SearchResult
from contextos.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_rewards_documents_present_in_both_rankings() -> None:
    sparse = [SearchResult("a", 20), SearchResult("shared", 10)]
    dense = [SearchResult("shared", 0.9), SearchResult("b", 0.8)]

    fused = reciprocal_rank_fusion([sparse, dense], k=60)

    assert fused[0].document_id == "shared"


def test_rrf_does_not_depend_on_raw_score_scale() -> None:
    ranking_a = [SearchResult("a", 1000), SearchResult("b", 900)]
    ranking_b = [SearchResult("b", 0.9), SearchResult("a", 0.8)]

    fused = reciprocal_rank_fusion([ranking_a, ranking_b], k=60)

    assert fused[0].score == pytest.approx(fused[1].score)


def test_rrf_validates_weights() -> None:
    with pytest.raises(ValueError, match="equal length"):
        reciprocal_rank_fusion([[SearchResult("a", 1)]], weights=[1, 2])

