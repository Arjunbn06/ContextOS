import sys

import pytest

from contextos.retrieval.faiss_index import FaissExactIndex


def test_faiss_dependency_is_optional(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "faiss", None)
    with pytest.raises(ImportError, match="faiss"):
        FaissExactIndex()
