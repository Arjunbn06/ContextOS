"""A small, inspectable BM25 implementation."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

from contextos.models import Document, SearchResult


Tokenizer = Callable[[str], list[str]]
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


def default_tokenizer(text: str) -> list[str]:
    """Lowercase and keep alphanumeric/underscore tokens."""

    return TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    """Rank documents using Okapi BM25."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Tokenizer = default_tokenizer,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer
        self._documents: list[Document] = []
        self._term_frequencies: list[Counter[str]] = []
        self._document_frequencies: Counter[str] = Counter()
        self._document_lengths: list[int] = []
        self._average_document_length = 0.0

    def index(self, documents: Sequence[Document]) -> None:
        if not documents:
            raise ValueError("at least one document is required")
        document_ids = [document.document_id for document in documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("document IDs must be unique")

        tokenized = [self.tokenizer(document.text) for document in documents]
        if any(len(tokens) == 0 for tokens in tokenized):
            raise ValueError("documents must contain at least one token")

        self._documents = list(documents)
        self._term_frequencies = [Counter(tokens) for tokens in tokenized]
        self._document_lengths = [len(tokens) for tokens in tokenized]
        self._average_document_length = sum(self._document_lengths) / len(documents)
        self._document_frequencies = Counter()
        for tokens in tokenized:
            self._document_frequencies.update(set(tokens))

    def inverse_document_frequency(self, term: str) -> float:
        """Return smoothed Robertson/Sparck Jones IDF for one term."""

        number_of_documents = len(self._documents)
        if number_of_documents == 0:
            raise RuntimeError("documents must be indexed before scoring")
        document_frequency = self._document_frequencies.get(term.lower(), 0)
        return math.log(
            1
            + (number_of_documents - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )

    def score(self, query: str, document_position: int) -> float:
        if not self._documents:
            raise RuntimeError("documents must be indexed before scoring")
        if not 0 <= document_position < len(self._documents):
            raise IndexError("document_position is out of range")

        query_terms = self.tokenizer(query)
        frequencies = self._term_frequencies[document_position]
        document_length = self._document_lengths[document_position]
        length_normalization = 1 - self.b + self.b * (
            document_length / self._average_document_length
        )

        total = 0.0
        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            if term_frequency == 0:
                continue
            numerator = term_frequency * (self.k1 + 1)
            denominator = term_frequency + self.k1 * length_normalization
            total += self.inverse_document_frequency(term) * numerator / denominator
        return total

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not self._documents:
            raise RuntimeError("documents must be indexed before search")

        results = [
            SearchResult(document.document_id, self.score(query, position))
            for position, document in enumerate(self._documents)
        ]
        results.sort(key=lambda result: result.score, reverse=True)
        return [result for result in results if result.score > 0][:top_k]

