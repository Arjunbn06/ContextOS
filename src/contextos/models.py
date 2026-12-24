"""Shared domain models for ContextOS retrieval."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """A retrievable text document."""

    document_id: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    """One ranked retrieval result."""

    document_id: str
    score: float

