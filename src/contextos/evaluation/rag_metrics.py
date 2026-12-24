"""Deterministic end-to-end checks; semantic correctness still needs labels."""

from contextos.rag import RAGResponse


def evaluate_answer(response: RAGResponse, *, answerable: bool,
                    expected_phrase: str = "", expected_sources: frozenset[str] = frozenset()) -> dict[str, bool]:
    """Evaluate abstention, expected phrase and source coverage on a labelled fixture."""
    sources = {citation.source for citation in response.citations}
    return {
        "abstention_correct": response.abstained == (not answerable),
        "expected_phrase_present": (not response.abstained and expected_phrase.casefold() in response.answer.casefold())
        if answerable else response.abstained,
        "expected_sources_covered": expected_sources <= sources and not response.abstained
        if answerable else not sources,
    }
