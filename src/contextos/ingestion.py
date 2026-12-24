"""Document ingestion and provenance-preserving word-window chunking."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re


@dataclass(frozen=True)
class SourceDocument:
    document_id: str
    text: str
    source: str
    access_group: str = "public"
    valid_from: date | None = None
    valid_until: date | None = None  # Exclusive end date.

    def __post_init__(self) -> None:
        if not self.document_id or not self.text.strip() or not self.source:
            raise ValueError("document id, text and source are required")
        if self.valid_from and self.valid_until and self.valid_from >= self.valid_until:
            raise ValueError("valid_from must precede valid_until")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document: SourceDocument
    text: str
    start: int
    end: int


def load_text(path: Path, *, document_id: str, access_group: str = "public") -> SourceDocument:
    """Load a UTF-8 text or Markdown file; paths are supplied by trusted application code."""
    if path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("only .txt and .md are supported in the core loader")
    return SourceDocument(document_id, path.read_text(encoding="utf-8"), str(path), access_group)


def chunk_document(document: SourceDocument, *, size: int = 100, overlap: int = 20) -> list[Chunk]:
    """Use overlapping word windows; preserve exact character offsets for citations."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    words = list(re.finditer(r"\S+", document.text))
    chunks = []
    for start_word in range(0, len(words), size - overlap):
        stop_word = min(start_word + size, len(words))
        start = words[start_word].start()
        end = words[stop_word - 1].end()
        chunks.append(Chunk(f"{document.document_id}:{start}", document, document.text[start:end], start, end))
        if stop_word == len(words):
            break
    return chunks


def authorized(document: SourceDocument, *, groups: frozenset[str], as_of: date) -> bool:
    """Check access and temporal validity before any text reaches the index."""
    return (
        (document.access_group == "public" or document.access_group in groups)
        and (document.valid_from is None or document.valid_from <= as_of)
        and (document.valid_until is None or as_of < document.valid_until)
    )
