"""Adaptive memory ranking and budget-constrained context selection."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math

from contextos.memory import Memory, MemoryStore
from contextos.models import Document
from contextos.retrieval import BM25Retriever, DenseTextRetriever, TfidfSvdEmbedder


@dataclass(frozen=True)
class MemoryHit:
    memory: Memory
    score: float
    relevance: float
    recency: float

    def evidence(self) -> dict:
        return {"memory_id": self.memory.memory_id, "key": self.memory.key,
                "content": self.memory.content, "source": self.memory.source,
                "valid_from": self.memory.valid_from, "valid_until": self.memory.valid_until}


class MemoryRetriever:
    """Restrict candidates to one owner/effective time; rank only relevant candidates.

    Rank fusion is bounded in [0,1]. Recency and importance can refine but
    cannot introduce candidates that both retrievers find irrelevant.
    """

    def __init__(self, store: MemoryStore, owner: str, *, as_of: datetime | None = None,
                 dense: bool = True, relevance_weight: float = 0.8,
                 recency_weight: float = 0.1, importance_weight: float = 0.1) -> None:
        store._validate_owner(owner)
        weights = (relevance_weight, recency_weight, importance_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights) or not math.isclose(sum(weights), 1.0) or relevance_weight <= 0:
            raise ValueError("weights must be nonnegative, sum to one and include relevance")
        self.store, self.owner, self.as_of, self.dense = store, owner, as_of, dense
        self.weights = weights

    def search(self, query: str, *, top_k: int = 5, adaptive: bool = True) -> list[MemoryHit]:
        if not query.strip() or top_k <= 0:
            raise ValueError("invalid query or top_k")
        now = self.as_of or datetime.now(timezone.utc)
        memories = self.store.memories(self.owner, as_of=now)
        if not memories:
            return []
        from contextos.retrieval.bm25 import default_tokenizer
        by_id = {m.memory_id: m for m in memories if default_tokenizer(f"{m.key} {m.content}")}
        corpus = [Document(m.memory_id, f"{m.key.replace('_', ' ')} {m.content}") for m in by_id.values()]
        if not corpus:
            return []
        sparse = BM25Retriever()
        sparse.index(corpus)
        rankings = [sparse.search(query, top_k=len(corpus))]
        if self.dense and len(corpus) >= 2:
            dense = DenseTextRetriever(TfidfSvdEmbedder())
            try:
                dense.index(corpus)
                rankings.append([hit for hit in dense.search(query, top_k=len(corpus)) if hit.score > 1e-8])
            except ValueError:
                pass  # Degenerate corpus: retain the lexical baseline.
        # Normalized RRF: a top-ranked item in every index has relevance 1.
        rr = {}
        for ranking in rankings:
            for rank, hit in enumerate(ranking, start=1):
                rr[hit.document_id] = rr.get(hit.document_id, 0.0) + 61 / (60 + rank) / len(rankings)
        hits = []
        for memory_id, relevance in rr.items():
            memory = by_id[memory_id]
            age_days = max(0.0, (now - datetime.fromisoformat(memory.valid_from)).total_seconds() / 86400)
            recency = math.exp(-age_days / 30)
            score = sum(w * v for w, v in zip(self.weights, (relevance, recency, memory.importance))) if adaptive else relevance
            hits.append(MemoryHit(memory, score, relevance, recency))
        return sorted(hits, key=lambda hit: (-hit.score, -hit.relevance, hit.memory.key))[:top_k]

    def recall(self, query: str, *, top_k: int = 5, max_bytes: int = 1500,
               adaptive: bool = True) -> list[dict]:
        if max_bytes < 2:
            raise ValueError("budget must fit an empty JSON list")
        selected = []
        for hit in self.search(query, top_k=top_k, adaptive=adaptive):
            candidate = [*selected, hit.evidence()]
            if len(json.dumps(candidate, ensure_ascii=False).encode("utf-8")) <= max_bytes:
                selected = candidate
        return selected
