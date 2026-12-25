"""Reproducible synthetic memory-retrieval smoke benchmark."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

from contextos.evaluation.metrics import evaluate_ranking, mean_metrics
from contextos.memory import MemoryStore
from contextos.memory_retrieval import MemoryRetriever


def main():
    old = datetime(2026, 11, 1, tzinfo=timezone.utc)
    recent = datetime(2026, 12, 24, tzinfo=timezone.utc)
    now = datetime(2026, 12, 25, tzinfo=timezone.utc)
    with tempfile.TemporaryDirectory() as directory:
        store = MemoryStore(Path(directory) / "memory.sqlite3")
        fixtures = [
            ("language", "Preferred programming language C++", 0.8, old),
            ("language", "Preferred programming language Python", 0.8, recent),
            ("project", "ContextOS retrieval project milestone", 0.9, recent),
            ("old_project", "Old retrieval prototype experiment", 0.2, old),
            ("city", "Lives in Pune", 0.5, old),
            ("diet", "Prefers vegetarian meals", 0.5, old),
            ("deadline", "Internship application deadline January 31", 1.0, recent),
            ("hobby", "Enjoys photography", 0.2, old),
        ]
        for key, content, importance, at in fixtures:
            store.remember("demo", key, content, importance=importance, at=at)
        store.remember("other", "language", "Preferred programming language Rust", at=recent)
        cases = [
            ("preferred programming language", "language"), ("retrieval project milestone", "project"),
            ("city where I live", "city"), ("vegetarian meal preference", "diet"),
            ("internship application deadline", "deadline"), ("photography hobby", "hobby"),
        ]
        current = {m.key: m for m in store.memories("demo", as_of=now)}
        systems = [("BM25 rank-only", False, False), ("Hybrid rank-only", True, False), ("Adaptive hybrid", True, True)]
        print("System | Recall@1 | MRR@1 | Mean context bytes | Reference full-current bytes")
        print("--- | --- | --- | --- | ---")
        full_bytes = len(json.dumps([{"memory_id": m.memory_id, "key": m.key, "content": m.content,
                                     "source": m.source, "valid_from": m.valid_from, "valid_until": m.valid_until}
                                    for m in current.values()], ensure_ascii=False).encode("utf-8"))
        for name, dense, adaptive in systems:
            retriever = MemoryRetriever(store, "demo", as_of=now, dense=dense)
            metrics, sizes = [], []
            for query, key in cases:
                hits = retriever.search(query, top_k=1, adaptive=adaptive)
                metrics.append(evaluate_ranking([h.memory.memory_id for h in hits], {current[key].memory_id: 1}, k=1))
                evidence = retriever.recall(query, top_k=1, adaptive=adaptive)
                sizes.append(len(json.dumps(evidence, ensure_ascii=False).encode("utf-8")))
            avg = mean_metrics(metrics)
            print(f"{name} | {avg['recall@1']:.3f} | {avg['reciprocal_rank']:.3f} | {sum(sizes)/len(sizes):.1f} | {full_bytes}")
        assert not MemoryRetriever(store, "demo", as_of=now).recall("unseenxyz")


if __name__ == "__main__":
    main()
