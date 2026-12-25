from datetime import datetime, timezone
import json

import pytest

from contextos.agent import Agent
from contextos.memory import MemoryStore
from contextos.memory_extraction import propose_memories
from contextos.memory_retrieval import MemoryRetriever


def day(n):
    return datetime(2026, 12, n, tzinfo=timezone.utc)


def test_persistence_update_history_and_deduplication(tmp_path):
    path = tmp_path / "memory.sqlite3"
    store = MemoryStore(path)
    first = store.remember("alice", "language", "I prefer C++", at=day(1))
    duplicate = store.remember("alice", "Language", "I prefer C++", at=day(2))
    assert first.memory_id == duplicate.memory_id
    second = store.remember("alice", "language", "I prefer Python", at=day(3))
    reopened = MemoryStore(path)
    assert reopened.memories("alice", as_of=day(2))[0].content == "I prefer C++"
    assert reopened.memories("alice", as_of=day(3))[0].memory_id == second.memory_id
    assert len(reopened.history("alice", "language")) == 2


def test_owner_isolation_and_forget(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember("alice", "city", "Kochi", at=day(1))
    store.remember("alice", "city", "Pune", at=day(2))
    store.remember("bob", "city", "Delhi", at=day(2))
    assert len(store.memories("bob", as_of=day(3))) == 1
    assert store.forget("alice", "city") == 2
    assert not store.history("alice", "city")
    assert store.memories("bob", as_of=day(3))[0].content == "Delhi"


def test_backdated_update_rejected(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember("alice", "city", "Pune", at=day(2))
    with pytest.raises(ValueError, match="backdated"):
        store.remember("alice", "city", "Kochi", at=day(1))


def test_memory_retrieval_filters_expired_and_other_owner(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember("alice", "preferred_language", "Preferred programming language C++", at=day(1))
    store.remember("alice", "preferred_language", "Preferred programming language Python", at=day(2))
    store.remember("bob", "preferred_language", "Preferred programming language Rust", at=day(2))
    retriever = MemoryRetriever(store, "alice", as_of=day(3))
    result = retriever.recall("preferred programming language")
    assert len(result) == 1 and "Python" in result[0]["content"]
    assert "Rust" not in json.dumps(result) and "C++" not in json.dumps(result)
    assert not retriever.recall("unseenxyz")
    assert retriever.recall("language", max_bytes=2) == []


def test_adaptive_score_uses_recency_and_importance(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember("alice", "topic_a", "retrieval project", importance=0.0, at=day(1))
    store.remember("alice", "topic_b", "retrieval project", importance=1.0, at=day(25))
    retriever = MemoryRetriever(store, "alice", as_of=day(26), dense=False)
    hits = retriever.search("retrieval project")
    assert hits[0].memory.key == "topic_b"
    assert 0 <= hits[0].score <= 1


def test_parameterized_owner_not_sql(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.remember("alice", "city", "Pune", at=day(1))
    assert store.memories("' OR 1=1 --", as_of=day(2)) == []


class Scripted:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def generate(self, system, user):
        return json.dumps(next(self.responses))


def test_memory_proposals_require_valid_quote():
    controller = Scripted({"memories": [
        {"key": "language", "content": "Prefers Python", "kind": "preference", "quote": "I prefer Python"},
        {"key": "city", "content": "Lives in Paris", "kind": "fact", "quote": "I live in Paris"},
    ]})
    proposals = propose_memories("I prefer Python", controller)
    assert len(proposals) == 1 and proposals[0].key == "language"


def test_agent_recall_is_read_only_and_scoped(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    memory = store.remember("alice", "language", "I prefer Python", at=day(1))
    store.remember("bob", "language", "I prefer Java", at=day(1))
    controller = Scripted({"action": "tool", "name": "recall_memory", "argument": "language"},
                          {"action": "final", "answer": "Python", "observation_ids": [1]})
    retriever = MemoryRetriever(store, "alice", as_of=day(2))
    result = Agent(controller, None, memory=retriever).run("What is my preferred language?")
    assert result.status == "completed"
    assert result.observations[0].result["memories"][0]["memory_id"] == memory.memory_id
    assert "Java" not in json.dumps(result.observations[0].result)
    assert len(store.history("alice", "language")) == 1
