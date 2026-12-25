"""Small, hand-labelled synthetic stress test; not a held-out public benchmark."""

import json
import platform
from time import perf_counter

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from contextos.evaluation.metrics import recall_at_k, reciprocal_rank
from contextos.models import Document, SearchResult
from contextos.retrieval import BM25Retriever, DenseTextRetriever, HybridRetriever, TfidfSvdEmbedder


CORPUS = {
    "remote": "Employees may work remotely twice per week with manager approval.",
    "leave": "Annual vacation entitlement is twenty paid days per year.",
    "sick": "Sick leave requires a medical certificate after three consecutive days.",
    "expense": "Travel expenses above fifty dollars require an itemized receipt.",
    "security": "Rotate API credentials every ninety days and revoke compromised keys immediately.",
    "backup": "Database backups are retained for thirty days; restore drills occur quarterly.",
    "incident": "Page the on-call engineer for critical outages and record an incident timeline.",
    "oncall": "On-call shifts run weekly. Engineers receive compensatory time off.",
    "memory": "Persistent memory stores versioned preferences in SQLite keyed by owner.",
    "delete": "A deletion request removes every version of a memory key for the owner.",
    "chunk": "Split long source documents into overlapping word windows retaining character offsets.",
    "bm25": "BM25 scores keyword matches using term frequency and inverse document frequency.",
    "vector": "Cosine similarity ranks vectors by their angle rather than magnitude.",
    "fusion": "Reciprocal rank fusion combines independent retrieval result lists by rank.",
    "rerank": "A cross encoder jointly scores query and candidate passages after retrieval.",
    "budget": "The serialized evidence prompt is limited by UTF-8 bytes, not model tokens.",
    "abstain": "When evidence is absent, return an abstention instead of inventing an answer.",
    "citation": "Citation validation verifies exact quotes and source offsets, not semantic entailment.",
    "scope": "Access group and effective date filters are applied before indexing documents.",
    "auth": "Authentication establishes caller identity; permission checks enforce access privileges.",
    "cache": "Cache entries expire after five minutes and are partitioned by tenant.",
    "logs": "Audit logs record timestamp, actor, resource and operation; never log raw secrets.",
    "queue": "A durable job queue retries failed jobs with exponential backoff.",
    "rate": "The gateway rejects requests above one hundred requests per minute per account.",
    "billing": "Invoices are generated monthly; payment is due within fifteen days.",
    "refund": "Refund requests must be submitted within fourteen days of purchase.",
    "travel": "International travel requires approval from a department director.",
    "training": "Employees may spend five hundred dollars annually on professional courses.",
    "retention": "Application event logs are retained for ninety days before automatic deletion.",
    "password": "Password resets require a verified email and a short-lived recovery link.",
}
QUERIES = [
    ("remote work manager approval", ["remote"]),
    ("how much paid holiday do I earn", ["leave"]),
    ("doctor note when ill", ["sick"]),
    ("travel receipt threshold dollars", ["expense"]),
    ("how often rotate API keys", ["security"]),
    ("how long are database backups kept", ["backup"]),
    ("who gets paged during a critical outage", ["incident"]),
    ("on-call duties and compensatory time", ["oncall", "incident"]),
    ("store versioned user preferences", ["memory"]),
    ("erase all historical facts about an owner", ["delete"]),
    ("overlapping word windows with offsets", ["chunk"]),
    ("lexical term scoring", ["bm25"]),
    ("compare direction of embeddings", ["vector"]),
    ("merge ranks from multiple retrievers", ["fusion"]),
    ("cross encoder passage scoring", ["rerank"]),
    ("maximum UTF-8 prompt size", ["budget"]),
    ("prevent invented answers when evidence is missing", ["abstain"]),
    ("verify exact cited text", ["citation"]),
    ("enforce permissions before indexing", ["scope", "auth"]),
    ("tenant cache expiry", ["cache"]),
    ("failed jobs backoff", ["queue"]),
    ("retention duration for backups and event logs", ["backup", "retention"]),
    ("capital of Argentina", []),
    ("remote work allowance for contractors", []),
    ("executive salary amount", []),
    ("database backup encryption algorithm", []),
]


class SparseTfidf:
    def index(self, documents):
        self.ids = [d.document_id for d in documents]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([d.text for d in documents])

    def search(self, query, *, top_k):
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        return [SearchResult(self.ids[i], float(scores[i])) for i in
                np.argsort(-scores, kind="stable")[:top_k] if scores[i] > 0]


def measure(name, retriever, index_ms):
    rankings = []
    for question, _ in QUERIES:
        retriever.search(question, top_k=5)
        rankings.append([r.document_id for r in retriever.search(question, top_k=5)])
    times = []
    for _ in range(20):
        for question, _ in QUERIES:
            start = perf_counter()
            retriever.search(question, top_k=5)
            times.append((perf_counter() - start) * 1000)
    positive = [(r, set(g)) for r, (_, g) in zip(rankings, QUERIES) if g]
    negative = [r for r, (_, g) in zip(rankings, QUERIES) if not g]
    return {"system": name, "index_ms": round(index_ms, 3),
            "recall@1": round(float(np.mean([recall_at_k(r, g, 1) for r, g in positive])), 4),
            "recall@5": round(float(np.mean([recall_at_k(r, g, 5) for r, g in positive])), 4),
            "mrr@5": round(float(np.mean([reciprocal_rank(r, g) for r, g in positive])), 4),
            "p50_ms": round(float(np.percentile(times, 50)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
            "unanswerable_with_candidates": sum(bool(r) for r in negative),
            "misses_at_5": [q for r, (q, g) in zip(rankings, QUERIES) if g and not set(r) & set(g)]}


def main():
    docs = [Document(key, value) for key, value in CORPUS.items()]
    systems = []
    for name, retriever in [("BM25", BM25Retriever()), ("TF-IDF", SparseTfidf()),
                            ("SVD", DenseTextRetriever(TfidfSvdEmbedder(dimensions=16)))]:
        start = perf_counter()
        retriever.index(docs)
        systems.append((name, retriever, (perf_counter() - start) * 1000))
    systems.append(("RRF", HybridRetriever(systems[0][1], systems[2][1]), systems[0][2] + systems[2][2]))
    print(json.dumps({"python": platform.python_version(), "numpy": np.__version__,
                      "sklearn": sklearn.__version__, "machine": platform.machine(),
                      "documents": len(docs), "queries": len(QUERIES),
                      "latency_samples_per_system": len(QUERIES) * 20,
                      "results": [measure(*system) for system in systems]}, indent=2))


if __name__ == "__main__":
    main()
