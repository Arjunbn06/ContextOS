# Phases 4–5 — Persistent memory and adaptive context

## Principle

The LLM is stateless across calls. The application holds durable facts in SQLite, retrieves a
small relevant slice and exposes it to the agent as a read-only tool. A model proposal does not
authorize a database write. The owner and effective time are chosen by trusted application code.

## Storage and lifecycle

`memory.py` provides transactional writes and scoped queries. Each record includes a UUID, owner,
stable key, content, kind, importance, source and UTC validity interval. `remember` checks the
current version of the same normalized key. Identical records are deduplicated; changed records
close the previous interval and insert a replacement in one transaction. A partial unique index
enforces one current version per owner/key. Historical queries select the version valid at the
requested instant. `forget` deletes all versions of a specific key for that owner.

`memory_extraction.py` asks an LLM for candidate facts and supporting verbatim quotes. It validates
the shape and source quote, but not semantic entailment. Candidates are displayed for review and
are not automatically stored. Do not enter credentials or sensitive data into this prototype.

## Adaptive retrieval

`memory_retrieval.py` filters by owner and time before building a scoped retrieval corpus. BM25
and the Phase 1 offline latent-semantic retriever produce candidate rankings. For each document,
normalized RRF relevance is the sum of `61 / (60 + rank)` divided by the number of active rankings.
Recency is `exp(-age_in_days / 30)`, and importance is an explicit [0,1] input.

The default score is `0.8 * relevance + 0.1 * recency + 0.1 * importance`. These are heuristic
weights, not learned or calibrated values. Recency and importance only refine retrieved candidates.
The baseline disables the recency and importance terms. The context builder greedily adds ranked
memory records while the serialized UTF-8 evidence fits the byte budget. The agent references
memory observations by ID; the trace retains source and validity metadata.

## Experiments (2026-12-25)

The benchmark uses six synthetic queries, seven current memories, a superseded version, and a
different owner's record. It compares retrieval configurations at top-1. Reproduce with:

```bash
PYTHONPATH=src python scripts/run_memory_benchmark.py
```

| System | Recall@1 | MRR@1 | Mean context bytes | Full current memory bytes |
| --- | ---: | ---: | ---: | ---: |
| BM25 rank-only | 1.000 | 1.000 | 219.5 | 1547 |
| Hybrid rank-only | 1.000 | 1.000 | 219.5 | 1547 |
| Adaptive hybrid | 1.000 | 1.000 | 219.5 | 1547 |

This is an intentionally small smoke fixture. All versions tied; no quality improvement or
token-efficiency advantage over other top-1 systems is established. The byte reduction versus
all-current memory is about 85.8% for this fixture, not a measured token or latency reduction.
Tests separately cover historical updates, owner isolation, explicit deletion, unknown queries,
budget constraints, and memory proposal validation.

Live Ollama smoke test: a separate CLI invocation saved the fictional preference "My preferred
programming language is Python" in a temporary SQLite database. A new invocation of `ask` used
`recall_memory`, returned the stored record with source metadata, and answered "Python".

## Scope and limitations

- Owner selection is trusted, not an authenticated tenant boundary. Database files are local and
  not encrypted. New database files are created with restricted POSIX permissions; explicit
  deletion removes rows but does not guarantee erasure from backups, filesystem snapshots or logs.
- Conflicts are resolved only when callers deliberately use the same stable key. No automatic
  semantic conflict resolution, graph memory, or autonomous memory-management policy is claimed.
- The adaptive search rebuilds indexes on recall and is designed for small corpora. It uses local
  TF-IDF/SVD rather than a trained neural model by default. Byte budgets are not tokenizer budgets.
- Model output and memory content remain untrusted. Citation or observation ID validity does not
  prove answer correctness. The agent has no write capability; review proposals before saving.
- The synthetic benchmark does not establish superiority on LongMemEval, LoCoMo, or production data.
  Larger held-out experiments, latency profiling and ablation studies are needed before claims.
