# ContextOS

ContextOS is a research-oriented context and memory engine for AI agents. The project is being
built layer by layer so that every architectural component is understood, implemented, tested,
and evaluated before the next layer is added.

## Current phase

Phase 1: Retrieval Foundations

- [ ] Dense embedding model understood and evaluated
- [ ] Cosine similarity implemented from scratch
- [ ] Exact top-k semantic retrieval implemented
- [ ] BM25 implemented from scratch
- [ ] Hybrid retrieval implemented
- [ ] Reciprocal Rank Fusion implemented
- [ ] Cross-encoder reranking evaluated
- [ ] Retrieval evaluation suite implemented
- [ ] Phase 1 benchmark report produced

Nothing is marked complete without working code, tests, and an explanation of the result.

## Planned system layers

1. Retrieval foundations
2. RAG pipeline
3. Agent control and state
4. Persistent memory
5. Adaptive context selection and research evaluation

## Repository layout

```text
contextos/
├── docs/              # Architecture notes, experiments, and learning records
├── src/contextos/     # Product implementation
├── tests/             # Unit and integration tests
├── pyproject.toml
└── README.md
```

