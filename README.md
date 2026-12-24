# ContextOS

ContextOS is a research-oriented context and memory engine for AI agents. The project is being
built layer by layer so that every architectural component is understood, implemented, tested,
and evaluated before the next layer is added.

## Current phase

Phase 1: Retrieval Foundations

- [x] Local TF-IDF→SVD dense baseline implemented and evaluated
- [ ] Pretrained Sentence Transformer evaluated on the benchmark
- [x] Cosine similarity implemented from scratch
- [x] Exact top-k vector retrieval implemented
- [x] BM25 implemented from scratch
- [x] Hybrid retrieval implemented
- [x] Reciprocal Rank Fusion implemented
- [x] Cross-encoder reranking interface implemented
- [ ] Cross-encoder model evaluated on the benchmark
- [x] Retrieval evaluation suite implemented
- [x] Phase 1 smoke-test benchmark report produced

Nothing is marked complete without working code, tests, and an explanation of the result.

The core Phase 1 pipeline runs locally. Neural Sentence Transformer, cross-encoder, and FAISS
experiments are optional extras because their model/library dependencies are not installed by default.

## Run the current phase

```bash
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python scripts/run_phase1_benchmark.py
```

Install optional neural or FAISS integrations with:

```bash
python -m pip install -e ".[neural]"
python -m pip install -e ".[faiss]"
```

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

