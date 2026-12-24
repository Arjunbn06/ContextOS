# ContextOS

ContextOS is a research-oriented context and memory engine for AI agents. The project is being
built layer by layer so that every architectural component is understood, implemented, tested,
and evaluated before the next layer is added.

## Current phase

Phase 3: AI Agents

- [x] Model-selected tools and validated JSON action schema
- [x] Bounded action-observation loop with request-local state
- [x] Safe calculator and integration with authorized Phase 2 RAG
- [x] Tool failure handling, execution limits and observation trace
- [x] Deterministic agent regression tests

Phase 2: RAG Engineering

- [x] Text/Markdown ingestion and overlapping word chunking with source offsets
- [x] Access-group and effective-date filtering before indexing
- [x] Hybrid retrieval and optional caller-supplied query rewrites
- [x] Bounded evidence prompt and local Ollama adapter
- [x] Structured responses, exact quote validation and abstention
- [x] Deterministic end-to-end and adversarial regression tests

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

Run Phase 2 with an installed local Ollama model:

```bash
PYTHONPATH=src python scripts/rag_demo.py "How often may employees work remotely?"
PYTHONPATH=src python scripts/rag_demo.py "What does this document say?" --file README.md
```

See [Phase 2 design and limitations](docs/phase-2-rag.md).

Run the tool-using agent with the same local model:

```bash
PYTHONPATH=src python scripts/agent_demo.py
```

See [Phase 3 design and limitations](docs/phase-3-agents.md).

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

