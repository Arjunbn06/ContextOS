# ContextOS

ContextOS is a local-first, research-oriented context and memory engine for AI agents. It combines
hybrid information retrieval, citation-aware RAG, bounded tool execution, and persistent, versioned
memory with adaptive context selection. It is a working v0.5 prototype, not a production service.

**Evidence from the December 25 audit:** a fresh installation runs the regression suite; on a
30-document synthetic fixture, hybrid Recall@5 is 0.909 versus BM25's 0.864, with no gain over
SVD alone. The local-model prompt-injection case fails. See the [engineering audit](docs/audit-2026-12-25.md)
for measured timings, failure examples, and reproduction instructions. Do not expose the prototype
to untrusted users or confidential documents.

## Architecture

```mermaid
flowchart TD
    Q[User question] --> A[Bounded agent controller]
    A --> R[Authorized RAG]
    A --> M[Scoped memory recall]
    A --> C[Arithmetic tool]
    R --> H[Hybrid retrieval and cited evidence]
    M --> S[SQLite versioned facts]
    S --> B[Adaptive ranking and context budget]
    H --> A
    B --> A
    C --> A
    A --> F[Answer and observation trace]
    W[Explicit user memory writes] --> S
```

## Implemented phases

Phase 5: Adaptive context selection and evaluation

- [x] Relevance, recency and importance scoring with normalized rank fusion
- [x] Budget-constrained memory context with provenance
- [x] Reproducible synthetic comparison of lexical, hybrid and adaptive retrieval

Phase 4: Persistent memory

- [x] SQLite persistence, owner-scoped storage and version history
- [x] Explicit add/update/deduplicate/delete workflow
- [x] Historical retrieval at explicit effective times
- [x] Model-generated memory proposals requiring review (no automatic writes)
- [x] Read-only memory recall integrated into the agent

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

## Quickstart

Core retrieval, tests, and explicit memory operations require Python 3.11+; generation additionally
requires a running Ollama daemon with an installed local model (`ollama pull qwen2.5-coder:3b`).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

The CLI stores explicit memory entries under `.contextos/` (excluded from Git). These examples use
fictional data. The owner flag is a trusted local selector, not an authentication mechanism.

```bash
PYTHONPATH=src python scripts/contextos_cli.py remember preferred_language 'My preferred programming language is Python' --kind preference
PYTHONPATH=src python scripts/contextos_cli.py ask 'What is my preferred programming language?'
PYTHONPATH=src python scripts/contextos_cli.py recall 'preferred language'
PYTHONPATH=src python scripts/contextos_cli.py list
PYTHONPATH=src python scripts/contextos_cli.py propose 'I prefer concise answers.'
```

Use `remember` again with the same key to create a new version, `history KEY` to inspect versions,
and `forget KEY` to explicitly delete all versions of that key. Proposals are never saved automatically.

## Evaluation and earlier demos

```bash
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python scripts/run_phase1_benchmark.py
PYTHONPATH=src python scripts/run_memory_benchmark.py
PYTHONPATH=src python scripts/run_audit_benchmark.py
PYTHONPATH=src python scripts/run_rag_audit.py  # requires local Ollama; reports failures honestly
```

Run Phase 2 with an installed local Ollama model:

```bash
PYTHONPATH=src python scripts/rag_demo.py "How often may employees work remotely?"
PYTHONPATH=src python scripts/rag_demo.py "What does this document say?" --file README.md
PYTHONPATH=src python scripts/rag_demo.py "How often may employees work remotely?" --extractive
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

## Research and production extensions

The core five-layer prototype is implemented. Remaining work includes real neural retrieval and
cross-encoder benchmarks, larger held-out memory benchmarks, semantic contradiction detection,
knowledge graphs, exact token budgeting, claim-level faithfulness, an authenticated service API,
concurrency/performance studies, and further adversarial testing. See
[memory design and benchmark limitations](docs/phase-4-5-memory.md).

The optional extractive mode returns verified quotes rather than generated prose; it does not
prove relevance or prevent prompt injection. For a knowledge-only agent, trusted application code
can set `Agent(..., required_tool="search_knowledge")` to require a successful referenced tool call.
This does not prove the final answer follows the observation. See [security boundaries](SECURITY.md).

This repository is publicly viewable; a redistribution license has not yet been selected.

## Repository layout

```text
contextos/
├── docs/              # Architecture notes, experiments, and learning records
├── src/contextos/     # Product implementation
├── tests/             # Unit and integration tests
├── pyproject.toml
└── README.md
```

