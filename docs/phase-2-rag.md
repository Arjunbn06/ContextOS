# Phase 2 — RAG engineering

## Execution flow

1. `load_text` reads local UTF-8 Markdown or text into a `SourceDocument`.
2. `authorized` filters documents by trusted access group and effective date before indexing.
3. `chunk_document` splits the accessible documents into overlapping word windows, preserving exact source offsets.
4. A BM25 and TF-IDF/SVD hybrid index from Phase 1 retrieves candidate chunks. Small or degenerate corpora use BM25 alone.
5. `build_context` selects ranked chunks that fit a serialized UTF-8 byte budget. It does not claim to measure actual tokenizer counts.
6. `OllamaGenerator` sends separate system and user messages containing the question and JSON evidence, requests JSON output, and supplies no tools.
7. `validate_response` accepts only citations to supplied evidence with verbatim quotes and maps them to original source offsets. Malformed outputs abstain.

## Evaluation

Run `PYTHONPATH=src python -m pytest -q`. Tests use a deterministic generator double to isolate access control, temporal filtering, retrieval, context budgeting and citation validation. The optional live demo exercises Ollama on fabricated company-policy documents, not real confidential data.

Observed local smoke test (2026-12-24, `qwen2.5-coder:3b`): the question "How often may employees work remotely?" returned "Employees may work remotely twice per week with manager approval." The citation resolved to `policy-2026.md`, characters 0–65; the retrieved chunks belonged to the current remote policy and leave policy only. This is one successful live example, not a statistical answer-quality benchmark.

## Trade-offs and remaining work

- The API assumes trusted caller-provided groups and an effective date; it does not implement authentication or automatically infer historical dates from questions. Each index belongs to one scope.
- Word chunking and byte budgeting are simple baselines. Recursive/semantic chunking, PDF/HTML loaders, exact tokenizer budgeting, persistent indexes and automatic multi-hop reasoning are extensions, not implemented here.
- Caller-provided alternate queries can be fused, but the system does not autonomously rewrite queries.
- A valid quote and citation do not prove the generated answer follows logically from that evidence. Claim-level entailment evaluation and stronger injection resilience need separate experiments.
- The local adapter connects to loopback only, disables proxies and redirects, and defaults to the installed local model. Use only verified local model tags; the application does not authenticate the daemon or independently attest its inference backend.
- Unknown-query abstention is a useful lexical/latent-semantic baseline, not a calibrated relevance classifier.
