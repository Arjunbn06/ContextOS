# Security boundaries

ContextOS is a local research prototype, not a multi-tenant service. Use synthetic or non-sensitive
documents. Caller-supplied owner and access-group identifiers are trusted selectors, not authentication.
Run separate scoped indexes; never populate scope values from a user prompt. Do not expose the CLI
or Python API directly to untrusted callers.

The agent only exposes read-only retrieval and arithmetic, and memory writes require an explicit
caller action. Exact quote checks do not prove semantic support. Untrusted-document prompt injection
was reproduced in a live local model test; neither the prompt nor extractive mode is an injection
defense. Local Ollama uses loopback and disables redirects and proxies, but the app cannot independently
attest to the daemon's network behavior. SQLite contents are plaintext; deleting rows is not a guarantee
of secure erasure from storage, journals or backups. Avoid storing private or regulated data.

For a suspected vulnerability, contact the repository maintainer privately if possible; do not
post credentials or real sensitive documents in public issues. See the audit for open limitations.
