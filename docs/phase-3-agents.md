# Phase 3 — Tool-using agent

The agent uses a bounded action-observation loop inspired by ReAct-style systems, without exposing internal reasoning or requiring a framework. The LLM proposes the next structured action; the Python controller validates it and executes only allowlisted tools. It does not use a provider-native function-calling API.

## Code path

1. `Agent.run` creates request-local state with a question and empty observations.
2. The controller sends the question, tool descriptions and observations to the LLM.
3. The LLM returns a JSON tool action, final answer or abstention. Ollama receives a JSON schema constraining allowed action shapes; the controller still validates the result independently.
4. `_parse_action` checks its shape and argument limits. `_execute` dispatches only `calculate` and `search_knowledge`.
5. The calculator walks an allowlisted Python AST, never `eval`. Knowledge search calls the already authorized Phase 2 RAG pipeline.
6. Each observation stores an ID, tool, argument, status and result. The next iteration receives these observations.
7. A final answer references actual successful observation IDs. Repeated calls, malformed output, state budget and step limit stop execution safely.

## Example

The question "If I use 7 days of annual leave, how many remain?" can require a knowledge search to determine the allowance, followed by a calculator call to subtract seven. The agent, rather than a hardcoded sequence, selects its next action.

Live smoke test with `qwen2.5-coder:3b`: initial JSON-mode output did not match the tool action protocol, so the controller stopped. With a constrained action schema and clarified routing instructions, the model called `search_knowledge` for the annual leave allowance, received twenty days with a validated quote from `leave.md`, called `calculate` with `20-7`, and finished with `13`, referencing both observations. This verifies one successful example, not general routing reliability.

```bash
PYTHONPATH=src python scripts/agent_demo.py
PYTHONPATH=src python scripts/agent_demo.py 'What is 5+7?'
PYTHONPATH=src python -m pytest -q
```

## Limitations

- Routing is model-dependent; correct tool choice and final answer faithfulness are not guaranteed. Observation references verify existence, not semantic support. No-tool answers are ungrounded parametric answers.
- Access control remains the responsibility of the trusted caller constructing the RAG index. Tool observations are untrusted data; prompt instructions are not a complete prompt-injection defense.
- The local prototype exposes only read-only RAG and bounded arithmetic. It has no shell, write, arbitrary URL, or credential tools. It has no durable memory or multi-agent planning.
- Request-local observation state is not persistent memory. The controller uses a byte budget rather than precise tokenizer accounting.
- Deterministic scripted tests measure controller behavior, not the model's general routing accuracy. Live demos are individual smoke tests.
