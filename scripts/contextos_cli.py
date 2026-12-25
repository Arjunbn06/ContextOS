"""Local CLI: explicit memory lifecycle and a memory-aware agent."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from contextos.agent import Agent
from contextos.llm import OllamaGenerator
from contextos.memory import MemoryStore
from contextos.memory_extraction import propose_memories
from contextos.memory_retrieval import MemoryRetriever
from contextos.rag import RAGPipeline
from rag_demo import demo_documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".contextos/memory.sqlite3"))
    parser.add_argument("--owner", default="local-demo", help="Trusted local owner identifier, not authentication")
    parser.add_argument("--model", default="qwen2.5-coder:3b")
    commands = parser.add_subparsers(dest="command", required=True)
    remember = commands.add_parser("remember")
    remember.add_argument("key")
    remember.add_argument("content")
    remember.add_argument("--kind", choices=["fact", "preference", "goal", "event", "procedure"], default="fact")
    remember.add_argument("--importance", type=float, default=0.5)
    for command in ("ask", "recall", "propose"):
        sub = commands.add_parser(command)
        sub.add_argument("text")
    for command in ("history", "forget"):
        sub = commands.add_parser(command)
        sub.add_argument("key")
    commands.add_parser("list")
    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(args.db)
    if args.command == "remember":
        result = asdict(store.remember(args.owner, args.key, args.content, kind=args.kind, importance=args.importance))
    elif args.command == "list":
        result = [asdict(m) for m in store.memories(args.owner)]
    elif args.command == "history":
        result = [asdict(m) for m in store.history(args.owner, args.key)]
    elif args.command == "forget":
        result = {"deleted_versions": store.forget(args.owner, args.key)}
    elif args.command == "propose":
        result = {"proposals": [asdict(p) for p in propose_memories(args.text, OllamaGenerator(args.model))],
                  "saved": False}
    else:
        memory = MemoryRetriever(store, args.owner)
        if args.command == "recall":
            result = memory.recall(args.text)
        else:
            model = OllamaGenerator(args.model)
            rag = RAGPipeline(demo_documents(), model)
            result = asdict(Agent(model, rag, memory=memory).run(args.text))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
