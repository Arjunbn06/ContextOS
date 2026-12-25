"""Try a question against a synthetic policy corpus with local Ollama."""

import argparse
from dataclasses import asdict
from datetime import date
import json
from pathlib import Path

from contextos.ingestion import SourceDocument, load_text
from contextos.llm import OllamaGenerator
from contextos.rag import RAGPipeline


def demo_documents() -> list[SourceDocument]:
    return [
        SourceDocument("remote-old", "Employees may work remotely three days per week.", "policy-2025.md", valid_until=date(2026, 1, 1)),
        SourceDocument("remote-new", "Employees may work remotely twice per week with manager approval.", "policy-2026.md", valid_from=date(2026, 1, 1)),
        SourceDocument("leave", "Employees receive twenty days of annual leave.", "leave.md"),
        SourceDocument("pay", "The fictional executive bonus is 123456 units.", "private-pay.md", access_group="hr"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="How often may employees work remotely?")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date(2026, 12, 24))
    parser.add_argument("--model", default="qwen2.5-coder:3b")
    parser.add_argument("--extractive", action="store_true", help="Return verified quotes instead of generated prose")
    parser.add_argument("--file", action="append", type=Path, help="Load a local .txt or .md file (repeatable)")
    args = parser.parse_args()
    documents = [load_text(path, document_id=f"file-{i}") for i, path in enumerate(args.file or [])] if args.file else demo_documents()
    rag = RAGPipeline(documents, OllamaGenerator(args.model), as_of=args.as_of)
    print(json.dumps(asdict(rag.ask(args.question, extractive=args.extractive)), indent=2))


if __name__ == "__main__":
    main()
