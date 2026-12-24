"""Run the Phase 3 agent on the existing synthetic RAG corpus."""

import argparse
from dataclasses import asdict
from datetime import date
import json

from contextos.agent import Agent
from contextos.llm import OllamaGenerator
from contextos.rag import RAGPipeline
from rag_demo import demo_documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="If I use 7 days of annual leave, how many remain?")
    parser.add_argument("--model", default="qwen2.5-coder:3b")
    args = parser.parse_args()
    generator = OllamaGenerator(args.model)
    rag = RAGPipeline(demo_documents(), generator, as_of=date(2026, 12, 24))
    agent = Agent(generator, rag)
    print(json.dumps(asdict(agent.run(args.question)), indent=2))


if __name__ == "__main__":
    main()
