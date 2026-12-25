"""Run the reproducible Phase 1 retrieval benchmark."""

from __future__ import annotations

import json
import argparse
import time
from pathlib import Path

from contextos.evaluation.metrics import evaluate_ranking, mean_metrics
from contextos.models import Document
from contextos.retrieval.bm25 import BM25Retriever
from contextos.retrieval.embeddings import TfidfSvdEmbedder
from contextos.retrieval.fusion import HybridRetriever
from contextos.retrieval.text_dense import DenseTextRetriever


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "benchmarks" / "phase1_dataset.json"
REPORT_PATH = ROOT / "docs" / "phase1-benchmark.md"


def load_dataset() -> tuple[list[Document], list[dict]]:
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    documents = [Document(**document) for document in raw["documents"]]
    return documents, raw["queries"]


def evaluate_system(name: str, retriever, queries: list[dict], *, k: int) -> dict:
    query_metrics = []
    latencies_ms = []
    rankings = []
    for example in queries:
        started = time.perf_counter()
        results = retriever.search(example["query"], top_k=k)
        latencies_ms.append((time.perf_counter() - started) * 1000)
        ranked_ids = [result.document_id for result in results]
        query_metrics.append(evaluate_ranking(ranked_ids, example["relevance"], k=k))
        rankings.append({"query": example["query"], "ranking": ranked_ids})
    return {
        "name": name,
        "metrics": mean_metrics(query_metrics),
        "mean_latency_ms": sum(latencies_ms) / len(latencies_ms),
        "rankings": rankings,
    }


def render_report(results: list[dict], *, k: int) -> str:
    metric_names = list(results[0]["metrics"])
    header = ["System", *metric_names, "Mean latency (ms)"]
    rows = []
    for result in results:
        rows.append(
            [
                result["name"],
                *[f"{result['metrics'][metric]:.3f}" for metric in metric_names],
                f"{result['mean_latency_ms']:.3f}",
            ]
        )

    lines = [
        "# Phase 1 retrieval benchmark",
        "",
        "This is a small engineering smoke test, not evidence of general state-of-the-art quality.",
        "It compares BM25, a local TF-IDF→SVD dense baseline, and RRF hybrid retrieval.",
        "",
        f"Evaluation cutoff: `k={k}`. Dataset: 10 documents and 8 labelled queries.",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.extend(
        [
            "",
            "## Interpretation constraints",
            "",
            "- The dataset is intentionally tiny and cannot support broad product claims.",
            "- The dense baseline learns only from this corpus and is not a pretrained semantic model.",
            "- Neural embedding and cross-encoder experiments remain separate optional experiments.",
            "- Latency values are local smoke-test measurements, not production benchmarks.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional output path; default prints to stdout")
    args = parser.parse_args()
    documents, queries = load_dataset()
    bm25 = BM25Retriever()
    bm25.index(documents)

    dense = DenseTextRetriever(TfidfSvdEmbedder(dimensions=8))
    dense.index(documents)

    hybrid = HybridRetriever(bm25, dense)
    k = 3
    results = [
        evaluate_system("BM25", bm25, queries, k=k),
        evaluate_system("TF-IDF→SVD dense", dense, queries, k=k),
        evaluate_system("RRF hybrid", hybrid, queries, k=k),
    ]
    report = render_report(results, k=k)
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
