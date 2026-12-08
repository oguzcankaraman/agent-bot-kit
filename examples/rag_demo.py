#!/usr/bin/env python3
"""End-to-end graph RAG demo: ingest sample docs, answer, and evaluate."""
from pathlib import Path

from agent_bot_kit.rag import EvalQuery, GraphRAG, evaluate

DOCS_DIR = Path(__file__).resolve().parent / "rag_docs"

EVAL_QUERIES = [
    EvalQuery("Which planet is closest to the Sun?", "solar_system"),
    EvalQuery("How do you define a function in Python?", "python_basics"),
    EvalQuery("What does the Telegram bot send back?", "agent_bot_kit"),
    EvalQuery("What is the largest planet?", "solar_system"),
]


def main() -> int:
    rag = GraphRAG()
    count = rag.ingest_directory(str(DOCS_DIR))
    print(f"Indexed {count} documents into {rag.chunk_count} chunks "
          f"({len(rag.graph.nodes)} entities, {len(rag.graph.edges)} relations).\n")

    for question in (
        "Which planet is closest to the Sun?",
        "What is the Great Red Spot on Jupiter?",
        "What does the Telegram bot send back?",
    ):
        answer = rag.query(question)
        print(f"Q: {question}")
        print(answer.render())
        print()

    report = evaluate(rag, EVAL_QUERIES, k=5)
    print(f"Evaluation: recall@5={report['recall_at_k']:.2f} MRR={report['mrr']:.2f}")
    for row in report["rows"]:
        print(f"  rank={row['found_rank']}  {row['question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
