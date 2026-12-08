"""A tiny retrieval evaluation harness.

Give it a :class:`GraphRAG` engine and a list of :class:`EvalQuery`, and it
computes recall@k and mean reciprocal rank (MRR) plus a per-query breakdown.
This keeps quality measurable as documents or weights change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from agent_bot_kit.rag.rag import Answer, GraphRAG


@dataclass
class EvalQuery:
    """A question plus the document (and optionally chunk) it should retrieve."""

    question: str
    expected_doc_id: str
    expected_chunk_index: Optional[int] = None


def _match(answer: Answer, expected: EvalQuery) -> Optional[int]:
    for citation in answer.citations:
        if citation.doc_id != expected.expected_doc_id:
            continue
        if expected.expected_chunk_index is None or citation.chunk_index == expected.expected_chunk_index:
            return citation.index
    return None


def evaluate(
    rag: GraphRAG,
    queries: Sequence[EvalQuery],
    *,
    k: int = 5,
) -> Dict[str, object]:
    """Return recall@k, MRR and per-query rows for ``queries``."""
    rows: List[Dict[str, object]] = []
    hits = 0
    reciprocal_rank = 0.0
    for expected in queries:
        answer = rag.query(expected.question, k=k)
        rank = _match(answer, expected)
        if rank is not None:
            hits += 1
            reciprocal_rank += 1.0 / rank
        rows.append(
            {
                "question": expected.question,
                "expected_doc_id": expected.expected_doc_id,
                "expected_chunk_index": expected.expected_chunk_index,
                "found_rank": rank,
                "citation_doc_ids": [citation.doc_id for citation in answer.citations],
            }
        )

    total = len(queries) or 1
    return {
        "queries": len(queries),
        "k": k,
        "recall_at_k": hits / total,
        "mrr": reciprocal_rank / total,
        "rows": rows,
    }


__all__ = ["EvalQuery", "evaluate"]
