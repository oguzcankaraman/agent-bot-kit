"""Answer generation: a default offline extractive answerer plus a hook for
plugging in any LLM provider.

The default :class:`ExtractiveAnswerer` needs no model and no network: it
selects the sentences from the retrieved chunks that best match the question
and tags each with its citation number. To use a real LLM, wrap your own
callable with :class:`CallableAnswerer` (or implement the :class:`Answerer`
protocol); the retriever and citations stay the same.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Protocol, Sequence

from agent_bot_kit.rag._text import sentences, token_set


@dataclass
class Context:
    """A retrieved chunk handed to the answerer, with its citation number."""

    citation_index: int
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float


class Answerer(Protocol):
    def answer(self, question: str, contexts: Sequence[Context]) -> str:
        ...


class ExtractiveAnswerer:
    """Default answerer: quote the best-matching sentences, with citations."""

    def __init__(self, max_sentences: int = 4) -> None:
        self.max_sentences = max(1, max_sentences)

    def answer(self, question: str, contexts: Sequence[Context]) -> str:
        if not contexts:
            return "I could not find anything relevant in the indexed documents."

        query_terms = token_set(question)
        candidates = []
        for context in contexts:
            for position, sentence in enumerate(sentences(context.text)):
                overlap = len(query_terms & token_set(sentence))
                candidates.append(
                    (overlap, -context.citation_index, -position, context.citation_index, sentence)
                )
        candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

        chosen: List[tuple] = []
        seen = set()
        for overlap, _, _, citation_index, sentence in candidates:
            text = sentence.strip()
            if not text or text in seen:
                continue
            if overlap == 0 and chosen:
                continue
            seen.add(text)
            chosen.append((citation_index, text))
            if len(chosen) >= self.max_sentences:
                break

        if not chosen:
            fallback = [item for item in candidates if item[4].strip()]
            if not fallback:
                return "I could not find anything relevant in the indexed documents."
            chosen = [(fallback[0][3], fallback[0][4].strip())]

        return " ".join(f"{text} [{index}]" for index, text in chosen)


class CallableAnswerer:
    """Adapt any ``fn(question, contexts) -> str`` into an :class:`Answerer`."""

    def __init__(self, fn: Callable[[str, Sequence[Context]], str]) -> None:
        self._fn = fn

    def answer(self, question: str, contexts: Sequence[Context]) -> str:
        return self._fn(question, contexts)


def build_prompt(question: str, contexts: Sequence[Context]) -> str:
    """Build a grounded prompt for an external LLM, preserving citation ids."""
    lines = [
        "Answer the question using only the numbered sources below.",
        "Cite every claim with the matching source number like [1].",
        "",
        f"Question: {question}",
        "",
        "Sources:",
    ]
    for context in contexts:
        lines.append(f"[{context.citation_index}] ({context.doc_id}) {context.text}")
    return "\n".join(lines)


__all__ = [
    "Context",
    "Answerer",
    "ExtractiveAnswerer",
    "CallableAnswerer",
    "build_prompt",
]
