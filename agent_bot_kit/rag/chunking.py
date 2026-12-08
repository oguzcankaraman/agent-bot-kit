"""Sentence-aware chunking with character-overlap between chunks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from agent_bot_kit.rag._text import sentences_with_positions


@dataclass
class Chunk:
    """A contiguous slice of a document, used as the retrieval unit."""

    doc_id: str
    index: int
    text: str
    start: int
    end: int

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.index}"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        preview = self.text if len(self.text) <= 40 else self.text[:37] + "..."
        return f"Chunk(chunk_id={self.chunk_id!r}, text={preview!r})"


def chunk_text(
    text: str,
    doc_id: str,
    *,
    max_chars: int = 500,
    overlap_chars: int = 80,
) -> List[Chunk]:
    """Split ``text`` into sentence-aligned chunks.

    Each chunk stays under ``max_chars`` where possible and re-uses trailing
    sentences up to ``overlap_chars`` so retrieval context is not lost at
    boundaries. A single sentence longer than ``max_chars`` becomes its own
    chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must not be negative")

    spans = sentences_with_positions(text)
    if not spans:
        return []

    chunks: List[Chunk] = []
    i = 0
    while i < len(spans):
        selected = []
        length = 0
        j = i
        while j < len(spans):
            piece = spans[j][0]
            extra = len(piece) + (1 if selected else 0)
            if selected and length + extra > max_chars:
                break
            selected.append(spans[j])
            length += extra
            j += 1

        chunk_body = " ".join(span[0] for span in selected).strip()
        chunks.append(
            Chunk(
                doc_id=doc_id,
                index=len(chunks),
                text=chunk_body,
                start=selected[0][1],
                end=selected[-1][2],
            )
        )

        if j >= len(spans):
            break

        if overlap_chars <= 0:
            i = j
            continue

        carry_chars = 0
        k = j
        while k > i + 1:
            candidate = spans[k - 1][0]
            if carry_chars + len(candidate) > overlap_chars:
                break
            carry_chars += len(candidate) + 1
            k -= 1
        i = k if k > i else j

    return chunks


__all__ = ["Chunk", "chunk_text"]
