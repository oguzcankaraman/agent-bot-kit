"""GraphRAG: a small hybrid (vector + entity-graph) retrieval engine.

Pipeline: documents -> sentence chunks -> hashed embeddings -> vector index,
and in parallel an entity-relation graph over the same chunks. A query is
scored by combining cosine similarity against chunk vectors with a graph
score from entity matching and one-hop expansion. The top chunks are passed
to an answerer (extractive by default) and returned together with citations
that point back to the exact document and chunk.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from agent_bot_kit.rag.chunking import Chunk, chunk_text
from agent_bot_kit.rag.documents import Document, load_directory, load_text
from agent_bot_kit.rag.embeddings import Embedder, HashingEmbedder, cosine
from agent_bot_kit.rag.graph import EntityRelationGraph
from agent_bot_kit.rag.llm import Answerer, Context, ExtractiveAnswerer


@dataclass
class Citation:
    """A source that supports the answer, pointing to a document chunk."""

    index: int
    chunk_id: str
    doc_id: str
    title: str
    chunk_index: int
    text: str
    score: float


@dataclass
class Answer:
    """A grounded answer with the citations used to produce it."""

    question: str
    text: str
    citations: List[Citation]

    def sources(self) -> List[str]:
        """Return one human-readable line per citation."""
        lines: List[str] = []
        for citation in self.citations:
            snippet = citation.text.strip()
            if len(snippet) > 160:
                snippet = snippet[:157] + "..."
            lines.append(
                f'[{citation.index}] {citation.doc_id} "{citation.title}" '
                f"(chunk {citation.chunk_index}) - {snippet}"
            )
        return lines

    def render(self) -> str:
        """Answer text followed by a numbered ``Sources:`` section."""
        lines = [self.text, "", "Sources:"]
        lines.extend(self.sources())
        return "\n".join(lines)


class GraphRAG:
    """Hybrid graph + vector retrieval-augmented generation engine."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        answerer: Optional[Answerer] = None,
        *,
        chunk_max_chars: int = 500,
        chunk_overlap_chars: int = 80,
        vector_weight: float = 1.0,
        graph_weight: float = 0.5,
        top_k: int = 5,
    ) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.answerer = answerer or ExtractiveAnswerer()
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap_chars = chunk_overlap_chars
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight
        self.top_k = top_k

        self.graph = EntityRelationGraph()
        self._documents: Dict[str, Document] = {}
        self._chunks: List[Chunk] = []
        self._vectors: List[List[float]] = []

    # -- ingestion ------------------------------------------------------
    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def add_document(self, document: Document) -> bool:
        """Index one document. Returns ``False`` if its id was already indexed."""
        if document.id in self._documents:
            return False
        self._documents[document.id] = document
        for chunk in chunk_text(
            document.text,
            document.id,
            max_chars=self.chunk_max_chars,
            overlap_chars=self.chunk_overlap_chars,
        ):
            self._chunks.append(chunk)
            self._vectors.append(self.embedder.embed_one(chunk.text))
            self.graph.add_chunk(chunk.chunk_id, chunk.text)
        return True

    def add_text(
        self,
        text: str,
        *,
        id: Optional[str] = None,
        title: str = "",
        metadata: Optional[Dict[str, str]] = None,
    ) -> bool:
        return self.add_document(load_text(text, id=id, title=title, metadata=metadata))

    def add_documents(self, documents: Sequence[Document]) -> int:
        return sum(1 for document in documents if self.add_document(document))

    def ingest_directory(self, path: str, **load_kwargs) -> int:
        """Load and index every text file under ``path``; returns doc count."""
        return self.add_documents(load_directory(path, **load_kwargs))

    # -- retrieval ------------------------------------------------------
    def _hybrid_scores(self, question: str) -> List[Tuple[float, int]]:
        query_vector = self.embedder.embed_one(question)
        vector_scores = [cosine(query_vector, vector) for vector in self._vectors]
        graph_scores = self.graph.score_chunks(question)

        max_vector = max(vector_scores) if vector_scores else 0.0
        max_graph = max(graph_scores.values()) if graph_scores else 0.0

        combined: List[Tuple[float, int]] = []
        for index, chunk in enumerate(self._chunks):
            vector_part = vector_scores[index] / max_vector if max_vector > 0 else 0.0
            raw_graph = graph_scores.get(chunk.chunk_id, 0.0)
            graph_part = raw_graph / max_graph if max_graph > 0 else 0.0
            score = self.vector_weight * vector_part + self.graph_weight * graph_part
            combined.append((score, index))
        combined.sort(key=lambda item: item[0], reverse=True)
        return combined

    def query(self, question: str, k: Optional[int] = None) -> Answer:
        """Answer ``question`` from the indexed documents and cite sources."""
        question = (question or "").strip()
        if not self._chunks:
            return Answer(question, "No documents have been indexed.", [])

        top_n = k or self.top_k
        ranked = self._hybrid_scores(question)[:top_n]

        contexts: List[Context] = []
        citations: List[Citation] = []
        for rank, (score, chunk_index) in enumerate(ranked, start=1):
            chunk = self._chunks[chunk_index]
            document = self._documents[chunk.doc_id]
            contexts.append(
                Context(
                    citation_index=rank,
                    chunk_id=chunk.chunk_id,
                    doc_id=document.id,
                    title=document.title,
                    text=chunk.text,
                    score=score,
                )
            )
            citations.append(
                Citation(
                    index=rank,
                    chunk_id=chunk.chunk_id,
                    doc_id=document.id,
                    title=document.title,
                    chunk_index=chunk.index,
                    text=chunk.text,
                    score=score,
                )
            )

        text = self.answerer.answer(question, contexts)
        return Answer(question=question, text=text, citations=citations)


__all__ = ["Citation", "Answer", "GraphRAG"]
