"""A lightweight entity-relation graph built from document chunks.

Entities are extracted with a dependency-free heuristic: capitalized
multi-word phrases become phrase entities, and remaining significant words
become single-word entities. Relations are co-occurrence edges: two entities
that appear in the same chunk are connected, and each edge remembers which
chunks support it. This gives a graph usable for query expansion without any
NLP model -- a real relation extractor can be substituted by subclassing.

The graph powers the "graph" half of the hybrid retriever: a query that names
an entity also pulls in chunks that mention closely related entities.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from agent_bot_kit.rag._text import tokens, words

_CAP_PHRASE_RE = re.compile(r"[A-ZÇĞİÖŞÜ][\wçğıöşü]*(?:\s+[A-ZÇĞİÖŞÜ][\wçğıöşü]*)+")

# Function words that should never become entities on their own.
ENTITY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "her", "his", "in", "is", "it", "its", "of", "on", "or",
    "she", "that", "the", "their", "them", "they", "this", "to", "was",
    "we", "were", "will", "with", "you", "your", "bir", "bu", "ve", "ile",
    "için", "olan", "olarak", "daha", "çok", "gibi", "ama", "ancak", "her",
    "ne", "da", "de", "ki", "şu", "o",
}


@dataclass
class Entity:
    key: str
    label: str
    chunks: Set[str] = field(default_factory=set)


@dataclass
class Relation:
    source: str
    target: str
    weight: int = 0
    chunks: Set[str] = field(default_factory=set)


def _edge_key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


class EntityRelationGraph:
    """Co-occurrence entity graph with chunk-level provenance."""

    def __init__(self, min_entity_len: int = 3) -> None:
        self.min_entity_len = min_entity_len
        self.nodes: Dict[str, Entity] = {}
        self.edges: Dict[Tuple[str, str], Relation] = {}
        self._incident: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)

    # -- construction ---------------------------------------------------
    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        """Return ``(key, label)`` pairs found in ``text``, deduplicated."""
        entities: List[Tuple[str, str]] = []
        seen: Set[str] = set()
        phrase_tokens: Set[str] = set()

        for match in _CAP_PHRASE_RE.finditer(text or ""):
            pieces = [
                piece
                for piece in match.group(0).split()
                if piece.casefold() not in ENTITY_STOPWORDS and not piece.isdigit()
            ]
            if not pieces:
                continue
            key = " ".join(piece.casefold() for piece in pieces)
            if len(key.replace(" ", "")) < self.min_entity_len:
                continue
            phrase_tokens.update(piece.casefold() for piece in pieces)
            if key not in seen:
                seen.add(key)
                entities.append((key, " ".join(pieces)))

        for raw in words(text):
            folded = raw.casefold()
            if (
                folded in seen
                or folded in phrase_tokens
                or folded in ENTITY_STOPWORDS
                or folded.isdigit()
                or len(folded) < self.min_entity_len
            ):
                continue
            seen.add(folded)
            entities.append((folded, raw))

        return entities

    def add_chunk(self, chunk_id: str, text: str) -> List[str]:
        """Extract entities from ``text`` and wire them into the graph."""
        pairs = self.extract_entities(text)
        keys = [key for key, _ in pairs]
        for key, label in pairs:
            node = self.nodes.get(key)
            if node is None:
                node = Entity(key=key, label=label)
                self.nodes[key] = node
            node.chunks.add(chunk_id)

        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                self._add_edge(keys[i], keys[j], chunk_id)
        return keys

    def _add_edge(self, a: str, b: str, chunk_id: str) -> None:
        if a == b:
            return
        edge_key = _edge_key(a, b)
        relation = self.edges.get(edge_key)
        if relation is None:
            relation = Relation(source=edge_key[0], target=edge_key[1])
            self.edges[edge_key] = relation
            self._incident[a].add(edge_key)
            self._incident[b].add(edge_key)
        relation.weight += 1
        relation.chunks.add(chunk_id)

    # -- queries --------------------------------------------------------
    def neighbors(self, key: str) -> List[Tuple[str, Relation]]:
        """Return ``(neighbor_key, relation)`` for a node."""
        result: List[Tuple[str, Relation]] = []
        for edge_key in self._incident.get(key, ()):  # type: ignore[arg-type]
            relation = self.edges[edge_key]
            other = relation.target if relation.source == key else relation.source
            result.append((other, relation))
        return result

    def match_entities(self, query: str) -> List[str]:
        """Return graph keys whose name appears in ``query``."""
        query_tokens = set(tokens(query))
        query_text = " " + " ".join(tokens(query)) + " "
        matched: List[str] = []
        for key in self.nodes:
            if " " in key:
                if f" {key} " in query_text:
                    matched.append(key)
            elif key in query_tokens:
                matched.append(key)
        return matched

    def score_chunks(self, query: str, hop_weight: float = 0.5) -> Dict[str, float]:
        """Graph-based relevance over chunks: direct hits plus one-hop neighbours."""
        scores: Dict[str, float] = defaultdict(float)
        for key in self.match_entities(query):
            node = self.nodes.get(key)
            if node is None:
                continue
            for chunk_id in node.chunks:
                scores[chunk_id] += 1.0
            for other_key, relation in self.neighbors(key):
                other = self.nodes.get(other_key)
                if other is None:
                    continue
                boost = hop_weight * min(1.0, relation.weight / 2.0)
                for chunk_id in other.chunks:
                    scores[chunk_id] += boost
        return dict(scores)


__all__ = [
    "Entity",
    "Relation",
    "EntityRelationGraph",
    "ENTITY_STOPWORDS",
]
