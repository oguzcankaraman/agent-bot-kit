"""Embedding providers for the RAG module.

The default provider, :class:`HashingEmbedder`, is fully offline and free: it
hashes word and character n-gram features into a fixed-size vector. It needs
no model download, so the kit works out of the box. Any object that matches
the :class:`Embedder` protocol can be plugged in instead (for example a
sentence-transformers or hosted-API embedder) without touching the rest of
the module.
"""
from __future__ import annotations

import hashlib
import math
from typing import List, Protocol, Sequence, runtime_checkable

from agent_bot_kit.rag._text import words

# Tokens that carry little signal on their own and would dominate a hashed vector.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "will", "with", "bir", "bu", "ve", "ile", "için",
    "olan", "olarak", "daha", "çok", "gibi", "ama", "ancak", "her",
}


@runtime_checkable
class Embedder(Protocol):
    """Minimal embedding interface (implemented by the default class)."""

    dim: int

    def embed_one(self, text: str) -> List[float]:
        ...

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        ...


def _char_ngrams(token: str, n: int = 3) -> List[str]:
    if len(token) <= n:
        return [token]
    return [token[i : i + n] for i in range(len(token) - n + 1)]


class HashingEmbedder:
    """Deterministic, dependency-free "hashing" embedder.

    Words (weight ``word_weight``) and character trigrams (weight
    ``gram_weight``) are hashed into ``dim`` buckets, weighted by sublinear
    term frequency, then L2-normalized so :func:`cosine` is a plain dot
    product. The hashing uses :mod:`hashlib`, so vectors are stable across
    processes and machines.
    """

    def __init__(
        self,
        dim: int = 256,
        *,
        word_weight: float = 1.0,
        gram_weight: float = 0.3,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.word_weight = word_weight
        self.gram_weight = gram_weight

    def _bucket(self, feature: str) -> int:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % self.dim

    def embed_one(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        for word in words(text):
            folded = word.casefold()
            if folded in _STOPWORDS:
                continue
            vector[self._bucket("w:" + folded)] += self.word_weight
            if len(folded) > 3:
                for gram in _char_ngrams(folded):
                    vector[self._bucket("g:" + gram)] += self.gram_weight

        norm = 0.0
        for i, value in enumerate(vector):
            if value:
                value = 1.0 + math.log(value)  # sublinear term-frequency
                vector[i] = value
                norm += value * value
        if norm:
            inv = 1.0 / math.sqrt(norm)
            vector = [value * inv for value in vector]
        return vector

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.embed_one(text) for text in texts]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity; falls back to 0.0 when either vector is empty."""
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 0.0
    return dot(a, b) / (na * nb)


__all__ = ["Embedder", "HashingEmbedder", "cosine", "dot"]
