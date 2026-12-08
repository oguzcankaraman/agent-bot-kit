"""Small, dependency-free text helpers shared by the RAG submodules."""
from __future__ import annotations

import re
from typing import List, Tuple

WORD_RE = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşü]+")
# A sentence ends at punctuation followed by whitespace/end. Dots inside a
# word (decimals like "4.6", abbreviations) are kept because only a dot
# followed by whitespace or end-of-text terminates a sentence.
SENTENCE_RE = re.compile(r"[^\n]+?(?:[.!?]+(?=\s|$)|$)")
PARAGRAPH_RE = re.compile(r"\n\s*\n")


def words(text: str) -> List[str]:
    """Return the raw word tokens of ``text`` (case preserved)."""
    return WORD_RE.findall(text or "")


def tokens(text: str) -> List[str]:
    """Return case-folded word tokens of ``text``."""
    return [word.casefold() for word in words(text)]


def token_set(text: str) -> set:
    return set(tokens(text))


def sentences(text: str) -> List[str]:
    """Split ``text`` into sentences, keeping paragraph boundaries."""
    result: List[str] = []
    for paragraph in PARAGRAPH_RE.split(text or ""):
        for match in SENTENCE_RE.finditer(paragraph):
            sentence = match.group(0).strip()
            if sentence:
                result.append(sentence)
    return result


def sentences_with_positions(text: str) -> List[Tuple[str, int, int]]:
    """Like :func:`sentences` but also returns ``(text, start, end)`` spans."""
    spans: List[Tuple[str, int, int]] = []
    cursor = 0
    for sentence in sentences(text):
        start = text.find(sentence, cursor)
        if start == -1:
            start = cursor
        end = start + len(sentence)
        spans.append((sentence, start, end))
        cursor = end
    return spans


__all__ = [
    "WORD_RE",
    "SENTENCE_RE",
    "PARAGRAPH_RE",
    "words",
    "tokens",
    "token_set",
    "sentences",
    "sentences_with_positions",
]
