"""Document loading for the graph-based RAG module.

A :class:`Document` is plain text with a stable id, an optional title and
free-form metadata. Loading is purely local: no network access and no
third-party dependencies.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

TEXT_SUFFIXES: Sequence[str] = (".txt", ".md", ".markdown", ".rst")


def _text_id(text: str) -> str:
    digest = hashlib.md5((text or "").encode("utf-8")).hexdigest()[:8]
    return f"doc-{digest}"


@dataclass
class Document:
    """A source document to be chunked and indexed."""

    id: str
    text: str
    title: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.text = self.text or ""
        if not self.title:
            stripped = self.text.strip()
            first_line = stripped.splitlines()[0] if stripped else ""
            self.title = first_line[:80] or self.id


def load_text(
    text: str,
    *,
    id: Optional[str] = None,
    title: str = "",
    metadata: Optional[Dict[str, str]] = None,
) -> Document:
    """Build a :class:`Document` from a string.

    When ``id`` is omitted a deterministic id derived from the text is used,
    so re-ingesting the same text yields the same id.
    """
    return Document(
        id=id or _text_id(text),
        text=text or "",
        title=title,
        metadata=dict(metadata or {}),
    )


def load_file(
    path: str,
    *,
    id: Optional[str] = None,
    title: Optional[str] = None,
    metadata: Optional[Dict[str, str]] = None,
) -> Document:
    """Read a UTF-8 text file into a :class:`Document`."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    meta = dict(metadata or {})
    meta.setdefault("path", str(file_path))
    return Document(
        id=id or file_path.stem,
        text=text,
        title=title if title is not None else file_path.stem,
        metadata=meta,
    )


def load_directory(
    path: str,
    *,
    suffixes: Sequence[str] = TEXT_SUFFIXES,
    recursive: bool = True,
) -> List[Document]:
    """Load every matching text file under ``path`` (sorted by name)."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    pattern = "**/*" if recursive else "*"
    normalized = {suffix.lower() for suffix in suffixes}
    documents: List[Document] = []
    for file_path in sorted(root.glob(pattern)):
        if file_path.is_file() and file_path.suffix.lower() in normalized:
            documents.append(load_file(str(file_path)))
    return documents


__all__ = [
    "Document",
    "TEXT_SUFFIXES",
    "load_text",
    "load_file",
    "load_directory",
]
