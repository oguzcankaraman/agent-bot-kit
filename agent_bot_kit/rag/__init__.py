"""Graph-based semantic RAG for agent-bot-kit.

The module is dependency-free and offline by default:

* :func:`load_text` / :func:`load_file` / :func:`load_directory` - document ingestion
* :func:`chunk_text` - sentence-aware chunking with overlap
* :class:`HashingEmbedder` - default local, free embedder (pluggable)
* :class:`EntityRelationGraph` - entity/relation graph over chunks
* :class:`GraphRAG` - hybrid graph + vector retrieval with citations
* :class:`ExtractiveAnswerer` / :class:`CallableAnswerer` - answer generation
* :func:`evaluate` / :class:`EvalQuery` - small retrieval measurement set
* :class:`RagTool` - expose the index as an agent tool (``/ask``)

See ``examples/rag_demo.py`` for an end-to-end example.
"""
from agent_bot_kit.rag.chunking import Chunk, chunk_text
from agent_bot_kit.rag.documents import (
    Document,
    TEXT_SUFFIXES,
    load_directory,
    load_file,
    load_text,
)
from agent_bot_kit.rag.embeddings import Embedder, HashingEmbedder, cosine, dot
from agent_bot_kit.rag.eval import EvalQuery, evaluate
from agent_bot_kit.rag.graph import Entity, EntityRelationGraph, Relation
from agent_bot_kit.rag.llm import (
    Answerer,
    CallableAnswerer,
    Context,
    ExtractiveAnswerer,
    build_prompt,
)
from agent_bot_kit.rag.rag import Answer, Citation, GraphRAG
from agent_bot_kit.rag.tool import RagTool

__all__ = [
    "Chunk",
    "chunk_text",
    "Document",
    "TEXT_SUFFIXES",
    "load_text",
    "load_file",
    "load_directory",
    "Embedder",
    "HashingEmbedder",
    "cosine",
    "dot",
    "EvalQuery",
    "evaluate",
    "Entity",
    "Relation",
    "EntityRelationGraph",
    "Answerer",
    "CallableAnswerer",
    "Context",
    "ExtractiveAnswerer",
    "build_prompt",
    "Answer",
    "Citation",
    "GraphRAG",
    "RagTool",
]
