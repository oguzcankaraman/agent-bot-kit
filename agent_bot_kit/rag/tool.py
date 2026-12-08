"""A :class:`Tool` adapter so a bot/agent can query a :class:`GraphRAG` index."""
from __future__ import annotations

from agent_bot_kit.rag.rag import GraphRAG
from agent_bot_kit.tools.base import Tool, ToolOutput


class RagTool(Tool):
    """Answer a question from indexed documents with sources: ``/ask ...``."""

    name = "ask"
    description = "Answer a question from the indexed documents with sources: /ask your question"

    def __init__(self, rag: GraphRAG, top_k: int = 5) -> None:
        self.rag = rag
        self.top_k = top_k

    def __call__(self, question=None, k=None) -> ToolOutput:
        if not question:
            raise ValueError("ask tool needs a question")
        answer = self.rag.query(question, k=k or self.top_k)
        return ToolOutput(text=answer.render())

    def run(self, raw_args: str) -> ToolOutput:
        if not (raw_args or "").strip():
            return ToolOutput(text=f"Usage: /{self.name} your question")
        return self(question=raw_args.strip())


__all__ = ["RagTool"]
