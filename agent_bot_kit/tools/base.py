"""Tool interface, output type and registry."""
from typing import Callable, Dict, List, Optional


class ToolOutput:
    """Result of a tool or agent run."""

    def __init__(self, text: str = "", artifacts: Optional[List[str]] = None):
        self.text = text
        self.artifacts: List[str] = list(artifacts or [])

    def __repr__(self) -> str:
        return f"ToolOutput(text={self.text!r}, artifacts={self.artifacts!r})"


class Tool:
    """A callable capability an agent can use.

    Subclasses set ``name`` and ``description`` and implement ``__call__``
    (programmatic use) and ``run`` (text-command use, e.g. from a chat).
    """

    name: str = "tool"
    description: str = ""

    def __call__(self, **kwargs) -> ToolOutput:
        raise NotImplementedError

    def run(self, raw_args: str) -> ToolOutput:
        raise NotImplementedError


class ToolRegistry:
    """Named lookup of tools."""

    def __init__(self, tools: Optional[List[Tool]] = None):
        self._tools: Dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name.lower()] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name.lower())

    def names(self) -> List[str]:
        return sorted(self._tools)

    def descriptions(self) -> Dict[str, str]:
        return {name: tool.description for name, tool in sorted(self._tools.items())}


__all__ = ["ToolOutput", "Tool", "ToolRegistry", "Callable"]
