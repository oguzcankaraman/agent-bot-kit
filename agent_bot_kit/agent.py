"""Agent skeleton: routes chat commands to tools."""
from typing import List, Optional

from agent_bot_kit.tools.base import Tool, ToolOutput, ToolRegistry

__all__ = ["Agent", "ToolOutput", "Optional", "List", "Tool"]


class Agent:
    """Minimal command-routing agent.

    Messages like ``/excel A,B|1,2`` are routed to the registered tool named
    ``excel``; the remaining text is passed to ``tool.run``. Non-command
    messages and unknown commands get the help text.
    """

    def __init__(self, tools: ToolRegistry, help_text: Optional[str] = None):
        self.tools = tools
        if help_text is None:
            lines = ["Commands:"]
            for name, description in tools.descriptions().items():
                lines.append(f"/{name} - {description}")
            help_text = "\n".join(lines)
        self.help_text = help_text

    def handle(self, text: str) -> ToolOutput:
        text = (text or "").strip()
        if not text or not text.startswith("/"):
            return ToolOutput(text=self.help_text)
        command, _, rest = text.partition(" ")
        name = command.lstrip("/").lower()
        tool = self.tools.get(name)
        if tool is None:
            return ToolOutput(text=f"Unknown command: /{name}\n{self.help_text}")
        try:
            return tool.run(rest.strip())
        except Exception as exc:
            return ToolOutput(text=f"Error running /{name}: {exc}")

    def execute(self, name: str, **kwargs) -> ToolOutput:
        """Call a tool programmatically by name."""
        tool = self.tools.get(name)
        if tool is None:
            raise KeyError(f"No tool named {name!r}; available: {', '.join(self.tools.names())}")
        return tool(**kwargs)
