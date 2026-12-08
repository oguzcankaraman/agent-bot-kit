"""agent-bot-kit: a minimal template for tool-using Telegram bots."""
from agent_bot_kit.agent import Agent, ToolOutput
from agent_bot_kit.rag import GraphRAG, RagTool
from agent_bot_kit.tools import ExcelTool, PdfTool, Tool, ToolRegistry
from agent_bot_kit.telegram_bot import BotApp, FakeTransport, MissingTokenError, load_token

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "ToolOutput",
    "Tool",
    "ToolRegistry",
    "ExcelTool",
    "PdfTool",
    "GraphRAG",
    "RagTool",
    "BotApp",
    "FakeTransport",
    "MissingTokenError",
    "load_token",
    "__version__",
]
