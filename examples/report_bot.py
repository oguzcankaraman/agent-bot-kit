#!/usr/bin/env python3
"""Example Telegram bot: /excel builds an .xlsx, /pdf builds a PDF."""
import sys

from agent_bot_kit.agent import Agent
from agent_bot_kit.telegram_bot import run_polling
from agent_bot_kit.tools import ExcelTool, PdfTool, ToolRegistry


def main() -> int:
    agent = Agent(ToolRegistry([ExcelTool(output_dir="outputs"), PdfTool(output_dir="outputs")]))
    try:
        run_polling(agent)
    except Exception as exc:
        print(f"Could not start bot: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
