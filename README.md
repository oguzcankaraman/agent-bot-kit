# agent-bot-kit

A minimal Python template for building tool-using Telegram bots.
Clone it, add your own tools, and you have a working bot that can produce
real files (Excel and PDF out of the box).

## Features

- **Agent skeleton** - a tiny command router: chat messages like `/excel ...`
  are dispatched to registered tools, with help text and error handling.
- **Tool interface** - implement one small class to add a capability.
- **Excel and PDF tools** - generate `.xlsx` (openpyxl) and `.pdf`
  (reportlab) files from plain text commands.
- **Easy Telegram connection** - the bot token is read from the environment
  or a `.env` file (never committed). A fake in-memory client lets you test
  the whole bot without Telegram.
- **Graph RAG slot** - `agent_bot_kit/rag` is reserved for a graph-based RAG
  module (planned).

## Quickstart

```bash
git clone https://github.com/oguzcankaraman/agent-bot-kit.git
cd agent-bot-kit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then paste your token from @BotFather
python examples/report_bot.py
```

In the chat with your bot:

```
/start            -> command help
/excel Name,Age|Alice,30|Bob,25
/pdf Quarterly Report|Revenue is up.|Costs are flat.
```

The bot replies with a confirmation message and sends the generated file
back as a document. Files are written to `outputs/`.

## Use as a library

```python
from agent_bot_kit import Agent, ToolRegistry, ExcelTool, PdfTool

agent = Agent(ToolRegistry([ExcelTool(output_dir="outputs"), PdfTool(output_dir="outputs")]))

result = agent.handle("/pdf Invoice|Item 1: 10 USD|Item 2: 5 USD")
print(result.text, result.artifacts)

# or programmatically
agent.execute("excel", rows=[["Name", "Age"], ["Alice", "30"]], path="outputs/people.xlsx")
```

## Writing your own tool

```python
from agent_bot_kit import Tool, ToolOutput

class DiceTool(Tool):
    name = "dice"
    description = "Roll a dice: /dice 6"

    def __call__(self, sides=6):
        import random
        return ToolOutput(text=f"Rolled {random.randint(1, sides)}")

    def run(self, raw_args):
        return self(sides=int(raw_args or 6))
```

Register it in the `ToolRegistry` (see `examples/report_bot.py`) and the bot
exposes it as a `/dice` command automatically.

## Telegram connection details

- `load_token()` reads `TELEGRAM_BOT_TOKEN` from the environment, then from
  `.env`. `require_token()` raises `MissingTokenError` with setup hints.
- `run_polling(agent)` starts long polling via `python-telegram-bot`.
- `BotApp` + `FakeTransport` run the full bot in memory, so tests verify real
  Excel/PDF output without touching the network.

## Tests

```bash
pytest
```

The test suite covers the tools, the agent router, and the example bot end to
end with a fake Telegram client.

## Project layout

```
agent_bot_kit/
  agent.py         Agent + ToolOutput
  telegram_bot.py  BotApp, FakeTransport, token loading, polling
  tools/           Tool base, ExcelTool, PdfTool
  rag/             reserved for graph-based RAG (planned)
examples/
  report_bot.py    example bot
tests/
```

## Roadmap

- Graph-based RAG module in `agent_bot_kit/rag`.

## License

MIT - see [LICENSE](LICENSE).
