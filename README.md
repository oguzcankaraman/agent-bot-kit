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
- **Graph-based RAG** - `agent_bot_kit/rag` ingests documents, chunks them,
  builds an entity/relation graph and a vector index, then answers questions
  with a hybrid (graph + vector) search and numbered source citations. The
  default embedder and answerer are local and free; both are pluggable.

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

## Graph-based RAG

`agent_bot_kit.rag` is a small, dependency-free retrieval-augmented generation
engine. Run the demo over the bundled sample documents:

```bash
python examples/rag_demo.py
```

Use it as a library:

```python
from agent_bot_kit.rag import GraphRAG, RagTool
from agent_bot_kit.agent import Agent
from agent_bot_kit.tools import ToolRegistry

rag = GraphRAG()
rag.ingest_directory("examples/rag_docs")       # .txt / .md / .rst files

answer = rag.query("Which planet is closest to the Sun?")
print(answer.render())                           # answer text + numbered sources
print(answer.citations[0].doc_id)                # 'solar_system'

# Expose the index to a bot/agent as the /ask command
agent = Agent(ToolRegistry([RagTool(rag)]))
print(agent.handle("/ask What is the Great Red Spot?").text)
```

How it works:

1. **Ingestion** - `load_text`, `load_file`, `load_directory` read local text
   and assign stable ids (files use their stem).
2. **Chunking** - `chunk_text` splits sentences into chunks under a character
   budget, re-using trailing sentences as overlap.
3. **Embedding** - `HashingEmbedder` (default) hashes word and character
   n-gram features into a fixed-size vector. It is deterministic, offline and
   free. Pass any object matching the `Embedder` protocol to use a different
   model (e.g. sentence-transformers or a hosted API).
4. **Entity/relation graph** - `EntityRelationGraph` extracts capitalized
   phrases and significant words as entities and connects entities that
   co-occur in a chunk, keeping the supporting chunk ids on every edge.
5. **Hybrid retrieval** - `GraphRAG.query` combines cosine similarity over
   chunk vectors with a graph score from entity matching and one-hop
   expansion, so a query naming an entity also reaches chunks that mention its
   neighbours.
6. **Answer + citations** - the default `ExtractiveAnswerer` quotes the
   best-matching sentences and tags each with its citation number; the
   `Answer` carries a `Citation` per source with `doc_id` and `chunk_index`.
   Swap in an LLM via `CallableAnswerer(lambda question, contexts: ...)`
   (use `build_prompt` to keep the citation ids).

### Measuring retrieval quality

`agent_bot_kit.rag.evaluate` runs a small query set and reports recall@k and
MRR, which makes it easy to see the effect of changing documents, chunking or
retrieval weights:

```python
from agent_bot_kit.rag import EvalQuery, evaluate

report = evaluate(rag, [
    EvalQuery("Which planet is closest to the Sun?", "solar_system"),
    EvalQuery("How do you define a function in Python?", "python_basics"),
], k=5)
print(report["recall_at_k"], report["mrr"])
```

Tune the hybrid balance with `GraphRAG(vector_weight=..., graph_weight=...)`
and the chunk size with `chunk_max_chars` / `chunk_overlap_chars`.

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
  rag/             graph-based RAG: documents, chunking, embeddings,
                   entity graph, hybrid retriever, answerers, eval, RagTool
examples/
  report_bot.py    example bot
  rag_demo.py      end-to-end RAG demo + evaluation
  rag_docs/        sample documents for the demo
tests/
```

## License

MIT - see [LICENSE](LICENSE).
