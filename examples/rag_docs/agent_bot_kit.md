# agent-bot-kit overview

agent-bot-kit is a small Python template for building tool-using Telegram bots.
The Agent class routes chat commands to registered tools.
Each tool subclasses Tool and implements a name, a description, and a run method.

The ExcelTool builds an xlsx file from comma-separated text.
The PdfTool builds a PDF from a title and lines of text.
The Telegram bot sends generated files back to the user as documents.

The RagTool answers questions from indexed documents and includes sources.
The graph RAG module chunks documents, builds an entity graph, and combines graph and vector search.
