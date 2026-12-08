import asyncio
import pathlib

import pytest

from agent_bot_kit.agent import Agent
from agent_bot_kit.telegram_bot import (
    BotApp,
    FakeTransport,
    MissingTokenError,
    load_token,
    require_token,
    run_polling,
)
from agent_bot_kit.tools import ExcelTool, PdfTool, ToolRegistry
from agent_bot_kit.tools.excel import read_excel_rows


def make_bot(tmp_path, transport=None):
    agent = Agent(ToolRegistry([ExcelTool(output_dir=str(tmp_path / "out")), PdfTool(output_dir=str(tmp_path / "out"))]))
    transport = transport or FakeTransport()
    return BotApp(agent, transport), transport


def test_example_bot_sends_excel_document(tmp_path):
    bot, transport = make_bot(tmp_path)
    out = asyncio.run(bot.handle_update(1, "/excel Name,Qty|Widget,3"))
    assert transport.messages == [(1, out.text)]
    assert len(transport.documents) == 1
    chat_id, path, caption = transport.documents[0]
    assert chat_id == 1
    assert path.suffix == ".xlsx"
    assert read_excel_rows(str(path)) == [["Name", "Qty"], ["Widget", "3"]]


def test_example_bot_sends_pdf_document(tmp_path):
    bot, transport = make_bot(tmp_path)
    asyncio.run(bot.handle_update(2, "/pdf Weekly Report|Revenue is up."))
    assert len(transport.documents) == 1
    chat_id, path, caption = transport.documents[0]
    assert chat_id == 2
    assert path.suffix == ".pdf"
    assert pathlib.Path(path).read_bytes().startswith(b"%PDF-")


def test_example_bot_help_and_unknown(tmp_path):
    bot, transport = make_bot(tmp_path)
    asyncio.run(bot.handle_update(3, "/start"))
    asyncio.run(bot.handle_update(4, "/nope"))
    texts = [text for _, text in transport.messages]
    assert "/excel -" in texts[0] and "/pdf -" in texts[0]
    assert texts[1].startswith("Unknown command: /nope")
    assert transport.documents == []


def test_load_token_prefers_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", " env-token ")
    assert load_token(str(tmp_path / "missing.env")) == "env-token"


def test_load_token_reads_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=1\nTELEGRAM_BOT_TOKEN=\"file-token\"\n")
    assert load_token(str(env_file)) == "file-token"


def test_require_token_raises_helpful_error(monkeypatch, tmp_path):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(MissingTokenError) as excinfo:
        require_token(str(tmp_path / ".env"))
    assert "TELEGRAM_BOT_TOKEN" in str(excinfo.value)
    assert "@BotFather" in str(excinfo.value)


def test_run_polling_missing_token_fails_fast(monkeypatch, tmp_path):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    agent = Agent(ToolRegistry([]))
    with pytest.raises(MissingTokenError):
        run_polling(agent, env_file=str(tmp_path / ".env"))
