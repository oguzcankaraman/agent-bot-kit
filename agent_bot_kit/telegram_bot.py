"""Telegram connection: send/receive abstraction, fake client, real polling."""
import os
from pathlib import Path
from typing import List, Optional, Protocol, Tuple

from agent_bot_kit.agent import Agent, ToolOutput


class MissingTokenError(RuntimeError):
    """Raised when TELEGRAM_BOT_TOKEN is neither in the environment nor in .env."""


class Transport(Protocol):
    """How the bot talks to Telegram (swap the implementation in tests)."""

    async def send_message(self, chat_id: int, text: str) -> None: ...

    async def send_document(self, chat_id: int, path: str, caption: str = "") -> None: ...


class FakeTransport:
    """In-memory transport: records messages and documents instead of sending."""

    def __init__(self):
        self.messages: List[Tuple[int, str]] = []
        self.documents: List[Tuple[int, Path, str]] = []

    async def send_message(self, chat_id: int, text: str) -> None:
        self.messages.append((chat_id, text))

    async def send_document(self, chat_id: int, path: str, caption: str = "") -> None:
        self.documents.append((chat_id, Path(path), caption))


class BotApp:
    """Wires an Agent to a Transport; testable without Telegram."""

    def __init__(self, agent: Agent, transport: Transport):
        self.agent = agent
        self.transport = transport

    async def handle_update(self, chat_id: int, text: str) -> ToolOutput:
        out = self.agent.handle(text)
        if out.text:
            await self.transport.send_message(chat_id, out.text)
        for artifact in out.artifacts:
            await self.transport.send_document(chat_id, artifact)
        return out


def load_token(env_file: str = ".env") -> Optional[str]:
    """Read TELEGRAM_BOT_TOKEN from the environment, then from a .env file."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if token:
        return token
    env_path = Path(env_file)
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("TELEGRAM_BOT_TOKEN="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value
    return None


def require_token(env_file: str = ".env") -> str:
    token = load_token(env_file)
    if not token:
        raise MissingTokenError(
            "No TELEGRAM_BOT_TOKEN found. Copy .env.example to .env and paste "
            "a bot token from @BotFather, or export TELEGRAM_BOT_TOKEN."
        )
    return token


def run_polling(agent: Agent, token: Optional[str] = None, env_file: str = ".env") -> None:
    """Run the agent as a long-polling Telegram bot (needs python-telegram-bot)."""
    from telegram.ext import Application, MessageHandler, filters

    class PollingTransport:
        async def send_message(self, chat_id: int, text: str) -> None:
            await app.bot.send_message(chat_id=chat_id, text=text)

        async def send_document(self, chat_id: int, path: str, caption: str = "") -> None:
            with open(path, "rb") as fh:
                await app.bot.send_document(chat_id=chat_id, document=fh, caption=caption or None)

    token = token or require_token(env_file)
    app = Application.builder().token(token).build()
    bot_app = BotApp(agent, PollingTransport())

    async def _on_message(update, context):
        if update.message is not None:
            await bot_app.handle_update(update.message.chat_id, update.message.text or "")

    app.add_handler(MessageHandler(filters.TEXT, _on_message))
    app.run_polling()


__all__ = [
    "Transport",
    "FakeTransport",
    "BotApp",
    "MissingTokenError",
    "load_token",
    "require_token",
    "run_polling",
]
