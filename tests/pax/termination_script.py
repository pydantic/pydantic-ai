"""`chat` in a process whose controlling terminal is its standard input, for `test_termination.py` to close."""

import asyncio
import fcntl
import sys
import termios
from collections.abc import AsyncIterator
from pathlib import Path

import anyio

from pydantic_ai import Agent, models
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_pax import chat
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, SessionEnd

models.ALLOW_MODEL_REQUESTS = False


async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'partial reply\n\n'
    await anyio.sleep_forever()


class Ends(Plugin):
    async def on_session_end(self, event: SessionEnd) -> None:
        Path('ended').write_text(event.reason, encoding='utf-8')


if __name__ == '__main__':
    # Only a controlling terminal sends `SIGHUP` as it closes.
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    folder = Path(sys.argv[1])
    asyncio.run(
        chat(
            Agent(FunctionModel(stream_function=reply)),
            deps=None,
            store=SettingsStore(folder / 'config.db'),
            builtin_plugins=[PluginSettings(id='ends', factory='tests.pax.termination_script:Ends')],
            agent_folder=folder,
        )
    )
