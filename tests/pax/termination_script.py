"""`chat` in a process whose controlling terminal is its standard input, for `test_termination.py` to close."""

import asyncio
import fcntl
import signal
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
from pydantic_ai_pax.ui.prompt import interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt

models.ALLOW_MODEL_REQUESTS = False


async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'partial reply\n\n'
    await anyio.sleep_forever()


async def reply_with_a_cleanup_that_never_finishes(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    """As `reply`, then a cleanup that ignores an `anyio` cancellation, though not a `Task.cancel`."""
    try:
        yield 'partial reply\n\n'
        await anyio.sleep_forever()
    finally:
        with anyio.CancelScope(shield=True):
            await anyio.sleep_forever()


class Ends(Plugin):
    async def on_session_end(self, event: SessionEnd) -> None:
        Path('ended').write_text(event.reason, encoding='utf-8')


def ignore_sighup_and_record_a_failed_repaint() -> None:
    """Ignore `SIGHUP`, as `nohup` does, and leave a file once a repaint fails."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    tick = LivePrompt.tick

    def recorded_tick(self: LivePrompt) -> float:
        try:
            return tick(self)
        except OSError:
            Path('repaint-failed').touch()
            raise

    LivePrompt.tick = recorded_tick


if __name__ == '__main__':
    # Only a controlling terminal sends `SIGHUP` as it closes.
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    folder = Path(sys.argv[1])
    stream_function = reply
    if sys.argv[2:]:
        ignore_sighup_and_record_a_failed_repaint()
    if sys.argv[2:] == ['sighup-ignored', 'stuck-cleanup']:
        stream_function = reply_with_a_cleanup_that_never_finishes
        interrupts.SHUTDOWN_LIMIT = 0.1
    asyncio.run(
        chat(
            Agent(FunctionModel(stream_function=stream_function)),
            deps=None,
            store=SettingsStore(folder / 'config.db'),
            builtin_plugins=[PluginSettings(id='ends', factory='tests.pax.termination_script:Ends')],
            agent_folder=folder,
        )
    )
