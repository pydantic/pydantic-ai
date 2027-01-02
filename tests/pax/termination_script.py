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
            Path('cleanup-stuck').touch()
            await anyio.sleep_forever()


class Ends(Plugin):
    async def on_session_end(self, event: SessionEnd) -> None:
        Path('ended').write_text(event.reason, encoding='utf-8')


def watch_for_a_failed_repaint(*, ignore_sighup: bool) -> None:
    """Record a repaint that fails once the terminal closes.

    Unless `ignore_sighup`, as `nohup` does, handle the `SIGHUP` of that terminal only after the failure.
    """
    if ignore_sighup:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    else:
        # Before any thread starts, so that every thread inherits the mask and none takes the signal.
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGHUP})
    tick = LivePrompt.tick

    def tick_then_hang_up(self: LivePrompt) -> float:
        try:
            return tick(self)
        except OSError:
            Path('repaint-failed').touch()
            if not ignore_sighup:
                # The write can fail before the kernel has sent the signal, so take it first, then deliver it.
                signal.sigwait({signal.SIGHUP})
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGHUP})
                signal.raise_signal(signal.SIGHUP)
            raise

    LivePrompt.tick = tick_then_hang_up


if __name__ == '__main__':
    # Only a controlling terminal sends `SIGHUP` as it closes.
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    folder = Path(sys.argv[1])
    stream_function = reply
    if sys.argv[2:]:
        watch_for_a_failed_repaint(ignore_sighup=sys.argv[2] == 'sighup-ignored')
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
