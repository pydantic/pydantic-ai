"""Best-effort desktop and terminal (OSC 9) notifications without conversation content."""

import os
import subprocess
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import anyio

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, on_event
from pydantic_ai.messages import DeferredToolRequestsEvent
from pydantic_ai_harness.ask_user import AskUserRequestedEvent
from pydantic_ai_harness.permissions import permission_requests
from pydantic_ai_pax.plugins import NoSettings, Plugin, PluginHost, TurnEnd
from pydantic_ai_pax.ui.terminal_osc import osc_notification, terminal_writable, write_terminal_osc


async def notify(message: str) -> bool:
    """Submit a local desktop notification; return whether the OS notifier succeeded."""
    if sys.platform == 'darwin':
        command = [
            '/usr/bin/osascript',
            '-e',
            'on run argv\n display notification (item 1 of argv) with title "Pax"\nend run',
            message,
        ]
    elif sys.platform.startswith('linux'):
        command = ['/usr/bin/notify-send', '--app-name=Pax', '--', 'Pax', message]
    else:
        return False
    try:
        with anyio.fail_after(2):
            result = await anyio.run_process(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    except (OSError, TimeoutError):
        return False
    return result.returncode == 0


@dataclass
class _WaitNotice(AbstractCapability[None]):
    """Notify before a question or approval picker waits for the user."""

    send: Callable[[str], Awaitable[None]]

    @on_event(AskUserRequestedEvent)
    async def _asked(self, ctx: RunContext[None], event: AskUserRequestedEvent) -> None:
        await self.send('Your input is needed.')

    @on_event(DeferredToolRequestsEvent)
    async def _held(self, ctx: RunContext[None], event: DeferredToolRequestsEvent) -> None:
        if permission_requests(event.requests):
            await self.send('Approval needed.')


class NotificationsPlugin(Plugin):
    """Notify on completed and failed turns, and before a question or approval picker waits."""

    shapes_context = False

    def __init__(self, host: PluginHost[None], settings: NoSettings) -> None:
        super().__init__(host, settings)
        # A remote process cannot address the local desktop notification service and falls back to OSC 9.
        self.local = host.console.is_terminal and not (os.environ.get('SSH_CONNECTION') or os.environ.get('SSH_TTY'))

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (_WaitNotice(self._send),) if self.local or terminal_writable(self.host.console) else ()

    async def _send(self, message: str) -> None:
        if self.local and await notify(message):
            return
        write_terminal_osc(self.host.console, osc_notification(message))

    async def on_turn_end(self, event: TurnEnd) -> None:
        if event.outcome == 'completed':
            await self._send('Task finished.')
        elif event.outcome == 'failed':
            await self._send('Task failed. Check the terminal for details.')
