"""Best-effort desktop notifications and OSC 7501 terminal status reports, without conversation content."""

import base64
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import anyio

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, on_event
from pydantic_ai_harness.ask_user import AskUserAnsweredEvent, AskUserRequestedEvent
from pydantic_ai_pax.plugins import NoSettings, Plugin, PluginHost, SessionEnd, SessionStart, TurnEnd, TurnStart

ProgramState = Literal['idle', 'working', 'blocked', 'done', 'error', 'clear']

QUESTION = 'Your input is needed.'
FINISHED = 'Task finished.'
FAILED = 'Task failed. Check the terminal for details.'


def status_report(state: ProgramState, *, kind: Literal['question'] | None = None, message: str | None = None) -> str:
    """An OSC 7501 Program Status report for the terminal's root record, as `app=pax`."""
    pairs = [f'state={state}', 'app=pax']
    if kind is not None:
        pairs.append(f'kind={kind}')
    if message is not None:
        pairs.append(f'msg={base64.b64encode(message.encode()).decode()}')
    return f'\x1b]7501;{":".join(pairs)}\x1b\\'


async def notify(message: str) -> None:
    """Submit a local desktop notification; unavailable services are nonfatal."""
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
        return
    try:
        with anyio.fail_after(2):
            await anyio.run_process(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    except (OSError, TimeoutError):
        pass


@dataclass
class _QuestionNotice(AbstractCapability[None]):
    """Report blocked and notify before the question picker waits, and report working once it is answered."""

    plugin: 'NotificationsPlugin'

    @on_event(AskUserRequestedEvent)
    async def _asked(self, ctx: RunContext[None], event: AskUserRequestedEvent) -> None:
        self.plugin.report('blocked', kind='question', message=QUESTION)
        if self.plugin.local:
            await notify(QUESTION)

    @on_event(AskUserAnsweredEvent)
    async def _answered(self, ctx: RunContext[None], event: AskUserAnsweredEvent) -> None:
        self.plugin.report('working')


class NotificationsPlugin(Plugin):
    """Notify on completed and failed turns and before the question picker waits; report each state to the terminal.

    Reports are OSC 7501 sequences, which terminals that do not implement them ignore, so they are sent
    without asking first, also over SSH.
    """

    def __init__(self, host: PluginHost[None], settings: NoSettings) -> None:
        super().__init__(host, settings)
        # A remote process cannot address the local desktop notification service.
        self.local = host.console.is_terminal and not (os.environ.get('SSH_CONNECTION') or os.environ.get('SSH_TTY'))

    def report(
        self, state: ProgramState, *, kind: Literal['question'] | None = None, message: str | None = None
    ) -> None:
        """Write an OSC 7501 report to the terminal the session shows on, if any."""
        console = self.host.console
        if console.is_terminal:
            console.file.write(status_report(state, kind=kind, message=message))
            console.file.flush()

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (_QuestionNotice(self),) if self.host.console.is_terminal else ()

    async def on_session_start(self, event: SessionStart) -> None:
        self.report('idle')

    async def on_turn_start(self, event: TurnStart) -> None:
        self.report('working')

    async def on_turn_end(self, event: TurnEnd) -> None:
        if event.outcome == 'completed':
            self.report('done', message=FINISHED)
            if self.local:
                await notify(FINISHED)
        elif event.outcome == 'failed':
            self.report('error', message=FAILED)
            if self.local:
                await notify(FAILED)
        else:
            self.report('idle')

    async def on_session_end(self, event: SessionEnd) -> None:
        self.report('clear')
