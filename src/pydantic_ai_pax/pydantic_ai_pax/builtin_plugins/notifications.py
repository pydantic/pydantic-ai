"""Best-effort desktop notifications and OSC 7501 terminal status reports, without conversation content."""

import base64
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import anyio

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, WrapRunHandler, on_event
from pydantic_ai_harness.ask_user import AskUserAnsweredEvent, AskUserRequestedEvent
from pydantic_ai_pax.plugins import (
    NoSettings,
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnEnd,
    TurnOutcome,
    TurnStart,
)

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


_AT_REST: dict[TurnOutcome, str] = {
    'completed': status_report('done', message=FINISHED),
    'failed': status_report('error', message=FAILED),
    # A program the user interrupts reports `idle`.
    'cancelled': status_report('idle'),
}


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
    """Track open questions for the status report, and notify before the question picker waits."""

    plugin: 'NotificationsPlugin'

    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        try:
            return await handler()
        finally:
            # A cancelled run's open questions get no answered event.
            if self.plugin.questions.pop(ctx.run_id, None):
                self.plugin.report()

    @on_event(AskUserRequestedEvent)
    async def _asked(self, ctx: RunContext[None], event: AskUserRequestedEvent) -> None:
        self.plugin.questions.setdefault(ctx.run_id, set()).add(event.request.id)
        self.plugin.report()
        if self.plugin.local:
            await notify(QUESTION)

    @on_event(AskUserAnsweredEvent)
    async def _answered(self, ctx: RunContext[None], event: AskUserAnsweredEvent) -> None:
        self.plugin.questions.get(ctx.run_id, set()).discard(event.request_id)
        self.plugin.report()


class NotificationsPlugin(Plugin):
    """Notify on completed and failed turns and before the question picker waits; report each state to the terminal.

    Reports are OSC 7501 sequences, which terminals that do not implement them ignore, so they are sent
    without asking first, also over SSH. Turns can overlap, as a `/fork` runs beside the foreground, so
    the reported state is derived from every open turn and question rather than from the latest event.
    """

    def __init__(self, host: PluginHost[None], settings: NoSettings) -> None:
        super().__init__(host, settings)
        # A remote process cannot address the local desktop notification service.
        self.local = host.console.is_terminal and not (os.environ.get('SSH_CONNECTION') or os.environ.get('SSH_TTY'))
        self.turns = 0
        self.questions: dict[str | None, set[str]] = {}
        """The open questions of each run, by run ID."""
        self.at_rest = status_report('idle')
        """What to report once no turn is open: `idle`, or how the last turn ended."""
        self.written: str | None = None
        """The last report written; repeating it would only make the live prompt repaint."""

    def report(self) -> None:
        """Report the session's current state."""
        if any(self.questions.values()):
            self._write(status_report('blocked', kind='question', message=QUESTION))
        elif self.turns:
            self._write(status_report('working'))
        else:
            self._write(self.at_rest)

    def _write(self, report: str) -> None:
        # Redirected output gets no escape sequences; a session the terminal does not show prints nowhere.
        console = self.host.console
        if not console.is_terminal:
            # Other sessions may write to the pane meanwhile, so the next report is written whatever it is.
            self.written = None
        elif report != self.written:
            console.file.write(report)
            console.file.flush()
            self.written = report

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (_QuestionNotice(self),)

    async def on_session_start(self, event: SessionStart) -> None:
        self.report()

    async def on_turn_start(self, event: TurnStart) -> None:
        self.turns += 1
        self.report()

    async def on_turn_end(self, event: TurnEnd) -> None:
        self.turns = max(self.turns - 1, 0)
        if not self.turns:
            self.at_rest = _AT_REST[event.outcome]
        self.report()
        if self.local and event.outcome != 'cancelled':
            await notify(FINISHED if event.outcome == 'completed' else FAILED)

    async def on_session_end(self, event: SessionEnd) -> None:
        self._write(status_report('clear'))
