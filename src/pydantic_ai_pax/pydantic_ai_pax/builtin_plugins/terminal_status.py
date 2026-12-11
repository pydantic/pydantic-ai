"""OSC 7501 Program Status reports, so the terminal can show whether Pax is working, waiting on the user, or done."""

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from rich.console import Console

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_pax.builtin_plugins.run_waits import RunWaits, RunWaitsCapability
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
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime, handled_session
from pydantic_ai_pax.plugins.sign_in import SIGNING_IN

_ProgramState = Literal['idle', 'working', 'blocked', 'done', 'error', 'clear']


def _status_report(
    state: _ProgramState,
    *,
    kind: Literal['permission', 'question', 'auth'] | None = None,
    message: str | None = None,
) -> str:
    """An OSC 7501 report for the terminal's root record, as `app=pax`."""
    pairs = [f'state={state}', 'app=pax']
    if kind is not None:
        pairs.append(f'kind={kind}')
    if message is not None:
        pairs.append(f'msg={base64.b64encode(message.encode()).decode()}')
    return f'\x1b]7501;{":".join(pairs)}\x1b\\'


_PERMISSION = _status_report('blocked', kind='permission', message='Approval needed.')
_QUESTION = _status_report('blocked', kind='question', message='Your input is needed.')
_AUTH = _status_report('blocked', kind='auth', message='Finish signing in in the browser.')
_WORKING = _status_report('working')
_IDLE = _status_report('idle')
_AT_REST: dict[TurnOutcome, str] = {
    'completed': _status_report('done', message='Task finished.'),
    'failed': _status_report('error', message='Task failed.'),
    # A program the user interrupts reports `idle`.
    'cancelled': _IDLE,
}


@dataclass
class _Status:
    """The session's open turns and user waits, and the report they add up to."""

    console: Console
    turns: int = 0
    waits: RunWaits = field(init=False)
    live: LiveRuntime | None = None
    signing_in: bool = False
    shown: bool = False
    """Whether the console reached the terminal at the last session change."""
    at_rest: str = _IDLE
    """What to report once no turn is open: `idle`, or how the last turn ended."""

    def __post_init__(self) -> None:
        self.waits = RunWaits(on_change=self.report)

    def session_changed(self) -> None:
        """Report when a sign-in wait opens or closes, or the terminal starts showing the session.

        The session's other changes are reported where they happen.
        """
        signing_in = self.live is not None and self.live.waiting_for == SIGNING_IN
        shown = self.writable()
        if (signing_in, shown) != (self.signing_in, self.shown):
            self.signing_in, self.shown = signing_in, shown
            self.report()

    def report(self) -> None:
        if self.waits.has_approvals:
            self.write(_PERMISSION)
        elif self.waits.has_questions:
            self.write(_QUESTION)
        elif self.signing_in:
            self.write(_AUTH)
        elif self.turns:
            self.write(_WORKING)
        else:
            self.write(self.at_rest)

    def writable(self) -> bool:
        """Whether reports reach a terminal that reads them.

        Not redirected output, nor a terminal that would print an escape sequence as text. A session the terminal
        does not show prints to a file that is not a terminal. The file decides, not `Console.is_terminal`, which
        `FORCE_COLOR` turns on whatever the file is.
        """
        console = self.console
        return console.file.isatty() and not console.is_dumb_terminal and not console.legacy_windows

    def write(self, report: str) -> None:
        if self.writable():
            self.console.file.write(report)
            self.console.file.flush()


class TerminalStatusPlugin(Plugin):
    """Report the session's state to the terminal as OSC 7501, which terminals that do not implement it ignore.

    Turns can overlap, as a `/fork` runs beside the foreground, so the state is derived from every open
    turn and question rather than from the latest event.
    """

    def __init__(self, host: PluginHost[None], settings: NoSettings) -> None:
        super().__init__(host, settings)
        self._status = _Status(console=host.console)
        self._unlisten: Callable[[], None] = lambda: None

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (RunWaitsCapability(self._status.waits),)

    async def on_session_start(self, event: SessionStart) -> None:
        # The session being handled is this one, whose sign-ins open user waits.
        self._status.live = handled_session()
        if self._status.live is not None:
            self._unlisten = self._status.live.listen(self._status.session_changed)
            # `/plugins enable` can load it during a turn or a `/fork`, whose start it did not see.
            live = self._status.live
            self._status.turns = int(live.running) + sum(fork.status == 'running' for fork in live.forks)
        self._status.shown = self._status.writable()
        self._status.report()

    async def on_turn_start(self, event: TurnStart) -> None:
        self._status.turns += 1
        self._status.report()

    async def on_turn_end(self, event: TurnEnd) -> None:
        status = self._status
        status.turns = max(status.turns - 1, 0)
        if not status.turns:
            status.at_rest = _AT_REST[event.outcome]
        status.report()

    async def on_session_end(self, event: SessionEnd) -> None:
        self._unlisten()
        self._status.write(_status_report('clear'))
