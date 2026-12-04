"""OSC 7501 Program Status reports, so the terminal can show whether Pax is working, waiting on the user, or done."""

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from rich.console import Console

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, WrapRunHandler, on_event
from pydantic_ai.messages import DeferredToolRequestsEvent, DeferredToolResultsEvent
from pydantic_ai_harness.ask_user import AskUserAnsweredEvent, AskUserRequestedEvent
from pydantic_ai_harness.permissions import permission_requests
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
    approvals: dict[str | None, set[str]] = field(default_factory=dict[str | None, set[str]])
    """The tool calls of each run, by run ID, that `Permissions` holds for the user to approve."""
    questions: dict[str | None, set[str]] = field(default_factory=dict[str | None, set[str]])
    """The open questions of each run, by run ID."""
    live: LiveRuntime | None = None
    signing_in: bool = False
    shown: bool = False
    """Whether the console reached the terminal at the last session change."""
    at_rest: str = _IDLE
    """What to report once no turn is open: `idle`, or how the last turn ended."""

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
        if any(self.approvals.values()):
            self.write(_PERMISSION)
        elif any(self.questions.values()):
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


@dataclass
class _RunWaits(AbstractCapability[None]):
    """Track each run's open `ask_user` questions and the approvals it waits for."""

    status: _Status

    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        try:
            return await handler()
        finally:
            # A cancelled run's open questions and approvals get no answer event.
            questions = self.status.questions.pop(ctx.run_id, None)
            if self.status.approvals.pop(ctx.run_id, None) or questions:
                self.status.report()

    @on_event(DeferredToolRequestsEvent)
    async def _held(self, ctx: RunContext[None], event: DeferredToolRequestsEvent) -> None:
        if held := permission_requests(event.requests):
            self.status.approvals.setdefault(ctx.run_id, set()).update(request.call.tool_call_id for request in held)
            self.status.report()

    @on_event(DeferredToolResultsEvent)
    async def _decided(self, ctx: RunContext[None], event: DeferredToolResultsEvent) -> None:
        if held := self.status.approvals.get(ctx.run_id):
            held.difference_update(event.results.approvals)
            self.status.report()

    @on_event(AskUserRequestedEvent)
    async def _asked(self, ctx: RunContext[None], event: AskUserRequestedEvent) -> None:
        self.status.questions.setdefault(ctx.run_id, set()).add(event.request.id)
        self.status.report()

    @on_event(AskUserAnsweredEvent)
    async def _answered(self, ctx: RunContext[None], event: AskUserAnsweredEvent) -> None:
        self.status.questions.get(ctx.run_id, set()).discard(event.request_id)
        self.status.report()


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
        return (_RunWaits(self._status),)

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
