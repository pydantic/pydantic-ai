"""Terminal status via OSC 7501 Program Status, OSC 0 tab titles, and OSC 9;4 tab progress."""

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, WrapRunHandler, on_event
from pydantic_ai.messages import DeferredToolRequestsEvent, DeferredToolResultsEvent
from pydantic_ai_harness.ask_user import AskUserAnsweredEvent, AskUserRequestedEvent
from pydantic_ai_harness.permissions import permission_requests
from pydantic_ai_harness.planning import (
    PlanCreatedEvent,
    PlanDeletedEvent,
    PlanItem,
    Planning,
    PlanUpdatedEvent,
    TaskStatus,
)
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    FieldRow,
    ModelFieldSource,
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    SettingsMenu,
    TurnEnd,
    TurnOutcome,
    TurnStart,
)
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime, handled_session
from pydantic_ai_pax.plugins.sign_in import SIGNING_IN
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import TranscriptOutput
from pydantic_ai_pax.ui.terminal_osc import (
    RESTORE_TITLE,
    SAVE_TITLE,
    ProgressState,
    osc_progress,
    osc_title,
    sanitize_osc_text,
    supports_osc_progress,
    terminal_writable,
    write_terminal_osc,
)

OSC_SETTINGS_FEATURE = 'terminal-status-osc'
"""Tags `terminal_status` settings so older builds using `NoSettings` drop them and keep defaults."""

ProgressMode = Literal['auto', 'on', 'off']
_ProgramState = Literal['idle', 'working', 'blocked', 'done', 'error', 'clear']


class TerminalStatusSettings(BaseModel):
    """Settings for the built-in `terminal_status` plugin."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    status: bool = Field(
        default=True,
        description='Send OSC 7501 Program Status reports for terminals such as cmux.',
    )
    title: bool = Field(
        default=True,
        description='Update the terminal tab title with OSC 0 from the conversation title or active plan step.',
    )
    progress: ProgressMode = Field(
        default='auto',
        description='Send OSC 9;4 tab progress: auto (known terminals only), on (always), or off.',
    )


_SETTINGS_ROWS: tuple[FieldRow, ...] = (
    FieldRow(
        key='status',
        label='OSC 7501 status',
        description='Send OSC 7501 Program Status reports for terminals such as cmux.',
        default='true',
        choices=('true', 'false'),
    ),
    FieldRow(
        key='title',
        label='Tab title',
        description='Update the terminal tab title with OSC 0 from the conversation title or active plan step.',
        default='true',
        choices=('true', 'false'),
    ),
    FieldRow(
        key='progress',
        label='Tab progress',
        description='Send OSC 9;4 tab progress: auto (known terminals only), on (always), or off.',
        default='auto',
        choices=('auto', 'on', 'off'),
    ),
)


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


def _plan_progress_percent(items: Sequence[PlanItem]) -> int | None:
    """Percentage of non-cancelled plan items completed, or `None` until at least one step finishes."""
    active = [item for item in items if item.status is not TaskStatus.cancelled]
    if not active:
        return None
    completed = sum(item.status is TaskStatus.completed for item in active)
    if not completed:
        return None
    return max(1, min(100, round(100 * completed / len(active))))


@dataclass
class _TitleState:
    """OSC 0 title-stack ownership for one underlying terminal output stream, shared across live sessions."""

    saved: bool = False
    last: str | None = None


_TERMINAL_TITLES: WeakKeyDictionary[object, _TitleState] = WeakKeyDictionary()


def _title_state(console: Console) -> _TitleState:
    """Return the shared title state for `console`'s underlying terminal stream."""
    stream: object = console.file
    while isinstance(stream, PromptSurface | TranscriptOutput):
        stream = stream.output
    state = _TERMINAL_TITLES.get(stream)
    if state is None:
        state = _TitleState()
        _TERMINAL_TITLES[stream] = state
    return state


@dataclass
class _Status:
    """The session's open turns, user waits, plan state, and title, and the OSC reports they add up to."""

    console: Console
    settings: TerminalStatusSettings
    conversation_id: str
    conversation_title: str | None = None
    turns: int = 0
    approvals: dict[str | None, set[str]] = field(default_factory=dict[str | None, set[str]])
    """The tool calls of each run, by run ID, that `Permissions` holds for the user to approve."""
    questions: dict[str | None, set[str]] = field(default_factory=dict[str | None, set[str]])
    """The open questions of each run, by run ID."""
    plan_items: tuple[PlanItem, ...] = ()
    """The current conversation's plan steps from the active run, for OSC 9;4 progress and live OSC 0 titles."""
    live: LiveRuntime | None = None
    signing_in: bool = False
    shown: bool = False
    """Whether the console reached the terminal at the last session change."""
    at_rest: str = _IDLE
    """What OSC 7501 reports once no turn is open: `idle`, or how the last turn ended."""
    last_outcome: TurnOutcome | None = None

    def session_changed(self) -> None:
        """Report when a sign-in wait opens or closes, or the terminal starts showing the session."""
        signing_in = self.live is not None and self.live.waiting_for == SIGNING_IN
        shown = terminal_writable(self.console)
        became_shown = shown and not self.shown
        if (signing_in, shown) != (self.signing_in, self.shown):
            self.signing_in, self.shown = signing_in, shown
            self.report(force_title=became_shown)

    def _osc7501(self) -> str:
        if any(self.approvals.values()):
            return _PERMISSION
        if any(self.questions.values()):
            return _QUESTION
        if self.signing_in:
            return _AUTH
        if self.turns:
            return _WORKING
        return self.at_rest

    def _progress_enabled(self) -> bool:
        mode = self.settings.progress
        return mode == 'on' or (mode == 'auto' and supports_osc_progress())

    def _progress_state(self) -> tuple[ProgressState, int | None]:
        if any(self.approvals.values()) or any(self.questions.values()) or self.signing_in:
            return ProgressState.PAUSED, None
        if self.turns:
            if (percent := _plan_progress_percent(self.plan_items)) is not None:
                return ProgressState.NORMAL, percent
            return ProgressState.INDETERMINATE, None
        if self.last_outcome == 'failed':
            return ProgressState.ERROR, 100
        return ProgressState.CLEAR, None

    def _desired_title(self) -> str | None:
        if self.turns:
            for item in self.plan_items:
                if item.status is TaskStatus.in_progress:
                    return item.active_form or item.content
        return self.conversation_title

    def _title_sequence(self, state: _TitleState, *, force: bool) -> tuple[str, bool, str | None]:
        desired = self._desired_title()
        clean = sanitize_osc_text(desired, limit=120) if desired else ''
        if clean:
            if force or clean != state.last:
                prefix = '' if state.saved else SAVE_TITLE
                return prefix + osc_title(clean), True, clean
            return '', state.saved, state.last
        if state.saved:
            return RESTORE_TITLE, False, None
        return '', False, None

    def report(self, *, include_status: bool = True, include_progress: bool = True, force_title: bool = False) -> None:
        if not terminal_writable(self.console):
            return
        parts: list[str] = []
        if include_status and self.settings.status:
            parts.append(self._osc7501())
        if include_progress and self._progress_enabled():
            parts.append(osc_progress(*self._progress_state()))
        state = _title_state(self.console)
        title_seq = ''
        next_saved, next_title = state.saved, state.last
        if self.settings.title:
            title_seq, next_saved, next_title = self._title_sequence(state, force=force_title)
            if title_seq:
                parts.append(title_seq)
        if parts and write_terminal_osc(self.console, ''.join(parts)) and title_seq:
            state.saved, state.last = next_saved, next_title

    def clear(self) -> None:
        if not terminal_writable(self.console):
            return
        state = _title_state(self.console)
        parts: list[str] = []
        if self.settings.status:
            parts.append(_status_report('clear'))
        if self._progress_enabled():
            parts.append(osc_progress(ProgressState.CLEAR))
        restored = self.settings.title and state.saved
        if restored:
            parts.append(RESTORE_TITLE)
        if parts and write_terminal_osc(self.console, ''.join(parts)) and restored:
            state.saved, state.last = False, None


@dataclass
class _RunWaits(AbstractCapability[None]):
    """Track each run's open `ask_user` questions, approvals, and plan progress."""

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

    @on_event(PlanCreatedEvent, PlanUpdatedEvent, PlanDeletedEvent)
    async def _plan_changed(
        self, ctx: RunContext[None], event: PlanCreatedEvent | PlanUpdatedEvent | PlanDeletedEvent
    ) -> None:
        if ctx.conversation_id is not None and ctx.conversation_id != self.status.conversation_id:
            return
        if isinstance(owner := ctx.capabilities.get(event.capability_id or ''), Planning):
            self.status.plan_items = tuple(await owner.resolve_store(ctx).get_items())
            self.status.report(include_status=False)


class TerminalStatusPlugin(Plugin[TerminalStatusSettings]):
    """Report session status to the terminal via OSC 7501, OSC 0 tab titles, and OSC 9;4 tab progress.

    Turns can overlap, as a `/fork` runs beside the foreground, so the state is derived from every open
    turn, question, approval, and plan rather than from the latest event alone.
    """

    requires = {
        'status': [OSC_SETTINGS_FEATURE],
        'title': [OSC_SETTINGS_FEATURE],
        'progress': [OSC_SETTINGS_FEATURE],
    }

    def __init__(self, host: PluginHost[None], settings: TerminalStatusSettings) -> None:
        super().__init__(host, settings)
        self._status = _Status(
            console=host.console,
            settings=settings,
            conversation_id=host.conversation.conversation_id,
            conversation_title=host.conversation.title,
        )
        self._unlisten: Callable[[], None] = lambda: None

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (_RunWaits(self._status),)

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(
            source=ModelFieldSource(
                self.host,
                TerminalStatusSettings,
                title='Terminal status settings',
                rows=_SETTINGS_ROWS,
            )
        )

    async def on_session_start(self, event: SessionStart) -> None:
        # The session being handled is this one, whose sign-ins open user waits.
        self._status.live = handled_session()
        if self._status.live is not None:
            self._unlisten = self._status.live.listen(self._status.session_changed)
            # `/plugins enable` can load it during a turn or a `/fork`, whose start it did not see.
            live = self._status.live
            self._status.turns = int(live.running) + sum(fork.status == 'running' for fork in live.forks)
        self._status.conversation_id = self.host.conversation.conversation_id
        self._status.conversation_title = self.host.conversation.title
        self._status.shown = terminal_writable(self._status.console)
        self._status.report()

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        plan_cleared = False
        if event.conversation_id != self._status.conversation_id:
            self._status.conversation_id = event.conversation_id
            plan_cleared = bool(self._status.plan_items)
            self._status.plan_items = ()
        self._status.conversation_title = event.title
        self._status.report(include_status=False, include_progress=plan_cleared)

    async def on_turn_start(self, event: TurnStart) -> None:
        self._status.turns += 1
        self._status.report()

    async def on_turn_end(self, event: TurnEnd) -> None:
        status = self._status
        status.turns = max(status.turns - 1, 0)
        if not status.turns:
            status.at_rest = _AT_REST[event.outcome]
            status.last_outcome = event.outcome
            status.plan_items = ()
        status.report()

    async def on_session_end(self, event: SessionEnd) -> None:
        self._unlisten()
        self._status.clear()
