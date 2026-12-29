"""Let the agent schedule deferred wake-up timers that fire between or during turns.

The built-in `timers` plugin: harness `Timers` backed by a session-scoped `TimerRegistry`
that wakes an idle interactive Pax prompt when a timer fires. Disabled in headless `-p` mode
and non-TTY line-mode sessions (`host.can_wake` is `False`) because neither has an interactive
prompt to wake.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import anyio
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.timers import TimerRegistry, Timers
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.plugins import (
    BackgroundWork,
    ConversationChanged,
    ConversationDeleted,
    DepsT,
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
)
from pydantic_ai_pax.ui.rendering.status import StatusSegment
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text


class TimersSettings(BaseModel):
    """Settings for the built-in `timers` plugin."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    max_timers: int = Field(default=10, ge=1, description='Maximum number of pending timers per conversation.')
    max_recurring_fires: int = Field(
        default=10, ge=1, description='Default and maximum repetition cap for recurring timers.'
    )
    min_delay_seconds: float = Field(default=1.0, ge=0.0, description='Minimum delay or repeat interval in seconds.')
    max_delay_seconds: float = Field(
        default=86_400.0, gt=0.0, description='Maximum delay or repeat interval in seconds.'
    )

    @model_validator(mode='after')
    def _check_bounds(self) -> 'TimersSettings':
        if self.max_delay_seconds < self.min_delay_seconds:
            raise ValueError('`max_delay_seconds` must be greater than or equal to `min_delay_seconds`.')
        return self


class TimersPlugin(Plugin[TimersSettings, DepsT]):
    """Session-scoped `Timers` that survive between turns and wake an idle interactive Pax prompt."""

    def __init__(self, host: PluginHost[DepsT], settings: TimersSettings) -> None:
        super().__init__(host, settings)
        self.timers = TimerRegistry(on_wakeup=self._on_wakeup)
        self._conversation_id = host.conversation.conversation_id
        self._stop: anyio.Event | None = None
        self._runner: asyncio.Task[None] | None = None

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if not self.host.can_wake:
            return ()
        return (_RunTimers[DepsT](self),)

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='timers',
                description='List or cancel scheduled wake-up timers (/timers [cancel <id|all>])',
                handler=self._timers_command,
                during_turn=True,
                args_during_turn=True,
            ),
        )

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (self._status_segment,)

    def background_work(self) -> Sequence[BackgroundWork]:
        conversation_id = self.host.conversation.conversation_id
        return [
            BackgroundWork(
                id=timer.id, kind='timer', name=timer.prompt, stop=partial(self._cancel, timer.id, conversation_id)
            )
            for timer in self.timers.list_timers(conversation_id=conversation_id)
        ]

    async def _cancel(self, timer_id: str, conversation_id: str) -> None:
        self.timers.cancel(timer_id, conversation_id=conversation_id)

    async def on_session_start(self, event: SessionStart) -> None:
        if self._runner is not None or not self.host.can_wake:
            return
        ready = anyio.Event()
        stop = anyio.Event()
        self._stop = stop

        async def _run() -> None:
            try:
                async with self.timers.opened():
                    ready.set()
                    await stop.wait()
            finally:
                ready.set()

        self._runner = runner = asyncio.create_task(_run(), name='pax-timers')
        await ready.wait()
        if runner.done():
            self._runner = self._stop = None
            runner.result()

    async def on_session_end(self, event: SessionEnd) -> None:
        runner, self._runner = self._runner, None
        stop, self._stop = self._stop, None
        if stop is not None:
            stop.set()
        if runner is not None:
            try:
                # `asyncio.wait` never forwards our own cancellation into `runner`, so a
                # `CancelledError` here is external and must propagate after draining `runner`.
                await asyncio.wait((runner,))
            except asyncio.CancelledError:
                runner.cancel()
                await asyncio.wait((runner,))
                raise
            if not runner.cancelled():
                runner.result()

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        if event.conversation_id == self._conversation_id:
            return
        self.timers.cancel_all(conversation_id=self._conversation_id)
        self._conversation_id = event.conversation_id

    async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
        self.timers.cancel_all(conversation_id=event.conversation_id)

    def _on_wakeup(self, conversation_id: str | None) -> None:
        if conversation_id == self.host.conversation.conversation_id:
            self.host.wake()

    def _status_segment(self) -> str:
        count = len(self.timers.list_timers(conversation_id=self.host.conversation.conversation_id))
        if not count:
            return ''
        return '1 timer' if count == 1 else f'{count} timers'

    def _timers_command(self, args: list[str]) -> str:
        conversation_id = self.host.conversation.conversation_id
        if not args:
            records = self.timers.list_timers(conversation_id=conversation_id)
            if not records:
                return 'No pending timers.'
            now = self.timers.clock()
            return '\n'.join(terminal_text(record.describe(now=now), keep='') for record in records)
        if args[0] == 'cancel' and len(args) == 2:
            target = args[1]
            if target == 'all':
                cancelled = self.timers.cancel_all(conversation_id=conversation_id)
                if not cancelled:
                    return 'No pending timers to cancel.'
                return f'Cancelled {cancelled} timer{"s" if cancelled != 1 else ""}.'
            if not self.timers.cancel(target, conversation_id=conversation_id):
                raise ValueError(f'No pending timer {target!r}.')
            return f'Cancelled timer {target}.'
        raise ValueError('Usage: /timers [cancel <id|all>]')

    def run_timers(self, ctx: RunContext[DepsT]) -> Timers[DepsT] | None:
        """`Timers` for a run of the shown conversation while the registry is open, else `None`."""
        conversation_id = self.host.conversation.conversation_id
        if not self.host.can_wake or not self.timers.is_open or ctx.conversation_id != conversation_id:
            return None
        return Timers[DepsT](
            registry=self.timers,
            conversation_id=conversation_id,
            keep_run_alive=False,
            max_timers=self.settings.max_timers,
            max_recurring_fires=self.settings.max_recurring_fires,
            min_delay_seconds=self.settings.min_delay_seconds,
            max_delay_seconds=self.settings.max_delay_seconds,
        )


@dataclass
class _RunTimers(AbstractCapability[DepsT]):
    """`TimersPlugin.run_timers` for each run.

    Code mode can't see what this builds before the run and trusts it, so it must bind no `FileSystem`,
    `Permissions` or tool guard.
    """

    plugin: TimersPlugin[DepsT]

    async def for_run(self, ctx: RunContext[DepsT]) -> AbstractCapability[DepsT]:
        timers = self.plugin.run_timers(ctx)
        return self if timers is None else await timers.for_run(ctx)
