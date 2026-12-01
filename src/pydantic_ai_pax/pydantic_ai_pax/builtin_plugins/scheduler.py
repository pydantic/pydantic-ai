"""Let the agent schedule deferred wake-up timers that fire between or during turns.

The built-in `scheduler` plugin: harness `Scheduler` backed by a session-scoped `ScheduledTimers`
owner that wakes an idle Pax prompt when a timer fires.
"""

import asyncio
from collections.abc import Sequence
from contextlib import suppress

import anyio
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.scheduler import ScheduledTimer, ScheduledTimers, Scheduler
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.plugins import ConversationChanged, DepsT, Plugin, PluginHost, SessionEnd, SessionStart
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.status import StatusSegment


def _format_timer(record: ScheduledTimer, *, now: float) -> str:
    remaining = format_duration(max(0.0, record.next_fire_at - now))
    if record.interval_seconds is not None:
        interval = format_duration(record.interval_seconds)
        fires = f'{record.fire_count}/{record.max_fires}' if record.max_fires is not None else str(record.fire_count)
        kind = f'recurring every {interval}, fired {fires}'
    else:
        kind = 'one-shot'
    return f'{record.id} (in {remaining}, {kind}): {record.prompt}'


class SchedulerSettings(BaseModel):
    """Settings for the built-in `scheduler` plugin."""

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
    def _check_bounds(self) -> 'SchedulerSettings':
        if self.max_delay_seconds < self.min_delay_seconds:
            raise ValueError('`max_delay_seconds` must be greater than or equal to `min_delay_seconds`.')
        return self


class SchedulerPlugin(Plugin[SchedulerSettings, DepsT]):
    """Session-scoped `Scheduler` timers that survive between turns and wake an idle Pax prompt."""

    def __init__(self, host: PluginHost[DepsT], settings: SchedulerSettings) -> None:
        super().__init__(host, settings)
        self.timers = ScheduledTimers(on_wakeup=self._on_wakeup)
        self._stop: anyio.Event | None = None
        self._runner: asyncio.Task[None] | None = None

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        return (self._for_run,)

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='timers',
                description='List or cancel scheduled wake-up timers (/timers [cancel <id|all>])',
                handler=self._timers_command,
                during_turn=True,
            ),
        )

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (self._status_segment,)

    async def on_session_start(self, event: SessionStart) -> None:
        if self._runner is not None:
            return
        ready = anyio.Event()
        stop = anyio.Event()
        self._stop = stop

        async def _run() -> None:
            async with self.timers.opened():
                ready.set()
                await stop.wait()

        self._runner = asyncio.create_task(_run(), name='pax-scheduler')
        await ready.wait()

    async def on_session_end(self, event: SessionEnd) -> None:
        runner, self._runner = self._runner, None
        stop, self._stop = self._stop, None
        if stop is not None:
            stop.set()
        if runner is not None:
            with suppress(asyncio.CancelledError):
                await runner

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        if self.timers.waiting(conversation_id=event.conversation_id):
            self.host.wake()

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
            return '\n'.join(_format_timer(record, now=now) for record in records)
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

    def _for_run(self, _ctx: RunContext[DepsT]) -> Scheduler[DepsT]:
        conversation_id = self.host.conversation.conversation_id
        return Scheduler[DepsT](
            timers=self.timers if self.timers.is_open else None,
            conversation_id=conversation_id,
            keep_run_alive=not self.host.can_wake,
            priority='asap' if self.timers.waiting(conversation_id=conversation_id) else 'when_idle',
            max_timers=self.settings.max_timers,
            max_recurring_fires=self.settings.max_recurring_fires,
            min_delay_seconds=self.settings.min_delay_seconds,
            max_delay_seconds=self.settings.max_delay_seconds,
        )
