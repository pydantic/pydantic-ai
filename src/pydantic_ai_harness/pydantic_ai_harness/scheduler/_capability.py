"""Deferred wake-up scheduler capability for one-shot and recurring timers."""

from __future__ import annotations

import math
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Literal, Self

import anyio

from pydantic_ai.capabilities import AbstractCapability, AgentNode, NodeResult, WrapRunHandler, on_event
from pydantic_ai.durable_exec import BaseDurabilityCapability
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import EnqueuedMessagesEvent
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.tools import AgentDepsT, DeferredToolRequests, RunContext
from pydantic_ai.toolsets import AgentToolset, FunctionToolset
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness.scheduler._timers import ScheduledTimer, ScheduledTimers, ScheduleFiredPart

if TYPE_CHECKING:
    from pydantic_ai import AgentRunResult
    from pydantic_ai._instructions import AgentInstructions
    from pydantic_ai.agent import AbstractAgent

_INSTRUCTIONS = """\
Use `schedule_timer` when you need to wait and check again later (for example, polling CI or a deployment) \
instead of running a shell `sleep` command. Pass `delay_seconds` for a one-shot timer or `interval_seconds` \
for a recurring check-in. After scheduling, continue independent work or end your response; you will be woken \
automatically with a `<scheduled_wakeup>` message when the timer fires. Use `list_timers` and `cancel_timer` \
to inspect or stop pending timers.\
"""


def _format_seconds(seconds: float) -> str:
    """Format a duration in seconds as a short human-readable string."""
    if seconds < 60:
        return f'{seconds:g}s'
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f'{hours}h')
    if minutes:
        parts.append(f'{minutes}m')
    if secs:
        parts.append(f'{secs}s')
    return ' '.join(parts)


def _enqueue_while_open(
    ctx: RunContext[object], part: ScheduleFiredPart, *, priority: Literal['asap', 'when_idle']
) -> str | None:
    """Enqueue `part` into `ctx` if the run is still open, returning `None` once closed."""
    try:
        return ctx.enqueue(part, priority=priority)
    except UserError:
        return None


@dataclass
class Scheduler(AbstractCapability[AgentDepsT]):
    """Let an agent schedule deferred wake-up timers for itself.

    Provides `schedule_timer`, `list_timers`, and `cancel_timer`. When a timer fires, the agent receives
    a [`ScheduleFiredPart`][pydantic_ai_harness.scheduler.ScheduleFiredPart] containing the wake-up prompt.

    With no `timers` argument, timers are scoped to a single `agent.run()` and `after_node_run` keeps the run
    alive while timers are pending so the agent wakes automatically. Pass an opened
    [`ScheduledTimers`][pydantic_ai_harness.scheduler.ScheduledTimers] to let timers outlive individual turns
    in a multi-turn host such as Pax.
    """

    timers: ScheduledTimers | None = None
    """Optional external timer owner for multi-turn hosts. When `None`, each run owns its own timers."""
    _: KW_ONLY
    conversation_id: str | None = None
    """Conversation scope when sharing a `ScheduledTimers` across conversations."""
    keep_run_alive: bool | None = None
    """Whether `after_node_run` waits for pending timers before ending the run.

    Defaults to `True` when `timers` is `None` (single-run mode) and `False` when an external `timers` owner
    is supplied (multi-turn host mode).
    """
    priority: Literal['asap', 'when_idle'] = 'when_idle'
    """Queue priority for wake-ups delivered during a run (`'asap'` for automated wake-up turns)."""
    max_timers: int = 10
    """Maximum number of concurrent pending timers per conversation."""
    max_recurring_fires: int | None = 10
    """Default and maximum repetition cap for recurring timers, or `None` for unlimited."""
    min_delay_seconds: float = 1.0
    """Minimum allowed delay or repeat interval, in seconds."""
    max_delay_seconds: float = 86_400.0
    """Maximum allowed delay or repeat interval, in seconds."""
    clock: Callable[[], float] = time.monotonic
    """Monotonic clock used when creating a run-local `ScheduledTimers`."""
    sleep: Callable[[float], Awaitable[None]] = anyio.sleep
    """Async sleep function used when creating a run-local `ScheduledTimers`."""
    id: str | None = 'scheduler'

    _active_timers: ScheduledTimers | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.max_timers < 1:
            raise UserError('`Scheduler.max_timers` must be at least 1.')
        if self.max_recurring_fires is not None and self.max_recurring_fires < 1:
            raise UserError('`Scheduler.max_recurring_fires` must be at least 1 or `None`.')
        if not math.isfinite(self.min_delay_seconds) or self.min_delay_seconds < 0:
            raise UserError('`Scheduler.min_delay_seconds` must be finite and non-negative.')
        if not math.isfinite(self.max_delay_seconds) or self.max_delay_seconds < self.min_delay_seconds:
            raise UserError('`Scheduler.max_delay_seconds` must be finite and >= `min_delay_seconds`.')

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Require multiple `Scheduler` capabilities under one id to agree."""
        return one_per_id(capabilities)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: holds live timer state and clock/sleep callables."""
        return None

    @property
    def _should_keep_run_alive(self) -> bool:
        if self.keep_run_alive is not None:
            return self.keep_run_alive
        return self.timers is None

    def for_agent(self, agent: AbstractAgent[AgentDepsT, object]) -> AbstractCapability[AgentDepsT]:
        """Reject durable execution: in-process timers are not recorded across replay boundaries."""
        siblings: list[AbstractCapability[AgentDepsT]] = []
        agent.root_capability.apply(siblings.append)
        if any(isinstance(sibling, BaseDurabilityCapability) for sibling in siblings):
            raise UserError(
                'Scheduler does not support durable execution: in-process timers are not recorded '
                'across replay or process boundaries.'
            )
        return self

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> Self:
        """Start each run with its own run-local timer binding."""
        return replace(self)

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return _INSTRUCTIONS

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        return _SchedulerToolset(self, self._require_timers, id=self.id)

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        async with AsyncExitStack() as stack:
            if self.timers is not None:
                timers = self.timers
                if not timers.is_open:
                    await stack.enter_async_context(timers.opened())
            else:
                timers = ScheduledTimers(clock=self.clock, sleep=self.sleep)
                await stack.enter_async_context(timers.opened())
            self._active_timers = timers
            stack.enter_context(
                timers.receiving(
                    conversation_id=self.conversation_id,
                    enqueue=lambda part: _enqueue_while_open(ctx, part, priority=self.priority),
                )
            )
            try:
                return await handler()
            finally:
                self._active_timers = None

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        from pydantic_graph import End

        timers = self._active_timers
        if timers is None or not self._should_keep_run_alive:
            return result
        while (
            isinstance(result, End)
            and not ctx.pending_messages
            and not isinstance(result.data.output, (DeferredToolRequests, PendingModelResponse))
            and timers.has_active(conversation_id=self.conversation_id)
        ):
            await timers.wait_for_change(conversation_id=self.conversation_id)
        return result

    @on_event(EnqueuedMessagesEvent)
    async def _delivered(self, ctx: RunContext[AgentDepsT], event: EnqueuedMessagesEvent) -> None:
        if self._active_timers is not None:
            self._active_timers.acknowledge(event.enqueue_id)

    def _require_timers(self) -> ScheduledTimers:
        if self._active_timers is None:
            raise UserError('Scheduler tools require an active run wrapped by `Scheduler`.')
        return self._active_timers


class _SchedulerToolset(FunctionToolset[AgentDepsT]):
    def __init__(
        self, capability: Scheduler[AgentDepsT], get_timers: Callable[[], ScheduledTimers], *, id: str | None = None
    ) -> None:
        super().__init__(id=id)
        self.capability = capability
        self._get_timers = get_timers
        self.add_function(self.schedule_timer)
        self.add_function(self.list_timers)
        self.add_function(self.cancel_timer)

    def _validate_duration(self, name: str, value: float) -> None:
        cap = self.capability
        if not math.isfinite(value) or value < cap.min_delay_seconds or value > cap.max_delay_seconds:
            raise ModelRetry(
                f'`{name}` must be between {cap.min_delay_seconds:g} and {cap.max_delay_seconds:g} seconds.'
            )

    async def schedule_timer(
        self,
        prompt: str,
        delay_seconds: float | None = None,
        interval_seconds: float | None = None,
        max_fires: int | None = None,
    ) -> str:
        """Schedule a deferred wake-up message for yourself.

        Provide `delay_seconds` for a one-shot timer (for example `delay_seconds=300` to check again in 5 minutes),
        or `interval_seconds` for a recurring check-in (optionally with `delay_seconds` for the first delay and
        `max_fires` to cap repetitions). When the timer fires, you are woken with `prompt`.

        Args:
            prompt: Short message reminding yourself what to check when the timer fires.
            delay_seconds: Seconds to wait before firing (defaults to `interval_seconds` for recurring timers).
            interval_seconds: Repeat interval in seconds for a recurring timer; omit for a one-shot timer.
            max_fires: Optional maximum number of times a recurring timer fires before stopping.
        """
        cap = self.capability
        cleaned = prompt.strip()
        if not cleaned:
            raise ModelRetry('`prompt` must not be empty.')
        if delay_seconds is None and interval_seconds is None:
            raise ModelRetry('Provide `delay_seconds` for a one-shot timer or `interval_seconds` for a recurring one.')
        if interval_seconds is not None:
            self._validate_duration('interval_seconds', interval_seconds)
        initial_delay = interval_seconds if delay_seconds is None else delay_seconds
        assert initial_delay is not None
        self._validate_duration('delay_seconds', initial_delay)
        effective_max_fires = self._resolve_max_fires(interval_seconds=interval_seconds, max_fires=max_fires)
        timers = self._get_timers()
        existing = timers.list_timers(conversation_id=cap.conversation_id)
        if len(existing) >= cap.max_timers:
            raise ModelRetry(
                f'Timer limit reached ({cap.max_timers} pending). Cancel an existing timer with `cancel_timer` first.'
            )
        record = timers.schedule(
            prompt=cleaned,
            delay_seconds=initial_delay,
            interval_seconds=interval_seconds,
            max_fires=effective_max_fires,
            conversation_id=cap.conversation_id,
        )
        return _format_scheduled(record)

    def _resolve_max_fires(self, *, interval_seconds: float | None, max_fires: int | None) -> int | None:
        cap = self.capability
        if max_fires is not None and max_fires < 1:
            raise ModelRetry('`max_fires` must be at least 1.')
        if interval_seconds is None:
            if max_fires is not None and max_fires != 1:
                raise ModelRetry('`max_fires` only applies to recurring timers with `interval_seconds`.')
            return 1
        if max_fires is None:
            return cap.max_recurring_fires
        if cap.max_recurring_fires is not None and max_fires > cap.max_recurring_fires:
            raise ModelRetry(f'`max_fires` must be at most {cap.max_recurring_fires}.')
        return max_fires

    async def list_timers(self) -> str:
        """List your pending scheduled timers with their ids, remaining time, and prompts."""
        cap = self.capability
        timers = self._get_timers()
        records = timers.list_timers(conversation_id=cap.conversation_id)
        if not records:
            return 'No pending timers.'
        now = timers.clock()
        return '\n'.join(_format_timer_row(record, now=now) for record in records)

    async def cancel_timer(self, timer_id: str) -> str:
        """Cancel a pending scheduled timer by its id."""
        cap = self.capability
        timers = self._get_timers()
        if not timers.cancel(timer_id, conversation_id=cap.conversation_id):
            raise ModelRetry(f'No pending timer {timer_id!r}. Call `list_timers` to see active timers.')
        return f'Cancelled timer {timer_id}.'


def _format_scheduled(record: ScheduledTimer) -> str:
    delay = _format_seconds(record.delay_seconds)
    if record.interval_seconds is not None:
        interval = _format_seconds(record.interval_seconds)
        cap_text = f', up to {record.max_fires} times' if record.max_fires is not None else ''
        schedule = f'every {interval} (first in {delay}{cap_text})'
    else:
        schedule = f'in {delay}'
    return f'Scheduled timer {record.id} {schedule}. End your response or continue other work; you will be woken when it fires.'


def _format_timer_row(record: ScheduledTimer, *, now: float) -> str:
    remaining = _format_seconds(max(0.0, record.next_fire_at - now))
    if record.interval_seconds is not None:
        interval = _format_seconds(record.interval_seconds)
        fires = f'{record.fire_count}/{record.max_fires}' if record.max_fires is not None else str(record.fire_count)
        kind = f'recurring every {interval}, fired {fires}'
    else:
        kind = 'one-shot'
    return f'{record.id} (in {remaining}, {kind}): {record.prompt}'
