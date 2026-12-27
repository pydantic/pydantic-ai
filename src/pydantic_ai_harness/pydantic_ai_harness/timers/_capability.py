"""Deferred wake-up timers capability for one-shot and recurring check-ins."""

from __future__ import annotations

import math
import time
import weakref
from collections.abc import Awaitable, Callable, Sequence
from contextlib import ExitStack
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Self

import anyio

from pydantic_ai.capabilities import AbstractCapability, AgentNode, CapabilityState, NodeResult, on_event
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.in_flight import InFlightWork
from pydantic_ai.messages import EnqueuedMessagesEvent
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.tools import AgentDepsT, DeferredToolRequests, RunContext
from pydantic_ai.toolsets import AgentToolset, FunctionToolset
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._report_delivery import answers_request, enqueue_while_open
from pydantic_ai_harness.timers._timers import (
    ScheduledTimer,
    TimerRegistry,
    TimerRunBinding,
    bind_timer_run,
    format_duration_seconds,
)

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions
    from pydantic_ai.durable_exec import DurabilityEngineSpec

_KIND = 'timer'

_INSTRUCTIONS = """\
Use `schedule_timer` when you need to wait and check again later (for example, polling CI or a deployment) \
instead of running a shell `sleep` command. Pass `delay_seconds` for a one-shot timer or `interval_seconds` \
for a recurring check-in. After scheduling, continue independent work or end your response; you will be woken \
automatically with a timer wake-up message when the timer fires. Use `list_timers` and `cancel_timer` \
to inspect or stop pending timers.\
"""


@dataclass
class Timers(AbstractCapability[AgentDepsT]):
    """Let an agent schedule deferred wake-up timers for itself.

    Provides `schedule_timer`, `list_timers`, and `cancel_timer`. When a timer fires, the agent receives
    a [`TimerFiredPart`][pydantic_ai_harness.timers.TimerFiredPart] containing the wake-up prompt.

    With no `registry` argument, timers are scoped to a single `agent.run()` and run as its
    [in-flight work][pydantic_ai.tools.RunContext.in_flight], which the run waits for so the agent wakes
    automatically. Pass an opened
    [`TimerRegistry`][pydantic_ai_harness.timers.TimerRegistry] to let timers outlive individual turns
    in a multi-turn host such as Pax.
    """

    registry: TimerRegistry | None = None
    """Optional external timer owner for multi-turn hosts. When `None`, each run owns its own timers."""
    _: KW_ONLY
    conversation_id: str | None = None
    """Conversation scope when sharing a `TimerRegistry` across conversations."""
    keep_run_alive: bool | None = None
    """Whether the run waits for its pending timers before ending.

    Defaults to `True` when `registry` is `None` (single-run mode) and `False` when an external `registry`
    is supplied (multi-turn host mode).
    """
    max_timers: int = 10
    """Maximum number of concurrent pending timers per conversation."""
    max_recurring_fires: int | None = 10
    """Default and maximum repetition cap for recurring timers, or `None` for unlimited."""
    min_delay_seconds: float = 1.0
    """Minimum allowed delay or repeat interval, in seconds."""
    max_delay_seconds: float = 86_400.0
    """Maximum allowed delay or repeat interval, in seconds."""
    clock: Callable[[], float] = time.monotonic
    """Monotonic clock used when creating a run-local `TimerRegistry`."""
    sleep: Callable[[float], Awaitable[None]] = anyio.sleep
    """Async sleep function used when creating a run-local `TimerRegistry`."""
    id: str | None = 'timers'

    _binding: TimerRunBinding | None = field(default=None, init=False, repr=False, compare=False)
    _draining: dict[InFlightWork[None], Callable[[], None]] = field(
        default_factory=dict[InFlightWork[None], Callable[[], None]], init=False, repr=False, compare=False
    )
    """This run's live `'drain'` timer work, with the callback that stops settling it."""
    _bound: ExitStack | None = field(default=None, init=False, repr=False, compare=False)
    """Exits this run's registry binding, from `on_activate` to `on_deactivate`."""
    _unconfirmed: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str], scope='activation')
    """Wake-ups delivered into a request the model hasn't answered yet, by enqueue ID (see `answers_request`)."""

    def __post_init__(self) -> None:
        if self.max_timers < 1:
            raise UserError('`Timers.max_timers` must be at least 1.')
        if self.max_recurring_fires is not None and self.max_recurring_fires < 1:
            raise UserError('`Timers.max_recurring_fires` must be at least 1 or `None`.')
        if not math.isfinite(self.min_delay_seconds) or self.min_delay_seconds < 0:
            raise UserError('`Timers.min_delay_seconds` must be finite and non-negative.')
        if not math.isfinite(self.max_delay_seconds) or self.max_delay_seconds < self.min_delay_seconds:
            raise UserError('`Timers.max_delay_seconds` must be finite and >= `min_delay_seconds`.')

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Require multiple `Timers` capabilities under one id to agree."""
        return one_per_id(capabilities)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Not spec-serializable: holds live timer state and clock/sleep callables."""
        return None

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        """Refuse every durable engine: in-process timers are not recorded across replay or process boundaries."""
        return f'in-process timers cannot survive {spec.durable_unit_noun} replay or worker restart'

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> Self:
        """Start each run with its own run-local timer binding."""
        return replace(self)

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return _INSTRUCTIONS

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        return _TimersToolset(self, self._require_registry, id=self.id)

    async def on_activate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Bind this run to the timer registry, also for a copy loaded mid-run, until `on_deactivate`."""
        start = None
        if self.registry is not None:
            registry = self.registry
            if not registry.is_open:
                raise UserError(
                    '`Timers(registry=...)` needs an opened `TimerRegistry`; '
                    'wrap the session in `async with registry.opened():`.'
                )
        else:
            registry = TimerRegistry(clock=self.clock, sleep=self.sleep)
            on_end = 'cancel' if self.keep_run_alive is False else 'drain'

            def start_local(record: ScheduledTimer, run: Callable[[], Awaitable[None]]) -> None:
                work = ctx.in_flight.start(run, kind=_KIND, name=_work_name(record), id=record.id, on_end=on_end)
                if on_end == 'drain':
                    self._hold(work, lambda: None)

            start = start_local

        with ExitStack() as stack:
            if self.registry is None:
                # Nothing else holds the run-local registry, so a timer it still has once this binding ends could
                # never be listed or cancelled again. After the run there are none; an unload mid-run can leave one.
                stack.callback(registry.cancel_all, all_conversations=True)
            self._binding = stack.enter_context(
                bind_timer_run(
                    registry,
                    conversation_id=self.conversation_id,
                    enqueue=lambda part, priority: enqueue_while_open(ctx, part, priority=priority),
                    dequeue=ctx.dequeue,
                    track=partial(self._track, ctx),
                    start=start,
                )
            )
            stack.callback(self._unbind)
            for record in registry.list_timers(conversation_id=self.conversation_id):
                self._track(ctx, record)
            self._bound = stack.pop_all()

    async def on_deactivate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Unbind the run, returning its unacknowledged wake-ups to the registry's pending queue.

        That's at the run's end, or earlier when the capability is unloaded: then the run stops waiting for this
        binding's timers, and a run-local registry's timers are cancelled. Wake-ups a run that didn't fail delivered
        are acknowledged first, also those in a request no model answered, such as one recorded at a pause.
        """
        bound, self._bound = self._bound, None
        assert bound is not None, '`on_deactivate` only follows an `on_activate` that returned'
        if ctx.run_error is None:
            self._acknowledge(ctx)
        bound.close()

    def _unbind(self) -> None:
        # At the run's end its in-flight timer work has already settled. An unload mid-run stops waiting for what's
        # left, as a pause does: unsubscribed, external timer work would never settle and keep the run waiting.
        self._binding = None
        for work, unsubscribe in self._draining.items():
            unsubscribe()
            work.cancel()
        self._draining.clear()

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        """Acknowledge wake-ups once the model answers their request, and stop waiting for timers at a pause.

        Stopping at a pause hands control back right away.
        """
        from pydantic_graph import End

        if answers_request(node):
            self._acknowledge(ctx)
        if isinstance(result, End) and isinstance(result.data.output, (DeferredToolRequests, PendingModelResponse)):
            for work in list(self._draining):
                work.cancel()
        return result

    @on_event(EnqueuedMessagesEvent)
    async def _delivered(self, ctx: RunContext[AgentDepsT], event: EnqueuedMessagesEvent) -> None:
        if event.already_in_history:
            self._acknowledge_ids([event.enqueue_id])
        else:
            self._unconfirmed(ctx).append(event.enqueue_id)

    def _acknowledge(self, ctx: RunContext[AgentDepsT]) -> None:
        """Acknowledge the wake-ups delivered into a request the model hasn't answered yet."""
        unconfirmed = self._unconfirmed(ctx)
        self._acknowledge_ids(unconfirmed)
        unconfirmed.clear()

    def _acknowledge_ids(self, enqueue_ids: list[str]) -> None:
        if self._binding is not None:  # pragma: no branch
            for enqueue_id in enqueue_ids:
                self._binding.acknowledge(enqueue_id)

    def _track(self, ctx: RunContext[AgentDepsT], record: ScheduledTimer) -> None:
        """Register a timer of an external registry as the run's in-flight work; run-local timers are started there.

        Detached work is settled when its timer finishes, even after the run has ended, as long as its handle lives.
        """
        if self.registry is None:
            return
        assert self._binding is not None
        on_end = 'drain' if self.keep_run_alive else 'detach'
        work = ctx.in_flight.register(kind=_KIND, name=_work_name(record), id=record.id, on_end=on_end)
        in_flight_ref, work_ref = weakref.ref(ctx.in_flight), weakref.ref(work)

        def settle() -> None:
            # The handle may be collected while the registry is already calling its callbacks.
            in_flight, live_work = in_flight_ref(), work_ref()
            if in_flight is not None and live_work is not None:  # pragma: no branch
                in_flight.settle(live_work)

        unsubscribe = self._binding.on_settled(record.id, settle)
        if on_end == 'drain':
            self._hold(work, unsubscribe)
        else:
            weakref.finalize(work, unsubscribe)

    def _hold(self, work: InFlightWork[None], unsubscribe: Callable[[], None]) -> None:
        self._draining = {w: u for w, u in self._draining.items() if w.state == 'running'}
        self._draining[work] = unsubscribe

    def _require_registry(self) -> TimerRegistry:
        if self._binding is None:
            raise UserError('Timer tools require an active run with `Timers` loaded.')
        return self._binding.registry


class _TimersToolset(FunctionToolset[AgentDepsT]):
    def __init__(
        self, capability: Timers[AgentDepsT], get_registry: Callable[[], TimerRegistry], *, id: str | None = None
    ) -> None:
        super().__init__(id=id)
        self.capability = capability
        self._get_registry = get_registry
        self.add_function(self.schedule_timer)
        self.add_function(self.list_timers)
        self.add_function(self.cancel_timer)

    def _validate_duration(self, name: str, value: float) -> None:
        cap = self.capability
        if not math.isfinite(value) or value < cap.min_delay_seconds or value > cap.max_delay_seconds:
            raise ModelRetry(
                f'`{name}` must be between {cap.min_delay_seconds:g} and {cap.max_delay_seconds:g} seconds.'
            )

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
        registry = self._get_registry()
        existing = registry.list_timers(conversation_id=cap.conversation_id)
        if len(existing) >= cap.max_timers:
            raise ModelRetry(
                f'Timer limit reached ({cap.max_timers} pending). Cancel an existing timer with `cancel_timer` first.'
            )
        record = registry.schedule(
            prompt=cleaned,
            delay_seconds=initial_delay,
            interval_seconds=interval_seconds,
            max_fires=effective_max_fires,
            conversation_id=cap.conversation_id,
        )
        return _format_scheduled(record)

    async def list_timers(self) -> str:
        """List your pending scheduled timers with their ids, remaining time, and prompts."""
        cap = self.capability
        registry = self._get_registry()
        records = registry.list_timers(conversation_id=cap.conversation_id)
        if not records:
            return 'No pending timers.'
        now = registry.clock()
        return '\n'.join(record.describe(now=now) for record in records)

    async def cancel_timer(self, timer_id: str) -> str:
        """Cancel a pending scheduled timer by its id."""
        cap = self.capability
        registry = self._get_registry()
        if not registry.cancel(timer_id, conversation_id=cap.conversation_id):
            raise ModelRetry(f'No pending timer {timer_id!r}. Call `list_timers` to see active timers.')
        return f'Cancelled timer {timer_id}.'


def _work_name(record: ScheduledTimer) -> str:
    return f'timer {record.id}'


def _format_scheduled(record: ScheduledTimer) -> str:
    delay = format_duration_seconds(record.delay_seconds)
    if record.interval_seconds is not None:
        interval = format_duration_seconds(record.interval_seconds)
        cap_text = f', up to {record.max_fires} times' if record.max_fires is not None else ''
        schedule = f'every {interval} (first in {delay}{cap_text})'
    else:
        schedule = f'in {delay}'
    return f'Scheduled timer {record.id} {schedule}. End your response or continue other work; you will be woken when it fires.'
