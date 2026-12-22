"""Timer registry and wake-up part for the `Timers` capability."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal
from uuid import uuid4

import anyio

from pydantic_ai._enqueue import PendingMessagePriority
from pydantic_ai.framing import register_tag
from pydantic_ai.messages import DataCapabilityPart, ModelSource

register_tag('scheduled_wakeup')

_EnqueuePart = Callable[['TimerFiredPart', PendingMessagePriority], str | None]
"""Callback that enqueues a fired wake-up part into an active run, returning its enqueue ID or `None` if closed."""

_StartTimer = Callable[['ScheduledTimer', Callable[[], Awaitable[None]]], None]
"""Callback that runs a timer's task."""


def format_duration_seconds(seconds: float) -> str:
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


@dataclass(kw_only=True)
class TimerFiredPart(
    DataCapabilityPart[str],
    namespace='timers',
    name='fired',
    tag='scheduled_wakeup',
    attributes=('timer_id', 'fire_count', 'schedule'),
    attribution_only=True,
):
    """A scheduled timer's wake-up message, delivered when the timer fires.

    Data on the user channel in a `<pyai:data kind="timers.fired">` frame naming the timer, with a note that the model
    scheduled it, not the user or the application (`attribution_only`, since the `Timers` instructions already tell
    the model it schedules timers to be woken by them).
    """

    timer_id: str
    """The timer's id."""

    fire_count: int = 1
    """How many times this timer has fired, including this wake-up."""

    schedule: Literal['one_shot', 'recurring'] = 'one_shot'
    """Whether this timer will fire again on its interval (`'recurring'`) or has completed (`'one_shot'`)."""

    def __post_init__(self) -> None:
        # `attribution_only` is only stored when true, and a part saved before the flag existed was sent with the
        # attribution alone, so a loaded part keeps that note rather than one telling the model not to act on it.
        if not self.rendering.attribution_only:
            self.rendering = replace(self.rendering, attribution_only=True)


@dataclass(frozen=True, kw_only=True)
class ScheduledTimer:
    """A pending timer owned by `TimerRegistry`."""

    id: str
    """Short unique timer identifier."""

    prompt: str
    """Message delivered to the agent when the timer fires."""

    delay_seconds: float
    """Initial delay before the first fire, in seconds."""

    interval_seconds: float | None = None
    """Repeat interval in seconds for recurring timers, or `None` for one-shot."""

    max_fires: int | None = None
    """Maximum number of times a recurring timer fires before stopping, or `None` for unlimited."""

    created_at: float
    """Clock timestamp when the timer was scheduled."""

    next_fire_at: float
    """Clock timestamp when the timer will next fire."""

    fire_count: int = 0
    """How many times this timer has fired so far."""

    conversation_id: str | None = None
    """Conversation scope for multi-conversation hosts, or `None` when unscoped."""

    def describe(self, *, now: float) -> str:
        """Render a one-line summary of this timer relative to `now`."""
        remaining = format_duration_seconds(max(0.0, self.next_fire_at - now))
        if self.interval_seconds is not None:
            interval = format_duration_seconds(self.interval_seconds)
            fires = f'{self.fire_count}/{self.max_fires}' if self.max_fires is not None else str(self.fire_count)
            kind = f'recurring every {interval}, fired {fires}'
        else:
            kind = 'one-shot'
        return f'{self.id} (in {remaining}, {kind}): {self.prompt}'


@dataclass
class _ActiveTimer:
    record: ScheduledTimer
    scope: anyio.CancelScope


@dataclass(frozen=True, kw_only=True)
class _RunReceiver:
    enqueue: _EnqueuePart
    dequeue: Callable[[str], bool]
    track: Callable[[ScheduledTimer], None]


@dataclass(frozen=True, kw_only=True)
class TimerRunBinding:
    """Package-internal handle binding an active agent run to a `TimerRegistry`."""

    registry: TimerRegistry
    acknowledge: Callable[[str], None]
    on_settled: Callable[[str, Callable[[], None]], Callable[[], None]]


@dataclass
class _RunState:
    """Package-internal delivery and pending-queue state for a `TimerRegistry`."""

    receivers: dict[str | None, _RunReceiver] = field(default_factory=dict[str | None, _RunReceiver])
    pending: dict[str | None, list[TimerFiredPart]] = field(default_factory=dict[str | None, list[TimerFiredPart]])
    in_flight: dict[str, tuple[str | None, TimerFiredPart]] = field(
        default_factory=dict[str, tuple[str | None, TimerFiredPart]]
    )
    settlers: dict[str, list[Callable[[], None]]] = field(default_factory=dict[str, list[Callable[[], None]]])

    @contextmanager
    def receiving(
        self,
        *,
        conversation_id: str | None,
        enqueue: _EnqueuePart,
        dequeue: Callable[[str], bool],
        track: Callable[[ScheduledTimer], None],
        get_on_wakeup: Callable[[], Callable[[str | None], None] | None],
        held: Collection[str],
    ) -> Generator[None]:
        """Register an active run to receive fired wake-ups for `conversation_id`, draining any already queued.

        A queued wake-up whose `record_id` is in `held`, the wake-ups the run's history already holds, is dropped: an
        earlier run took it into a request and then failed before acknowledging it, so its history carries it on.
        """
        receiver = _RunReceiver(enqueue=enqueue, dequeue=dequeue, track=track)
        self.receivers[conversation_id] = receiver
        queued = self.pending.pop(conversation_id, [])
        for part in queued:
            if part.record_id in held:
                continue
            self.enqueue_or_pend(conversation_id, part, enqueue, priority='asap')
        try:
            yield
        finally:
            # Guard against a later receiver replacing this one for the same conversation_id.
            if self.receivers.get(conversation_id) is receiver:  # pragma: no branch
                del self.receivers[conversation_id]
            # Unacknowledged wake-ups return to pending so a cancelled or failed run does not drop them.
            remaining = [
                (enqueue_id, part) for enqueue_id, (cid, part) in self.in_flight.items() if cid == conversation_id
            ]
            for enqueue_id, part in remaining:
                self.in_flight.pop(enqueue_id, None)
                self.append_pending(conversation_id, part)
            if remaining and (on_wakeup := get_on_wakeup()) is not None:
                on_wakeup(conversation_id)

    def acknowledge(self, enqueue_id: str) -> None:
        """Mark a delivered wake-up part as received by the run."""
        self.in_flight.pop(enqueue_id, None)

    def enqueue_or_pend(
        self,
        conversation_id: str | None,
        part: TimerFiredPart,
        enqueue: _EnqueuePart,
        *,
        priority: PendingMessagePriority,
    ) -> bool:
        enqueue_id = enqueue(part, priority)
        if enqueue_id is not None:
            self.in_flight[enqueue_id] = (conversation_id, part)
            return True
        self.append_pending(conversation_id, part)
        return False

    def append_pending(self, conversation_id: str | None, part: TimerFiredPart) -> None:
        """Append `part` to the pending queue, keeping the highest `fire_count` for the same timer."""
        pending = self.pending.setdefault(conversation_id, [])
        for idx, existing in enumerate(pending):
            if existing.timer_id == part.timer_id:
                if part.fire_count > existing.fire_count:
                    pending[idx] = part
                return
        pending.append(part)

    def drop_pending(self, timer_id: str, *, conversation_id: str | None, all_conversations: bool) -> bool:
        dropped = False
        keys = list(self.pending) if all_conversations else [conversation_id]
        for cid in keys:
            pending = self.pending.get(cid)
            if not pending:
                continue
            kept = [part for part in pending if part.timer_id != timer_id]
            if len(kept) != len(pending):
                dropped = True
                if kept:
                    self.pending[cid] = kept
                else:
                    del self.pending[cid]
        return dropped

    def drop_in_flight(self, timer_id: str | None, *, conversation_id: str | None, all_conversations: bool) -> bool:
        matching = [
            (enqueue_id, cid)
            for enqueue_id, (cid, part) in self.in_flight.items()
            if (timer_id is None or part.timer_id == timer_id) and (all_conversations or cid == conversation_id)
        ]
        for enqueue_id, cid in matching:
            self.in_flight.pop(enqueue_id, None)
            receiver = self.receivers.get(cid)
            # In-flight entries exist only while their conversation's receiver is bound.
            if receiver is not None:  # pragma: no branch
                receiver.dequeue(enqueue_id)
        return bool(matching)

    def on_settled(self, timer_id: str, callback: Callable[[], None]) -> Callable[[], None]:
        """Call `callback` once the timer finishes, fired for the last time or cancelled; returns an unsubscribe."""
        callbacks = self.settlers.setdefault(timer_id, [])
        callbacks.append(callback)

        # Bound to this timer's callbacks, not the registry's state, which an unsubscribe can outlive. Each is called once.
        return partial(callbacks.remove, callback)

    def settle(self, timer_id: str) -> None:
        for callback in tuple(self.settlers.pop(timer_id, ())):
            callback()


class TimerRegistry:
    """In-process owner for scheduled timers and their pending wake-up messages.

    Open with `async with registry.opened():` to run timers across multiple turns (as in a host such as Pax).
    A standalone `Timers()` without an external `TimerRegistry` opens a run-local instance automatically.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
        on_wakeup: Callable[[str | None], None] | None = None,
    ) -> None:
        self.clock = clock
        self.sleep = sleep
        self.on_wakeup = on_wakeup
        self._start: _StartTimer | None = None
        self._active: dict[str, _ActiveTimer] = {}
        self._state = _RunState()

    @property
    def is_open(self) -> bool:
        """Whether the timer task group is currently open."""
        return self._start is not None

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[TimerRegistry]:
        """Run scheduled timers for the lifetime of this context; exiting cancels all pending timers."""
        if self._start is not None:
            raise RuntimeError('`TimerRegistry` is already opened.')
        async with anyio.create_task_group() as group:

            def start(record: ScheduledTimer, run: Callable[[], Awaitable[None]]) -> None:
                async def run_timer() -> None:
                    await run()

                group.start_soon(run_timer, name=f'timer {record.id}')

            self._start = start
            try:
                yield self
            finally:
                self._start = None
                group.cancel_scope.cancel()
        self._active.clear()

    def schedule(
        self,
        *,
        prompt: str,
        delay_seconds: float,
        interval_seconds: float | None = None,
        max_fires: int | None = None,
        conversation_id: str | None = None,
    ) -> ScheduledTimer:
        """Schedule a new one-shot or recurring timer."""
        if self._start is None:
            raise RuntimeError('`TimerRegistry` is not opened; enter `async with registry.opened():` first.')
        now = self.clock()
        timer_id = uuid4().hex[:8]
        # Random 32-bit hex collision guard, also against a cancelled timer not yet settled; unreachable in practice.
        while timer_id in self._active or timer_id in self._state.settlers:  # pragma: no branch
            timer_id = uuid4().hex[:8]  # pragma: no cover
        record = ScheduledTimer(
            id=timer_id,
            prompt=prompt,
            delay_seconds=delay_seconds,
            interval_seconds=interval_seconds,
            max_fires=max_fires,
            created_at=now,
            next_fire_at=now + delay_seconds,
            conversation_id=conversation_id,
        )
        active = _ActiveTimer(record=record, scope=anyio.CancelScope())
        self._active[timer_id] = active
        self._start(record, partial(self._run_timer, active))
        if (receiver := self._state.receivers.get(conversation_id)) is not None:
            receiver.track(record)
        return record

    def list_timers(
        self, *, conversation_id: str | None = None, all_conversations: bool = False
    ) -> tuple[ScheduledTimer, ...]:
        """Return active timers ordered by next fire time."""
        records = [
            active.record
            for active in self._active.values()
            if all_conversations or active.record.conversation_id == conversation_id
        ]
        records.sort(key=lambda record: record.next_fire_at)
        return tuple(records)

    def has_active(self, *, conversation_id: str | None = None) -> bool:
        """Whether at least one timer is pending for `conversation_id`."""
        return any(active.record.conversation_id == conversation_id for active in self._active.values())

    def waiting(self, *, conversation_id: str | None = None) -> bool:
        """Whether at least one fired wake-up is queued for `conversation_id`."""
        return bool(self._state.pending.get(conversation_id))

    def cancel(self, timer_id: str, *, conversation_id: str | None = None, all_conversations: bool = False) -> bool:
        """Cancel a pending timer and drop any queued or unacknowledged wake-up for it; returns `True` if matched."""
        matched = False
        active = self._active.get(timer_id)
        if active is not None and (all_conversations or active.record.conversation_id == conversation_id):
            del self._active[timer_id]
            active.scope.cancel()
            matched = True
        if self._state.drop_pending(timer_id, conversation_id=conversation_id, all_conversations=all_conversations):
            matched = True
        if self._state.drop_in_flight(timer_id, conversation_id=conversation_id, all_conversations=all_conversations):
            matched = True
        return matched

    def cancel_all(self, *, conversation_id: str | None = None, all_conversations: bool = False) -> int:
        """Cancel all pending timers and drop queued/in-flight wake-ups for `conversation_id`; returns active timers cancelled."""
        matching = [
            timer_id
            for timer_id, active in self._active.items()
            if all_conversations or active.record.conversation_id == conversation_id
        ]
        for timer_id in matching:
            self.cancel(timer_id, all_conversations=True)
        if all_conversations:
            self._state.pending.clear()
        else:
            self._state.pending.pop(conversation_id, None)
        self._state.drop_in_flight(None, conversation_id=conversation_id, all_conversations=all_conversations)
        return len(matching)

    async def _run_timer(self, active: _ActiveTimer) -> None:
        timer_id = active.record.id
        try:
            with active.scope:
                while True:
                    wait = max(0.0, active.record.next_fire_at - self.clock())
                    await self.sleep(wait)
                    # Guard if cancelled concurrently with sleep returning.
                    if self._active.get(timer_id) is not active:  # pragma: no cover
                        return
                    fire_count = active.record.fire_count + 1
                    interval = active.record.interval_seconds
                    will_repeat = interval is not None and (
                        active.record.max_fires is None or fire_count < active.record.max_fires
                    )
                    part = TimerFiredPart(
                        content=active.record.prompt,
                        source=ModelSource('timers'),
                        timer_id=timer_id,
                        fire_count=fire_count,
                        schedule='recurring' if will_repeat else 'one_shot',
                    )
                    conversation_id = active.record.conversation_id
                    if will_repeat:
                        assert interval is not None
                        active.record = replace(
                            active.record,
                            fire_count=fire_count,
                            next_fire_at=self.clock() + interval,
                        )
                    else:
                        self._active.pop(timer_id, None)
                    self._deliver(conversation_id, part)
                    if not will_repeat:
                        return
        finally:
            if self._active.get(timer_id) is active:
                self._active.pop(timer_id, None)
            self._state.settle(timer_id)

    def _deliver(self, conversation_id: str | None, part: TimerFiredPart) -> None:
        receiver = self._state.receivers.get(conversation_id)
        if receiver is not None and self._state.enqueue_or_pend(
            conversation_id, part, receiver.enqueue, priority='when_idle'
        ):
            return
        if receiver is None:
            self._state.append_pending(conversation_id, part)
        if self.on_wakeup is not None:
            self.on_wakeup(conversation_id)


@contextmanager
def bind_timer_run(
    registry: TimerRegistry,
    *,
    conversation_id: str | None,
    enqueue: _EnqueuePart,
    dequeue: Callable[[str], bool],
    track: Callable[[ScheduledTimer], None],
    start: _StartTimer | None = None,
    held: Collection[str] = (),
) -> Generator[TimerRunBinding]:
    """Attach an active run to `registry`; drains queued wake-ups as `'asap'` and live fires as `'when_idle'`.

    `track` is called with each timer scheduled for the conversation while bound. With `start`, the run runs an
    unopened `registry`'s timers. `held` is the `record_id` of each wake-up the run's history already holds, which
    is not queued again.
    """
    state = registry._state  # pyright: ignore[reportPrivateUsage]
    if start is not None:
        registry._start = start  # pyright: ignore[reportPrivateUsage]
    try:
        with state.receiving(
            conversation_id=conversation_id,
            enqueue=enqueue,
            dequeue=dequeue,
            track=track,
            get_on_wakeup=lambda: registry.on_wakeup,
            held=held,
        ):
            yield TimerRunBinding(registry=registry, acknowledge=state.acknowledge, on_settled=state.on_settled)
    finally:
        if start is not None:
            registry._start = None  # pyright: ignore[reportPrivateUsage]
