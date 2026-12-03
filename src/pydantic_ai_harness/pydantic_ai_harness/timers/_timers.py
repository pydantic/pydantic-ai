"""Timer registry and wake-up part for the `Timers` capability."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from typing import Literal
from uuid import uuid4
from weakref import WeakKeyDictionary

import anyio
import anyio.abc

from pydantic_ai._enqueue import PendingMessage, PendingMessagePriority, PendingMessageQueue
from pydantic_ai.framing import register_tag
from pydantic_ai.messages import DataCapabilityPart, ModelSource

register_tag('scheduled_wakeup')

_EnqueuePart = Callable[['TimerFiredPart', PendingMessagePriority], str | None]
"""Callback that enqueues a fired wake-up part into an active run, returning its enqueue ID or `None` if closed."""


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
):
    """A scheduled timer's wake-up message, delivered when the timer fires.

    Data on the user channel in a `<scheduled_wakeup>` tag naming the timer, with a note that the model scheduled it,
    not the user or the application.
    """

    timer_id: str
    """The timer's id."""

    fire_count: int = 1
    """How many times this timer has fired, including this wake-up."""

    schedule: Literal['one_shot', 'recurring'] = 'one_shot'
    """Whether this timer will fire again on its interval (`'recurring'`) or has completed (`'one_shot'`)."""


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


@dataclass(frozen=True, kw_only=True)
class TimerRunBinding:
    """Package-internal handle binding an active agent run to a `TimerRegistry`."""

    registry: TimerRegistry
    acknowledge: Callable[[str], None]
    wait_for_change: Callable[[Sequence[PendingMessage] | None], Awaitable[None]]


def _threadsafe_event_setter(event: anyio.Event) -> Callable[[], None]:
    try:
        loop = asyncio.get_running_loop()
    # Non-asyncio backends (such as Trio) have no running asyncio loop; set the event directly.
    except RuntimeError:  # pragma: no cover
        return event.set

    def _set() -> None:
        # Closed-loop guard for callbacks invoked during shutdown after loop teardown.
        if not loop.is_closed():  # pragma: no branch
            loop.call_soon_threadsafe(event.set)

    return _set


@dataclass
class _RunState:
    """Package-internal delivery, pending-queue, and waiter state for a `TimerRegistry`."""

    receivers: dict[str | None, _RunReceiver] = field(default_factory=dict[str | None, _RunReceiver])
    pending: dict[str | None, list[TimerFiredPart]] = field(default_factory=dict[str | None, list[TimerFiredPart]])
    in_flight: dict[str, tuple[str | None, TimerFiredPart]] = field(
        default_factory=dict[str, tuple[str | None, TimerFiredPart]]
    )
    waiters: dict[str | None, list[anyio.Event]] = field(default_factory=dict[str | None, list[anyio.Event]])

    @contextmanager
    def receiving(
        self,
        *,
        conversation_id: str | None,
        enqueue: _EnqueuePart,
        dequeue: Callable[[str], bool],
        get_on_wakeup: Callable[[], Callable[[str | None], None] | None],
    ) -> Generator[None]:
        """Register an active run to receive fired wake-ups for `conversation_id`, draining any already queued."""
        receiver = _RunReceiver(enqueue=enqueue, dequeue=dequeue)
        self.receivers[conversation_id] = receiver
        queued = self.pending.pop(conversation_id, [])
        for part in queued:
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

    async def wait_for_change(
        self,
        *,
        conversation_id: str | None = None,
        pending_messages: Sequence[PendingMessage] | None = None,
    ) -> None:
        """Suspend until a timer fires/cancels or a message is appended to `pending_messages`."""
        event = anyio.Event()
        waiters = self.waiters.setdefault(conversation_id, [])
        waiters.append(event)
        try:
            with ExitStack() as stack:
                # `RunContext.pending_messages` is always a `PendingMessageQueue` during a live run.
                if isinstance(pending_messages, PendingMessageQueue):  # pragma: no branch
                    stack.enter_context(pending_messages.watch_append(_threadsafe_event_setter(event)))
                    # Guard the narrow race where a message arrives before `watch_append` registers.
                    if pending_messages:  # pragma: no cover
                        return
                await event.wait()
        finally:
            waiters.remove(event)
            # Only one run per conversation waits at a time in normal usage.
            if not waiters:  # pragma: no branch
                self.waiters.pop(conversation_id, None)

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

    def notify_waiters(self, conversation_id: str | None) -> None:
        for event in list(self.waiters.get(conversation_id, ())):
            event.set()


_RUN_STATES: WeakKeyDictionary[TimerRegistry, _RunState] = WeakKeyDictionary()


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
        self._task_group: anyio.abc.TaskGroup | None = None
        self._active: dict[str, _ActiveTimer] = {}
        self._state = _RunState()
        _RUN_STATES[self] = self._state

    @property
    def is_open(self) -> bool:
        """Whether the timer task group is currently open."""
        return self._task_group is not None

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[TimerRegistry]:
        """Run scheduled timers for the lifetime of this context; exiting cancels all pending timers."""
        if self._task_group is not None:
            raise RuntimeError('`TimerRegistry` is already opened.')
        async with anyio.create_task_group() as group:
            self._task_group = group
            try:
                yield self
            finally:
                self._task_group = None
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
        if self._task_group is None:
            raise RuntimeError('`TimerRegistry` is not opened; enter `async with registry.opened():` first.')
        now = self.clock()
        timer_id = uuid4().hex[:8]
        # Random 32-bit hex collision guard; unreachable under normal timer counts.
        while timer_id in self._active:  # pragma: no cover
            timer_id = uuid4().hex[:8]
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
        self._task_group.start_soon(self._run_timer, timer_id, name=f'timer {timer_id}')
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
            self._state.notify_waiters(active.record.conversation_id)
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

    async def _run_timer(self, timer_id: str) -> None:
        active = self._active.get(timer_id)
        # Guard if cancelled before the scheduled task starts running.
        if active is None:  # pragma: no cover
            return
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

    def _deliver(self, conversation_id: str | None, part: TimerFiredPart) -> None:
        receiver = self._state.receivers.get(conversation_id)
        if receiver is not None and self._state.enqueue_or_pend(
            conversation_id, part, receiver.enqueue, priority='when_idle'
        ):
            self._state.notify_waiters(conversation_id)
            return
        if receiver is None:
            self._state.append_pending(conversation_id, part)
        self._state.notify_waiters(conversation_id)
        if self.on_wakeup is not None:
            self.on_wakeup(conversation_id)


@contextmanager
def bind_timer_run(
    registry: TimerRegistry,
    *,
    conversation_id: str | None,
    enqueue: _EnqueuePart,
    dequeue: Callable[[str], bool],
) -> Generator[TimerRunBinding]:
    """Attach an active run to `registry`; drains queued wake-ups as `'asap'` and live fires as `'when_idle'`."""
    state = _RUN_STATES[registry]
    with state.receiving(
        conversation_id=conversation_id,
        enqueue=enqueue,
        dequeue=dequeue,
        get_on_wakeup=lambda: registry.on_wakeup,
    ):
        yield TimerRunBinding(
            registry=registry,
            acknowledge=state.acknowledge,
            wait_for_change=lambda pending_messages: state.wait_for_change(
                conversation_id=conversation_id, pending_messages=pending_messages
            ),
        )
