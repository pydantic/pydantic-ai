"""Tracking work that outlives the step that started it, through [`RunContext.in_flight`][pydantic_ai.tools.RunContext.in_flight].

See [Work that outlives a step](../capabilities/custom.md#in-flight-work).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeAlias

import anyio
from typing_extensions import TypeVar

from pydantic_graph import End

from . import _durable_replay, _utils
from ._enqueue import PendingMessageQueue, run_queue
from ._instrumentation import record_uncaught_errors
from .exceptions import UserError
from .messages import AgentStreamEvent, CapabilityEvent
from .output import PendingModelResponse
from .tools import DeferredToolRequests

if TYPE_CHECKING:
    from . import _agent_graph
    from ._run_context import RunContext
    from .result import FinalResult

__all__ = (
    'InFlightOnEnd',
    'InFlightWorkState',
    'InFlightWorkPhase',
    'InFlightWork',
    'InFlightWorkSnapshot',
    'InFlightWorkEvent',
    'InFlightRegistry',
)

T = TypeVar('T', default=Any)

InFlightOnEnd: TypeAlias = Literal['drain', 'cancel', 'detach']
"""What happens to live work when the run ends.

- `'drain'`: for work whose result belongs to this run. The run waits for it: when the run ends with output,
    until content has been queued or all draining work has finished, so the model gets another turn on what
    was queued; when the run pauses with [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] or a
    [`PendingModelResponse`][pydantic_ai.output.PendingModelResponse], until all of it has. While it runs, an
    output tool call doesn't end the run: it's refused, and the model gives its output again once it has the
    work's result (see [`end_strategy`](../output.md#parallel-output-tool-calls)).
- `'cancel'`: for best-effort work that is worthless once the run is over. The run cancels it when it ends.
- `'detach'`: for work that lives in a resource that outlives the run, like a shell job, a process in a
    workspace that is kept, or a task an application-owned object runs. The run lists it while it lives, but
    never waits for it or cancels it.

A run that ends with an error, is cancelled, times out or hits a usage limit cancels all work except `'detach'`
work.

A durable run that waits for an external event the engine records, such as an answer to a
[`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler that takes a resume token,
applies `on_end` at the wait as well. It cancels `'cancel'` work before it waits. It keeps `'drain'` work running
through the wait and goes on as soon as the answer arrives, without waiting for that work: its result still reaches a
later request, as the run waits for it before it ends. It leaves `'detach'` work alone.
"""

InFlightWorkState: TypeAlias = Literal['running', 'succeeded', 'failed', 'cancelled']
"""Where a piece of in-flight work is in its life."""

InFlightWorkPhase: TypeAlias = Literal['started', 'settled', 'draining', 'drained']
"""What an [`InFlightWorkEvent`][pydantic_ai.in_flight.InFlightWorkEvent] reports.

- `'started'`: a piece of work was started or registered.
- `'settled'`: a piece of work finished, failed or was cancelled.
- `'draining'`: the run is waiting for its `'drain'` work: as it's about to end, or before the request after an
    output tool call it refused a second time in a row while that work ran.
- `'drained'`: the run stopped waiting.
"""


@dataclass(frozen=True, kw_only=True)
class InFlightWorkSnapshot:
    """The state of a piece of in-flight work at the time an [`InFlightWorkEvent`][pydantic_ai.in_flight.InFlightWorkEvent] was emitted."""

    id: str
    """The work's ID, unique among the run's live work."""
    kind: str
    """The kind of work, such as `'background_tool'`."""
    name: str
    """A name for the work, for display."""
    on_end: InFlightOnEnd
    """What happens to the work when the run ends."""
    durable: bool
    """Whether a durable execution engine records the work's result on its own."""
    state: InFlightWorkState
    """Where the work was in its life."""
    abandoned: bool = False
    """Whether the work was cancelled and didn't stop within its `cancel_timeout`, so its task was still running."""


@dataclass(repr=False, kw_only=True)
class InFlightWorkEvent(CapabilityEvent, namespace='in_flight', name='work'):
    """Reports in-flight work starting and settling, and the run waiting for it before it ends.

    A UI can show that the agent is still working from `live`, without knowing which capability started the
    work. Emitted by the run itself, so its `capability_id` is `None`.
    """

    phase: InFlightWorkPhase
    """What happened."""
    work: tuple[InFlightWorkSnapshot, ...]
    """The work it happened to: the piece that started or settled, or the `'drain'` work the run waits for.

    For `'draining'`, the work the run starts waiting for; for `'drained'`, all the work it waited for, including
    draining work started while it waited.
    """
    live: int
    """How many pieces of work were live afterwards, of any `on_end`."""


class InFlightWork(Generic[T]):
    """A handle on a piece of work that outlives the step that started it.

    Returned by [`InFlightRegistry.start()`][pydantic_ai.in_flight.InFlightRegistry.start] and
    [`InFlightRegistry.register()`][pydantic_ai.in_flight.InFlightRegistry.register]; don't create one yourself.
    """

    def __init__(
        self,
        *,
        id: str,
        kind: str,
        name: str,
        on_end: InFlightOnEnd,
        durable: bool,
        task: asyncio.Task[T] | None,
        cancel: Callable[[], None] | None,
        on_settled: Callable[[InFlightWork[Any], BaseException | None], None],
        cancel_timeout: float | None = None,
    ) -> None:
        self.id = id
        """The work's ID, unique among the run's live work: usually the tool call or task ID it belongs to."""
        self.kind = kind
        """The kind of work, such as `'background_tool'`, to tell different producers' work apart."""
        self.name = name
        """A name for the work, for display."""
        self._on_end: InFlightOnEnd = on_end
        self.durable = durable
        """Whether a durable execution engine records the work's result on its own, as an activity, step or task.

        Recorded on the handle and in events; the run doesn't act on it yet.
        """
        self._state: InFlightWorkState = 'running'
        self._task = task
        self._cancel = cancel
        self._on_settled = on_settled
        # The registry runs on asyncio only, and sets its events from loop callbacks, outside any task.
        self._done = asyncio.Event()  # noqa: TID251
        self._value: _utils.Option[T] = None
        self._error: BaseException | None = None
        self._cancel_timeout = cancel_timeout
        self._abandon_timer: asyncio.TimerHandle | None = None
        self._abandoned_task: asyncio.Task[T] | None = None
        if task is not None:
            task.add_done_callback(self._task_done)

    @property
    def on_end(self) -> InFlightOnEnd:
        """What happens to the work when the run ends, fixed when it was started or registered."""
        return self._on_end

    @property
    def state(self) -> InFlightWorkState:
        """Where the work is in its life."""
        return self._state

    @property
    def abandoned(self) -> bool:
        """Whether the work was cancelled and didn't stop within its `cancel_timeout`, and its task is still running.

        The work settled as cancelled when the timeout passed, so nothing waits for it any more. It stops being
        abandoned once its task stops, and whatever the task returns or raises then is dropped.
        """
        return self._abandoned_task is not None and not self._abandoned_task.done()

    async def wait(self) -> None:
        """Wait until the work has settled: finished, failed or been cancelled. Never raises the work's error.

        Work started with [`start()`][pydantic_ai.in_flight.InFlightRegistry.start] that waits for itself never
        returns.
        """
        await self._done.wait()

    async def result(self) -> T:
        """Wait until the work has settled, and return its result.

        Work that was [registered][pydantic_ai.in_flight.InFlightRegistry.register] has no result, so this
        returns `None` for it.

        Raises:
            BaseException: The error the work failed with.
            asyncio.CancelledError: If the work was cancelled, as awaiting a cancelled task does.
        """
        await self._done.wait()
        if self._value is not None:
            return self._value.value
        if self._error is not None:
            raise self._error
        raise asyncio.CancelledError(f'In-flight work {self.id!r} was cancelled.')

    def cancel(self) -> None:
        """Cancel the work, if it's still running.

        Work run by [`start()`][pydantic_ai.in_flight.InFlightRegistry.start] has its task cancelled, and
        settles once the task has stopped, or once its `cancel_timeout` has passed. Registered work has the
        `cancel` callback it was registered with called, and settles as cancelled right away, even if the
        callback raises.
        """
        if self._state != 'running':
            return
        if self._task is not None:
            if self._abandon_timer is not None:
                # Already cancelled: another cancellation could cut short the cleanup the work is still doing.
                return
            self._task.cancel()
            if self._cancel_timeout is not None:
                self._abandon_timer = self._task.get_loop().call_later(self._cancel_timeout, self._abandon)
            return
        try:
            if self._cancel is not None:
                self._cancel()
        finally:
            self._finish('cancelled')

    def _finish(
        self, state: InFlightWorkState, *, value: _utils.Option[T] = None, error: BaseException | None = None
    ) -> None:
        if self._state != 'running':
            return
        self._state = state
        self._value = value
        self._error = error
        self._task = None
        if self._abandon_timer is not None:
            self._abandon_timer.cancel()
            self._abandon_timer = None
        self._done.set()
        self._on_settled(self, error)

    def _abandon(self) -> None:
        """Stop waiting for a cancelled task that is still running past its `cancel_timeout`."""
        self._abandon_timer = None
        task = self._task
        assert task is not None  # `_finish` cancels the timer.
        if task.done():
            # It stopped in time, and `_task_done` is about to settle it with what it ended with.
            return
        # Held so the task isn't garbage-collected while it runs.
        self._abandoned_task = task
        _abandoned_tasks.add(task)
        task.add_done_callback(_abandoned_tasks.discard)
        self._finish('cancelled')

    def _task_done(self, task: asyncio.Task[T]) -> None:
        # An abandoned task's late outcome is dropped, so the handle stops holding it.
        self._abandoned_task = None
        if task.cancelled():
            # Reading the outcome releases the `CancelledError` the task keeps, whose traceback holds its frames.
            with suppress(asyncio.CancelledError):
                task.exception()
            self._finish('cancelled')
        elif (error := task.exception()) is not None:
            self._finish('failed', error=error)
        else:
            self._finish('succeeded', value=_utils.Some(task.result()))


_abandoned_tasks: set[asyncio.Task[Any]] = set()
"""The tasks of abandoned work that are still running."""

_current_work: ContextVar[tuple[list[InFlightWork[Any]], ...]] = ContextVar('_current_in_flight_work', default=())
"""The started work the current task runs, outermost first, inherited by the tasks that work starts.

Each entry holds the handle once `start()` has it, which under an eager task factory is only after the task
first ran.
"""


async def _call(fn: Callable[[], Awaitable[T]], started: list[InFlightWork[Any]]) -> T:
    _current_work.set((*_current_work.get(), started))
    return await fn()


def _check_on_loop(method: str, agent_loop: asyncio.AbstractEventLoop | None) -> asyncio.AbstractEventLoop:
    """`agent_loop`, the loop running the agent, if it's running this call: the registry isn't safe to touch from elsewhere."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        try:
            anyio.get_current_task()
        except RuntimeError:
            pass
        else:
            # Running on another async backend, which the registry's tasks and events don't support.
            raise UserError(
                f'`ctx.in_flight.{method}()` requires the asyncio event loop and is not supported under other async '
                'backends, such as Trio.'
            ) from None
    else:
        if loop is agent_loop:
            return loop
    # A thread without an event loop, or another event loop, like one a sync tool started in its worker thread.
    raise UserError(
        f'`ctx.in_flight.{method}()` must be called from the event loop running the agent, such as from an async '
        'tool or a capability hook.'
    )


def _snapshot(work: InFlightWork[Any]) -> InFlightWorkSnapshot:
    return InFlightWorkSnapshot(
        id=work.id,
        kind=work.kind,
        name=work.name,
        on_end=work.on_end,
        durable=work.durable,
        state=work.state,
        abandoned=work.abandoned,
    )


_waiting_registry: ContextVar[tuple[InFlightRegistry, RunContext[Any]] | None] = ContextVar(
    '_waiting_in_flight_registry', default=None
)
"""The registry and context of the run whose capability hooks are resolving deferred tool calls, which may wait for an
external event."""

_NO_DRAIN_AFTER_DURABLE_WAIT_PATCH = 'pydantic_ai.in_flight.no_drain_after_durable_wait'
"""The replay patch for a durable wait going on without waiting for `'drain'` work: a run recorded before it waited."""


@contextmanager
def external_waits_apply_on_end(registry: InFlightRegistry | None, ctx: RunContext[Any]) -> Generator[None]:
    """Make a durable wait for an external event inside apply the `on_end` of `registry`'s work."""
    token = _waiting_registry.set(None if registry is None else (registry, ctx))
    try:
        yield
    finally:
        _waiting_registry.reset(token)


@asynccontextmanager
async def durable_wait_scope() -> AsyncGenerator[None]:
    """Apply the `on_end` of the waiting run's work around a wait for an external event that a durable engine records."""
    waiting = _waiting_registry.get()
    if waiting is None:
        yield
        return
    registry, ctx = waiting
    async with registry._durable_wait(ctx):  # pyright: ignore[reportPrivateUsage]
        yield


class InFlightRegistry:
    """The run's registry of work that outlives the step that started it, available as [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight].

    Work goes in either way:

    - [`start()`][pydantic_ai.in_flight.InFlightRegistry.start] runs a coroutine as a task the run owns.
    - [`register()`][pydantic_ai.in_flight.InFlightRegistry.register] tracks work something else runs, like a
        process, until you [`settle()`][pydantic_ai.in_flight.InFlightRegistry.settle] it. By default the run
        only lists that work, since it usually outlives the run.

    Each run has its own registry, which a run started from inside it doesn't share. Call its methods from the
    event loop running the agent, such as from an async tool or a capability hook.
    """

    def __init__(self, event_stream_buffer: list[AgentStreamEvent]) -> None:
        """Created by the run; don't create one yourself."""
        self._event_stream_buffer = event_stream_buffer
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            # Not on asyncio, which runs need, so every call raises.
            self._loop = None
        self._live: dict[str, InFlightWork[Any]] = {}
        self._started: set[InFlightWork[Any]] = set()
        self._failures: list[BaseException] = []
        self._changed = asyncio.Event()  # noqa: TID251  (set from loop callbacks, see `_done`)
        self._closed = False
        self._in_wait: list[list[InFlightWork[Any]]] = []
        """The work inside a durable wait, or waiting for work that is, as `start()` holders, once per wait."""
        self._starting: set[str] = set()
        """The IDs of work `start()` is adding, which an eager task factory may run before it's added."""
        self._waited: dict[InFlightWork[Any], None] | None = None
        """While the run waits, the draining work it waited for, including work started during the wait."""
        self._hold_next_request = False
        """Whether the step refused an output a second time in a row for the same work, with nothing queued yet.

        The request after it then waits as the run's end does, so the model's next turn brings what arrived rather
        than another chance at the same refusal.
        """
        self._refused_for: frozenset[str] | None = None
        """The work the last step's output was refused for, with nothing queued, if it was."""

    def start(
        self,
        fn: Callable[[], Awaitable[T]],
        /,
        *,
        kind: str,
        name: str,
        id: str,
        on_end: Literal['drain', 'cancel'] = 'drain',
        durable: bool = False,
        cancel_timeout: float | None = None,
    ) -> InFlightWork[T]:
        """Run `fn()` as a task the run owns, and track it.

        `fn` delivers its own results, usually by calling [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue].
        An error `fn` raises ends the run once the step that's running when it fails has finished, or while the
        run waits for the work to end, so catch the errors the model should hear about and enqueue them instead.
        The run's node error hooks don't see the error, and an error raised after the run's last step is not
        raised at all. If several pieces of work fail, only the first error is raised.
        When the run ends, it cancels the work it doesn't wait for and waits for it to stop, which nothing,
        not even the run's `timeout=`, cuts short: `fn` must let cancellation stop it, or the run never returns.
        Pass `cancel_timeout` when `fn` may not, such as when it calls code you don't control.

        Args:
            fn: The work to run, called with no arguments.
            kind: The kind of work, such as `'background_tool'`, to tell different producers' work apart.
            name: A name for the work, for display.
            id: The work's ID, unique among the run's live work. Make it deterministic, such as the ID of the
                tool call that starts the work, so the same work gets the same ID when a run is replayed.
            on_end: What happens to the work when the run ends: `'drain'` waits for it, `'cancel'` cancels it.
                Work that should outlive the run isn't the run's to own: run it yourself and
                [`register()`][pydantic_ai.in_flight.InFlightRegistry.register] it, which detaches it by default.
            durable: Whether a durable execution engine records the work's result on its own, as an activity,
                step or task. The run doesn't act on it yet.
            cancel_timeout: How long, in seconds, to wait for the work to stop once it's cancelled, whether by
                [`cancel()`][pydantic_ai.in_flight.InFlightWork.cancel] or as the run ends. Past it, the work
                settles as cancelled and is [`abandoned`][pydantic_ai.in_flight.InFlightWork.abandoned]: nothing
                waits for it any more, and its task keeps running until it stops. `None` waits however long it takes.

        Returns:
            A handle on the work.

        Raises:
            UserError: If the run has ended, live work already has this `id`, `on_end` is `'detach'`, or this
                isn't called from the event loop running the agent.
        """
        if on_end not in ('drain', 'cancel'):
            raise UserError(
                f'`ctx.in_flight.start()` takes `on_end` of `drain` or `cancel`, not {on_end!r}: the run owns the work '
                'it starts. Run work that should outlive the run yourself, and `register()` it.'
            )
        self._check_can_add(id, 'start')
        loop = _check_on_loop('start', self._loop)
        started: list[InFlightWork[Any]] = []
        # Reserved until the work is added, as an eager task factory runs `fn` inside `create_task()`.
        self._starting.add(id)
        try:
            task = loop.create_task(_call(fn, started), name=f'in_flight {kind} {id}')
            work = InFlightWork[T](
                id=id,
                kind=kind,
                name=name,
                on_end=on_end,
                durable=durable,
                task=task,
                cancel=None,
                on_settled=self._settled,
                cancel_timeout=cancel_timeout,
            )
            started.append(work)
            self._started.add(work)
            self._add(work)
        finally:
            self._starting.discard(id)
        return work

    def register(
        self,
        *,
        kind: str,
        name: str,
        id: str,
        on_end: InFlightOnEnd = 'detach',
        durable: bool = False,
        cancel: Callable[[], None] | None = None,
    ) -> InFlightWork[None]:
        """Track work that something else runs, such as a process or a task another object owns.

        Call [`settle()`][pydantic_ai.in_flight.InFlightRegistry.settle] when it has finished. The work delivers
        its own results, as with [`start()`][pydantic_ai.in_flight.InFlightRegistry.start], but an error it
        settles with doesn't end the run.

        Work that something else owns usually lives in a resource that outlives the run, so by default the run
        only lists it. Pass `on_end='drain'` when its result belongs to this run, or `on_end='cancel'` when it's
        worthless once the run is over.

        Args:
            kind: The kind of work, such as `'shell_job'`, to tell different producers' work apart.
            name: A name for the work, for display.
            id: The work's ID, unique among the run's live work. Make it deterministic, such as the ID of the
                tool call that starts the work.
            on_end: What happens to the work when the run ends: by default nothing, as it's `'detach'`. See
                [`InFlightOnEnd`][pydantic_ai.in_flight.InFlightOnEnd].
            durable: Whether a durable execution engine records the work's result on its own, as an activity,
                step or task. The run doesn't act on it yet.
            cancel: Stops the work, when the run or a call to
                [`InFlightWork.cancel()`][pydantic_ai.in_flight.InFlightWork.cancel] cancels it. Without one,
                cancelling the work only stops tracking it. If it raises when the run cancels the work, the run
                still cancels its other work, then raises the error, unless the run is failing or being cancelled
                anyway, in which case the caller gets that instead.

        Returns:
            A handle on the work.

        Raises:
            UserError: If the run has ended, live work already has this `id`, or this isn't called from the event
                loop running the agent.
        """
        self._check_can_add(id, 'register')
        _check_on_loop('register', self._loop)
        work = InFlightWork[None](
            id=id,
            kind=kind,
            name=name,
            on_end=on_end,
            durable=durable,
            task=None,
            cancel=cancel,
            on_settled=self._settled,
        )
        self._add(work)
        return work

    def settle(self, work: InFlightWork[None], *, error: BaseException | None = None) -> None:
        """Record that [registered][pydantic_ai.in_flight.InFlightRegistry.register] work has finished.

        Settling work that has already settled, for example because it was cancelled, does nothing. Once the run
        has ended, only `'detach'` work is left, and it can be settled from anywhere, like a later run's event loop.

        Args:
            work: The handle `register()` returned.
            error: The error the work failed with, if it failed.

        Raises:
            UserError: If `work` was started with `start()`, which settles it when its coroutine finishes, or this
                isn't called from the event loop running the agent, unless the run has ended and `work` is `'detach'`
                work. From another thread, schedule the call on that loop: capture it with
                `asyncio.get_running_loop()` where you registered the work, and call
                `loop.call_soon_threadsafe(ctx.in_flight.settle, work)`.
        """
        if not (self._closed and work.on_end == 'detach'):
            # Once the run has ended, its loop may be gone, and nothing else touches its detached work. The run's
            # other work is still being stopped on that loop as it ends.
            _check_on_loop('settle', self._loop)
        if work in self._started:
            raise UserError(
                f'In-flight work {work.id!r} was started with `start()`, so it settles when its coroutine finishes.'
            )
        if error is None:
            work._finish('succeeded', value=_utils.Some(None))  # pyright: ignore[reportPrivateUsage]
        else:
            work._finish('failed', error=error)  # pyright: ignore[reportPrivateUsage]

    def live(self, *, kind: str | None = None) -> tuple[InFlightWork[Any], ...]:
        """The work that hasn't settled yet, of every `on_end`, oldest first.

        Args:
            kind: Only list work of this kind.

        Raises:
            UserError: If this isn't called from the event loop running the agent, which changes the live work.
        """
        _check_on_loop('live', self._loop)
        return tuple(work for work in self._live.values() if kind is None or work.kind == kind)

    async def wait_idle(self, *, kind: str | None = None) -> None:
        """Wait until all live work, except `'detach'` work, has settled. Never raises the work's errors.

        Called from work started with [`start()`][pydantic_ai.in_flight.InFlightRegistry.start] that this would
        wait for, it waits for itself and never returns: pass a `kind` that excludes it.

        Args:
            kind: Only wait for work of this kind.

        Raises:
            UserError: If this isn't called from the event loop running the agent.
        """
        _check_on_loop('wait_idle', self._loop)
        while any(work.on_end != 'detach' for work in self.live(kind=kind)):
            await self._changed.wait()

    def _check_can_add(self, id: str, method: str) -> None:
        if self._closed:
            raise UserError(f'`ctx.in_flight.{method}()` is not available because the agent run has ended.')
        if id in self._live or id in self._starting:
            raise UserError(
                f'In-flight work {id!r} is already running in this run; give each piece of work its own `id`.'
            )

    def _add(self, work: InFlightWork[Any]) -> None:
        self._live[work.id] = work
        if self._waited is not None and work.on_end == 'drain':
            self._waited[work] = None
        self._emit('started', (work,))

    def _settled(self, work: InFlightWork[Any], error: BaseException | None) -> None:
        del self._live[work.id]
        if work in self._started:
            self._started.discard(work)
            if error is not None:
                self._failures.append(error)
        self._emit('settled', (work,))
        self._notify()

    def _notify_from(self, loop: asyncio.AbstractEventLoop) -> None:
        """`_notify` on `loop`, from wherever content was queued, as `enqueue` may be called from another thread."""
        try:
            on_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            # A thread with no event loop running, like a sync tool's worker thread.
            on_loop = False
        if on_loop:
            # Directly, since not every event loop has `call_soon_threadsafe`, and one that runs on a pool of
            # threads, like Temporal's workflow loop, can't be recognized by its thread.
            self._notify()
        else:
            loop.call_soon_threadsafe(self._notify)

    def _notify(self) -> None:
        """Wake whoever waits for work to settle or content to be queued, so they check again."""
        self._changed.set()
        self._changed = asyncio.Event()  # noqa: TID251  (set from loop callbacks, see `_done`)

    def _emit(self, phase: InFlightWorkPhase, works: Sequence[InFlightWork[Any]]) -> None:
        # Nothing streams events once the run has ended.
        if not self._closed:
            self._event_stream_buffer.append(
                InFlightWorkEvent(phase=phase, work=tuple(_snapshot(work) for work in works), live=len(self._live))
            )

    def _raise_failure(self) -> None:
        if self._failures:
            raise self._failures.pop(0)

    def _draining(self) -> list[InFlightWork[Any]]:
        return [work for work in self._live.values() if work.on_end == 'drain']

    def _record_refusal(self, work_ids: frozenset[str] | None) -> None:
        """Record what a step that processed tool calls refused an output for, `None` if it refused none.

        A refusal while work the step before was refused for is still pending holds the next request until work
        queues a result or finishes: the model already had a turn to do something else, and refusals are free, so
        another would be an unbounded retry loop. Work it started or replaced since doesn't lift the hold.
        """
        self._hold_next_request = (
            work_ids is not None and self._refused_for is not None and not work_ids.isdisjoint(self._refused_for)
        )
        self._refused_for = work_ids

    async def _after_step(
        self,
        ctx: RunContext[Any],
        result: _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]],
    ) -> _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]]:
        """Raise the error of failed work, and apply the end rule when the step ends the run.

        Runs after every capability hook of the step and before the pending messages are drained, so the drain
        handles content the work queued while the run waited, as it does any content queued when a run ends.
        The request after a second refusal in a row of an output while the same work ran waits the same way, so the
        model's next turn brings the work's result instead of the same refusal.
        """
        self._raise_failure()
        hold, self._hold_next_request = self._hold_next_request, False
        if not (isinstance(result, End) or hold) or not (waiting := self._draining()):
            return self._release_after_hold(run_queue(ctx), hold, result)
        # A pause hands control back to the caller without another model request, so no later step would take
        # a result that arrives after it. Ending with output, the model gets another turn as soon as content has
        # been queued, which work that keeps running after reporting may do. Work that settles without queuing
        # anything only wakes the wait: ending then would cancel the draining work that's still running.
        pause = isinstance(result, End) and isinstance(result.data.output, (DeferredToolRequests, PendingModelResponse))
        queue = run_queue(ctx)
        if not pause and queue:
            return self._release_after_hold(queue, hold, result)
        loop = asyncio.get_running_loop()
        with (
            _durable_replay.start_as_current_span(
                ctx.tracer,
                'in_flight drain',
                attributes={'in_flight.waiting': len(waiting), 'in_flight.until': 'all' if pause else 'queued'},
                record_exception=False,
                set_status_on_exception=False,
            ) as span,
            # The error of failed work may quote content, so it's recorded only as the run's content policy allows.
            record_uncaught_errors(span, include_content=ctx.trace_include_content),
            queue.watch_append(lambda: self._notify_from(loop)),
        ):
            self._emit('draining', waiting)
            self._waited = waited = dict.fromkeys(waiting)
            try:
                while self._draining() and (pause or not queue):
                    await self._changed.wait()
                    self._raise_failure()
            finally:
                self._waited = None
            span.set_attribute('in_flight.waited', len(waited))
            self._emit('drained', tuple(waited))
        return self._release_after_hold(queue, hold, result)

    @staticmethod
    def _release_after_hold(
        queue: PendingMessageQueue,
        hold: bool,
        result: _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]],
    ) -> _agent_graph.AgentNode[Any, Any] | End[FinalResult[Any]]:
        """Send what work queued while the request was held with that request, `'when_idle'` content included."""
        if hold:
            queue.release_when_idle()
        return result

    @asynccontextmanager
    async def _durable_wait(self, ctx: RunContext[Any]) -> AsyncGenerator[None]:
        """Cancel `'cancel'` work before a durable wait, and, for a run recorded before, wait for `'drain'` work after it.

        On an engine that keeps the run's tasks across a wait (`RunDurability.keeps_tasks_across_waits`), `'drain'`
        work goes on alongside the wait, and the run continues once the wait has its answer, without waiting for that
        work: it may itself be waiting on what the answer lets the run do, like a watcher for an approval-gated deploy.
        Its result reaches a later request, as the run waits for `'drain'` work before it ends. The engines that don't
        keep tasks refuse `ctx.in_flight` for now, so there is no such work there (see `external_events._before_park`).
        A wait that raises, like one that timed out or one the engine refuses, raises straight away, and the run's end
        rule then handles the work as it would after any other step. Unlike the wait to end the run, this wait emits
        no events and opens no span.

        A run the engine recorded before the wait stopped waiting for `'drain'` work goes on, replayed, only once that
        work has finished too, where its history has it. The engine is asked through a replay patch, and only when
        there is such work: without it both ways are the same, and a run's history gets no patch it doesn't need.
        Work in this wait itself isn't waited for, since it would wait for itself.
        """
        # Work that reaches the wait itself, from its own task or one it started, like a call it makes that needs
        # approval, isn't cancelled: the wait is its own. That includes the work that started it.
        # The chain is read as holders, filled in once `start()` has the handle: under an eager task factory, work
        # can reach the wait before that. Other work that is in such a wait itself is left alone too.
        chain = _current_work.get()
        self._in_wait.extend(chain)
        try:
            # Asked as the wait begins, so at the same point on replay.
            drain_after = False
            if any(not self._is_in_wait(work) for work in self._draining()):
                from .durable_exec._patches import replay_patched

                drain_after = not await replay_patched(ctx, _NO_DRAIN_AFTER_DURABLE_WAIT_PATCH)
            cancelling = [
                work for work in self._live.values() if work.on_end == 'cancel' and not self._is_in_wait(work)
            ]
            # As at teardown, a failing `cancel` callback mustn't keep the rest of the work running.
            errors: list[Exception] = []
            for work in cancelling:
                try:
                    work.cancel()
                except Exception as error:
                    errors.append(error)
            for work in cancelling:
                await work.wait()
            if errors:
                raise errors[0]
            yield
            while drain_after and any(not self._is_in_wait(work) for work in self._draining()):
                await self._changed.wait()
        finally:
            # One entry per holder, found by identity: holders are lists, and two empty ones compare equal, while the
            # same holder is listed once for each wait its work is in.
            for started in chain:
                del self._in_wait[next(i for i, held in enumerate(self._in_wait) if held is started)]

    def _is_in_wait(self, work: InFlightWork[Any]) -> bool:
        return any(work in started for started in self._in_wait)

    async def _close_on_exit(self, _exc_type: object, exc_val: BaseException | None, *_: object) -> None:
        """Close the registry as the run exits, raising a `cancel` callback's error only if the run itself didn't fail.

        A failure of the run, or its cancellation, stays what the caller gets, so a cancellation is still classified as
        one. The callback's error is added to its notes.
        """
        await self._aclose(run_error=exc_val)

    async def _aclose(self, *, run_error: BaseException | None) -> None:
        """Cancel the work that doesn't outlive the run, and wait for it to stop.

        A failing `cancel` callback's error is raised if the run didn't fail. If it did, `run_error`, what it fails
        with, stays what it raises, and the callbacks' errors are added to its notes.
        """
        self._closed = True
        ending = [work for work in self._live.values() if work.on_end != 'detach']
        if not ending:
            return
        # A failing `cancel` callback mustn't keep the rest of the work running: it's raised once all of it stopped.
        errors: list[Exception] = []
        for work in ending:
            try:
                work.cancel()
            except Exception as error:
                errors.append(error)
        # Teardown may already be under cancellation, which must not cut the wait for the work to stop.
        with anyio.CancelScope(shield=True):
            for work in ending:
                await work.wait()
        if run_error is not None:
            _utils.note_dropped_errors(run_error, 'Cancelling in-flight work', errors)
        elif errors:
            raise errors[0]
