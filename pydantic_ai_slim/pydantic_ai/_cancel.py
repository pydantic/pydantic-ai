"""Run-scoped cancellation controller for first-party run cancellation.

First-party cancellation (`AgentRun.cancel()`, `RunContext.cancel()`) is implemented by
cancelling the asyncio task that drives the run: that wakes whatever the run is blocked on (a
model stream, tool tasks, a suspended-job poll) and reuses the exact same teardown machinery as
external cancellation — streams are closed, in-flight tool tasks are cancelled and drained,
suspended server-side jobs are best-effort cancelled, and completed work is recorded to message
history. At the outer edge of [`Agent.iter()`][pydantic_ai.agent.Agent.iter], after teardown, the
resulting `CancelledError` is translated back into
[`RunCancelled`][pydantic_ai.exceptions.RunCancelled] — but only if the cancellation was ours:

- The controller counts every `Task.cancel()` it issues. On catching `CancelledError`, the
  outer edge consumes exactly that many cancellations via `Task.uncancel()` (mirroring what
  `asyncio.timeout()` does for its own cancellation).
- If `Task.cancelling()` is still positive afterwards, an *external* cancellation raced in; it
  wins, and the `CancelledError` keeps propagating as itself.

The controller is runtime-only state: it holds a live task reference and is never serialized.
"""

from __future__ import annotations as _annotations

import asyncio
import dataclasses
import functools
import threading
import weakref
from collections.abc import Callable, Generator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from types import CoroutineType
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import anyio

from . import _utils
from .exceptions import UserError

if TYPE_CHECKING:
    from .run import AgentRun

__all__ = (
    'CancellationToken',
    'RunBinding',
    'RunCancellation',
    'claim_run_work',
    'claim_run_work_task',
    'current_run_clock',
    'inherited_run_deadline',
    'outside_run_work',
    'provide_run_binding',
    'provide_run_deadline',
    'take_run_binding',
)


class CancellationToken:
    """A thread-safe handle for cancelling one or more agent runs.

    A token is permanently cancelled once [`cancel`][pydantic_ai.CancellationToken.cancel]
    succeeds. The same token may be passed to multiple concurrent runs, in which case all of them
    are cancelled. If a run's event loop can't be reached from where the token is fired, as with a run
    inside a Temporal workflow cancelled from outside it, `cancel()` raises a [`UserError`][pydantic_ai.exceptions.UserError] and the
    token stays uncancelled (see [Temporal cancellation](../harness/temporal.md#cancellation)).
    """

    def __init__(self) -> None:
        self._cancelled = False
        self._registrations: set[RunCancellation] = set()
        self._lock = threading.Lock()

    @property
    def cancelled(self) -> bool:
        """Whether cancellation has been requested."""
        with self._lock:
            return self._cancelled

    def cancel(self) -> None:
        """Cancel every live run registered with this token.

        Idempotent once it succeeds, and may be called from any thread as long as each run's event
        loop can be reached from it.

        Raises:
            UserError: If a run's event loop can't be reached from the calling thread or loop, as with
                a run inside a Temporal workflow fired from outside it (see
                [Temporal cancellation](../harness/temporal.md#cancellation)). The other
                registered runs are still cancelled, but the token stays uncancelled and that run
                untouched, so firing the token again from the run's own loop still cancels it.
        """
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            registrations = tuple(self._registrations)

        # `RunCancellation.cancel()` delivers synchronously when called on the run's own loop and
        # marshals via `call_soon_threadsafe` otherwise, raising `UserError` for a loop that can't be
        # reached that way. Every run is still tried: one unreachable run doesn't shield the others.
        error: UserError | None = None
        for cancellation in registrations:
            try:
                cancellation.cancel()
            except UserError as e:
                error = error or e
        if error is not None:
            # Leave the token uncancelled so firing it again from the right place still reaches the
            # run that was missed; runs already cancelled ignore the repeat request.
            with self._lock:
                self._cancelled = False
            raise error

    def _register(self, cancellation: RunCancellation) -> None:
        with self._lock:
            if self._cancelled:
                should_cancel = True
            else:
                self._registrations.add(cancellation)
                should_cancel = False
        if should_cancel:
            cancellation.cancel()

    def _unregister(self, cancellation: RunCancellation) -> None:
        with self._lock:
            self._registrations.discard(cancellation)


class RunCancellation:
    """Tracks first-party cancellation of a single agent run.

    One instance per run, shared (by reference) between the run's public handles and its
    internals. The task driving the run binds itself with [`bind`][pydantic_ai._cancel.RunCancellation.bind]
    at each step boundary, so `cancel()` always cancels the task currently doing the work.
    """

    def __init__(self) -> None:
        self._owner: asyncio.Task[object] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._issued: dict[asyncio.Task[object], int] = {}
        self._requested = False
        self._timed_out = False
        self._finished = False
        self._lock = threading.RLock()
        self._tokens: list[CancellationToken] = []

    @property
    def cancel_requested(self) -> bool:
        """Whether a first-party cancellation has been requested. Sticky for the life of the run."""
        with self._lock:
            return self._requested

    @property
    def timed_out(self) -> bool:
        """Whether the requested cancellation came from the run's deadline expiring (see `expire()`)."""
        with self._lock:
            return self._timed_out

    @property
    def has_token(self) -> bool:
        """Whether a [`CancellationToken`][pydantic_ai.CancellationToken] was attached to this run."""
        with self._lock:
            return bool(self._tokens)

    def bind(self, task: asyncio.Task[object] | None = None) -> None:
        """Bind the task that is currently driving the run.

        Called at run start and at each step boundary, so manual `AgentRun.next()` driving from
        a different task than the one that started the run still gets cancelled correctly.
        If a cancellation was requested before any task was bound (e.g. `cancel()` on a
        lazily-started run) or was issued to a previous driving task, it is (re-)delivered to
        this one. A caller that catches and uncancels the controller's own cancellation takes
        over its bookkeeping; the issued count is re-synchronized at the next step boundary.
        """
        if task is None:
            try:
                task = asyncio.current_task()
            except RuntimeError:  # No running asyncio loop (e.g. a Trio-backed run)
                return
        if task is None:  # pragma: no cover — agent runs always execute inside a task
            return
        with self._lock:
            self._owner = task
            self._loop = task.get_loop()
            if task in self._issued:
                # Re-sync our issued count with what's actually pending, in case user code
                # uncancelled some of it. Because this clamps counts rather than tracking
                # issuance identity, a user uncancel followed by a matching external cancel can
                # retain a stale issuance that `resolve()` then mis-attributes as ours (#7240).
                self._issued[task] = min(self._issued[task], task.cancelling())
                if self._issued[task] == 0:
                    del self._issued[task]
            if self._requested and not self._finished and task not in self._issued:
                # Deliver a request that arrived before this task was bound, or was previously
                # delivered to a different driving task.
                self._issue(task)

    def cancel(self) -> None:
        """Request cancellation of the run from any thread.

        Idempotent; a no-op once the run has finished.
        """
        self._request(timed_out=False)

    def cancel_from_run_work(self) -> None:
        """Request cancellation for [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel].

        Like `cancel()`, and when this call is the one that requests the cancellation from a task the run drives (see
        `claim_run_work()` and `claim_run_work_task()`), other than the driving one, like a graph node's or a tool's, it
        also cancels that task the way the run's teardown would, so the cancellation lands at the caller's next `await`.
        """
        requested_before = self.cancel_requested
        self.cancel()
        work = _run_work.get()
        if requested_before or work is None or work.cancellation is not self:
            return
        try:
            task = asyncio.current_task()
        except RuntimeError:
            # No running loop here: synchronous code in a worker thread, which a cancellation can't reach.
            return
        with self._lock:
            if (
                task is None
                or task not in work.claims
                or self._finished
                or task is self._owner
                or task.get_loop() is not self._loop
            ):
                return
        # Deferred to the next loop iteration: a caller that suspends at an `await` is cancelled there, while one that
        # returns without awaiting finishes normally first, its value discarded as ever; the driving task tears the run down.
        task.get_loop().call_soon(self._deliver_to_run_work, task, work.claims[task])

    def _deliver_to_run_work(self, task: asyncio.Task[object], scope: anyio.CancelScope | None) -> None:
        with self._lock:
            # A task already being cancelled, by teardown for one, gets it at its next `await` anyway, and a second
            # native cancel would cut its cleanup.
            if self._finished or task.done() or task is self._owner or task.cancelling():
                return
            if scope is None:
                self._issue(task)
            else:
                scope.cancel()

    @contextmanager
    def running_work(self) -> Generator[None]:
        """Open a step of the run's own work for `cancel_from_run_work()`.

        Tasks that the step's code claims with `claim_run_work()` or `claim_run_work_task()` become run work. Tasks started from this context
        without a claim, like a tool's own `asyncio.create_task()`, are left alone.
        """
        token = _run_work.set(_RunWork(self))
        try:
            yield
        finally:
            _run_work.reset(token)

    def expire(self) -> None:
        """Request cancellation because the run's deadline passed, so the run ends with `RunTimedOut`.

        A no-op if a cancellation was already requested (the earlier request decides the outcome) or
        the run has finished.
        """
        self._request(timed_out=True)

    def _request(self, *, timed_out: bool) -> None:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        with self._lock:
            if self._finished or self._requested:
                return
            owner = self._owner
            loop = self._loop
            if owner is not None and loop is not None and not owner.done() and running_loop is not loop:
                try:
                    loop.call_soon_threadsafe(self._deliver)
                except NotImplementedError:
                    # A loop that only its own code may drive, like a Temporal workflow's: a cancel
                    # from elsewhere would land at a point the engine never recorded. Raise without
                    # recording the request, so it isn't delivered at the next step boundary either.
                    raise UserError(
                        "This run's event loop can't be reached from another thread or loop. Cancel it "
                        'from code running on that loop, such as a Temporal `@workflow.signal` handler.'
                    ) from None
            self._requested = True
            self._timed_out = timed_out
        if running_loop is loop and owner is not None and not owner.done():
            self._deliver()

    def _deliver(self) -> None:
        with self._lock:
            owner = self._owner
            if self._finished or owner is None or owner.done() or owner in self._issued:
                return
            self._issue(owner)

    def issued_tasks(self) -> frozenset[asyncio.Task[object]]:
        """The tasks this controller has cancelled and not yet released, which teardown shouldn't cancel again."""
        with self._lock:
            return frozenset(self._issued)

    async def deliver_requested(self) -> None:
        """Let a requested cancellation land before the caller dispatches a model request or a tool call.

        A hook that calls `RunContext.cancel()` and returns without awaiting would otherwise reach the dispatch with
        the cancellation undelivered. One checkpoint is enough: `cancel_from_run_work()` schedules the delivery with
        `call_soon`, which runs before the checkpoint resumes, so the checkpoint raises in the caller's task. Without a
        requested cancellation this does nothing.
        """
        if self.cancel_requested:
            await anyio.lowlevel.checkpoint()

    def _issue(self, task: asyncio.Task[object]) -> None:
        self._issued[task] = self._issued.get(task, 0) + 1
        task.cancel()

    def attach_token(self, token: CancellationToken) -> None:
        """Register this run with a cancellation token until the run finishes."""
        with self._lock:
            self._tokens.append(token)
        token._register(self)  # pyright: ignore[reportPrivateUsage]

    def finish(self) -> None:
        """Mark the run as finished: later `cancel()` calls become no-ops."""
        with self._lock:
            self._finished = True
            tokens = tuple(self._tokens)
            self._tokens.clear()
        for token in tokens:
            token._unregister(self)  # pyright: ignore[reportPrivateUsage]

    def resolve(self) -> bool:
        """Resolve a caught `CancelledError` at the run's outer edge: is it ours to translate?

        Consumes only the cancellations this controller issued to the calling task via
        `Task.uncancel()`. Returns `True` if the cancellation was first-party and no external
        cancellation is still pending (translate to `RunCancelled`); `False` if it must keep
        propagating as `CancelledError`.

        Must be called on the task the cancellation was delivered to.

        Unlike `asyncio.timeout()`, which arbitrates against a baseline count captured at scope
        entry, this check is baseline-free: a cancellation count already pending when the run
        started makes a first-party cancel resolve as external. That is deliberate — the
        conservative direction is "external wins".

        One residual window escapes that guarantee: because attribution counts cancellations
        rather than tracking their identity, if user code catches a first-party cancellation and
        calls `Task.uncancel()` itself, then an external `Task.cancel()` arrives before the next
        `bind()` with a matching count, `bind()`'s clamp keeps the stale issuance and this check
        consumes the external cancellation as first-party. Reaching it requires user code to
        uncancel a cancellation it was handed; a robust fix needs issuance-identity tracking (#7240).
        """
        if not self._requested:
            return False
        try:
            task = asyncio.current_task()
        except RuntimeError:  # pragma: no cover - no running asyncio loop (e.g. a Trio-backed run)
            return True
        if task is None:  # pragma: no cover — agent runs always execute inside a task
            return True
        count = self._issued.pop(task, 0)
        while count > 0 and task.cancelling() > 0:
            task.uncancel()
            count -= 1
        # Anything left on the counter was issued externally and takes precedence.
        return task.cancelling() == 0

    def release_issued(self) -> None:
        """Release controller-issued cancellations that were never resolved.

        This includes cancellations swallowed by user code or issued to a superseded driving
        task. Releasing them prevents contamination of the tasks' outer cancellation bookkeeping,
        such as `asyncio.timeout()` and AnyIO cancellation scopes.
        """
        for task, count in self._issued.items():
            if not task.done():
                for _ in range(count):
                    if task.cancelling() > 0:
                        task.uncancel()
        self._issued.clear()


@dataclasses.dataclass(eq=False)
class _RunWork:
    """The run's own work in one step: the cancellation it belongs to and the tasks the run drives for it.

    Each task maps to the cancel scope a `RunContext.cancel()` from it cancels, or to `None` to cancel the task itself.
    """

    cancellation: RunCancellation
    claims: weakref.WeakKeyDictionary[asyncio.Task[Any], anyio.CancelScope | None] = dataclasses.field(
        default_factory=weakref.WeakKeyDictionary[asyncio.Task[Any], anyio.CancelScope | None]
    )


_run_work: ContextVar[_RunWork | None] = ContextVar('pydantic_ai.run_work', default=None)


_P = ParamSpec('_P')
_R = TypeVar('_R')


def claim_run_work(func: Callable[_P, CoroutineType[Any, Any, _R]]) -> Callable[_P, CoroutineType[Any, Any, _R]]:
    """Mark a graph node's run as work the run drives in its task, so a `RunContext.cancel()` from it is delivered to it.

    Like the run's teardown of its graph tasks, the delivery cancels an `anyio.CancelScope` the function runs in rather
    than the task itself, so it stops at the shields of the function's own `anyio.CancelScope`s. If that scope
    swallows the cancellation, the task still ends cancelled.

    Tasks that the run's code starts without claiming, like a tool's own `asyncio.create_task(...)`, are left alone.
    """

    @functools.wraps(func)
    async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        work = _run_work.get()
        # Outside a step of a run, nothing delivers to the scope: the function just runs in it.
        claims: MutableMapping[asyncio.Task[Any], anyio.CancelScope | None] = work.claims if work is not None else {}
        try:
            task = asyncio.current_task()
        except RuntimeError:  # No running asyncio loop (e.g. a Trio-backed run): there is no task to claim
            return await func(*args, **kwargs)
        assert task is not None
        scope = anyio.CancelScope()
        try:
            with scope:
                claims[task] = scope
                return await func(*args, **kwargs)
            # Only reached when the scope swallowed its own cancellation: the task still ends cancelled.
            raise asyncio.CancelledError
        finally:
            claims.pop(task, None)
            # An escaping exception's traceback keeps this frame alive: don't let it hold the task (and its scope,
            # which references the task), or the task, which holds that exception, can only be freed by the gc.
            del task, scope, work, claims

    return wrapper


def claim_run_work_task() -> None:
    """Mark the current task, a tool call's, as work the run drives, so a `RunContext.cancel()` from it is delivered to it.

    Like the run's teardown of its tool tasks, the delivery cancels the task itself, once, so the tool's async cleanup
    after the `CancelledError` still runs.
    """
    if (work := _run_work.get()) is not None:
        try:
            task = asyncio.current_task()
        except RuntimeError:  # No running asyncio loop (e.g. a Trio-backed run): there is no task to claim
            return
        assert task is not None
        work.claims[task] = None


@contextmanager
def outside_run_work() -> Generator[None]:
    """Start tasks in this context as work the run doesn't drive step by step, like in-flight work.

    The run cancels such work itself when it ends, so a `RunContext.cancel()` from it is delivered only to the task
    driving the run.
    """
    token = _run_work.set(None)
    try:
        yield
    finally:
        _run_work.reset(token)


@dataclasses.dataclass
class RunBinding:
    """Bridge an `AgentRunEvents` handle to the run it starts.

    The handle exists before its lazy background run, so it owns the cancellation controller.
    `Agent.iter()` later attaches the live run state while retaining that same controller.
    """

    cancellation: RunCancellation = dataclasses.field(default_factory=RunCancellation)
    agent_run: AgentRun[Any, Any] | None = None
    started_by_installed_package: bool = False
    """Whether an installed package started the run, decided in the caller's stack before the background run.

    The run itself can't tell: below its task are only the frames of whatever drives the event loop.
    """


_current_run_binding: ContextVar[RunBinding | None] = ContextVar('pydantic_ai.run_binding', default=None)


@contextmanager
def provide_run_binding(binding: RunBinding) -> Generator[None]:
    """Set the binding for runs started in this context, resetting it on exit."""
    token = _current_run_binding.set(binding)
    try:
        yield
    finally:
        _current_run_binding.reset(token)


def take_run_binding() -> RunBinding | None:
    """Consume and return the pending binding at most once.

    Consuming prevents nested agent runs from inheriting the outer handle's binding.
    """
    binding = _current_run_binding.get()
    if binding is not None:
        _current_run_binding.set(None)
    return binding


@dataclasses.dataclass
class _InheritedDeadline:
    """A run's deadline and clock as runs started inside it inherit them, while that run is active."""

    deadline: datetime
    clock: Callable[[], datetime] | None
    active: bool = True


_current_run_deadline: ContextVar[_InheritedDeadline | None] = ContextVar('pydantic_ai.run_deadline', default=None)
"""The deadline of the agent run whose context this is, inherited by agent runs started inside it.

A task spawned inside the run copies this context and can outlive the run, so the run marks it
inactive on exit: a finished run's deadline no longer applies to agent runs that task starts.
"""


def _active_run_deadline() -> _InheritedDeadline | None:
    inherited = _current_run_deadline.get()
    return inherited if inherited is not None and inherited.active else None


def current_run_clock() -> Callable[[], datetime]:
    """The clock that remaining run time is measured against in this context."""
    inherited = _active_run_deadline()
    return inherited.clock if inherited is not None and inherited.clock is not None else _utils.now_utc


def inherited_run_deadline() -> datetime | None:
    """The deadline a run started in this context inherits from the active run it was started inside of."""
    inherited = _active_run_deadline()
    return inherited.deadline if inherited is not None else None


@contextmanager
def provide_run_deadline(deadline: datetime, clock: Callable[[], datetime] | None = None) -> Generator[None]:
    """Make `deadline` (and the clock it's measured against, the system clock by default) the one runs started in this context inherit."""
    inherited = _InheritedDeadline(deadline, clock)
    token = _current_run_deadline.set(inherited)
    try:
        yield
    finally:
        inherited.active = False
        _current_run_deadline.reset(token)
