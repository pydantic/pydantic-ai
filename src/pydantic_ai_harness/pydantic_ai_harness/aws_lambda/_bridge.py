"""Bridge between Lambda's synchronous durable API and the async agent loop.

`DurableContext.step()` is synchronous, must be called from the handler's own thread, and
blocks until the step body returns. An agent run is async. The bridge connects them with two
threads and a queue:

- the handler thread runs `run_durable`, which drains a queue of step requests and calls
  `context.step(...)` for each one (or creates a callback and waits for it, or waits with
  `context.wait(...)`), so every durable operation is created on the handler's thread in one
  continuous sequence;
- a background thread runs a persistent event loop that hosts the agent run and the actual
  model and tool calls.

A step body dispatched on the handler thread schedules its async operation back onto the agent
loop and blocks on the result, so the loop stays free while the handler thread waits.

`run_parallel` runs operations as the branches of one `context.parallel(...)`. The SDK runs each
branch on a thread of its own, against a child context whose step IDs derive from the branch's
position, and that thread services the branch operation's steps the way the handler thread services
the root context's.

The active bridge is published in a `ContextVar` rather than passed around, so the capability
does not have to be handed a `DurableContext` per invocation.

The invariant the bridge holds: **every queued step request is resolved exactly once**. The
handler thread blocks on the result of the step it is servicing, so a request that is never
resolved wedges the invocation until the function times out.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import threading
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from queue import Queue
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, cast, overload, runtime_checkable
from weakref import WeakKeyDictionary

import anyio

from pydantic_ai.durable_exec import record_durable_unit, replay_scope
from pydantic_ai.exceptions import UserError

if TYPE_CHECKING:
    from aws_durable_execution_sdk_python.config import CallbackConfig, Duration, ParallelConfig, StepConfig

T = TypeVar('T')

ENGINE_NAME = 'AWS Lambda'

DEFAULT_CANCEL_TIMEOUT_SECONDS = 5.0
"""Default for `run_durable(cancel_timeout=...)`: how long to wait for an abandoned run to unwind.

Bounded so a tool whose cleanup hangs cannot wedge the handler, which is the failure mode the
bridge exists to avoid everywhere else. The value is a heuristic -- long enough for ordinary
`__aexit__`/`finally` cleanup (closing an HTTP client, cancelling a task group), short enough to
leave the handler room to return. Raise it for a workload with genuinely slow cleanup; the wait
timing out retires the loop so the next invocation does not reuse its loop-bound resources.
"""

_LOOP_START_TIMEOUT_SECONDS = 5.0
"""How long to wait for a scheduled agent run to start before failing the invocation."""

_RETIRED_LOOP_GRACE_SECONDS = 5.0
"""Maximum extra time a retired loop gets to finish cancellation cleanup.

See `_AgentLoop.retire` for what happens at the deadline.
"""

_LOOP_LIVENESS_POLL_SECONDS = 5.0
"""How often the handler thread re-checks that the agent loop is still alive while blocked.

A step body blocks the handler thread on a result the agent loop will deliver. Steps can
legitimately run for minutes, so the wait cannot simply time out; instead it wakes periodically to
check that the loop that owes it a result still exists.
"""


class AgentLoopGone(BaseException):
    """The agent loop stopped while a durable step was in flight, so its result can never arrive.

    A `BaseException` rather than an `Exception` on purpose: `consume()` routes ordinary step
    failures back into the agent run so it can handle them, and that is precisely what cannot work
    here -- the loop that would receive them is the thing that is gone. Like the SDK's own control
    flow, this has to leave the handler instead.
    """


class DurableCallback(Protocol):
    """The part of the SDK's `Callback` this package uses."""

    callback_id: str

    # Structural declaration, never executed.
    def result(self) -> Any: ...  # pragma: no cover


class DurableStepContext(Protocol):
    """The part of `DurableContext` this package uses.

    Structural so the durable handler's real `DurableContext` satisfies it without this module
    depending on the concrete class, and so tests can supply a recording stand-in.
    """

    def step(  # pragma: no cover - structural declaration, never executed
        self,
        func: Callable[[Any], Any],
        name: str | None = None,
        config: StepConfig | None = None,
    ) -> Any: ...

    # Structural declaration, never executed.
    def create_callback(  # pragma: no cover
        self,
        name: str | None = None,
        config: CallbackConfig | None = None,
    ) -> DurableCallback: ...

    # Structural declaration, never executed.
    def wait(self, duration: Duration, name: str | None = None) -> None: ...  # pragma: no cover


class _DurableParallelContext(DurableStepContext, Protocol):
    """A `DurableContext` that also runs `parallel` operations, which the real one always does."""

    def parallel(  # pragma: no cover - structural declaration, never executed
        self,
        functions: Sequence[Callable[[Any], Any]],
        name: str | None = None,
        config: Any = None,
    ) -> Any: ...


class _RecordedOperation(Protocol):
    name: str | None


class _Checkpoint(Protocol):
    operation: _RecordedOperation | None


@runtime_checkable
class _PeekingContext(DurableStepContext, Protocol):
    """A `DurableContext` that can look up the checkpoint its next operation would replay, which the real one always can."""

    def _peek_next_checkpoint(self) -> _Checkpoint: ...  # pragma: no cover - structural declaration, never executed


class _ExecutionState(Protocol):
    durable_execution_arn: str


@runtime_checkable
class _ExecutionContext(Protocol):
    """The part of `DurableContext` that names the execution, which a `DurableStepContext` need not have."""

    state: _ExecutionState


ContextT = TypeVar('ContextT', bound=DurableStepContext)

_default_run_counts: WeakKeyDictionary[DurableStepContext, Counter[str]] = WeakKeyDictionary()
"""Agent runs that drew a default `run_id`, per agent name, in each invocation's `DurableContext`.

Kept per context rather than per bridge, so the `run_durable` calls of one invocation count together.
"""

REPLAY_PATCH_MARKER_PREFIX = 'pydantic_ai:patch:'
"""Prefix of the step that records a run took a replay patch, followed by the patch ID."""


class _RecordingFailed:
    """Stands in for a replay patch answer whose marker step failed in this invocation."""


_patch_answers: WeakKeyDictionary[DurableStepContext, dict[str, bool | _RecordingFailed]] = WeakKeyDictionary()
"""Each replay patch's answer, per patch ID, in each invocation's `DurableContext`, shared by the agent runs in it.

The handler thread services one request at a time, so a run that asks while another run's ask is queued finds its
answer here rather than recording a second marker.
"""


class _AgentLoop:
    """A background event loop reused across invocations of a warm execution environment.

    Reusing it keeps loop-bound async resources (a provider's cached HTTP client, for example)
    valid between invocations, which a fresh loop per invocation would invalidate. The tradeoff is
    that a run abandoned mid-flight would otherwise survive into the next invocation, so
    `run_durable` cancels the run it started before returning, and retires the loop if that
    cancellation does not finish in time.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def get(self) -> asyncio.AbstractEventLoop:
        """A loop that is confirmed to be running.

        `is_closed()` alone is not enough to decide a loop is reusable: a stopped-but-open loop
        answers `False` to it while still never running a callback, so `run_durable` would queue
        `schedule_run` on a loop that can never execute it and then block in `consume()` until
        Lambda timed the function out. Hence the `is_running()` check -- and hence, in turn,
        waiting for a freshly-built loop to actually start before returning it, so that check
        cannot race a loop whose thread has not reached `run_forever` yet.
        """
        with self._lock:
            loop = self._loop
            if loop is not None and not loop.is_closed() and loop.is_running():
                return loop
            loop = asyncio.new_event_loop()
            running = threading.Event()

            def run(loop: asyncio.AbstractEventLoop = loop) -> None:
                asyncio.set_event_loop(loop)
                loop.call_soon(running.set)
                try:
                    loop.run_forever()
                finally:
                    loop.close()

            thread = threading.Thread(target=run, daemon=True, name='pydantic-ai-lambda-agent')
            thread.start()
            running.wait()
            self._loop = loop
            self._thread = thread
            return loop

    def retire(self, loop: asyncio.AbstractEventLoop, task: asyncio.Task[Any] | None) -> None:
        """Stop handing `loop` to later invocations, then stop and close it.

        The retired loop gets a bounded grace period for the abandoned task's cleanup, and stops as
        soon as cleanup finishes. At the grace deadline, whatever is still running is cancelled and
        the loop stops a few iterations later (on Python 3.11, once jobs already submitted to its
        default executor finish); a cleanup that suppresses the cancellation, or is still awaiting
        something by then, is left unfinished. If user code cancels this method's own cleanup, as
        one that cancels every task on the loop does, the loop just stops at the deadline. The
        loop's own thread closes it after `run_forever()` exits.
        """
        with self._lock:
            if self._loop is not loop:
                return
            thread = self._thread
            self._loop = None
            self._thread = None

        try:
            loop.call_soon_threadsafe(_arrange_shutdown, loop, task)
        except RuntimeError:
            pass
        if thread is not None:  # pragma: no branch - every published loop has an owning thread
            thread.join(timeout=0.1)


def _arrange_shutdown(loop: asyncio.AbstractEventLoop, task: asyncio.Task[object] | None) -> None:
    """Start the retired `loop`'s cleanup, and stop the loop at the grace deadline once it is done. Runs on `loop`."""
    deadline = loop.time() + _RETIRED_LOOP_GRACE_SECONDS
    cleaning = loop.create_task(_clean_up_retired_loop(loop, task, deadline))
    # Stopping at the deadline itself would end the loop before `_clean_up_retired_loop` wakes from its
    # timed-out waits to cancel them, leaving it and the abandoned task pending on a closed
    # loop. Instead, at the deadline, stop once `_clean_up_retired_loop` has finished, or right then if user
    # code already cancelled it along with every other task on the loop.
    loop.call_at(deadline, lambda: cleaning.add_done_callback(lambda _: loop.stop()))


async def _clean_up_retired_loop(
    loop: asyncio.AbstractEventLoop, task: asyncio.Task[object] | None, deadline: float
) -> None:
    if task is not None and not task.done():
        await _wait_within_budget(asyncio.shield(task), loop, deadline)

    # Let callbacks queued by the run's finalizers create any follow-up cleanup tasks
    # before taking the snapshot that will be drained.
    await anyio.sleep(0)
    current = asyncio.current_task()
    pending = [pending for pending in asyncio.all_tasks(loop) if pending is not current]
    if task is None:
        for pending_task in pending:
            pending_task.cancel()
    if pending:
        await _wait_within_budget(asyncio.gather(*pending, return_exceptions=True), loop, deadline)

    await _wait_within_budget(loop.shutdown_asyncgens(), loop, deadline)
    await _wait_within_budget(loop.shutdown_default_executor(), loop, deadline)
    # Stop on the next iteration, which delivers the cancellations queued above.
    loop.call_soon(loop.stop)


async def _wait_within_budget(awaitable: Awaitable[object], loop: asyncio.AbstractEventLoop, deadline: float) -> None:
    future = asyncio.ensure_future(awaitable)
    done, _ = await asyncio.wait((future,), timeout=max(0, deadline - loop.time()))
    if not done:
        future.cancel()


_agent_loop = _AgentLoop()

_step_attempt: contextvars.ContextVar[int] = contextvars.ContextVar(
    'pydantic_ai_harness.aws_lambda.step_attempt', default=1
)
"""The SDK's attempt number of the step whose operation runs under this context, starting at `1`."""


def current_step_attempt() -> int:
    """The attempt of the durable step now running, `1` outside a step or on an SDK that doesn't report it."""
    return _step_attempt.get()


_in_step_body: contextvars.ContextVar[bool] = contextvars.ContextVar(
    'pydantic_ai_harness.aws_lambda.in_step_body', default=False
)
"""Set in the context a step's operation runs under, so a nested step can be detected.

A step body blocks the handler thread inside `context.step(...)`, so a step requested from within
another step's operation could never be serviced. Concurrent *sibling* steps are fine: they queue,
and the handler thread runs them one at a time.
"""


@dataclass
class _StepRequest:
    name: str
    body: Callable[[Any], Any]
    config: StepConfig | None
    reply: Callable[[bool, Any], None]
    context: contextvars.Context


@dataclass
class _CallbackRequest:
    name: str
    callback_config: CallbackConfig
    ask: Callable[[str], Awaitable[str | None]]
    ask_config: StepConfig | None
    loop: asyncio.AbstractEventLoop
    reply: Callable[[bool, Any], None]
    context: contextvars.Context


@dataclass
class _WaitRequest:
    name: str
    duration: Duration
    reply: Callable[[bool, Any], None]
    context: contextvars.Context


@dataclass
class _PatchRequest:
    patch_id: str
    reply: Callable[[bool, Any], None]
    context: contextvars.Context


@dataclass
class _ParallelRequest:
    name: str
    branches: list[Callable[[Any], Any]]
    config: ParallelConfig | None
    reply: Callable[[bool, Any], None]
    context: contextvars.Context


_Request = _StepRequest | _CallbackRequest | _WaitRequest | _ParallelRequest | _PatchRequest


@dataclass
class _Finished(Generic[T]):
    result: T | None
    error: BaseException | None


def _record(item: _Request, *, executed: bool) -> None:
    """Report a completed step in the requesting task's context, so it counts for the spans it ran under.

    A callback wait or a timed wait runs no work of its own, and a `parallel` operation's branches report their own
    steps.
    """
    if isinstance(item, _StepRequest):
        item.context.run(record_durable_unit, executed=executed)


class StepBridge:
    """Runs durable steps on the handler thread on behalf of the agent loop."""

    def __init__(self, context: DurableStepContext, *, execution_id: str | None = None) -> None:
        self._context = context
        self._queue: Queue[_Request | _Finished[Any]] = Queue()
        # Serialises step requests so their queue order -- and so the order Lambda assigns
        # checkpoint identity in -- is first-come, rather than depending on how the event loop
        # interleaves concurrent callers (two MCP servers being listed in parallel, say).
        self._order = anyio.Lock(fast_acquire=True)
        self._execution_id = execution_id

    def next_run_id(self, agent_name: str) -> str | None:
        """A `run_id` for the next run of `agent_name` in this invocation, numbered in the order runs start.

        `None` without an execution ID, as in a parallel branch, whose runs can start in any order.
        """
        if self._execution_id is None:
            return None
        counts = _default_run_counts.setdefault(self._context, Counter())
        index = counts[agent_name]
        counts[agent_name] += 1
        return f'{self._execution_id}:{agent_name}:{index}'

    async def run_step(
        self,
        name: str,
        operation: Callable[[], Awaitable[T]],
        config: StepConfig | None = None,
    ) -> T:
        """Checkpoint `operation` as a durable step. Runs on the agent loop."""
        loop = asyncio.get_running_loop()
        body = functools.partial(_run_step_body, loop, name, operation)
        return await self._submit(
            lambda reply: _StepRequest(
                name=name, body=body, config=config, reply=reply, context=contextvars.copy_context()
            )
        )

    async def run_parallel(
        self, name: str, operations: Sequence[Callable[[], Awaitable[T]]], config: ParallelConfig | None = None
    ) -> list[T]:
        """Run `operations` concurrently as the branches of one durable `parallel` operation. Runs on the agent loop.

        Each branch gets a child context of its own, whose step IDs derive from the branch's index, so
        the steps of one operation replay into it however the branches interleave. Each operation runs
        on the agent loop with a bridge of its own, serviced by the thread the SDK runs its branch on.
        """
        loop = asyncio.get_running_loop()
        branches = [functools.partial(_run_branch, loop, contextvars.copy_context(), op) for op in operations]
        batch = await self._submit(
            lambda reply: _ParallelRequest(
                name=name, branches=branches, config=config, reply=reply, context=contextvars.copy_context()
            )
        )
        return [item.result for item in sorted(batch.all, key=lambda item: item.index)]

    async def wait_for_callback(
        self,
        name: str,
        *,
        callback_config: CallbackConfig,
        ask: Callable[[str], Awaitable[str | None]],
        ask_config: StepConfig | None,
    ) -> str | None:
        """Create a Lambda callback, pass its ID to `ask` in a step, and return the answer `ask` gives or else the callback's result.

        Runs on the agent loop. Apart from the answer `ask` may give, this is what `DurableContext.wait_for_callback` does, without the child context it wraps the
        operations in: that way `Callback.result()` raises the SDK's `CallbackError` itself for a
        timed-out or failed callback on every supported SDK version, rather than a version-specific
        wrapper around it. An unanswered callback raises `SuspendExecution`, which ends the invocation
        like a step retry does. `wait_for_external_event` has already rejected a wait from inside a step,
        which could never start while the handler thread services that step.
        """
        loop = asyncio.get_running_loop()
        return await self._submit(
            lambda reply: _CallbackRequest(
                name=name,
                callback_config=callback_config,
                ask=ask,
                ask_config=ask_config,
                loop=loop,
                reply=reply,
                context=contextvars.copy_context(),
            )
        )

    async def wait(self, name: str, duration: Duration) -> None:
        """Wait `duration` with a durable Lambda wait. Runs on the agent loop.

        A wait that isn't over raises `SuspendExecution`, which ends the invocation like a step retry
        does, and no compute is billed until Lambda invokes the function again once it's over. The
        replayed wait then returns straight away.
        """
        await self._submit(
            lambda reply: _WaitRequest(name=name, duration=duration, reply=reply, context=contextvars.copy_context())
        )

    async def patched(self, patch_id: str) -> bool:
        """Whether this execution takes the code path the change `patch_id` identifies introduced. Runs on the agent loop.

        Lambda identifies each recorded operation by its position in the context, so the answer has to come from
        what's recorded at the point of the first ask, on the handler thread that runs the steps around it.
        """
        return await self._submit(
            lambda reply: _PatchRequest(patch_id=patch_id, reply=reply, context=contextvars.copy_context())
        )

    async def _submit(self, request: Callable[[Callable[[bool, Any], None]], _Request]) -> Any:
        """Queue a request for the handler thread and wait for its reply."""
        if _in_step_body.get():
            raise UserError(
                f'A durable step was requested from inside another {ENGINE_NAME} durable step. Lambda '
                'durable steps cannot be nested, and the handler thread is blocked servicing the outer '
                'step, so the inner one could never run. This usually means a tool starts a nested agent '
                'run that also has `AWSLambdaDurability` attached; drop the capability from the nested '
                "agent, or opt the tool out of checkpointing with `metadata={'aws_lambda': False}`."
            )
        loop = asyncio.get_running_loop()
        async with self._order:
            future: asyncio.Future[Any] = loop.create_future()

            def reply(succeeded: bool, value: Any) -> None:
                try:
                    if succeeded:
                        loop.call_soon_threadsafe(_set_result_if_pending, future, value)
                    else:
                        loop.call_soon_threadsafe(_set_exception_if_pending, future, value)
                except RuntimeError:
                    # A stopped loop is closed by its owning thread. The handler's liveness check
                    # supplies the actionable AgentLoopGone error when no callback can be delivered.
                    pass

            self._queue.put(request(reply))
            return await future

    def finish(self, result: Any = None, error: BaseException | None = None) -> None:
        self._queue.put(_Finished(result=result, error=error))

    def consume(self) -> Any:
        """Run queued steps on the handler thread until the agent run finishes.

        A `BaseException` that is not an `Exception` is the SDK's own control flow, most importantly
        `SuspendExecution`, which is how a step retry ends the invocation so Lambda can re-invoke it
        later. Those have to reach the SDK's handler wrapper unchanged, so they propagate out of here
        rather than being routed into the agent, and the queue stops being serviced.
        """
        while True:
            item = self._queue.get()
            if isinstance(item, _Finished):
                if item.error is not None:
                    raise item.error
                return item.result
            executed = False

            def body(step_context: Any, item: Any = item) -> Any:
                nonlocal executed
                executed = True
                return item.body(step_context)

            try:
                value = self._run(item, body)
            except Exception as exc:
                # An ordinary step failure, already past the SDK's retry policy. Hand it to the agent
                # so the run can surface or handle it.
                _record(item, executed=executed)
                item.reply(False, exc)
            except BaseException as exc:
                # SDK control flow (suspension, interruption). Resolve the waiting step so the agent
                # task is not left on a future, then let it out of the handler untouched. A body that
                # ran before the suspension (a failed attempt awaiting its retry) was real work.
                if executed:
                    _record(item, executed=True)
                item.reply(False, exc)
                raise
            else:
                # In the requesting task's context, so it counts for the spans that step ran under, and
                # before the reply, so they see it when they end.
                _record(item, executed=executed)
                item.reply(True, value)

    def _run(self, item: _Request, body: Callable[[Any], Any]) -> Any:
        if isinstance(item, _PatchRequest):
            return item.context.run(self._answer_patch, item.patch_id)
        if isinstance(item, _CallbackRequest):
            return item.context.run(self._wait_for_callback, item)
        if isinstance(item, _WaitRequest):
            return item.context.run(self._context.wait, item.duration, name=item.name)
        if isinstance(item, _ParallelRequest):
            # The real `DurableContext` has `parallel`. `DurableStepContext` declares only what every
            # stand-in implements.
            context = cast(_DurableParallelContext, self._context)
            return item.context.run(context.parallel, item.branches, name=item.name, config=item.config)
        return item.context.run(self._context.step, body, name=item.name, config=item.config)

    def _answer_patch(self, patch_id: str) -> bool:
        """Answer whether this execution takes the patch, recording a marker step if it does. Runs on the handler thread.

        Lambda identifies each recorded operation by its position, and some SDK versions replay a step at a recorded
        position whatever its name. So an execution recorded past this point without the patch, whose next recorded
        operation is one of its own steps, keeps its old path and records nothing, so its later steps keep their
        positions. One whose next recorded operation is the marker took the patch, and replays the marker. One with
        nothing recorded ahead takes the patch, and records the marker so its replays find it there.
        """
        answers = _patch_answers.setdefault(self._context, {})
        answer = answers.get(patch_id)
        if isinstance(answer, bool):
            return answer
        if isinstance(answer, _RecordingFailed):
            raise RuntimeError(f'Recording the answer for replay patch {patch_id!r} failed earlier in this invocation.')
        marker = f'{REPLAY_PATCH_MARKER_PREFIX}{patch_id}'
        # The real `DurableContext` has `_peek_next_checkpoint`. `DurableStepContext` declares only what every
        # stand-in implements, so a stand-in without it fails here, readably, rather than deep in the handler thread.
        context = self._context
        if not isinstance(context, _PeekingContext):
            raise TypeError(
                f'Replay patches need a context that can look up recorded checkpoints, and {type(context).__name__} '
                'has no `_peek_next_checkpoint`. Pass the `DurableContext` your durable handler received.'
            )
        recorded = context._peek_next_checkpoint().operation  # pyright: ignore[reportPrivateUsage]
        if recorded is not None and recorded.name != marker:
            answers[patch_id] = False
            return False
        try:
            answers[patch_id] = answer = bool(self._context.step(_take_patch, name=marker))
        except Exception:
            # The failed marker step took its position, and Lambda records the failure there, so recording it again in
            # this invocation would put a second marker one position later, which no replay finds. Later asks fail
            # instead, as a replay does when it reaches the recorded failure.
            answers[patch_id] = _RecordingFailed()
            raise
        return answer

    def _wait_for_callback(self, request: _CallbackRequest) -> str | None:
        callback = self._context.create_callback(name=request.name, config=request.callback_config)
        ask_name = f'{request.name}.ask'
        ask = functools.partial(request.ask, callback.callback_id)
        answer = self._context.step(
            functools.partial(_run_step_body, request.loop, ask_name, ask),
            name=ask_name,
            config=request.ask_config,
        )
        if answer is not None:
            # `ask` answered, and its step recorded the answer, so nothing waits on the callback. It stays
            # open until its timeout, and resolving it has no effect on the run.
            return answer
        return callback.result()


def _take_patch(_step_context: Any) -> bool:
    """The body of a replay patch's marker step: the execution takes the patch."""
    return True


def _run_branch(
    loop: asyncio.AbstractEventLoop,
    context: contextvars.Context,
    operation: Callable[[], Awaitable[T]],
    branch_context: DurableStepContext,
) -> T:
    # Runs on the thread the SDK runs this branch on, which services the operation's steps
    # against the branch's own child context, as the handler thread does for the root context.
    bridge = StepBridge(branch_context)
    context = context.copy()
    context.run(_active_bridge.set, bridge)
    _schedule(loop, 'a parallel branch', lambda: loop.create_task(_finish(bridge, operation), context=context))
    return bridge.consume()


async def _replay_scoped(agent_run: Callable[[], Awaitable[T]]) -> T:
    with replay_scope():
        return await agent_run()


async def _finish(bridge: StepBridge, operation: Callable[[], Awaitable[Any]]) -> None:
    """Run `operation` on the agent loop, and hand its outcome to the thread consuming `bridge`."""
    try:
        bridge.finish(result=await operation())
    except BaseException as exc:
        bridge.finish(error=exc)


def _schedule(loop: asyncio.AbstractEventLoop, what: str, callback: Callable[[], object]) -> None:
    """Hand `callback` to the agent loop from another thread, failing if the loop has stopped."""
    try:
        if not loop.is_running():
            raise RuntimeError
        loop.call_soon_threadsafe(callback)
    except RuntimeError:
        raise AgentLoopGone(
            f'The {ENGINE_NAME} agent event loop stopped before {what} could be scheduled, so its '
            'result can never arrive. This should not happen; please report it at '
            'https://github.com/pydantic/pydantic-ai/issues.'
        ) from None


def _run_step_body(
    loop: asyncio.AbstractEventLoop, name: str, operation: Callable[[], Awaitable[T]], sdk_step_context: object
) -> T:
    # Runs on the handler thread, inside `context.step(...)`. Hand the real work back to
    # the agent loop and block until it finishes.
    result: Future[T] = Future()
    step_context = contextvars.copy_context()
    step_context.run(_in_step_body.set, True)
    # `StepContext.attempt` was added after the oldest supported SDK, which doesn't report an attempt.
    attempt = getattr(sdk_step_context, 'attempt', 1)
    step_context.run(_step_attempt.set, attempt if isinstance(attempt, int) else 1)

    _schedule(
        loop,
        f'durable step {name!r}',
        functools.partial(_schedule_step_operation, loop, step_context, operation, result),
    )
    while True:
        try:
            return result.result(timeout=_LOOP_LIVENESS_POLL_SECONDS)
        except asyncio.CancelledError:
            # A `BaseException` would bypass the SDK's step failure handling and crash the
            # invocation, so report the cancelled operation as an ordinary step failure.
            raise RuntimeError(f'Durable step {name!r} was cancelled before it finished.') from None
        except FutureTimeoutError:
            # A step can legitimately run for minutes, so the wait itself must not time
            # out. What it must not do is block forever on a loop that is no longer there
            # to deliver the result: the loop is what runs the done-callback, so if it has
            # stopped, nothing will ever resolve `result`.
            if result.done() and not result.cancelled() and isinstance(result.exception(), FutureTimeoutError):
                # The operation itself raised a `TimeoutError`, like a workspace command's `WorkspaceTimeoutError`,
                # which `result.result()` raises on every poll.
                return result.result()
            if loop.is_running() or result.done():
                continue
            raise AgentLoopGone(
                f'The {ENGINE_NAME} agent event loop stopped while durable step {name!r} was in '
                'flight, so its result can never arrive. This should not happen; please report '
                'it at https://github.com/pydantic/pydantic-ai/issues.'
            ) from None


def _schedule_step_operation(
    loop: asyncio.AbstractEventLoop,
    step_context: contextvars.Context,
    operation: Callable[[], Awaitable[T]],
    result: Future[T],
) -> None:
    try:
        # Creating the task inside `step_context` makes it the task's context.
        task: asyncio.Task[T] = step_context.run(lambda: loop.create_task(_run_operation(operation)))
    except BaseException as exc:  # pragma: lax no cover - runs when task creation fails, as under some test orders
        result.set_exception(exc)
        return
    task.add_done_callback(lambda finished: _forward(finished, result))


async def _run_operation(operation: Callable[[], Awaitable[T]]) -> T:
    return await operation()


def _forward(task: asyncio.Task[T], target: Future[T]) -> None:
    """Resolve `target` from a finished task, without ever leaving it unresolved.

    `Task.exception()` *raises* `CancelledError` for a cancelled task, so the naive spelling lets an
    exception escape this done-callback and strands `target`, wedging the handler thread.
    """
    try:
        if task.cancelled():
            target.set_exception(asyncio.CancelledError())
            return
        exc = task.exception()
        if exc is not None:
            target.set_exception(exc)
        else:
            target.set_result(task.result())
    except BaseException as exc:  # pragma: no cover - defensive: the resolve-exactly-once invariant
        target.set_exception(exc)


def _set_result_if_pending(future: asyncio.Future[T], value: T) -> None:
    if not future.done():  # pragma: no branch - the future is only resolved here
        future.set_result(value)


def _set_exception_if_pending(future: asyncio.Future[T], error: BaseException) -> None:
    if not future.done():  # pragma: no branch - the future is only resolved here
        future.set_exception(error)


_active_bridge: contextvars.ContextVar[StepBridge | None] = contextvars.ContextVar(
    'pydantic_ai_harness.aws_lambda.active_bridge', default=None
)
_active_run = threading.Lock()


def current_bridge() -> StepBridge | None:
    return _active_bridge.get()


def in_durable_context() -> bool:
    return _active_bridge.get() is not None


@overload  # pragma: no cover - typing-only overload
def durable_agent_handler(
    func: Callable[[Any, ContextT], Coroutine[Any, Any, T]],
    /,
) -> Callable[[Any, ContextT], T]: ...


@overload  # pragma: no cover - typing-only overload
def durable_agent_handler(
    func: None = None,
    /,
    *,
    cancel_timeout: float = DEFAULT_CANCEL_TIMEOUT_SECONDS,
) -> Callable[
    [Callable[[Any, ContextT], Coroutine[Any, Any, T]]],
    Callable[[Any, ContextT], T],
]: ...


def durable_agent_handler(
    func: Callable[[Any, ContextT], Coroutine[Any, Any, T]] | None = None,
    /,
    *,
    cancel_timeout: float = DEFAULT_CANCEL_TIMEOUT_SECONDS,
) -> (
    Callable[[Any, ContextT], T]
    | Callable[
        [Callable[[Any, ContextT], Coroutine[Any, Any, T]]],
        Callable[[Any, ContextT], T],
    ]
):
    """Adapt an async handler body for the AWS durable execution decorator.

    `@durable_execution` must be outermost because its synchronous wrapper is what Lambda invokes.

    Example:
        ```python {test="skip"}
        @durable_execution
        @durable_agent_handler
        async def handler(event: dict[str, Any], context: DurableContext) -> str:
            result = await agent.run(event['prompt'])
            return result.output
        ```

    Args:
        func: Async durable handler body.
        cancel_timeout: Seconds to wait for an abandoned handler body to unwind. See `run_durable`.
    """

    def decorate(
        handler: Callable[[Any, ContextT], Coroutine[Any, Any, T]],
    ) -> Callable[[Any, ContextT], T]:
        if not inspect.iscoroutinefunction(handler):
            raise UserError(
                '`@durable_agent_handler` requires an async handler. `@durable_execution` must be the '
                'outermost decorator because it is what Lambda invokes. A synchronous handler should '
                'call `run_durable` directly instead.'
            )

        @functools.wraps(handler)
        def wrapped(event: Any, context: ContextT) -> T:
            return run_durable(lambda: handler(event, context), context=context, cancel_timeout=cancel_timeout)

        return wrapped

    if func is None:
        return decorate
    return decorate(func)


def run_durable(
    agent_run: Callable[[], Coroutine[Any, Any, T]],
    *,
    context: DurableStepContext,
    cancel_timeout: float = DEFAULT_CANCEL_TIMEOUT_SECONDS,
) -> T:
    """Run an async agent call from a synchronous Lambda durable handler.

    Hosts `agent_run()` on a background event loop and services its durable steps on the calling
    (handler) thread, so every `context.step(...)` is created in one continuous sequence on the
    thread Lambda invoked. Returns whatever `agent_run()` returns.

    Args:
        agent_run: Callable returning the coroutine to run, e.g. `lambda: agent.run(prompt)`.
            It is called once per handler invocation, including each replay.
        context: The `DurableContext` the durable handler was invoked with.
        cancel_timeout: Seconds to wait for a run abandoned by a suspension or an error to finish
            unwinding before returning. Raise it for a workload whose cleanup is genuinely slow.
            When it expires, the background event loop is retired so the next invocation builds a
            fresh loop and the cleanup cannot touch its loop-bound resources, such as a provider's
            cached HTTP client. The cleanup can still run during that invocation for the retired
            loop's grace period, so it can still affect module-global state or external systems.

    Example:
        ```python {test="skip"}
        @durable_execution
        def handler(event: dict[str, Any], context: DurableContext) -> str:
            result = run_durable(lambda: agent.run(event['prompt']), context=context)
            return result.output
        ```
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise UserError(
            '`run_durable()` blocks the calling thread until the agent run finishes, so it cannot be '
            f'called from a running event loop. An {ENGINE_NAME} durable handler is synchronous, so '
            'call it directly from the handler; if you already have an event loop, await the agent '
            'run instead.'
        )
    if _active_bridge.get() is not None:
        raise UserError(
            f'`run_durable()` is already active on this thread. An {ENGINE_NAME} durable handler runs '
            'one agent run at a time; call `run_durable()` once per handler invocation.'
        )
    if not _active_run.acquire(blocking=False):
        raise UserError(
            f'`run_durable()` is already active on another thread. An {ENGINE_NAME} execution '
            'environment has one shared agent event loop, so concurrent handler calls are unsafe.'
        )
    try:
        return _run_durable_on_agent_loop(agent_run, context=context, cancel_timeout=cancel_timeout)
    finally:
        _active_run.release()


def _run_durable_on_agent_loop(
    agent_run: Callable[[], Coroutine[Any, Any, T]],
    *,
    context: DurableStepContext,
    cancel_timeout: float,
) -> T:
    # Hashed so the run ID, which ends up in messages and UI message IDs, doesn't carry the account and function.
    execution_id = (
        str(uuid.uuid5(uuid.NAMESPACE_URL, context.state.durable_execution_arn))
        if isinstance(context, _ExecutionContext)
        else None
    )
    bridge = StepBridge(context, execution_id=execution_id)
    token = _active_bridge.set(bridge)
    loop = _agent_loop.get()
    run_context = contextvars.copy_context()
    tasks: list[asyncio.Task[None]] = []
    started = threading.Event()

    def schedule_run() -> None:
        try:
            tasks.append(
                run_context.run(lambda: loop.create_task(_finish(bridge, functools.partial(_replay_scoped, agent_run))))
            )
        except BaseException as exc:  # pragma: no cover - task creation failing is not reproducible
            # Nothing else will ever call `bridge.finish()` if the run never started, so
            # `consume()` below would block until Lambda timed the function out. Resolve it here.
            bridge.finish(error=exc)
        finally:
            # Always, so the `finally` below cannot wait on a flag a failed scheduling never set.
            started.set()

    try:
        loop.call_soon_threadsafe(schedule_run)
        if not started.wait(timeout=_LOOP_START_TIMEOUT_SECONDS):
            _agent_loop.retire(loop, None)
            raise AgentLoopGone(
                f'The {ENGINE_NAME} agent event loop did not start the scheduled run within '
                f'{_LOOP_START_TIMEOUT_SECONDS:g} seconds.'
            )
        return bridge.consume()
    finally:
        _active_bridge.reset(token)
        # The loop outlives the invocation, so a run abandoned by a suspension or an error escaping
        # the handler would otherwise keep running into the next warm invocation. Wait for it to
        # finish unwinding: an agent coroutine's `finally`/`__aexit__` cleanup runs during
        # cancellation, and letting that overlap the next invocation would touch shared provider
        # resources after the execution it belonged to was abandoned.
        if tasks:  # pragma: no branch - only empty when scheduling itself failed
            task = tasks[0]
            finished = threading.Event()
            finished_at: list[float] = []

            def record_completion() -> None:
                finished_at.append(time.monotonic())
                finished.set()

            def cancel_and_notify() -> None:
                if task.done():
                    # Already finished before the budget started; the flag alone says so.
                    finished.set()
                    return
                task.add_done_callback(lambda _: record_completion())
                task.cancel()

            try:
                loop.call_soon_threadsafe(cancel_and_notify)
            except RuntimeError:
                # The owner closes an unexpectedly stopped loop as soon as run_forever returns.
                # There is no live loop left on which cancellation cleanup could run.
                _agent_loop.retire(loop, task)
            else:
                # A single `Event.wait(timeout)` is not a deadline: a starved waiter can be woken by
                # the timeout and only read the flag once a late completion has set it, so the flag
                # alone cannot say the cleanup beat the budget. It only unblocks here; the decision
                # re-checks the task itself, judging a completion by the time the loop recorded it.
                deadline = time.monotonic() + cancel_timeout
                finished.wait(timeout=cancel_timeout)
                if not task.done() or (finished_at and finished_at[0] > deadline):
                    # Cleanup is still running, or it finished past the budget. Returning while it
                    # holds the shared loop is the leak this wait exists to prevent, so give the loop
                    # up: the next invocation gets a fresh one instead of inheriting this one's
                    # half-torn-down state.
                    _agent_loop.retire(loop, task)
