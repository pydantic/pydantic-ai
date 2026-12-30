"""Wait inside an agent run until something outside it resolves a token the run handed out.

A run waiting on input from outside (an approval, an answer, a review) hands a resume token to an
`ask` function. `ask` either answers right away, as a terminal prompt or an automated policy does, or
delivers the token to whoever will answer, by posting a Slack message, sending an email or writing a
database row, and the run waits until code elsewhere resolves the token with the answer.
[`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] is built on this, for a
handler that takes a resume token.

By default the wait happens in the current process: the token is a random ID, and
[`resolve_external_event`][pydantic_ai.external_events.resolve_external_event] or
[`fail_external_event`][pydantic_ai.external_events.fail_external_event], called from anywhere in the
same process (such as your approval endpoint), ends it. The wait only lives as long as the process.

Inside a durable run, the durable engine supplies the wait instead, so it survives restarts. On the
engines that suspend the run while it waits, it holds no compute while it lasts; on Prefect, the flow's
process keeps running and polls for the answer. Engines whose API hands out tokens map onto it directly: AWS Lambda
durable functions call it a callback, Restate an awakeable, Trigger.dev a waitpoint token, Vercel
Workflow a hook. An engine returns an [`ExternalEventWaiter`][pydantic_ai.external_events.ExternalEventWaiter]
from its durability capability's
[`external_event_waiter()`][pydantic_ai.durable_exec.BaseDurabilityCapability.external_event_waiter], and
`BaseDurabilityCapability.wrap_run` installs it for each durable agent run with
[`external_event_scope`][pydantic_ai.external_events.external_event_scope].
In the durable runs of an engine that installs none, the wait is refused:
a wait in process would not be recorded, so a replay would ask again, could get a different answer than
the one the run already acted on, and diverge from the engine's history.
Engines whose external events are addressed by name rather than by token (Temporal signals, Azure
Durable Task external events, DBOS messages, Hatchet events) can implement the same contract by encoding the
execution's ID and an event key in the token they hand out, as Temporal's and DBOS's do.
A waiter that has handed the token on and is about to park the run calls `_before_park`, which announces the wait
to the run, so stream consumers see it while it lasts.
"""

from __future__ import annotations

import asyncio
import secrets
import threading
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta

import anyio
from pydantic import JsonValue
from pydantic_core import PydanticSerializationError, to_jsonable_python

from pydantic_ai._deferred import DeferredToolResults, wrap_plain_call_values
from pydantic_ai._utils import await_maybe, is_async_callable, run_in_executor
from pydantic_ai.durable_exec._capability_operation import dispatches_as_durable_operation
from pydantic_ai.durable_exec._operation_backend import durable_unit_scope, in_durable_unit
from pydantic_ai.exceptions import UserError
from pydantic_ai.in_flight import durable_wait_scope

__all__ = (
    'ExternalEventError',
    'ExternalEventWaiter',
    'external_event_scope',
    'wait_for_external_event',
    'resolve_external_event',
    'fail_external_event',
)


class ExternalEventError(Exception):
    """The external event a run waited for will not arrive.

    Raised by [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event] when the
    wait's `timeout` elapsed, or the token was resolved with a failure instead of a payload. The message
    is the reason.
    """


class ExternalEventWaiter(ABC):
    """What a durable engine implements so a run can wait for an external event durably.

    An engine returns one from its durability capability's
    [`external_event_waiter()`][pydantic_ai.durable_exec.BaseDurabilityCapability.external_event_waiter]. See
    [Waiting for external events](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/#waiting-for-external-events).
    """

    @abstractmethod
    async def wait(
        self,
        name: str,
        *,
        ask: Callable[[str], Awaitable[JsonValue]],
        timeout: timedelta | None,
    ) -> JsonValue:
        """Create a resume token, pass it to `ask`, and unless `ask` answered, suspend the run until the token is resolved.

        The engine must journal every part, so that a replay of the run returns the recorded payload
        without creating a second token or calling `ask` again.

        Args:
            name: A name for the wait in the engine's history, stable across replays.
            ask: Called once with the token, inside a durable unit whose result the engine records.
                It returns the payload when it answered right away, and the wait returns that
                payload without suspending. It returns `None` when it handed the token to whoever
                will resolve it, and the wait suspends until they do.
            timeout: How long to wait before giving up, or `None` to wait as long as the engine allows.

        Returns:
            The payload `ask` returned, or else the JSON payload the token was resolved with.

        Raises:
            ExternalEventError: The timeout elapsed, or the token was resolved with a failure.
        """


_on_wait: ContextVar[Callable[[str], Awaitable[None]] | None] = ContextVar('_on_external_event_wait', default=None)
"""What to call with the token once `ask` handed it on and the run is about to wait, for the current wait."""


async def _before_park(token: str) -> None:
    """The step a waiter takes after `ask` returned `None` and before it parks the run, unless the token is already resolved.

    It announces the wait to the run, so a stream consumer sees that it's pending: `HandleDeferredToolCalls` emits
    `DeferredToolCallsWaitStartEvent`. The in-process waiter, Temporal's, Azure Durable Task's and Hatchet's call it:
    Azure's and Hatchet's have announced since their first release, so they have no histories recorded without it. The
    DBOS, Prefect, AWS Lambda, Absurd and pgtask waiters don't yet (https://github.com/pydantic/pydantic-ai/issues/13207): announcing adds an event
    dispatch, a durable unit of its own, to the history those engines identify units by the order of, so it needs a
    way to keep histories recorded without it replaying, as Temporal's `workflow.patched` does. Waiters that don't call
    it still work; the run then waits without announcing it.

    On an engine that parks a run by ending it (`DurabilityEngineSpec.keeps_tasks_across_waits=False`), this is also
    where the run's `'drain'` in-flight work is to finish before the run parks, each piece bounded by its tool's timeout, once
    `ctx.in_flight` is available there (https://github.com/pydantic/pydantic-ai/issues/16537): that is the decided
    behavior for Absurd and pgtask. Until then `ctx.in_flight` is refused on those engines, so no such work exists.
    Making it live takes two changes: the Absurd and pgtask waiters have to call this, which needs the same answer
    for histories recorded without it as announcing does (#13207), and `InFlightRegistry._durable_wait`, which drains
    `'drain'` work after the wait, has to drain it here instead when `ctx.durability.keeps_tasks_across_waits` is
    `False`.
    """
    if (on_wait := _on_wait.get()) is not None:
        await on_wait(token)


_current_waiter: ContextVar[ExternalEventWaiter | None] = ContextVar('_current_external_event_waiter', default=None)


@dataclass(frozen=True)
class _OperationAsk:
    """An `ask` that is a capability's durable operation, which a waiter can run as its own durable unit.

    Called, it runs the operation inline inside the waiter's durable unit, as every `ask` is called. A
    waiter whose units can't run the run's own objects, such as Temporal's, whose workflow sandbox holds
    its own copy of the agent, calls `dispatch` from the run itself instead, outside any unit: the engine
    runs the operation as the capability's own durable unit, on the worker's copy of the capability.
    """

    inline: Callable[[str], Awaitable[JsonValue]]
    dispatch: Callable[[str], Awaitable[JsonValue]]

    async def __call__(self, token: str) -> JsonValue:
        return await self.inline(token)


@contextmanager
def external_event_scope(waiter: ExternalEventWaiter) -> Generator[ExternalEventWaiter]:
    """Install `waiter` for the code inside, typically one durable agent run.

    [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event] called inside
    the scope waits through `waiter` instead of in the current process.
    """
    token = _current_waiter.set(waiter)
    try:
        yield waiter
    finally:
        _current_waiter.reset(token)


@dataclass(eq=False)
class _PendingEvent:
    """One in-process wait: the outcome a resolver sets, and how to wake the waiting task from any thread."""

    done: anyio.Event
    wake: Callable[[], object]
    """Sets `done` on the waiting task's event loop; safe to call from any thread."""
    payload: JsonValue = None
    error: ExternalEventError | None = None
    resolved: bool = False
    """Set, with `payload` or `error`, by the one resolver that takes the wait out of the registry."""

    @classmethod
    def for_current_task(cls) -> _PendingEvent:
        done = anyio.Event()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Not on asyncio, so on Trio, the only other backend AnyIO runs on.
            import trio

            trio_token = trio.lowlevel.current_trio_token()
            return cls(done=done, wake=lambda: trio_token.run_sync_soon(done.set))
        return cls(done=done, wake=lambda: loop.call_soon_threadsafe(done.set))


_pending_events: dict[str, _PendingEvent] = {}
"""The in-process waits that are still pending, by token. Each wait removes its own entry when it ends."""

_pending_events_lock = threading.Lock()
"""Taking a wait out of the registry and settling its outcome is one step, for resolvers on any thread."""


class _InProcessWaiter(ExternalEventWaiter):
    """The waiter used outside a durable run: the token is a random ID, resolved through `resolve_external_event`."""

    async def wait(
        self,
        name: str,
        *,
        ask: Callable[[str], Awaitable[JsonValue]],
        timeout: timedelta | None,
    ) -> JsonValue:
        token = secrets.token_urlsafe(32)
        pending = _PendingEvent.for_current_task()
        _pending_events[token] = pending
        try:
            # The timeout also bounds `ask`, so an answerer that asks a person directly is cancelled with it.
            with anyio.move_on_after(None if timeout is None else timeout.total_seconds()):
                answer = await ask(token)
                if answer is not None:
                    return answer
                # A resolver called from inside `ask` already settled the wait: there's nothing to announce.
                if not pending.resolved:
                    await _before_park(token)
                await pending.done.wait()
        finally:
            with _pending_events_lock:
                _pending_events.pop(token, None)
        # Read after the entry is gone: a resolver either settled the outcome before that, and was told it
        # succeeded, or found no wait and raised. A resolution that landed as the timeout fired still counts.
        if not pending.resolved:
            raise ExternalEventError(f'No resolution arrived within {timeout}.')
        if pending.error is not None:
            raise pending.error
        return pending.payload


_IN_PROCESS_WAITER = _InProcessWaiter()


@dataclass
class _UnsupportedWaiter(ExternalEventWaiter):
    """Refuses to wait, for the durable runs of an engine that can't record a wait for an external event."""

    engine_name: str

    async def wait(
        self, name: str, *, ask: Callable[[str], Awaitable[JsonValue]], timeout: timedelta | None
    ) -> JsonValue:
        raise UserError(
            f'{self.engine_name} does not support waiting for external events yet, such as answers to a '
            '`HandleDeferredToolCalls` handler that takes a resume token or to `AskUser` (https://github.com/pydantic/pydantic-ai/issues/12975). A wait in process would '
            'not be recorded: a replay would ask again and could get a different answer than the one the run '
            'already acted on, diverging from the recorded history, and a restart would lose the wait. End the '
            'run with `DeferredToolRequests` output and start a new run with the results, or use an engine that '
            'supports it, such as Temporal with `TemporalDurability`, DBOS with `DBOSDurability`, Prefect with '
            '`PrefectDurability`, Hatchet with `HatchetDurability`, or AWS Lambda durable functions with '
            '`AWSLambdaDurability`, Absurd with `AbsurdDurability` or Azure Durable Task with '
            '`AzureDurableTaskDurability`, all from `pydantic-ai-harness`.'
        )


@contextmanager
def _refuse_unsupported_external_events(engine_name: str) -> Generator[None]:
    """Refuse waits inside, unless the code around the run already installed a waiter that supports them.

    Installed by `BaseDurabilityCapability.wrap_run` around every durable run, so that every engine
    refuses a wait it can't record instead of waiting in process.
    """
    if _current_waiter.get() is not None:
        yield
        return
    with external_event_scope(_UnsupportedWaiter(engine_name)):
        yield


async def wait_for_external_event(
    name: str,
    *,
    ask: Callable[[str], Awaitable[object | None] | object | None],
    timeout: timedelta | None = None,
) -> JsonValue:
    """Hand a resume token to `ask`, and return the answer `ask` gives or else the payload the token is resolved with.

    A resume token is created and `ask` is called with it once. `ask` either answers right away, as a
    terminal prompt or an automated policy does, by returning the payload, or hands the token to whoever
    will answer, by posting to Slack, sending an email or writing a database row, and returns `None`. Then
    code you write elsewhere delivers the answer by resolving the token. A payload of `None` can't be
    returned from `ask`; resolve the token with it instead.

    Outside a durable run, the wait happens in this process, and
    [`resolve_external_event`][pydantic_ai.external_events.resolve_external_event] or
    [`fail_external_event`][pydantic_ai.external_events.fail_external_event] ends it. It only lives
    as long as the process does.

    Inside a durable run on an engine that supports it, currently Temporal through
    [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability], DBOS through
    [`DBOSDurability`][pydantic_ai.durable_exec.dbos.DBOSDurability], Prefect through
    [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability], Hatchet through
    [`HatchetDurability`][pydantic_ai.durable_exec.hatchet.HatchetDurability], and AWS Lambda durable
    functions, Absurd and Azure Durable Task through Pydantic AI Harness's `AWSLambdaDurability`,
    `AbsurdDurability` and `AzureDurableTaskDurability`,
    the engine records the token, the answer `ask` returns and the payload, so the wait survives
    restarts and a replay doesn't ask again. All but Prefect suspend the run while it waits; Prefect
    polls for the payload in the flow's process. Hatchet's durable task waits for the event until its eviction
    policy evicts it, which ends the run until the event arrives. The token is then resolved through the engine's API.
    Inside an agent run on a durable engine that doesn't support it, the engine refuses the wait with a
    `UserError`: a wait in process would not be recorded, so a replay would ask again and could get a
    different answer than the one the run already acted on, and a restart would lose the wait.

    A durable wait called from a `handle_deferred_tool_calls` capability hook, as
    [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] does, also applies the
    `on_end` of the run's [in-flight work][pydantic_ai.in_flight.InFlightOnEnd]. `'cancel'` work is cancelled
    before the wait. A wait that returns does so only once `'drain'` work has finished as well.

    Args:
        name: A name for the wait in a durable engine's history. Keep it stable across deployments.
        ask: Sync or async function called with the token, returning the answer or `None`. A sync
            function runs in a worker thread, like a sync tool. An answer is converted to its JSON form,
            as it is on its way through a durable engine. In a durable run, an exception it raises fails
            the durable unit it runs in, which the engine retries according to its policy, so it must
            return quickly and be safe to call again. `ask` can also be a capability's
            [`@durable_operation`][pydantic_ai.capabilities.durable_operation] method, bound to the capability,
            with its leading arguments bound with `functools.partial`, as `HandleDeferredToolCalls` and
            Pydantic AI Harness's `AskUser` pass it. On Temporal, Azure Durable Task and Hatchet, the wait then
            runs it as that capability's own durable operation, an activity or child task that calls the method
            with its own `RunContext`, like a tool (on Temporal, on the worker's copy of the capability); other
            engines call it inside the wait's durable unit, as they call any `ask`. The capability needs an
            `id`. On Azure Durable Task and Hatchet, `ask` has to be such an operation: orchestrator code
            can't do I/O on Azure Durable Task, and on Hatchet the child task can run on another worker, so a
            plain function has nowhere to run.
        timeout: How long to wait before giving up, or `None` to wait without a limit (or, in a
            durable run, as long as the engine allows). In process, it also bounds `ask`: an async
            `ask` still running when it elapses is cancelled.

    Returns:
        The JSON payload `ask` returned, or the token was resolved with.

    Raises:
        ExternalEventError: The timeout elapsed, or the token was resolved with a failure.
        UserError: The wait was requested from inside a durable unit, such as a tool call, or inside a
            durable agent run on an engine that does not support waiting for external events; or, on Azure
            Durable Task or Hatchet, `ask` isn't a capability's durable operation; or `ask` returned a value that can't
            be converted to JSON.
    """
    return await _wait_for_external_event(name, ask=ask, timeout=timeout, on_wait=None)


async def _wait_for_external_event(
    name: str,
    *,
    ask: Callable[[str], Awaitable[object | None] | object | None],
    timeout: timedelta | None,
    on_wait: Callable[[str], Awaitable[None]] | None,
) -> JsonValue:
    """`wait_for_external_event`, also calling `on_wait` with the token when the run starts waiting."""
    _check_timeout(timeout)
    if in_durable_unit():
        raise UserError(
            '`wait_for_external_event()` was called from inside a durable unit, such as a tool call or an '
            '`ask` callback. The wait has to be recorded by the durable run itself, so resolve the call '
            'with a `HandleDeferredToolCalls` handler that takes a resume token, or call it from a '
            '`handle_deferred_tool_calls` capability hook only outside '
            'durable runs or on an engine that supports waiting for external events, such as Temporal with '
            '`TemporalDurability`, DBOS with `DBOSDurability`, Prefect with `PrefectDurability`, Hatchet with '
            '`HatchetDurability`, AWS Lambda durable functions with `AWSLambdaDurability`, Absurd with '
            '`AbsurdDurability` or Azure Durable Task with `AzureDurableTaskDurability`.'
        )
    # A durable engine installs its waiter, or one that refuses, for its runs; elsewhere, wait in process.
    durable_waiter = _current_waiter.get()
    waiter = durable_waiter or _IN_PROCESS_WAITER

    async def ask_with_token(token: str) -> JsonValue:
        # `ask` runs inside the engine's durable unit, so mark it as one: a durable operation it
        # calls runs directly, and a wait it starts is rejected above.
        with durable_unit_scope():
            # A plain bool, so the checker keeps `ask`'s declared return type in both branches.
            is_async: bool = is_async_callable(ask)
            if is_async:
                answer = await await_maybe(ask(token))
            else:
                answer = await await_maybe(await run_in_executor(ask, token))
        return None if answer is None else _to_json(answer)

    wait_ask: Callable[[str], Awaitable[JsonValue]] = ask_with_token
    if dispatches_as_durable_operation(ask):

        async def dispatch(token: str) -> JsonValue:
            # Outside `durable_unit_scope`: the run's dispatcher sends the operation to its own durable unit.
            answer = await await_maybe(ask(token))
            return None if answer is None else _to_json(answer)

        wait_ask = _OperationAsk(inline=ask_with_token, dispatch=dispatch)
    context_token = _on_wait.set(on_wait)
    try:
        if durable_waiter is None:
            return await waiter.wait(name, ask=wait_ask, timeout=timeout)

        # A durable wait applies the `on_end` of the run's in-flight work: see `InFlightOnEnd`.
        async with durable_wait_scope():
            return await waiter.wait(name, ask=wait_ask, timeout=timeout)
    finally:
        _on_wait.reset(context_token)


def resolve_external_event(token: str, payload: object) -> None:
    """End an in-process [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event] with `payload`.

    Call it from anywhere in the process the run is waiting in, such as the endpoint your approval UI
    posts to, from any thread. A token from a durable engine is resolved through that engine's API
    instead, such as [`resolve_external_event`][pydantic_ai.durable_exec.temporal.resolve_external_event]
    from `pydantic_ai.durable_exec.temporal`, [`resolve_external_event`][pydantic_ai.durable_exec.dbos.resolve_external_event]
    from `pydantic_ai.durable_exec.dbos`, [`resolve_external_event`][pydantic_ai.durable_exec.prefect.resolve_external_event]
    from `pydantic_ai.durable_exec.prefect`,
    [`resolve_external_event`][pydantic_ai.durable_exec.hatchet.resolve_external_event]
    from `pydantic_ai.durable_exec.hatchet`, AWS Lambda's `SendDurableExecutionCallbackSuccess`,
    `pydantic_ai_harness.absurd.resolve_external_event` for Absurd, or
    `pydantic_ai_harness.azure_durable_task.resolve_external_event` for Azure Durable Task.

    `payload` is converted to its JSON form, as it would be on its way through a durable engine, so the
    wait gets the same value in process as on an engine.

    Raises:
        UserError: `payload` can't be converted to JSON, or no in-process wait has this token: it is
            wrong, from another process, or its wait already ended because it was resolved, timed out
            or was cancelled.
    """
    _settle(token, payload=_to_json(payload))


def fail_external_event(token: str, reason: str) -> None:
    """End an in-process [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event] without a payload.

    The wait raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] with `reason`,
    as it does when it times out. [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]
    then denies the pending calls with `reason` in the message to the model.

    Raises:
        UserError: No in-process wait has this token: it is wrong, from another process, or its wait
            already ended because it was resolved, timed out or was cancelled.
    """
    _settle(token, error=ExternalEventError(reason))


def _settle(token: str, *, payload: JsonValue = None, error: ExternalEventError | None = None) -> None:
    """Take the wait for `token` out of the registry and settle its outcome, so that only one resolver ever does."""
    with _pending_events_lock:
        pending = _pending_events.pop(token, None)
        if pending is None:
            raise UserError(
                'No wait in this process has this token: it is wrong, from another process, or its wait already '
                'ended because it was resolved, timed out or was cancelled.'
            )
        pending.payload = payload
        pending.error = error
        pending.resolved = True
    # The outcome is settled, so a wait that ended by timeout or cancellation in the meantime, and whose
    # event loop has since closed, needs no waking. Trio's `RunFinishedError` is a `RuntimeError` too.
    with suppress(RuntimeError):
        pending.wake()


def _to_json(payload: object) -> JsonValue:
    """The JSON form of a payload, as it would arrive through a durable engine."""
    try:
        if isinstance(payload, DeferredToolResults):
            # Read back, a plain `calls` value that spells a call result would become that result.
            payload = wrap_plain_call_values(payload, by_alias=True)
        return to_jsonable_python(payload, by_alias=True)
    except PydanticSerializationError as error:
        raise UserError(f'The payload for an external event must be JSON-serializable: {error}') from error


def _check_timeout(timeout: timedelta | None) -> None:
    """Reject a `timeout` that is not positive."""
    if timeout is not None and timeout <= timedelta(0):
        raise UserError(f'`timeout` must be positive, got {timeout!r}.')
