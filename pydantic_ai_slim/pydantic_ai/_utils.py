from __future__ import annotations as _annotations

import ast
import asyncio
import copy
import functools
import hashlib
import inspect
import linecache
import math
import os
import re
import sys
import tempfile
import textwrap
import time
import uuid
import warnings
import weakref
from builtins import BaseExceptionGroup as BaseExceptionGroup
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Container,
    Generator,
    Iterable,
    Iterator,
    Mapping,
)
from concurrent.futures import Executor
from contextlib import aclosing, asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar, copy_context
from dataclasses import MISSING, dataclass, fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from functools import partial
from pathlib import Path
from types import FrameType, GenericAlias
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    TypeAlias,
    TypeGuard,
    get_args,
    get_origin,
    overload,
)
from urllib.parse import unquote, unquote_plus, urlparse, urlsplit, urlunsplit

import anyio
from anyio.to_thread import run_sync
from pydantic import BaseModel, JsonValue, SecretStr, TypeAdapter
from pydantic._internal import _decorators, _typing_extra
from pydantic.json_schema import JsonSchemaValue
from typing_extensions import ParamSpec, TypeIs, TypeVar, is_typeddict
from typing_inspection import typing_objects
from typing_inspection.introspection import is_union_origin

from pydantic_graph._utils import (
    AbstractSpan,
    get_signature as get_signature,
    run_until_complete as _graph_run_until_complete,
)
from pydantic_graph.exceptions import UnsupportedEventLoopError
from pydantic_graph.util import get_callable_name

from ._json_schema_keywords import iter_subschemas
from .exceptions import UserError

AbstractSpan = AbstractSpan

if TYPE_CHECKING:
    from pydantic_ai.agent import AgentRun, AgentRunResult
    from pydantic_graph import GraphRun

    from . import messages as _messages
    from .models import ModelRequestContext
    from .tools import ObjectJsonSchema


def validate_model_response(response: _messages.ModelResponse | None) -> _messages.ModelResponse:
    """Return `response`, raising `UserError` when a model-request hook returned `None` instead of one."""
    if response is None:
        raise UserError(
            'A `wrap_model_request` or `after_model_request` hook returned `None` instead of a `ModelResponse`. '
            'Return a `ModelResponse`.'
        )
    return response


def validate_before_model_request_context(request_context: ModelRequestContext | None) -> ModelRequestContext:
    """Return `request_context`, raising `UserError` when a `before_model_request` hook returned `None`."""
    if request_context is None:
        raise UserError(
            'A `before_model_request` hook returned `None` instead of a `ModelRequestContext`. '
            'Return a `ModelRequestContext`.'
        )
    return request_context


_P = ParamSpec('_P')
_R = TypeVar('_R')

_disable_threads: ContextVar[bool] = ContextVar('_disable_threads', default=sys.platform == 'emscripten')
_thread_executor: ContextVar[Executor | None] = ContextVar('_thread_executor', default=None)
_in_sync_callback: ContextVar[bool] = ContextVar('_in_sync_callback', default=False)
# Any cancellation delivered while awaiting a worker thread abandons that thread, not just the one a
# deadline schedules: `anyio` cannot tell them apart. That is acceptable only because this dial is set
# tightly around calls that are already armed with a deadline, whose owner asked for a timeout.
_abandon_on_cancel: ContextVar[bool] = ContextVar('_abandon_on_cancel', default=False)


def check_no_nested_sync_run() -> None:
    """Reject sync agent entry points inside sync callbacks dispatched by Pydantic AI.

    Sync tools, output functions, and similar callbacks are dispatched through
    [`run_in_executor`][pydantic_ai._utils.run_in_executor], which flags the callback's context —
    whether the callback runs on a worker thread or inline under [`disable_threads`][pydantic_ai._utils.disable_threads].
    On a worker thread, a nested sync run starts a second event loop that can deadlock against an async
    resource bound to the parent run's loop; inline, it would drive the already-running loop and fail
    anyway. Either way we fail fast with guidance instead.
    """
    if _in_sync_callback.get():
        raise UserError(
            '`Agent.run_sync()` and `Agent.run_stream_sync()` cannot be used inside a synchronous tool, '
            'output function, or other function called during an agent run, as they can deadlock the run. '
            'Make the function `async def` and use `await agent.run(...)` or `async with agent.run_stream(...)` instead.'
        )


def run_until_complete(coro: Awaitable[_R]) -> _R:
    """Run `coro` to completion on the event loop, for use by the sync wrappers.

    Wraps `pydantic_graph`'s `run_until_complete()` to report an event loop that can't be driven by the caller
    -- like Temporal's workflow event loop -- as a `UserError`, which is how the rest of the library reports
    usage mistakes, and which durable execution integrations know to treat as a deterministic failure rather
    than an infrastructure one to retry.
    """
    try:
        return _graph_run_until_complete(coro)
    except UnsupportedEventLoopError as e:
        raise UserError(e.message) from e


@contextmanager
def disable_threads() -> Generator[None]:
    """Context manager to disable thread-based execution for sync functions.

    Inside this context, sync functions will execute inline rather than
    being sent to a thread pool via [`anyio.to_thread.run_sync`][anyio.to_thread.run_sync].

    This is useful in environments where threading is restricted, such as
    Temporal workflows which use a sandboxed event loop. On emscripten,
    sync callbacks already run inline by default because Python threads are
    unavailable there.

    Yields:
        None
    """
    token = _disable_threads.set(True)
    try:
        yield
    finally:
        _disable_threads.reset(token)


@contextmanager
def using_thread_executor(executor: Executor) -> Generator[None]:
    """Context manager to use a custom executor for running sync functions in threads.

    Inside this context, sync functions will be executed using the provided executor
    via [`asyncio.get_running_loop().run_in_executor()`][asyncio.loop.run_in_executor]
    instead of the default [`anyio.to_thread.run_sync`][anyio.to_thread.run_sync].

    This is useful in long-running servers (e.g. FastAPI) where thread accumulation
    from ephemeral anyio worker threads can be a problem, and you want to use a bounded
    `ThreadPoolExecutor` instead.

    Args:
        executor: The executor to use for running sync functions.

    Yields:
        None
    """
    token = _thread_executor.set(executor)
    try:
        yield
    finally:
        _thread_executor.reset(token)


@contextmanager
def abandon_threads_on_cancel() -> Generator[None]:
    """Context manager to abandon worker threads running sync functions when they're cancelled.

    Inside this context, a cancellation delivered while awaiting a worker thread abandons that thread
    -- it runs to completion in the background and its result is discarded -- instead of waiting for it
    to finish. Outside it, [`anyio.to_thread.run_sync`][anyio.to_thread.run_sync] shields the await, so
    the cancellation is only delivered once the thread returns.

    This is used around calls that carry a deadline, so that [`anyio.fail_after`][anyio.fail_after] can
    actually raise `TimeoutError` when a sync function overruns it, rather than only after it returns.

    Yields:
        None
    """
    token = _abandon_on_cancel.set(True)
    try:
        yield
    finally:
        _abandon_on_cancel.reset(token)


async def run_in_executor(func: Callable[_P, _R], *args: _P.args, **kwargs: _P.kwargs) -> _R:
    @overload
    def call_with_sync_agent_guard(return_outcome: Literal[False] = False) -> _R: ...

    @overload
    def call_with_sync_agent_guard(
        return_outcome: Literal[True],
    ) -> tuple[Literal[True], _R] | tuple[Literal[False], BaseException]: ...

    def call_with_sync_agent_guard(
        return_outcome: bool = False,
    ) -> _R | tuple[Literal[True], _R] | tuple[Literal[False], BaseException]:
        token = _in_sync_callback.set(True)
        try:
            value = func(*args, **kwargs)
            return (True, value) if return_outcome else value
        except BaseException as exc:
            if return_outcome:
                return False, exc
            raise
        finally:
            _in_sync_callback.reset(token)

    if _disable_threads.get():
        return call_with_sync_agent_guard()

    executor = _thread_executor.get()
    if executor is not None:
        loop = asyncio.get_running_loop()
        ctx = copy_context()
        return await loop.run_in_executor(executor, ctx.run, call_with_sync_agent_guard)

    # AnyIO's worker future retains a raised error in its own traceback. Relay an outcome only here:
    # ThreadPoolExecutor needs a propagated exception to clear its worker frame.
    outcome = await run_sync(partial(call_with_sync_agent_guard, True), abandon_on_cancel=_abandon_on_cancel.get())
    try:
        if outcome[0] is True:
            return outcome[1]
        raise outcome[1]
    finally:
        del outcome


def is_model_like(type_: Any) -> bool:
    """Check if something is a pydantic model, dataclass or typedict.

    These should all generate a JSON Schema with `{"type": "object"}` and therefore be usable directly as
    function parameters.
    """
    return bool(
        isinstance(type_, type)
        and not isinstance(type_, GenericAlias)
        and (
            issubclass(type_, BaseModel)
            or is_dataclass(type_)  # pyright: ignore[reportUnknownArgumentType]
            or is_typeddict(type_)  # pyright: ignore[reportUnknownArgumentType]
            or getattr(type_, '__is_model_like__', False)  # pyright: ignore[reportUnknownArgumentType]
        )
    )


def check_object_json_schema(schema: JsonSchemaValue) -> ObjectJsonSchema:
    from .exceptions import UserError

    if schema.get('type') == 'object':
        return schema
    elif ref := schema.get('$ref'):
        prefix = '#/$defs/'
        # Return the referenced schema unless it contains additional nested references.
        if (
            ref.startswith(prefix)
            and (resolved := schema.get('$defs', {}).get(ref[len(prefix) :]))
            and resolved.get('type') == 'object'
            and not contains_ref(resolved)
        ):
            return resolved
        return schema
    else:
        raise UserError('Schema must be an object')


def contains_ref(node: JsonValue) -> bool:
    """Whether a `$ref` appears anywhere in `node`."""
    if isinstance(node, dict):
        return '$ref' in node or any(contains_ref(value) for value in node.values())
    if isinstance(node, list):
        return any(contains_ref(value) for value in node)
    return False


T = TypeVar('T')


def check_tools_prepare_func_result(result: Iterable[T] | None, prepare_func: Any) -> list[T]:
    """Validate and normalize a tool-prepare callback result."""
    if result is None:
        raise UserError(
            f'Prepare function {get_callable_name(prepare_func)!r} returned `None`; '
            'return `[]` to expose no tools, or return `tool_defs` to pass them through unchanged.'
        )
    return list(result)


@dataclass
class Some(Generic[T]):
    """Analogous to Rust's `Option::Some` type."""

    value: T


Option: TypeAlias = Some[T] | None
"""Analogous to Rust's `Option` type, usage: `Option[Thing]` is equivalent to `Some[Thing] | None`."""


async def gather(*coros: Awaitable[T]) -> list[T]:
    """Run awaitables concurrently via an `anyio` task group and return results in input order.

    Unlike `asyncio.gather`, a failure in one coroutine cancels the rest instead of leaving them
    as orphan background tasks. If exactly one task fails, its exception is re-raised directly to
    match `asyncio.gather`'s shape; multi-failure cases propagate as an `ExceptionGroup`.

    A single awaitable has nothing to run alongside, so it is awaited directly in the calling task.
    """
    if len(coros) == 1:
        return [await coros[0]]

    sentinel = Unset()
    results: list[T | Unset] = [sentinel] * len(coros)

    async def _run(index: int, coro: Awaitable[T]) -> None:
        results[index] = await coro

    try:
        async with anyio.create_task_group() as tg:
            for i, coro in enumerate(coros):
                tg.start_soon(_run, i, coro)
    except BaseExceptionGroup as eg:
        if len(eg.exceptions) == 1:
            exc = eg.exceptions[0]
            exc.__suppress_context__ = True
            raise exc
        raise

    final_results: list[T] = []
    for result in results:
        assert not isinstance(result, Unset)
        final_results.append(result)
    return final_results


async def cancel_and_drain(
    *tasks: asyncio.Task[Any], msg: object = None, already_cancelled: Container[asyncio.Task[Any]] = ()
) -> None:
    """Cancel any tasks still running and wait for them to finish unwinding.

    Cleanup-only: results and exceptions from `tasks` are intentionally discarded so a
    cancelled child cannot replace an exception already propagating in the caller.
    Use after `asyncio.create_task` when an outer cancel/exception means the spawned
    tasks must be torn down before the caller exits.

    Tasks in `already_cancelled` are only drained: a second native cancel would cut their cleanup, even under an
    `anyio` shield.
    """
    for task in tasks:
        if not task.done() and task not in already_cancelled:
            task.cancel(msg=msg)

    # Pydantic Graph runs nodes under AnyIO cancel scopes. Once the outer scope
    # is cancelled, AnyIO uses level cancellation and can keep re-cancelling at
    # each await. Shield the drain so child tasks get one explicit cancel above,
    # then can finish normal async `finally` cleanup before we re-raise.
    with anyio.CancelScope(shield=True):
        await asyncio.gather(*tasks, return_exceptions=True)


@asynccontextmanager
async def acquire_shielded(lock: anyio.Lock) -> AsyncGenerator[None]:
    """Hold `lock` for the block, shielding only the acquire from `anyio` cancellation.

    A cancelled scope can't stop an exit before it releases its entry, but it still cuts an `await` in the block
    that doesn't shield itself.
    """
    with anyio.CancelScope(shield=True):
        await lock.acquire()
    try:
        yield
    finally:
        lock.release()


def in_cancelled_anyio_scope() -> bool:
    """Whether the current task is inside a cancelled `anyio` cancel scope that no shield stops."""
    # `anyio` reports a cancelled enclosing scope as a deadline of minus infinity.
    return anyio.current_effective_deadline() == -math.inf


class ScopedTask(Generic[T]):
    """An `asyncio` task that takes its awaiter's cancellation in the form it arrived, so `anyio` shields in it hold.

    The task runs its awaitable under an `anyio` cancel scope it owns, outside the awaiter's `anyio` cancel scopes. A
    plain `await task` would forward each cancellation of the awaiter into it natively, and on asyncio a native
    cancellation goes through `anyio` shields: a cancelled `anyio` scope re-cancels the awaiter every loop iteration,
    so shielded work in the task would be cut short. Wait for the task with `wait()` or `result()` instead.
    """

    def __init__(self, awaitable: Awaitable[T]):
        # `run()` must not close over `self`: a cancelled task keeps its `CancelledError`, whose traceback holds
        # `run()`'s frame, so a reference to `self` there cycles back through `self.task` and keeps the run's frames,
        # and the run's `deps`, alive until garbage collection.
        self._scope = scope = anyio.CancelScope()
        self._native_cancel_passed_on = False

        async def run() -> T:
            with scope:
                return await awaitable
            # The scope caught the cancellation passed on to it: end cancelled, as a native cancellation would.
            raise asyncio.CancelledError

        self.task = asyncio.create_task(run())

    async def wait(self) -> None:
        """Wait for the task to finish and discard its outcome, then re-raise the awaiter's cancellation, if any.

        Each cancellation of the awaiter is passed on to the task. An `anyio` cancellation is passed on as a cancel of
        the task's own scope, so shielded work in the task finishes and the rest is cut, as in the awaiter; so is a
        native one that arrives first while the awaiter is in a cancelled `anyio` scope. Every other native
        cancellation, including one after an `anyio` cancellation, is passed on as one native cancel with its message,
        and a later `anyio` cancellation, such as a deadline, still reaches the task's scope. The first cancellation is
        the one re-raised.

        The outcome is read before it's discarded: until it's read, a cancelled task keeps its `CancelledError`, whose
        traceback holds the task's frames.
        """
        cancellation = await self.wait_passing_on_cancellation()
        with suppress(asyncio.CancelledError):
            self.task.exception()
        if cancellation is not None:
            try:
                raise cancellation
            finally:
                del cancellation

    async def result(self) -> T:
        """Wait for the task like `wait()` and return its result.

        An error the task raised wins over a cancellation of the awaiter, and so does a result it returned after
        absorbing a native cancellation passed on to it: the awaiter can record it before `raise_if_cancelling`
        re-asserts the cancellation. A cancellation that arrives once the task has returned is re-raised instead of the
        result, as from a plain `await`. After `anyio` cancellations alone, the awaiter's cancellation is re-raised
        instead of a result, since finalizing under the cancelled scope would raise a `CancelledError` the scope doesn't
        catch. An awaiter that must keep that result reads it from `task`.
        """
        cancellation = await self.wait_passing_on_cancellation()
        if cancellation is not None and (
            self.task.cancelled() or (self.task.exception() is None and not self._native_cancel_passed_on)
        ):
            # Read the task's outcome before re-raising the awaiter's cancellation instead, as `wait()` does.
            with suppress(asyncio.CancelledError):
                self.task.exception()
            try:
                raise cancellation
            finally:
                del cancellation
        # On some CPython versions, such as 3.12.15 and 3.13.3, the cancellation's traceback keeps the frame of
        # `wait_passing_on_cancellation()` linked to this one through `f_back`, so a local that keeps the cancellation
        # here would cycle with it after the task absorbed it and returned.
        del cancellation
        return self.task.result()

    async def wait_passing_on_cancellation(self) -> asyncio.CancelledError | None:
        """Wait for the task to finish, pass each cancellation of the awaiter on to it, and return the first one.

        It returns the cancellation instead of raising it, so callers can read the task's outcome outside this `except`
        block: a `CancelledError` the task raised, which may be the run's own error, would otherwise be chained to the
        awaiter's through `__context__`. A caller must `del` the returned cancellation in the frame that raises it or
        returns: the cancellation's traceback can reach that frame, so a local that keeps it there would cycle with it
        and keep the task's frames alive until garbage collection.
        """
        try:
            await asyncio.wait((self.task,))
        except asyncio.CancelledError as cancellation:
            message = self._cancellation_message(cancellation)
            shielded = False
            while not self.task.done():
                if not shielded and in_cancelled_anyio_scope():
                    # A cancelled scope re-cancels the awaiter every loop iteration, so from here wait out the task
                    # shielded. Only a native cancel gets through the shield.
                    self._scope.cancel()
                    shielded = True
                else:
                    # Keep waiting after a native cancel, so a later cancellation of the awaiter still reaches the task.
                    self.task.cancel(message)
                    self._native_cancel_passed_on = True
                with anyio.CancelScope(shield=shielded):
                    try:
                        await asyncio.wait((self.task,))
                    except asyncio.CancelledError as exc:
                        message = self._cancellation_message(exc)
            return cancellation
        return None

    @staticmethod
    def _cancellation_message(cancellation: asyncio.CancelledError) -> object:
        """The message a cancellation was raised with, to pass on with it."""
        return cancellation.args[0] if cancellation.args else None


def raise_if_cancelling() -> None:
    """Re-assert an external cancellation that a completed step absorbed (level-triggered backstop).

    A step the run awaits — a Temporal activity under `WAIT_CANCELLATION_COMPLETED`, an
    `event_stream_handler`, a capability hook — can catch the `CancelledError` injected by
    `task.cancel()` and return normally. asyncio even *delegates* a task's cancellation to the
    future it is currently awaiting, so an awaited child task that absorbs its cancel silently
    completes the awaiting task too. Either way the cancellation is an edge the framework never
    sees, and without a re-check the run would complete as if it was never cancelled.

    Well-behaved consumers of their own cancellation, like `asyncio.timeout()` and AnyIO cancel
    scopes, balance `Task.cancelling()` back down with `Task.uncancel()`, so a positive count at
    a step boundary is treated as a still-pending cancellation of the run and re-raised. This is
    deliberately a *policy*, not a proof of external intent: code awaited by the run that cancels
    its own task as an internal wake-up and suppresses the `CancelledError` without calling
    `Task.uncancel()` (a pre-3.11 idiom) will be read as a cancelled run. Call this only after
    the just-completed step's results have been recorded to message history, so cancellation
    never discards completed work.

    The re-raise is a fresh `CancelledError`: the originally-injected exception object (and any
    message it carried) was consumed by whatever absorbed it and cannot be recovered — the
    cancellation *state* is re-asserted, not the original exception.

    """
    try:
        task = asyncio.current_task()
    except RuntimeError:  # pragma: no cover
        # No running asyncio loop (e.g. a Trio-backed run).
        return
    if task is not None and task.cancelling() > 0:
        raise asyncio.CancelledError('pydantic-ai: re-asserting a cancellation absorbed by a completed step')


class Unset:
    """A singleton to represent an unset value."""

    pass


UNSET = Unset()


def is_set(t_or_unset: T | Unset) -> TypeGuard[T]:
    return t_or_unset is not UNSET


def replace_no_init(obj: T, **changes: Any) -> T:
    """Return a shallow copy of a dataclass instance with `changes` applied to its fields.

    Use instead of `dataclasses.replace` on instances of subclassable dataclasses:
    `replace` reconstructs through `type(obj).__init__`, which crashes for subclasses whose
    custom `__init__` doesn't accept the dataclass field names
    (https://github.com/pydantic/pydantic-ai/issues/6674). Copying preserves the subclass
    and all of its state, and never re-runs `__init__`/`__post_init__` — the caller must
    refresh any state it derives from the changed fields.

    Not a drop-in for `replace`: fields declared `init=False` are carried over rather than
    reset, so call sites that rely on `replace` resetting derived state (e.g. per-run state
    isolation) must keep using `replace`.
    """
    assert is_dataclass(obj)
    field_names = {f.name for f in fields(obj)}
    if unknown := changes.keys() - field_names:
        raise TypeError(f'Invalid field name(s) for {type(obj).__name__}: {", ".join(sorted(unknown))}')
    new_obj = copy.copy(obj)
    if new_obj is obj:
        # A `__copy__` that returns `self` (immutable-style classes) would make the loop below
        # mutate the original in place, silently leaking the changes to everyone holding it.
        raise TypeError(f'Cannot replace fields on {type(obj).__name__}: its `__copy__` does not return a new instance')
    for name, value in changes.items():
        # `object.__setattr__` so frozen dataclasses work too: `new_obj` is a fresh copy no
        # caller has seen yet, the same way a frozen dataclass's own `__init__` assigns fields.
        object.__setattr__(new_obj, name, value)
    return new_obj


async def _cleanup_temporal_group(
    task: asyncio.Task[Any] | None,
    aiterator: AsyncIterator[Any],
) -> None:
    """Clean up pending task and async iterator after group_by_temporal exits."""
    if task:
        # A plain `await task` would forward each re-cancel of an outer `anyio` scope into the pull natively,
        # interrupting the source's shielded cleanup. The drain discards the pull's outcome, so read it back to
        # keep propagating a source failure.
        await cancel_and_drain(task, msg='Cancelling group_by_temporal pending task')
        # Not `contextlib.suppress`: on Python 3.12+ it splits an exception group, turning a subclass such as
        # `FallbackExceptionGroup` into a plain `ExceptionGroup`. This `except` never matches a group,
        # so one propagates whole.
        try:
            task.result()
        except (asyncio.CancelledError, StopAsyncIteration):
            pass
    aclose = getattr(aiterator, 'aclose', None)
    if aclose is not None:  # pragma: no branch
        await aclose()


async def aclose_if_supported(stream: AsyncIterable[Any]) -> None:
    """Close an async iterable if it exposes an `aclose` method."""
    aclose: Callable[[], Awaitable[None]] | None = getattr(stream, 'aclose', None)
    if aclose is not None:
        await aclose()


async def aclose_all(streams: Iterable[AsyncIterable[Any]]) -> None:
    """Close every async iterable, then propagate any close failures."""
    errors: list[BaseException] = []
    for stream in streams:
        try:
            await aclose_if_supported(stream)
        except BaseException as error:
            errors.append(error)

    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup('Errors closing async iterables', errors)


def note_dropped_errors(error: BaseException, action: str, dropped: Iterable[BaseException]) -> None:
    """Add each of `dropped` to the notes of `error`, the error propagating, as what `action` also raised.

    For cleanup that failed while `error` unwinds and mustn't replace it, such as an `on_deactivate` failing as a run is
    cancelled: the scope that cancelled the run still catches the cancellation, and its traceback shows the failure.
    """
    for failure in dropped:
        error.add_note(f'{action} also failed: {failure!r}')


@dataclass
class _TemporalGroupsContext(Generic[T]):
    """The iterator `group_by_temporal` groups, with the pending pull its cleanup cancels."""

    aiterator: AsyncIterator[T]
    # we might wait for the next item more than once, so we store the task to await next time
    task: asyncio.Task[T] | None = None


async def _ungrouped_items(context: _TemporalGroupsContext[T]) -> AsyncGenerator[list[T]]:
    async for item in context.aiterator:
        yield [item]


async def _debounced_groups(context: _TemporalGroupsContext[T], soft_max_interval: float) -> AsyncGenerator[list[T]]:
    assert soft_max_interval >= 0, 'soft_max_interval must be a positive number'
    buffer: list[T] = []
    group_start_time: float | None = None

    while True:
        done = await _wait_for_next_item(context, soft_max_interval, group_start_time)

        if done:
            # the one task we waited for completed
            try:
                item = done.pop().result()
            except StopAsyncIteration:
                # if the task raised StopAsyncIteration, we're done iterating
                if buffer:
                    yield buffer
                context.task = None
                break
            else:
                # we got an item, add it to the buffer and set task to None to get the next item
                buffer.append(item)
                context.task = None
                # if this is the first item in the group, set the group start time
                if group_start_time is None:
                    group_start_time = time.monotonic()
        elif buffer:
            # otherwise if the task timeout expired and we have items in the buffer, yield the buffer
            yield buffer
            # clear the buffer and reset the group start time ready for the next group
            buffer = []
            group_start_time = None


async def _wait_for_next_item(
    context: _TemporalGroupsContext[T], soft_max_interval: float, group_start_time: float | None
) -> set[asyncio.Task[T]]:
    """Wait for the next item until the group's interval is up, and return the pull if it finished."""
    if group_start_time is None:
        # group hasn't started, we just wait for the maximum interval
        wait_time = soft_max_interval
    else:
        # wait for the time remaining in the group
        wait_time = soft_max_interval - (time.monotonic() - group_start_time)

    # if there's no current task, we get the next one
    if context.task is None:
        # anext(aiter) returns an Awaitable[T], not a Coroutine which asyncio.create_task expects
        # so far, this doesn't seem to be a problem
        context.task = asyncio.create_task(anext(context.aiterator))  # pyright: ignore[reportArgumentType]

    # we use asyncio.wait to avoid cancelling the coroutine if it's not done
    done, _ = await asyncio.wait((context.task,), timeout=wait_time)
    return done


@asynccontextmanager
async def group_by_temporal(
    aiterable: AsyncIterable[T], soft_max_interval: float | None
) -> AsyncGenerator[AsyncIterable[list[T]]]:
    """Group items from an async iterable into lists based on time interval between them.

    Effectively, this debounces the iterator.

    This returns a context manager usable as an iterator so any pending tasks can be cancelled if an error occurs
    during iteration.

    Usage:

    ```python
    async with group_by_temporal(yield_groups(), 0.1) as groups_iter:
        async for groups in groups_iter:
            print(groups)
    ```

    Args:
        aiterable: The async iterable to group.
        soft_max_interval: Maximum interval over which to group items, this should avoid a trickle of items causing
            a group to never be yielded. It's a soft max in the sense that once we're over this time, we yield items
            as soon as `anext(aiter)` returns. If `None`, no grouping/debouncing is performed

    Returns:
        A context manager usable as an async iterable of lists of items produced by the input async iterable.
    """
    context = _TemporalGroupsContext(aiter(aiterable))
    try:
        # A consumer that leaves early drops the groups generator still suspended, and a reference cycle can keep it
        # alive until the garbage collector finalizes it in a detached `aclose()` task, at an arbitrary later point.
        async with aclosing(
            _ungrouped_items(context) if soft_max_interval is None else _debounced_groups(context, soft_max_interval)
        ) as groups:
            yield groups
    finally:
        await _cleanup_temporal_group(context.task, context.aiterator)


def sync_anext(iterator: Iterator[T]) -> T:
    """Get the next item from a sync iterator, raising `StopAsyncIteration` if it's exhausted.

    Useful when iterating over a sync iterator in an async context.
    """
    try:
        return next(iterator)
    except StopIteration as e:
        raise StopAsyncIteration() from e


_now_utc_clock: ContextVar[Callable[[], datetime] | None] = ContextVar('pydantic_ai.now_utc_clock', default=None)
"""A replay-safe clock a durable execution engine installs for `now_utc`, or `None` for the system clock."""


def now_utc() -> datetime:
    if (clock := _now_utc_clock.get()) is not None:
        return clock()
    return datetime.now(tz=UTC)


@contextmanager
def override_now_utc(clock: Callable[[], datetime]) -> Generator[None]:
    """Make `now_utc` read `clock` in this context, so a durable engine's replays stamp the same times.

    Durable execution engines whose replay checks what a durable unit is called with install their
    deterministic clock with this, the way Temporal's workflow sandbox makes `datetime.now` replay-safe.
    """
    token = _now_utc_clock.set(clock)
    try:
        yield
    finally:
        _now_utc_clock.reset(token)


def fill_run_metadata(message: _messages.ModelMessage, *, run_id: str | None, conversation_id: str | None) -> None:
    """Fill in framework-tracked metadata (`timestamp`, `run_id`, `conversation_id`) that's still unset.

    Producer-supplied values are preserved; only unset fields are filled in. Centralizing the field
    list here means a new framework-tracked field only needs to be handled in one place, rather than
    every site that materializes a message into the history.
    """
    message.timestamp = message.timestamp or now_utc()
    message.run_id = message.run_id or run_id
    message.conversation_id = message.conversation_id or conversation_id


def validate_uploaded_file_provider(item: _messages.UploadedFile, *, system: str, model_type_name: str) -> None:
    """Raise `UserError` if an `UploadedFile` references a different provider than the model it was passed to."""
    if item.provider_name != system:
        raise UserError(
            f'UploadedFile with `provider_name={item.provider_name!r}` cannot be used with {model_type_name}. '
            f'Expected `provider_name` to be `{system!r}`.'
        )


def guard_tool_call_id(
    t: _messages.ToolCallPart
    | _messages.ToolReturnPart
    | _messages.NativeToolCallPart
    | _messages.NativeToolReturnPart,
) -> str:
    """Type guard that either returns the tool call id or generates a new one if it's None."""
    return t.tool_call_id or generate_tool_call_id()


TOOL_NAME_SANITIZER = re.compile(r'[^a-zA-Z0-9_-]')
"""Regex matching characters not allowed in tool names by most providers."""


def sanitize_tool_name(name: str) -> str:
    """Replace characters outside `[a-zA-Z0-9_-]` with `_`."""
    return TOOL_NAME_SANITIZER.sub('_', name)


TOOL_CALL_ID_PREFIX = 'pyd_ai_'


def generate_tool_call_id() -> str:
    """Generate a tool call id.

    Ensure that the tool call id is unique.
    """
    return f'{TOOL_CALL_ID_PREFIX}{uuid.uuid4().hex}'


SourceT = TypeVar('SourceT', bound=AsyncIterable[Any], default=AsyncIterable[T])


class PeekableAsyncStream(Generic[T, SourceT]):
    """Wraps an async iterable of type T and allows peeking at the *next* item without consuming it.

    We only buffer one item at a time (the next item). Once that item is yielded, it is discarded.
    This is a single-pass stream.
    """

    def __init__(self, source: SourceT):
        self.source = source
        self._source_iter: AsyncIterator[T] | None = None
        self._buffer: T | Unset = UNSET
        self._exhausted = False
        # Serialize access to the underlying source so cancelling an in-flight pull releases the lock before
        # `aclose()` closes it. A debounced consumer (`group_by_temporal`) prefetches the next item in a background
        # task, so the source generator can be mid-`anext` when the stream is abandoned; closing it concurrently
        # would raise `RuntimeError: aclose(): asynchronous generator is already running`.
        self._source_lock = anyio.Lock()
        self._pull_scopes: set[anyio.CancelScope] = set()

    async def peek(self) -> T | Unset:
        """Returns the next item that would be yielded without consuming it.

        Returns None if the stream is exhausted.
        """
        if self._exhausted:
            return UNSET

        # If we already have a buffered item, just return it.
        if not isinstance(self._buffer, Unset):
            return self._buffer

        # Otherwise, we need to fetch the next item from the underlying iterator.
        if self._source_iter is None:
            self._source_iter = aiter(self.source)

        with anyio.CancelScope() as scope:
            self._pull_scopes.add(scope)
            try:
                async with self._source_lock:
                    try:
                        self._buffer = await anext(self._source_iter)
                    except StopAsyncIteration:
                        self._exhausted = True
                        return UNSET
                return self._buffer
            finally:
                self._pull_scopes.discard(scope)

        # Only reached when `aclose()` cancelled the scope: the stream is closed, so iteration is over.
        self._exhausted = True
        return UNSET

    async def is_exhausted(self) -> bool:
        """Returns True if the stream is exhausted, False otherwise."""
        return isinstance(await self.peek(), Unset)

    def __aiter__(self) -> AsyncIterator[T]:
        # For a single-pass iteration, we can return self as the iterator.
        return self

    async def __anext__(self) -> T:
        """Yields the buffered item if present, otherwise fetches the next item from the underlying source.

        Raises StopAsyncIteration if the stream is exhausted.
        """
        if self._exhausted:
            raise StopAsyncIteration

        # If we have a buffered item, yield it.
        if not isinstance(self._buffer, Unset):
            item = self._buffer
            self._buffer = UNSET
            return item

        # Otherwise, fetch the next item from the source.
        if self._source_iter is None:
            self._source_iter = aiter(self.source)

        with anyio.CancelScope() as scope:
            self._pull_scopes.add(scope)
            try:
                async with self._source_lock:
                    try:
                        return await anext(self._source_iter)
                    except StopAsyncIteration:
                        self._exhausted = True
                        raise
            finally:
                self._pull_scopes.discard(scope)

        # Only reached when `aclose()` cancelled the scope: the stream is closed, so iteration is over.
        self._exhausted = True
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self._exhausted = True
        for scope in self._pull_scopes:
            scope.cancel()
        value = self._source_iter if self._source_iter is not None else self.source
        # Wait for the cancelled pull to release the source before closing it, so we don't close a
        # generator that's still running. Shielded, as this is teardown: it often runs inside an anyio scope that
        # was cancelled, e.g. at a `request_timeout` deadline, where waiting for the lock would raise again and
        # leave the source open.
        with anyio.CancelScope(shield=True):
            async with self._source_lock:
                await aclose_if_supported(value)


def get_traceparent(x: AgentRun | AgentRunResult | GraphRun[Any, Any, Any]) -> str:
    return x._traceparent(required=False) or ''  # type: ignore[reportPrivateUsage]


def dataclass_fields_equal(left: object, right: object) -> bool:
    """Whether two instances of one class are equal by the class's `compare` dataclass fields.

    A class that hashes by identity (one that isn't a dataclass, or a `@dataclass(eq=False)` over bases that
    don't generate equality) compares by identity, so equal instances always hash equal.
    """
    if not is_dataclass(left) or type(left).__hash__ is object.__hash__:
        return left is right
    names = [f.name for f in fields(left) if f.compare]
    return tuple(getattr(left, name) for name in names) == tuple(getattr(right, name) for name in names)


def dataclasses_no_defaults_repr(self: Any) -> str:
    """Exclude fields with values equal to the field default.

    A field is shown when its value differs from an explicit `default`. Fields that are
    required or that only have a `default_factory` have no plain default to compare against
    here, so they are always shown (the `default_factory` is deliberately not called: some
    factories are impure, e.g. `uuid7()` or `now_utc()`, and `repr()` must stay observational).

    The comparison is guarded because a value whose `__ne__`/`__bool__` does not return a plain
    `bool` (e.g. a numpy array or pandas `Series`/`DataFrame`) would otherwise make `repr()`
    raise `ValueError`, which breaks logging and traceback formatting of the message history.
    """

    def include_field(f: Any) -> bool:
        if not f.repr:
            return False
        if f.default is MISSING:
            return True
        try:
            return bool(getattr(self, f.name) != f.default)
        except Exception:
            # `repr()` must never raise, regardless of how a field value implements `__ne__`/`__bool__`
            # (e.g. numpy/pandas return non-bool comparisons), so the broad catch here is intentional.
            return True

    kv_pairs = (f'{f.name}={getattr(self, f.name)!r}' for f in fields(self) if include_field(f))
    return f'{self.__class__.__qualname__}({", ".join(kv_pairs)})'


def dataclass_setstate(self: Any, state: dict[str, Any]) -> None:
    """Unpickle a dataclass, filling `default_factory` fields missing from `state`, as in a pickle from before they existed.

    A field with a plain `default` needs nothing: the class attribute stands in for it.
    """
    self.__dict__.update(state)
    for f in fields(self):
        if f.name not in self.__dict__ and f.default_factory is not MISSING:
            self.__dict__[f.name] = f.default_factory()


def own_annotations(cls: type) -> dict[str, Any]:
    """The annotations written on `cls` itself, without forcing lazy (PEP 649) evaluation.

    On Python 3.14+ annotations are evaluated lazily, so a field referencing a class defined later in
    the module must not be evaluated while the class is still being built — `@dataclass` defers it,
    and anything inspecting a class from `__init_subclass__` has to as well. `Format.FORWARDREF`
    never raises `NameError`, so an unresolvable annotation comes back as a `ForwardRef` instead.
    """
    if sys.version_info >= (3, 14):
        import annotationlib

        return dict(annotationlib.get_annotations(cls, format=annotationlib.Format.FORWARDREF))
    return dict(inspect.get_annotations(cls))


def prepend_class_annotations(cls: type, extra: dict[str, Any]) -> None:
    """Declare `extra` on `cls` ahead of the annotations written on it, for a later `@dataclass` to pick up.

    On Python 3.14+ this wraps the class's lazy (PEP 649) `__annotate__` function rather than
    materializing `__annotations__`, so annotations referencing names defined later in the module
    stay unevaluated until `@dataclass` (or Pydantic) asks for them.
    """
    if sys.version_info >= (3, 14):
        import annotationlib

        original_annotate = annotationlib.get_annotate_from_class_namespace(cls.__dict__)
        if original_annotate is not None:

            def annotate(format: int, /) -> dict[str, Any]:
                return {
                    **extra,
                    **annotationlib.call_annotate_function(original_annotate, annotationlib.Format(format), owner=cls),
                }

            cls.__annotate__ = annotate  # pyright: ignore[reportAttributeAccessIssue]
            return
        # No lazy annotate function: the class body had no annotations, or stored them eagerly
        # (e.g. under `from __future__ import annotations`); merge with whatever it has.
    cls.__annotations__ = {**extra, **cls.__dict__.get('__annotations__', {})}


def declares_dataclass_fields(cls: type) -> bool:
    """Whether `@dataclass` would give `cls` fields of its own, i.e. it annotates a non-`ClassVar` name.

    Annotations are inspected without being evaluated (see [`own_annotations`][]), so a `ClassVar`
    that can't be resolved yet is still recognized from the way it was written.
    """
    return any(not is_classvar_annotation(annotation) for annotation in own_annotations(cls).values())


def is_classvar_annotation(annotation: Any) -> bool:
    """Whether an annotation from [`own_annotations`][] declares a `ClassVar`, evaluated or not."""
    if typing_objects.is_classvar(get_origin(annotation)) or typing_objects.is_classvar(annotation):
        return True
    # An unevaluated annotation arrives as a string or `ForwardRef`; match how it was written.
    text = annotation if isinstance(annotation, str) else getattr(annotation, '__forward_arg__', None)
    return text is not None and re.match(r'^(typing\.)?ClassVar\b', text.strip()) is not None


def copy_dataclass_fields(src: Any, dst_cls: type, **overrides: Any) -> Any:
    """Shared utility for typed-part narrowers — preserves base fields when promoting to a typed subclass.

    Construct a new dataclass instance from `src`'s fields, overriding selected ones.
    Lets typed-part narrowers stay maintainable when fields are added to the base
    class — base-class field changes flow through automatically instead of needing
    every narrower to be updated by hand.
    """
    field_values: dict[str, Any] = {f.name: getattr(src, f.name) for f in fields(src)}
    field_values.update(overrides)
    return dst_cls(**field_values)


_datetime_ta = TypeAdapter(datetime)


def number_to_datetime(x: int | float) -> datetime:
    return _datetime_ta.validate_python(x)


AwaitableCallable = Callable[..., Awaitable[T]]


@overload
def is_async_callable(obj: AwaitableCallable[T]) -> TypeIs[AwaitableCallable[T]]: ...


@overload
def is_async_callable(obj: Any) -> TypeIs[AwaitableCallable[Any]]: ...


def is_async_callable(obj: Any) -> Any:
    """Correctly check if a callable is async.

    This function was copied from Starlette:
    https://github.com/encode/starlette/blob/78da9b9e218ab289117df7d62aee200ed4c59617/starlette/_utils.py#L36-L40
    """
    while isinstance(obj, functools.partial):
        obj = obj.func

    return inspect.iscoroutinefunction(obj) or (callable(obj) and inspect.iscoroutinefunction(obj.__call__))


async def await_maybe(value: T | Awaitable[T]) -> T:
    """Await `value` if it is awaitable, otherwise return it unchanged.

    Use this to resolve the result of calling a callback typed as `X | Awaitable[X]`, regardless of
    how the awaitable is produced: an `async def`, or a plain `def` / callable object that *returns*
    a coroutine. [`is_async_callable`][pydantic_ai._utils.is_async_callable] can't detect the latter
    because it inspects the callable rather than its result, so dispatching on it alone drops such a
    callback's coroutine un-awaited.
    """
    if inspect.isawaitable(value):
        return await value
    return value


def takes_run_context(callable_obj: Callable[..., Any]) -> bool:
    """Check if a callable takes a `RunContext` as its first argument.

    Args:
        callable_obj: The callable to check.

    Returns:
        `True` if the callable takes a `RunContext` as first argument, `False` otherwise.
        A type alias whose value can't be resolved returns `False` and doesn't raise.

    Raises:
        UserError: If the callable has annotations that cannot be resolved at runtime.
    """
    first_param_type = get_first_param_type(callable_obj)
    if first_param_type is None:
        return False
    return is_call_ctx(first_param_type)


def is_call_ctx(annotation: Any) -> bool:
    """Return whether the annotation is `RunContext`, parameterized or through a type alias."""
    from ._run_context import RunContext

    seen_aliases: set[int] = set()
    while typing_objects.is_typealiastype(alias := get_origin(annotation) or annotation):
        if id(alias) in seen_aliases:  # A circular alias never resolves to a concrete type.
            return False
        seen_aliases.add(id(alias))
        try:
            annotation = alias.__value__
        except Exception:  # We can't tell whether such an alias is a `RunContext`, so we return
            # False and a callable with an unrelated alias keeps working.
            return False
    return annotation is RunContext or get_origin(annotation) is RunContext


def get_first_param_type(callable_obj: Callable[..., Any]) -> Any | None:
    """Get the type annotation of the first parameter of a callable.

    Handles regular functions, methods, and callable classes with __call__.
    Uses Pydantic internals to properly resolve type hints including forward references.

    Args:
        callable_obj: The callable to inspect.

    Returns:
        The type annotation of the first parameter, or None if the callable has no introspectable
            annotations.

    Raises:
        UserError: If the callable has annotations that cannot be resolved at runtime.
    """
    try:
        sig = inspect.signature(callable_obj)
    except ValueError:
        return None

    try:
        first_param_name = next(iter(sig.parameters.keys()))
    except StopIteration:
        return None

    # See https://github.com/pydantic/pydantic/pull/11451 for a similar implementation in Pydantic
    callable_for_hints = callable_obj
    name = get_callable_name(callable_obj)
    if not isinstance(callable_obj, _decorators._function_like):  # pyright: ignore[reportPrivateUsage]
        call_func = getattr(type(callable_obj), '__call__', None)
        if call_func is not None:
            callable_for_hints = call_func
            # Name the class rather than the (address-bearing) repr of the instance.
            name = type(callable_obj).__name__
        else:
            return None  # pragma: no cover

    try:
        type_hints = _typing_extra.get_function_type_hints(_decorators.unwrap_wrapped_function(callable_for_hints))
    except NameError as e:
        # A `NameError` means the callable does have annotations, we just can't resolve them. Treating that
        # like "no annotations" would silently pick the wrong calling convention, so we surface it instead.
        raise UserError(
            f'Unable to resolve the type annotations of {name!r}: {e}. '
            'This typically happens when a type is imported inside an `if TYPE_CHECKING:` block '
            'in a module that uses `from __future__ import annotations`. '
            'Pydantic AI resolves these annotations at runtime to determine how to call the function, '
            'so every type used in its signature needs to be imported at runtime as well.'
        ) from e
    except (TypeError, AttributeError):
        return None

    return type_hints.get(first_param_name)


def get_function_type_hints(
    func: Any, *, include_keys: set[str] | None = None, globalns: dict[str, object] | None = None
) -> dict[str, Any]:
    """Resolve type hints for a function, including forward references.

    Wraps `pydantic._internal._typing_extra.get_function_type_hints` so callers
    don't need to import Pydantic internals directly. With `include_keys`, only
    those annotations are resolved. With `globalns`, names resolve in that namespace
    instead of the function's module.
    """
    return _typing_extra.get_function_type_hints(func, include_keys=include_keys, globalns=globalns)


def _update_mapped_json_schema_refs(s: dict[str, Any] | bool, name_mapping: dict[str, str]) -> None:
    """Update $refs in a schema to use the new names from name_mapping."""
    if isinstance(s, bool):
        return
    if '$ref' in s:
        ref = s['$ref']
        if ref.startswith('#/$defs/'):  # pragma: no branch
            original_name = ref[8:]  # Remove '#/$defs/'
            new_name = name_mapping.get(original_name, original_name)
            s['$ref'] = f'#/$defs/{new_name}'

    for subschema in iter_subschemas(s):
        _update_mapped_json_schema_refs(subschema, name_mapping)


def _unique_def_name(name: str, schema: dict[str, Any], all_defs: dict[str, dict[str, Any]]) -> str:
    """Generate a unique definition name by appending the schema title and/or a numeric suffix."""
    new_name = name
    if title := schema.get('title'):
        new_name = f'{title}_{name}'

    i = 1
    original_new_name = new_name
    new_name = f'{new_name}_{i}'
    while new_name in all_defs:
        i += 1
        new_name = f'{original_new_name}_{i}'
    return new_name


def merge_json_schema_defs(schemas: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Merges the `$defs` from different JSON schemas into a single deduplicated `$defs`, handling name collisions of `$defs` that are not the same, and rewrites `$ref`s to point to the new `$defs`.

    Returns a tuple of the rewritten schemas and a dictionary of the new `$defs`.
    """
    all_defs: dict[str, dict[str, Any]] = {}
    rewritten_schemas: list[dict[str, Any]] = []

    for schema in schemas:
        if '$defs' not in schema:
            rewritten_schemas.append(schema)
            continue

        schema = copy.deepcopy(schema)
        defs = schema.pop('$defs')
        renames: dict[str, str] = {}
        new_names: list[str] = []

        # New names are kept; same-named defs with a different body get a unique name. Both point
        # `all_defs` at this schema's own copy of the def, whose refs are rewritten in place below.
        for name, def_schema in defs.items():
            if name not in all_defs:
                all_defs[name] = def_schema
                new_names.append(name)
            elif def_schema != all_defs[name]:
                renames[name] = _unique_def_name(name, schema, all_defs)
                all_defs[renames[name]] = def_schema

        shared = [name for name in defs if name not in renames and name not in new_names]
        _rename_shared_defs_with_renamed_refs(shared, defs, renames, schema, all_defs)

        # Rewrite the refs of every def this schema contributes. Shared defs left under their
        # name only reference unrenamed defs, so the earlier schema's copy is already correct.
        for name in [*new_names, *renames]:
            _update_mapped_json_schema_refs(defs[name], renames)

        _update_mapped_json_schema_refs(schema, renames)
        rewritten_schemas.append(schema)

    return rewritten_schemas, all_defs


def _rename_shared_defs_with_renamed_refs(
    shared: list[str],
    defs: dict[str, dict[str, Any]],
    renames: dict[str, str],
    schema: dict[str, Any],
    all_defs: dict[str, dict[str, Any]],
) -> None:
    """Give each of `merge_json_schema_defs`'s `shared` defs that references a renamed def a unique name of its own.

    A def equal to an earlier schema's def ("shared") can reuse it only if none of the defs it
    transitively references were renamed; otherwise its `$ref`s resolve differently and it needs
    its own copy. Iterate to a fixpoint before keeping any shared def, so the result does not
    depend on the order of `$defs`.
    """
    changed = True
    while changed:
        changed = False
        for name in shared:
            if name in renames:
                continue
            updated = copy.deepcopy(defs[name])
            _update_mapped_json_schema_refs(updated, renames)
            if updated != defs[name]:
                renames[name] = _unique_def_name(name, schema, all_defs)
                all_defs[renames[name]] = defs[name]
                changed = True


# A fence's info string is any text up to the end of the opening line, without backticks (CommonMark), which also
# keeps matching linear on long backtick runs. The JSON after it may be preceded by whitespace.
_MARKDOWN_FENCES_PATTERN = re.compile(r'```[^`\r\n]*\r?\n\s*(\{.*?\})\s*(?:\r?\n?```|\Z)', flags=re.DOTALL)
_MARKDOWN_FENCE_OPENING_PATTERN = re.compile(r'```(?P<info>[^`\r\n]*)\r?\n\s*\{')
# A one-word info string with `{` right on the next line. Such an opening wins over an earlier, looser one, so that
# e.g. a `c++` block ahead of a `json` block isn't taken for the response.
_MARKDOWN_PLAIN_FENCE_OPENING_PATTERN = re.compile(r'```(?:\w+)?\r?\n\{')


def strip_markdown_fences(text: str, *, allow_partial: bool = False) -> str:
    if text.startswith('{'):
        return text

    # A search with the full pattern would scan to the end of the text from every opening that has no closing, which
    # takes quadratic time, so only match at one opening.
    opening = _MARKDOWN_PLAIN_FENCE_OPENING_PATTERN.search(text)
    # Unfenced JSON after leading whitespace can hold backticks at the end of a string, which only the looser opening
    # would take for a fence.
    if not opening and not text.lstrip().startswith('{'):
        # A block tagged as some kind of JSON wins over an earlier block in another language. Its fence has to start
        # its line: backticks inside a JSON string have at least a quote before them.
        openings = list(_MARKDOWN_FENCE_OPENING_PATTERN.finditer(text))
        tagged = (
            o
            for o in openings
            if 'json' in o['info'].lower() and not text[text.rfind('\n', 0, o.start()) + 1 : o.start()].strip(' \t`')
        )
        opening = next(tagged, openings[0] if openings else None)
    if opening:
        match = _MARKDOWN_FENCES_PATTERN.match(text, opening.start())
        if match:
            return match.group(1)
        # While a still-open fenced response is streaming there is no closing fence yet, so with `allow_partial`
        # return the partial JSON so consumers can validate it incrementally. Only a single opening counts as a
        # stream in progress: with more than one, the partial JSON would also capture text after the object, so
        # leave such text alone. Only a plain opening counts as another one, as the looser pattern also matches
        # backticks at the end of a JSON string.
        if allow_partial and not _MARKDOWN_PLAIN_FENCE_OPENING_PATTERN.search(text, opening.end()):
            return text[opening.end() - 1 :]

    return text


def unwrap_annotated(tp: Any) -> Any:
    origin = get_origin(tp)
    while typing_objects.is_annotated(origin):
        tp = tp.__origin__
        origin = get_origin(tp)
    return tp


def get_union_args(tp: Any, *, unwrap_members: bool = True) -> tuple[Any, ...]:
    """Extract the arguments of a Union type if `tp` is a union, otherwise return an empty tuple.

    Each `Annotated[X, ...]` member is returned as `X`, which is what an `isinstance` check or a type's name needs.
    With `unwrap_members=False` it is returned as written instead, keeping the validators and `Field(...)` a schema
    built from that member has to carry.
    """
    if typing_objects.is_typealiastype(tp):
        tp = tp.__value__

    tp = unwrap_annotated(tp)
    origin = get_origin(tp)
    if is_union_origin(origin):
        args = get_args(tp)
        return tuple(unwrap_annotated(arg) for arg in args) if unwrap_members else args
    else:
        return ()


def get_event_loop() -> asyncio.AbstractEventLoop:
    try:
        with warnings.catch_warnings():
            # With no current loop in the main thread, Python 3.12 and 3.13 create one and warn that this will
            # change; 3.14 raises `RuntimeError` instead, handled below. Either way, the loop handling here stays
            # the same.
            warnings.simplefilter('ignore', DeprecationWarning)
            event_loop = asyncio.get_event_loop()
    except RuntimeError:
        event_loop = None

    if event_loop is None or event_loop.is_closed():
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
    return event_loop


def json_nesting_exceeds(text: str, limit: int) -> bool:
    """Whether the JSON in `text` nests objects and arrays deeper than `limit`, read without parsing it."""
    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in '[{':
            depth += 1
            if depth > limit:
                return True
        elif char in ']}':
            depth -= 1
    return False


def is_str_dict(obj: Any) -> TypeGuard[dict[str, Any]]:
    """Check if obj is a dict, narrowing the type to `dict[str, Any]`."""
    return isinstance(obj, dict)


@overload
def secret_value(value: str | SecretStr) -> str: ...


@overload
def secret_value(value: str | SecretStr | None) -> str | None: ...


def secret_value(value: str | SecretStr | None) -> str | None:
    """The plain value of a secret, such as an API key, that may be wrapped in a `SecretStr`."""
    return value.get_secret_value() if isinstance(value, SecretStr) else value


def is_str_mapping(value: object) -> TypeGuard[Mapping[str, object]]:
    """Whether a value is a mapping whose keys are all strings."""
    if not isinstance(value, Mapping):
        return False
    return all(isinstance(key, str) for key in value)  # pyright: ignore[reportUnknownVariableType]


def is_body_mapping(value: object) -> TypeGuard[Mapping[str, object]]:
    """Whether an `extra_body` value can be merged into a request body: a `dict`, or a string-keyed mapping.

    This is wider than `is_str_mapping` because a `dict` with other keys is sent today, and stays so.
    """
    return isinstance(value, dict) or is_str_mapping(value)


def is_list(obj: Any) -> TypeGuard[list[Any]]:
    """Check if obj is a list, narrowing the type to `list[Any]`."""
    return isinstance(obj, list)


def is_google_files_api_url(url: str) -> bool:
    """Whether a URL uses the Google Files API prefix recognized by the Google adapters.

    This is a literal, case-sensitive prefix check, not URL validation: the bare prefix and
    suffixes without a path separator also match.
    """
    return url.startswith('https://generativelanguage.googleapis.com/v1beta/files')


_MAX_HOST_LENGTH = 253
"""The longest a DNS name can be; `is_provider_file_url` matches a URL whose host is longer."""

_PROVIDER_FILE_HOSTS = ('generativelanguage.googleapis.com', 'storage.googleapis.com')
"""Hosts whose `http(s)` URLs name files that Google, rather than a public fetch, resolves with the application's
credentials: the Gemini Files API and Cloud Storage."""


def is_provider_file_url(url: str) -> bool:
    """Whether some model may send `url` for its provider to resolve with the application's credentials.

    `sanitize_messages` doesn't know which model will see a client-submitted file URL, so this is the union of the file
    references every model passes on for its provider to resolve rather than downloading or having fetched publicly.
    Keep it in step with those models:

    - `GoogleModel` on the Gemini API sends the Files API URLs `is_google_files_api_url` matches as `file_uri`.
    - `GoogleModel` on Google Cloud, and `GoogleInteractionsModel` on either transport, send every file URL without
      `force_download` as `file_uri` or `uri`, so Google resolves any reference it owns: a Files API URL in any API
      version or letter case, a bare `files/<id>` name, and a Cloud Storage object as `gs://` or
      `https://storage.googleapis.com/`.
    - `BedrockConverseModel` sends `s3://` URLs as an S3 location.

    So this matches every URL whose scheme isn't `http` or `https`, every string without a scheme or host, and every
    `http(s)` URL on a host in `_PROVIDER_FILE_HOSTS` or a subdomain of one, compared case-insensitively in its IDNA
    form. A URL that can't be parsed, or whose host has no IDNA form or is longer than a DNS name can be, matches too.
    """
    host = _comparable_http_host(url)
    return host is None or _on_any_host(host, _PROVIDER_FILE_HOSTS)


_YOUTUBE_HOSTS = ('youtube.com', 'youtu.be')
"""Hosts whose videos `GoogleModel` sends to Google as a `file_uri` for Google to fetch.

Broader than `VideoUrl.is_youtube`, which matches four exact hosts: on Google Cloud every `FileUrl` without
`force_download` is sent as a `file_uri`, so any subdomain or spelling of these hosts is matched here.
"""


def is_youtube_url(url: str) -> bool:
    """Whether `url` is an `http(s)` URL on a YouTube host or a subdomain of one, compared as `is_provider_file_url` does.

    `GoogleModel` sends a YouTube video to Google as a `file_uri`, and on Google Cloud, Google fetches it with the
    application's credentials. So a client-submitted one is kept only when the application opts in, like a provider
    file URL. A URL `is_provider_file_url` matches because its host can't be compared isn't matched here.
    """
    host = _comparable_http_host(url)
    return host is not None and _on_any_host(host, _YOUTUBE_HOSTS)


def _comparable_http_host(url: str) -> str | None:
    """The host of an `http(s)` URL, lower-cased in its IDNA form without a trailing dot.

    `None` when there is none to compare: a URL that can't be parsed, one whose scheme isn't `http` or `https` or that
    has no host, or one whose host has no IDNA form or is longer than a DNS name can be.
    """
    try:
        parsed = urlparse(url)
        host = parsed.hostname
    except ValueError:
        return None
    if parsed.scheme.lower() not in ('http', 'https') or not host or '\\' in parsed.netloc:
        return None
    # Each character of a DNS name takes at most 12 characters percent-encoded (4 UTF-8 bytes), so a longer host is
    # rejected before decoding copies it.
    if len(host) > 12 * _MAX_HOST_LENGTH:
        return None
    host = unquote(host)
    if len(host) > _MAX_HOST_LENGTH:
        # No longer than a DNS name can be, and the IDNA codec's time grows faster than the host's length.
        return None
    try:
        # The IDNA form, so a host written with full-width letters or an ideographic full stop compares as the
        # host it resolves to.
        host = host.encode('idna').decode('ascii')
    except UnicodeError:
        return None
    return host.rstrip('.').lower()


def _on_any_host(host: str, known_hosts: tuple[str, ...]) -> bool:
    return any(host == known or host.endswith(f'.{known}') for known in known_hosts)


def host_derived_id(url: str) -> str | None:
    """An id taken from `url`'s hostname, or `None` when it has none.

    `:` delimits instruction id segments, so an IPv6 literal such as `::1` is spelled `--1`.
    Shared by `MCPToolset` and the `MCP` capability so both derive the same id from one URL.
    """
    host = urlparse(url).hostname
    return host.replace(':', '-') if host else None


def is_text_like_media_type(media_type: str) -> bool:
    """Check if a media type represents text-like content.

    Returns True for `text/*`, JSON, XML, YAML and TOML, and the `+json` and `+xml` structured syntax suffixes.
    `+yaml` types aren't included: see `has_yaml_structured_suffix`.
    """
    # Media types may carry parameters (RFC 2045); classify on the bare type.
    media_type = media_type.split(';', 1)[0].strip()
    return (
        media_type.startswith('text/')
        or media_type == 'application/json'
        or media_type.endswith('+json')
        or media_type == 'application/xml'
        or media_type.endswith('+xml')
        or media_type in ('application/x-yaml', 'application/yaml')
        # TOML is UTF-8 text (RFC 9519); `BinaryContent.from_path` infers it for `.toml` files.
        or media_type == 'application/toml'
    )


def has_yaml_structured_suffix(media_type: str) -> bool:
    """Check if a media type has the `+yaml` structured syntax suffix (RFC 9512), ignoring its parameters.

    `is_text_like_media_type` doesn't include these types, so only the adapters that call this inline them as text:
    https://github.com/pydantic/pydantic-ai/issues/13925.
    """
    return media_type.split(';', 1)[0].strip().endswith('+yaml')


_INLINED_FILE_ATTRIBUTE_ESCAPES = str.maketrans(
    {'"': '&quot;'} | {line_break: f'&#{ord(line_break)};' for line_break in '\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029'}
)
"""A `"` and every character `str.splitlines` breaks a line at, as a character reference."""


def format_inlined_text_file(text: str, *, media_type: str, identifier: str) -> str:
    """Format text file content with delimiters for inlining into a text prompt.

    The identifier and media type are written with `_INLINED_FILE_ATTRIBUTE_ESCAPES`, so each stays inside its quotes
    on its own line. Everything else goes in as written: text in the file or in those values that resembles a framework
    frame gets a lookalike note from `Model.prepare_messages` instead.
    """
    identifier = identifier.translate(_INLINED_FILE_ATTRIBUTE_ESCAPES)
    media_type = media_type.translate(_INLINED_FILE_ATTRIBUTE_ESCAPES)
    return '\n'.join(
        [
            f'-----BEGIN FILE id="{identifier}" type="{media_type}"-----',
            text,
            f'-----END FILE id="{identifier}"-----',
        ]
    )


_TOKEN_SPLIT_PATTERN = re.compile(r'[\s",.:]+')


def estimate_string_tokens(text: str) -> int:
    """Roughly estimate the number of tokens in a string by splitting on whitespace and punctuation.

    Shared by the test models, which report a plausible usage count without pulling in a tokenizer.
    Blank text counts as one token, so a caller that wants zero for it guards the call itself.
    A double quote, period, comma or colon at the start or the end of the text counts as one more token at
    that end, so `'hello'` is 1, `'hello,'` is 2 and `'"hello"'` is 3.
    """
    return len(_TOKEN_SPLIT_PATTERN.split(text.strip()))


_captured_class_sources: weakref.WeakKeyDictionary[type, str] = weakref.WeakKeyDictionary()
"""The source of each class `capture_class_source` found, for `enum_member_docstrings` to fall back on."""


def capture_class_source(cls: type, frame: FrameType | None) -> None:
    """Keep the source of a class whose module has no file, from the text the interpreter registered for it.

    `inspect.getsource` finds a class through its module's `__file__`, which the `__main__` of a notebook or
    IPython session does not have, so it never reads a class defined in a cell. IPython and ipykernel do register
    each cell's text in `linecache` under the filename they compile it with, which is how `getsource` works for a
    function defined there. While the class is being created, one of `frame`'s callers is the frame running the
    `class` statement, which knows that filename and the line it is on, so the class can be found in the cell
    then, and told apart from another class of the same name in it.

    A class whose module has a file is left to `getsource`, so importing a module costs nothing.
    """
    if getattr(sys.modules.get(cls.__module__), '__file__', None):
        return
    # Walk out of the metaclass's machinery (`enum`'s, for an enum) to the frame running the `class` statement.
    while frame is not None and frame.f_globals.get('__name__') != cls.__module__:
        frame = frame.f_back
    if frame is None:
        return
    lines = linecache.getlines(frame.f_code.co_filename, frame.f_globals)
    try:
        tree = ast.parse(''.join(lines))
    except (SyntaxError, ValueError):  # Python 3.11 raises `ValueError` for null bytes, later versions `SyntaxError`.
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__:
            start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            end = node.end_lineno or node.lineno
            if start <= frame.f_lineno <= end:
                _captured_class_sources[cls] = ''.join(lines[node.lineno - 1 : end])
                return


def _class_source(cls: type) -> str | None:
    """A class's source, from `inspect.getsource` or else what `capture_class_source` kept, or `None` if neither."""
    try:
        return inspect.getsource(cls)
    except (OSError, TypeError):
        return _captured_class_sources.get(cls)


def enum_member_docstrings(cls: type[Enum]) -> dict[str, str] | None:
    """The docstring under each member of an `Enum`, by member name, or `None` when its source cannot be read.

    Pydantic reads a docstring under a model field with `use_attribute_docstrings`, but not one under an enum
    member; this does the same for enums, so each option can be described where it is declared. The source is
    read with `inspect.getsource`, or for a class defined in a notebook cell, from what `capture_class_source`
    kept when the class was created. An enum built by the functional API has no source to read.
    """
    source = _class_source(cls)
    if source is None:
        return None
    class_def = ast.parse(textwrap.dedent(source)).body[0]
    if not isinstance(class_def, ast.ClassDef):  # pragma: no cover
        return {}
    docstrings: dict[str, str] = {}
    for previous, node in zip(class_def.body, class_def.body[1:]):
        if not (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        ):
            continue
        # A member is a plain or an annotated assignment; a string after anything else describes no option,
        # and neither does one after a name that is not a member, such as `_ignore_`.
        match previous:
            case ast.Assign():
                targets = previous.targets
            case ast.AnnAssign():
                targets = [previous.target]
            case _:
                continue
        for name in [target.id for target in targets if isinstance(target, ast.Name) and target.id in cls.__members__]:
            docstrings[name] = inspect.cleandoc(node.value.value)
    return docstrings


def user_cache_dir() -> Path:
    """Where Pydantic AI keeps what it caches for the user: `pydantic-ai` under the platform's user cache directory.

    `LOCALAPPDATA` on Windows, `XDG_CACHE_HOME` or `~/.cache` elsewhere. Shared by every cache, so the
    places the docs describe as one location can't drift apart. Doesn't create the directory. An empty
    variable counts as unset, as the XDG spec has it, rather than as the current working directory.
    """
    if os.name == 'nt':
        base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    else:
        base = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return base / 'pydantic-ai'


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write `content` to `path` atomically via a same-directory temporary file.

    The temporary file lives in `path.parent` (on the same filesystem, so the rename is atomic)
    and is unlinked on any failure — including a write failure or interruption — so a crashed
    write can never leave the destination existing-but-incomplete or leak a temporary file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False)
    tmp_path = Path(tmp_file.name)
    try:
        # Close the handle before the rename: Windows refuses to replace a file that still has an
        # open handle, which would break the atomic write there.
        with tmp_file:
            tmp_file.write(content)
            tmp_file.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


_REDACTED_QUERY_VALUE = re.compile(r'REDACTED-[0-9a-f]{8}')


def redact_url(url: str) -> str:
    """`url` without its user info and with every query value replaced, so it can be recorded or printed.

    Each query value becomes `REDACTED-` and a short digest of its key and value, so that endpoints that differ
    only in a query value stay distinct. A value already in the `REDACTED-<8 hex>` form is left as is, so a URL
    read back from history isn't digested twice.

    The path and a fragment are kept. A URL with neither user info nor a query is returned unchanged. One too
    malformed to split, which may contain user info or a query, becomes `REDACTED`.
    """
    # This runs for every response, so most URLs are passed over without being parsed.
    if '@' not in url and '?' not in url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:  # a malformed stored URL, such as an unclosed IPv6 bracket, with parts we can't tell apart
        return 'REDACTED'
    if '@' not in parts.netloc and not parts.query:
        return url
    params: list[str] = []
    for param in parts.query.split('&'):
        key, separator, value = param.partition('=')
        if not separator:  # a parameter without `=` is all value
            key, value = '', param
        if param and not _REDACTED_QUERY_VALUE.fullmatch(value):
            # Bytes that aren't valid UTF-8 stay apart rather than all becoming U+FFFD, and a lone surrogate
            # doesn't make `encode` raise.
            unquoted_key = unquote_plus(key, errors='surrogateescape')
            unquoted_value = unquote_plus(value, errors='surrogateescape')
            hashed = f'pydantic-ai provider_url v1\0{unquoted_key}={unquoted_value}'.encode(errors='surrogatepass')
            value = f'REDACTED-{hashlib.sha256(hashed).hexdigest()[:8]}'
        params.append(f'{key}{separator}{value}')
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition('@')[2], query='&'.join(params)))


def synthetic_capability_id(base_id: str, random_hex: str) -> str:
    """The key the run gives a capability without an `id`: its base id and a per-instance suffix of `random_hex`.

    Angle brackets say the framework named it. `stable_capability_id` takes the suffix back off, so keep the two in
    step.
    """
    return f'<{base_id}:{random_hex[:6]}>'


_SYNTHETIC_CAPABILITY_ID = re.compile(r'<([a-z0-9_]+):[0-9a-f]{6}>')
"""What `synthetic_capability_id` returns: the base id is a class name in snake case."""


def stable_capability_id(capability_id: str) -> str:
    """`capability_id` without the per-instance suffix `synthetic_capability_id` adds, or as it is if it has none.

    The same capability enqueueing again from a new agent gets another suffix, so code that recognizes its content
    across runs compares this.
    """
    match = _SYNTHETIC_CAPABILITY_ID.fullmatch(capability_id)
    return capability_id if match is None else f'<{match[1]}>'
