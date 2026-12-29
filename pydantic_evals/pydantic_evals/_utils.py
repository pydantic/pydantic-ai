from __future__ import annotations as _annotations

import asyncio
import inspect
import warnings
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from datetime import timedelta
from functools import partial
from numbers import Number
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard, TypeVar

import anyio
import logfire_api
from pydantic import TypeAdapter
from typing_extensions import ParamSpec, TypeIs

from pydantic_ai._utils import check_event_loop, is_str_dict
from pydantic_ai.exceptions import UserError
from pydantic_graph._utils import is_runtime_owned_event_loop

# Optional, not a dependency: it used to arrive only transitively, and AnyIO dropped it in 4.12.
try:
    import sniffio as _sniffio
except ModuleNotFoundError:  # pragma: no cover - exercised by the clean-import test in a subprocess
    _sniffio = None

_logfire = logfire_api.Logfire(otel_scope='pydantic-evals')
logfire_api.add_non_user_code_prefix(Path(__file__).parent.absolute())


class Unset:
    """A singleton to represent an unset value.

    Used to distinguish between explicitly set `None` values and values that were never set.

    Copied from pydantic_ai/_utils.py.
    """

    pass


UNSET = Unset()
"""Singleton instance of the [`Unset`][pydantic_evals._utils.Unset] class to represent unset values."""

T = TypeVar('T')


def is_set(t_or_unset: T | Unset) -> TypeIs[T]:
    """Check if a value is set (not the UNSET singleton).

    Args:
        t_or_unset: The value to check, which may be the UNSET singleton or a regular value.

    Returns:
        True if the value is not UNSET, narrowing the type to T in a type-aware way.
    """
    return t_or_unset is not UNSET


_DURATION_ADAPTER = TypeAdapter(float | timedelta)


def decode_duration(value: timedelta | float | str) -> timedelta:
    """Decode a `timedelta`, a number of seconds, or an ISO-8601 duration string like `'PT5S'`.

    Serialized datasets store `timedelta` durations as ISO-8601 strings, and spec loading passes them through
    unvalidated, so duration fields can hold any of these forms.
    """
    decoded = _DURATION_ADAPTER.validate_python(value)
    return decoded if isinstance(decoded, timedelta) else timedelta(seconds=decoded)


def get_unwrapped_function_name(func: Callable[..., Any]) -> str:
    """Get the name of a function, unwrapping partials and decorators.

    Args:
        func: The function to get the name of.

    Returns:
        The name of the function.

    Raises:
        AttributeError: If the function doesn't have a __name__ attribute and isn't a method.
    """

    def _unwrap(f: Callable[..., Any]) -> Callable[..., Any]:
        """Unwraps f, also unwrapping partials, for the sake of getting f's name."""
        f = inspect.unwrap(f)
        if isinstance(f, partial):
            return _unwrap(f.func)
        return f

    try:
        return _unwrap(func).__name__
    except AttributeError as e:
        # Handle instances of types with `__call__` as a method
        if inspect.ismethod(getattr(func, '__call__', None)):
            return f'{type(func).__qualname__}.__call__'
        else:
            raise e


def get_unwrapped_task_name(task: Callable[..., Any]) -> str:
    """Get the name of a task, like `get_unwrapped_function_name`, also naming a wrapper around a callable instance.

    A wrapper that `get_unwrapped_function_name` can't name, like a `functools.partial` around an instance of a type
    with `__call__`, is named after the callable it wraps.

    Raises:
        AttributeError: If neither the task nor any callable it wraps has a name.
    """
    try:
        return get_unwrapped_function_name(task)
    except AttributeError:
        wrapped = task.func if isinstance(task, partial) else getattr(task, '__wrapped__', None)
        if wrapped is None:
            raise
        return get_unwrapped_task_name(wrapped)


def get_function_serialization_name(func: Callable[..., Any]) -> str | None:
    """Get the name that identifies a function in serialized data, like a dataset file.

    Returns:
        The function's `__name__`, or `None` if it doesn't have one that identifies it: a lambda has the name
        `<lambda>` and a `functools.partial` or other callable object has no name, while a bound method's name
        doesn't identify the instance it's bound to, just like the name of the function a partial wraps doesn't
        capture its bound arguments.
    """
    # Python and built-in bound methods both have a `__self__`, while built-in functions are bound to their module.
    bound_to = getattr(func, '__self__', None)
    if bound_to is not None and not inspect.ismodule(bound_to):
        return None
    name = getattr(func, '__name__', None)
    return name if isinstance(name, str) and name.isidentifier() else None


_P = ParamSpec('_P')
_R = TypeVar('_R')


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

    if event_loop is None or (not is_runtime_owned_event_loop(event_loop) and event_loop.is_closed()):
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
    return event_loop


def running_on_asyncio() -> bool:
    """Whether the caller runs on asyncio rather than Trio.

    Inspired by AnyIO's private `current_async_library`. With `sniffio` installed, ask it: Trio records itself
    there, so the answer holds even for Trio guest mode on an asyncio loop. Without it, Trio cannot be running,
    because Trio depends on `sniffio`, so a running asyncio loop means asyncio. If Trio ever drops `sniffio`,
    only guest mode would be misread, as AnyIO would misread it too.
    """
    if _sniffio is None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True
    try:
        return _sniffio.current_async_library() == 'asyncio'
    except _sniffio.AsyncLibraryNotFoundError:
        return False


def run_until_complete(coro: Awaitable[T]) -> T:
    """Run `coro` to completion on the event loop, cleaning up after itself if interrupted.

    If the caller interrupts `loop.run_until_complete()` (e.g. by pressing Ctrl-C, raising
    `KeyboardInterrupt`) while `coro` is suspended, asyncio leaves its task pending with its
    `async with`/`finally` blocks un-run, leaking the task and any open connections. We cancel
    the task driving `coro` and drive its cleanup to completion before re-raising, without touching
    any other tasks on the (caller-owned) loop. An `asyncio.Task` or `asyncio.Future` passed in is
    that task, so a drive that fails before it completes, such as one attempted inside an already
    running event loop, cancels it.
    """
    loop = get_event_loop()
    try:
        check_event_loop(loop, coro)
    except UserError:
        # A runtime-owned loop's futures are its own to run, and a future of another loop is not ours.
        if isinstance(coro, asyncio.Future) and coro.get_loop() is loop and not is_runtime_owned_event_loop(loop):
            coro.cancel()
        raise
    task = asyncio.ensure_future(coro, loop=loop)
    try:
        return loop.run_until_complete(task)
    except BaseException:
        if not task.done():
            task.cancel()
            with suppress(BaseException):
                loop.run_until_complete(task)
        raise


async def task_group_gather(tasks: Sequence[Callable[[], Awaitable[T]]]) -> list[T]:
    """Run multiple awaitable callables concurrently using an AnyIO task group.

    Args:
        tasks: A list of no-argument callables that return awaitable objects.

    Returns:
        A list of results in the same order as the input tasks.
    """
    results: list[T] = [None] * len(tasks)  # pyright: ignore[reportAssignmentType]

    async def _run_task(tsk: Callable[[], Awaitable[T]], index: int) -> None:
        """Helper function to run a task and store the result in the correct index."""
        results[index] = await tsk()

    async with anyio.create_task_group() as tg:
        for i, task in enumerate(tasks):
            tg.start_soon(_run_task, task, i)

    return results


try:
    from logfire._internal.config import (
        LogfireNotConfiguredWarning,  # pyright: ignore[reportAssignmentType]
    )
except ImportError:

    class LogfireNotConfiguredWarning(UserWarning):
        pass


if TYPE_CHECKING:
    logfire_span = _logfire.span
else:

    @contextmanager
    def logfire_span(*args: Any, **kwargs: Any) -> Generator[logfire_api.LogfireSpan, None, None]:
        """Create a Logfire span without warning if logfire is not configured."""
        # TODO: Remove once Logfire has the ability to suppress this warning from non-user code.
        # Closest: https://github.com/pydantic/logfire/issues/1331 (does not cover library-code suppress).
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=LogfireNotConfiguredWarning)
            with _logfire.span(*args, **kwargs) as span:
                yield span


def check_min_assertion_pass_rate(min_assertion_pass_rate: float | None) -> None:
    """Raise a `ValueError` unless the minimum assertion pass rate is `None` or between 0 and 1."""
    if min_assertion_pass_rate is not None and not 0 <= min_assertion_pass_rate <= 1:
        raise ValueError('`min_assertion_pass_rate` must be between 0 and 1.')


def is_list_or_tuple(obj: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    """Check if `obj` is a list or a tuple, narrowing its items to `object`."""
    return isinstance(obj, list | tuple)


def pairs_bool_with_number(actual: object, expected: object) -> bool:
    """Whether two values that compare equal pair a boolean with a number anywhere, as `True == 1` does."""
    # An explicit stack, so that walking deeply nested JSON can't raise `RecursionError`.
    pairs = [(actual, expected)]
    while pairs:
        left, right = pairs.pop()
        if isinstance(left, bool) != isinstance(right, bool):
            if isinstance(left, Number) and isinstance(right, Number):
                return True
        elif is_str_dict(left) and is_str_dict(right):
            pairs.extend((value, right[key]) for key, value in left.items())
        elif is_list_or_tuple(left) and is_list_or_tuple(right):
            pairs.extend(zip(left, right))
    return False
