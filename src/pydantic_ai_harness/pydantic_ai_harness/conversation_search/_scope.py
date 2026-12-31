"""Dynamic per-call recall scope hooks (`HistoryAccess` and `ScopeHook`) for `ConversationSearch`."""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Literal, TypeAlias

import anyio

from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.conversation_search._source import HistorySource, SearchableHistorySource

HistoryAccessScope: TypeAlias = Literal['all', 'conversation', 'none']
"""Effective recall scope decided for one search, read, or browse call."""

ACCESS_DENIED_MESSAGE = 'Conversation history is not available here.'
"""Uniform tool result returned when a dynamic `scope` hook yields `HistoryAccess(scope='none')`."""

ACCESS_TIMEOUT_MESSAGE = 'Conversation history access could not be confirmed in time.'
"""Tool result returned when entering or exiting a dynamic `scope` hook exceeds its deadline."""

MAX_NOTICE_CHARS = 1_000
"""Maximum characters kept from combined dynamic-scope notices so bounded read/browse outputs stay within 8,000 chars."""

SCOPE_ENTER_DEADLINE_SECONDS = 30.0
"""Deadline for entering a dynamic `scope` async context manager (e.g. acquiring a shared DB lock)."""

SCOPE_EXIT_DEADLINE_SECONDS = 10.0
"""Deadline for shielded `__aexit__` cleanup (e.g. rolling back a transaction or releasing a lock)."""

_UNSET = object()


class _QueryTimedOut(Exception):
    """Internal signal raised inside a dynamic `scope` hook so `__aexit__` rolls back on query timeout."""


@dataclass(frozen=True, kw_only=True)
class HistoryAccess:
    """Per-call recall access yielded by a dynamic `scope` hook on `ConversationSearch`.

    Use with a hook decorated with `@asynccontextmanager` so any database transaction or advisory
    lock stays open across the entire search, read, or browse call and releases on exit.

    Warning:
        Yielding `HistoryAccess(scope='all')` over a `ConversationStoreHistorySource` built with
        `conversation_scope=None` searches every owner's conversations in the store. Multi-tenant
        apps must either configure a per-tenant `conversation_scope` or yield a tenant-scoped
        `source` on `HistoryAccess`.
    """

    scope: HistoryAccessScope
    """How much of the source this call may reach: `'all'`, `'conversation'`, or `'none'`."""

    source: HistorySource | SearchableHistorySource | None = None
    """Optional replacement history source for this call (for example over the hook's locked DB
    connection or a tenant/channel-specific store scope). `None` uses the source configured on
    `ConversationSearch`. Must be the same source kind (`SearchableHistorySource` vs plain
    `HistorySource`) as the configured source and satisfy `allow_read` / `allow_browse`."""

    notice: str | None = None
    """Optional note prepended to this call's tool output, ahead of any `RunScope.notice`."""

    def __post_init__(self) -> None:
        if self.scope not in ('all', 'conversation', 'none'):
            raise ValueError(f"scope must be 'all', 'conversation', or 'none', got {self.scope!r}.")
        if self.scope == 'none' and self.source is not None:
            raise UserError("`HistoryAccess(scope='none')` cannot carry a `source`.")


ScopeHook: TypeAlias = Callable[[RunContext[AgentDepsT]], AbstractAsyncContextManager[HistoryAccess]]
"""Callable taking `RunContext` and returning an async context manager that yields a `HistoryAccess`."""


def is_async_callable(obj: object) -> bool:
    """Whether `obj` is a coroutine or async-generator function (or callable object with one as `__call__`)."""
    call_attr = getattr(obj, '__call__', None)
    return (
        inspect.iscoroutinefunction(obj)
        or inspect.isasyncgenfunction(obj)
        or inspect.iscoroutinefunction(call_attr)
        or inspect.isasyncgenfunction(call_attr)
    )


def _clip_notice(notice: str | None) -> str | None:
    if not notice:
        return None
    if len(notice) <= MAX_NOTICE_CHARS:
        return notice
    return notice[: MAX_NOTICE_CHARS - 3].rstrip() + '...'


def format_denied_message(notice: str | None) -> str:
    """Format the uniform denial text for `HistoryAccess(scope='none')`, preserving a bounded `notice`."""
    clipped = _clip_notice(notice)
    return f'{clipped}\n\n{ACCESS_DENIED_MESSAGE}' if clipped else ACCESS_DENIED_MESSAGE


def format_dynamic_scope_prefix(
    effective_scope: Literal['all', 'conversation'],
    notice: str | None,
) -> str:
    """Header announcing the effective scope of a dynamic-scope call, plus any bounded combined notice."""
    scope_line = (
        'Scope: this conversation only.' if effective_scope == 'conversation' else 'Scope: all in-scope conversations.'
    )
    clipped = _clip_notice(notice)
    return f'{scope_line}\n\n{clipped}' if clipped else scope_line


def combine_notices(hook_notice: str | None, run_notice: str | None, *, clip: bool = False) -> str | None:
    """Combine `HistoryAccess.notice` (first) and `RunScope.notice` (second), clipping only when requested."""
    parts = [part for part in (hook_notice, run_notice) if part]
    if not parts:
        return None
    combined = '\n\n'.join(parts)
    return _clip_notice(combined) if clip else combined


def _is_only_query_timeout(exc: BaseException) -> bool:
    """Whether `exc` is solely `_QueryTimedOut` (possibly wrapped in an `ExceptionGroup` by a hook's task group)."""
    if isinstance(exc, _QueryTimedOut):
        return True
    if isinstance(exc, BaseExceptionGroup):
        _, rest = exc.split(_QueryTimedOut)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        return rest is None
    return False


def _finalize_hook_outcome(
    *,
    value: object,
    query_timed_out: bool,
    query_exc: BaseException | None,
    outer_cancelled: bool,
    on_timeout: Callable[[], str],
    on_access_timeout: Callable[[], str],
) -> str:
    if query_exc is not None:
        if isinstance(query_exc, Exception):
            if outer_cancelled:
                raise query_exc
            raise UserError('Dynamic `scope` hook suppressed an exception without returning a result.')
        return on_access_timeout()
    if query_timed_out:
        return on_timeout()
    if outer_cancelled:
        return on_access_timeout()
    assert isinstance(value, str)
    return value


async def _execute_in_query_scope(
    access: object,
    operate: Callable[[HistoryAccess], Awaitable[str]],
    query_deadline: float,
) -> str:
    if not isinstance(access, HistoryAccess):
        raise UserError(f'Dynamic `scope` hook must yield a `HistoryAccess`, got {type(access).__name__}.')
    value: str | None = None
    with anyio.move_on_after(query_deadline) as query_scope:
        value = await operate(access)
    if query_scope.cancel_called:
        raise _QueryTimedOut
    assert value is not None
    return value


async def run_with_scope_hook(
    hook: ScopeHook[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    operate: Callable[[HistoryAccess], Awaitable[str]],
    *,
    enter_deadline: float,
    query_deadline: float,
    exit_deadline: float,
    on_timeout: Callable[[], str],
    on_access_timeout: Callable[[], str] = lambda: ACCESS_TIMEOUT_MESSAGE,
) -> str:
    """Run `operate(access)` inside `async with hook(ctx) as access` with strict LIFO AnyIO cancel scopes.

    Uses one outer `CancelScope` around the entire `async with` lifetime (so hooks holding an `anyio.create_task_group()`
    or `anyio.fail_after()` across `yield` always nest cleanly in LIFO order) and updates its deadline/shielding
    between phases: enter uses `enter_deadline`, query runs inside a nested `query_deadline` scope with `outer.deadline = inf`,
    and exit shields `outer` with `exit_deadline` so rollback completes on query timeout or external parent cancellation.
    """
    cm: object = hook(ctx)
    if not isinstance(cm, AbstractAsyncContextManager):
        if inspect.iscoroutine(cm):
            cm.close()
        raise UserError('Dynamic `scope` hook must return an async context manager yielding a `HistoryAccess`.')

    value: object = _UNSET
    query_timed_out = False
    query_exc: BaseException | None = None
    try:
        with anyio.CancelScope(deadline=anyio.current_time() + enter_deadline) as outer:
            async with cm as access:
                if not outer.cancel_called:
                    outer.deadline = math.inf
                    try:
                        value = await _execute_in_query_scope(access, operate, query_deadline)
                    except _QueryTimedOut:
                        query_timed_out = True
                        raise
                    except BaseException as exc:
                        query_exc = exc
                        raise
                    finally:
                        outer.shield = True
                        outer.deadline = anyio.current_time() + exit_deadline
    except BaseException as exc:
        if query_timed_out and _is_only_query_timeout(exc):
            return on_timeout()
        raise
    return _finalize_hook_outcome(
        value=value,
        query_timed_out=query_timed_out,
        query_exc=query_exc,
        outer_cancelled=outer.cancel_called,
        on_timeout=on_timeout,
        on_access_timeout=on_access_timeout,
    )
