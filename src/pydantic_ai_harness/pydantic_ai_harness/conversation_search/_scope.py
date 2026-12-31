"""Dynamic per-call recall scope hooks (`HistoryAccess` and `ScopeHook`) for `ConversationSearch`."""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from types import TracebackType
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


def combine_notices(hook_notice: str | None, run_notice: str | None) -> str | None:
    """Combine `HistoryAccess.notice` (first) and `RunScope.notice` (second)."""
    parts = [part for part in (hook_notice, run_notice) if part]
    return '\n\n'.join(parts) if parts else None


@dataclass
class _HookState:
    """Mutable outcome state populated inside `run_with_scope_hook` so exit overruns preserve prior errors."""

    value: object = _UNSET
    query_timed_out: bool = False
    query_exc: BaseException | None = None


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
    state: _HookState,
    outer_cancelled: bool,
    on_timeout: Callable[[], str],
    on_access_timeout: Callable[[], str],
) -> str:
    if state.query_exc is not None:
        if outer_cancelled:
            raise state.query_exc
        if isinstance(state.query_exc, Exception):
            raise UserError('Dynamic `scope` hook suppressed an exception without returning a result.')
        return on_access_timeout()
    if state.query_timed_out:
        return on_timeout()
    if outer_cancelled:
        return on_access_timeout()
    assert isinstance(state.value, str)
    return state.value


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


async def _run_entered_cm(
    cm: AbstractAsyncContextManager[HistoryAccess],
    access: object,
    outer: anyio.CancelScope,
    state: _HookState,
    operate: Callable[[HistoryAccess], Awaitable[str]],
    *,
    query_deadline: float,
    exit_deadline: float,
) -> None:
    """Run `operate(access)` and exit `cm` under shielded `exit_deadline`, preserving LIFO nesting with `outer`."""
    outer.deadline = math.inf
    exc_info: tuple[type[BaseException] | None, BaseException | None, TracebackType | None] = (None, None, None)
    try:
        state.value = await _execute_in_query_scope(access, operate, query_deadline)
    except _QueryTimedOut as exc:
        state.query_timed_out = True
        exc_info = (type(exc), exc, exc.__traceback__)
    except BaseException as exc:
        state.query_exc = exc
        exc_info = (type(exc), exc, exc.__traceback__)
    outer.shield = True
    outer.deadline = anyio.current_time() + exit_deadline
    suppressed = await cm.__aexit__(*exc_info)
    if exc_info[1] is not None and not suppressed:
        raise exc_info[1]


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

    Uses one outer `CancelScope` across normal enter/query/exit (so hooks holding an `anyio.create_task_group()` or
    `anyio.fail_after()` across `yield` always nest cleanly in LIFO order) and updates its deadline/shielding between
    phases. If a shielded `__aenter__` completes after `enter_deadline` has already cancelled `outer`, exits `outer`
    first and runs `__aexit__` inside a fresh shielded `CancelScope(deadline=now + exit_deadline)` so async cleanup
    (transaction rollback or lock release) still finishes cleanly.
    """
    cm: object = hook(ctx)
    if not isinstance(cm, AbstractAsyncContextManager):
        if inspect.iscoroutine(cm):
            cm.close()
        raise UserError('Dynamic `scope` hook must return an async context manager yielding a `HistoryAccess`.')

    state = _HookState()
    enter_timed_out = False
    try:
        with anyio.CancelScope(deadline=anyio.current_time() + enter_deadline) as outer:
            access = await cm.__aenter__()
            if outer.cancel_called:
                enter_timed_out = True
            else:
                await _run_entered_cm(
                    cm,
                    access,
                    outer,
                    state,
                    operate,
                    query_deadline=query_deadline,
                    exit_deadline=exit_deadline,
                )
    except BaseException as exc:
        if state.query_timed_out and _is_only_query_timeout(exc):
            return on_timeout()
        raise
    if enter_timed_out:
        with anyio.CancelScope(shield=True, deadline=anyio.current_time() + exit_deadline):
            await cm.__aexit__(None, None, None)
        return on_access_timeout()
    return _finalize_hook_outcome(
        state=state,
        outer_cancelled=outer.cancel_called,
        on_timeout=on_timeout,
        on_access_timeout=on_access_timeout,
    )
