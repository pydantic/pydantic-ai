"""Dynamic per-call recall scope hooks (`HistoryAccess` and `ScopeHook`) for `ConversationSearch`."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import anyio

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._standalone_toolset import recording_ctx
from pydantic_ai_harness.conversation_search._source import HistorySource, SearchableHistorySource

HistoryAccessScope: TypeAlias = Literal['all', 'conversation', 'none']
"""Effective recall scope decided for one search, read, or browse call."""

ACCESS_DENIED_MESSAGE = 'Conversation history is not available here.'
"""Uniform tool result returned when a dynamic `scope` hook yields `HistoryAccess(scope='none')`."""

MAX_NOTICE_CHARS = 1_000
"""Maximum characters kept from combined dynamic-scope notices so bounded read/browse outputs stay within 8,000 chars."""


class _StandaloneConversationSearch(AbstractCapability[Any]):
    """Stands in for a directly registered `ConversationSearchToolset` so tool-call span annotations carry its namespace."""

    telemetry_namespace = 'conversation_search'


_STANDALONE_CONVERSATION_SEARCH = _StandaloneConversationSearch()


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


async def run_with_scope_hook(
    hook: ScopeHook[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    operate: Callable[[HistoryAccess], Awaitable[str]],
    *,
    query_deadline: float,
    on_timeout: Callable[[], str],
) -> str:
    """Run `operate(access)` inside `async with hook(ctx) as access`, bounding only the query.

    Bounding only the query inside `async with` guarantees strict LIFO AnyIO cancel-scope nesting even when the hook
    holds an `anyio.create_task_group()` or `anyio.fail_after()` across `yield`, and leaves `__aexit__` uncancelled
    when the query times out so cleanup (such as releasing a lock or rolling back a transaction) always runs cleanly.
    Lock-acquisition timeouts belong to the hook itself (for example with `anyio.fail_after(...)` around lock acquire).
    """
    cm: object = hook(ctx)
    if not isinstance(cm, AbstractAsyncContextManager):
        if inspect.iscoroutine(cm):
            cm.close()
        raise UserError('Dynamic `scope` hook must return an async context manager yielding a `HistoryAccess`.')

    timed_out = False
    result: str | None = None
    async with cm as access:
        if not isinstance(access, HistoryAccess):
            raise UserError(f'Dynamic `scope` hook must yield a `HistoryAccess`, got {type(access).__name__}.')
        recording_ctx(ctx, _STANDALONE_CONVERSATION_SEARCH).instrumentation.annotate_tool_call(
            {'pydantic_ai.conversation_search.scope': access.scope}
        )
        with anyio.move_on_after(query_deadline) as query_scope:
            result = await operate(access)
        if query_scope.cancel_called:
            timed_out = True
    if timed_out:
        return on_timeout()
    if result is None:
        raise UserError('Dynamic `scope` hook suppressed an exception without returning a result.')
    return result
