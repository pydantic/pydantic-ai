"""`ConversationStoreHistorySource`: search the history saved in a `ConversationStore`.

It reads through the store's public methods, so it works with every backend and writes nothing.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Awaitable, Callable
from typing import Generic, TypeAlias

import anyio.to_thread

from pydantic_ai._state_parts import drop_rewritten_state
from pydantic_ai.conversation_store import ConversationEntry, ConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._history_bm25 import Bm25Params
from pydantic_ai_harness.conversation_search._source import (
    HistoryMatch,
    HistoryMatches,
    RunScope,
    without_compaction_artifacts,
)
from pydantic_ai_harness.conversation_search._toolset import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_MAX_SCANNED_MESSAGES,
    newest_sections,
    rank_windows,
)

_Loaded = list[tuple[str, list[ModelMessage], int]]
"""`(conversation_id, messages, first_index)` of each conversation's own searchable messages, oldest first."""

_ConversationScopeResolver: TypeAlias = Callable[[RunContext[AgentDepsT]], str | Awaitable[str]]
"""Resolves the `ConversationStore` scope for one run from its `RunContext`."""


def _unclaimed_messages(
    entries: list[ConversationEntry], seen: set[str], run_id: str | None
) -> tuple[list[ModelMessage], int]:
    """The searchable messages of one history that no earlier history holds, and the position of the first.

    Adds the history's entry ids to `seen`. Histories share only their beginnings, so without `run_id` what is
    left is one unbroken tail, numbered from the first. With `run_id`, only that run's messages are returned.
    A `StatePart` value a later statement replaced under `on_change='rewrite'` is left out, as the agent's own
    requests leave it off, deciding against the whole history.
    """
    searchable = [(entry, message) for entry in entries for message in without_compaction_artifacts([entry.message])]
    # One message for each, so positions in the history still hold.
    kept = drop_rewritten_state([message for _, message in searchable], history=[entry.message for entry in entries])
    messages: list[ModelMessage] = []
    first_index = 0
    for position, ((entry, _), message) in enumerate(zip(searchable, kept, strict=True)):
        if entry.id not in seen and run_id in (None, message.run_id):
            first_index = first_index if messages else position
            messages.append(message)
    seen.update(entry.id for entry in entries)
    return messages, first_index


class ConversationStoreHistorySource(Generic[AgentDepsT]):
    """A `SearchableHistorySource` over a [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore].

    Under `scope='all'`, each search loads conversations in scope from the most recently saved until it reaches
    `max_scanned_messages` messages, then ranks the newest `max_scanned_messages` with BM25, as the
    search over a `HistorySource` does. It covers each conversation's current history, not the
    branches it has left.

    Implements [`RunScopedHistorySource`][pydantic_ai_harness.conversation_search.RunScopedHistorySource]:
    pass a sync or async callable as `conversation_scope` to resolve the owner per run from `RunContext`
    on a shared `Agent`.
    """

    def __init__(
        self,
        store: ConversationStore,
        *,
        conversation_scope: str | None | _ConversationScopeResolver[AgentDepsT],
        max_scanned_messages: int = DEFAULT_MAX_SCANNED_MESSAGES,
    ) -> None:
        """Search the conversations in `store` that belong to one owner, or to every owner.

        Args:
            store: The store to read.
            conversation_scope: Only search conversations saved with this `scope`, under either
                `ConversationSearch(scope=...)`. Pass a sync or async callable `(ctx) -> str` to
                resolve the owner per run on a shared `Agent` (fails closed with `UserError` if it
                returns `None`, a blank string, or a non-string). Pass `None` to search every
                owner's conversations.
            max_scanned_messages: How many of the newest in-scope messages one search scores. Must be positive.
        """
        if max_scanned_messages < 1:
            raise ValueError(f'max_scanned_messages must be positive, got {max_scanned_messages!r}.')
        self._store = store
        self._conversation_scope: str | None | _ConversationScopeResolver[AgentDepsT] = conversation_scope
        self._max_scanned_messages = max_scanned_messages

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> RunScope:
        """Resolve a callable `conversation_scope` for this run, failing closed on blank or invalid values."""
        scope = self._conversation_scope
        if not callable(scope):
            return RunScope(self)
        resolved: object = scope(ctx)
        if inspect.isawaitable(resolved):
            resolved = await resolved
        if not isinstance(resolved, str) or not resolved.strip():
            raise UserError(
                '`ConversationStoreHistorySource(conversation_scope=...)` resolver must return a non-empty string.'
            )
        bound = copy.copy(self)
        bound._conversation_scope = resolved
        return RunScope(bound)

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> HistoryMatches:
        """Return up to `limit` BM25-ranked matches for `query` from the newest in-scope messages."""
        scope = self._conversation_scope
        if callable(scope):
            raise UserError(
                '`ConversationStoreHistorySource` with a callable `conversation_scope` must be bound with '
                '`await source.for_run(ctx)` before calling `search()`.'
            )
        loaded, stopped_early = await self._load(scope, conversation_id, run_id)
        # Rendering and ranking are CPU work, so they run off the event loop.
        return await anyio.to_thread.run_sync(self._rank, query, loaded, stopped_early, limit, context_lines)

    async def _load(self, scope: str | None, conversation_id: str | None, run_id: str | None) -> tuple[_Loaded, bool]:
        if conversation_id is not None:
            entries = await self._store.load_entries(conversation_id, scope=scope) or []
            messages, first_index = _unclaimed_messages(entries, set(), run_id)
            return ([(conversation_id, messages, first_index)] if messages else []), False

        records = await self._store.list_conversations(scope=scope)
        # Break equal-timestamp ties deterministically so forks and the scan window stay stable across backends.
        records = sorted(records, key=lambda record: (record.updated_at, record.conversation_id), reverse=True)

        loaded: _Loaded = []
        # A fork shares its entries with the conversation it came from. The most recently saved one keeps them.
        seen: set[str] = set()
        loaded_count = 0
        stopped_early = False
        for record in records:
            if record.head_id is None or record.head_id in seen:
                continue
            if loaded_count >= self._max_scanned_messages:
                stopped_early = True
                break
            # `None` for another owner's conversation, as for one the store doesn't have.
            entries = await self._store.load_entries(record.conversation_id, scope=scope) or []
            messages, first_index = _unclaimed_messages(entries, seen, run_id)
            if messages:
                loaded.append((record.conversation_id, messages, first_index))
                loaded_count += len(messages)
        loaded.reverse()
        return loaded, stopped_early

    def _rank(self, query: str, loaded: _Loaded, stopped_early: bool, limit: int, context_lines: int) -> HistoryMatches:
        sections, total_messages = newest_sections(loaded, self._max_scanned_messages)
        params = Bm25Params(k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B)
        _, windows = rank_windows(query, sections, params, limit=limit, context_lines=context_lines)
        return HistoryMatches(
            (
                HistoryMatch(
                    messages=section.messages[window.start : window.stop],
                    conversation_id=section.label,
                    run_id=section.messages[match].run_id,
                    first_index=section.first_index + window.start,
                )
                for section, window, match, _ in windows
            ),
            searched_messages=sum(len(section.messages) for section in sections),
            total_messages=None if stopped_early else total_messages,
        )
