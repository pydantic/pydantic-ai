"""`ConversationStoreHistorySource`: search the history saved in a `ConversationStore`.

It reads through the store's public methods, so it works with every backend and writes nothing.
"""

from __future__ import annotations

from datetime import datetime

import anyio.to_thread

from pydantic_ai._state_parts import drop_rewritten_state
from pydantic_ai.conversation_store import ConversationEntry, ConversationStore
from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness._history_bm25 import Bm25Params
from pydantic_ai_harness.conversation_search._source import (
    HistoryMatch,
    HistoryMatches,
    without_compaction_artifacts,
)
from pydantic_ai_harness.conversation_search._toolset import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_MAX_SCANNED_MESSAGES,
    filter_messages_since,
    newest_dated_sections,
    newest_sections,
    normalize_utc,
    rank_windows,
    recent_windows,
)

_Loaded = list[tuple[str, list[ModelMessage], int]]
"""`(conversation_id, messages, first_index)` of each conversation's own searchable messages, oldest first."""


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


def _conversation_slices(
    conversation_id: str, messages: list[ModelMessage], first_index: int, since: datetime | None
) -> _Loaded:
    if since is None:
        return [(conversation_id, messages, first_index)]
    return [(conversation_id, kept, start) for kept, start in filter_messages_since(messages, first_index, since)]


class ConversationStoreHistorySource:
    """A `SearchableHistorySource` over a [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore].

    Each search loads the history of every conversation in scope and ranks the newest `max_scanned_messages`
    of them with BM25, as the search over a `HistorySource` does. It covers each conversation's current
    history, not the branches it has left.
    """

    def __init__(
        self,
        store: ConversationStore,
        *,
        conversation_scope: str | None,
        max_scanned_messages: int = DEFAULT_MAX_SCANNED_MESSAGES,
    ) -> None:
        """Search the conversations in `store` that belong to one owner, or to every owner.

        Args:
            store: The store to read.
            conversation_scope: Only search conversations saved with this `scope`, under either
                `ConversationSearch(scope=...)`. Pass `None` to search every owner's conversations.
            max_scanned_messages: How many of the newest in-scope messages one search scores. Must be positive.
        """
        if max_scanned_messages < 1:
            raise ValueError(f'max_scanned_messages must be positive, got {max_scanned_messages!r}.')
        self._store = store
        self._conversation_scope = conversation_scope
        self._max_scanned_messages = max_scanned_messages

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        since: datetime | None = None,
    ) -> HistoryMatches:
        """Return up to `limit` BM25-ranked matches for `query` (or newest entries when `query` is blank and `since` is set)."""
        since_utc = normalize_utc(since) if since is not None else None
        loaded = await self._load(conversation_id, run_id, since=since_utc)
        # Rendering and ranking are CPU work, so they run off the event loop.
        return await anyio.to_thread.run_sync(self._rank, query, loaded, limit, context_lines, since_utc)

    async def _load(self, conversation_id: str | None, run_id: str | None, *, since: datetime | None = None) -> _Loaded:
        if conversation_id is None:
            records = await self._store.list_conversations(scope=self._conversation_scope)
            conversation_ids = [record.conversation_id for record in records]
        else:
            conversation_ids = [conversation_id]

        per_conversation: list[_Loaded] = []
        # A fork shares its entries with the conversation it came from. The most recently saved one keeps them.
        seen: set[str] = set()
        for current_id in conversation_ids:
            # `None` for another owner's conversation, as for one the store doesn't have.
            entries = await self._store.load_entries(current_id, scope=self._conversation_scope) or []
            messages, first_index = _unclaimed_messages(entries, seen, run_id)
            if not messages:
                continue
            slices = _conversation_slices(current_id, messages, first_index, since)
            if slices:
                per_conversation.append(slices)
        per_conversation.reverse()
        return [item for group in per_conversation for item in group]

    def _rank(
        self, query: str, loaded: _Loaded, limit: int, context_lines: int, since: datetime | None = None
    ) -> HistoryMatches:
        if since is None:
            sections, total_messages = newest_sections(loaded, self._max_scanned_messages)
        else:
            sections, total_messages = newest_dated_sections(loaded, self._max_scanned_messages)
        if not query.strip() and since is not None:
            recent = recent_windows(sections, limit=limit, context_lines=context_lines)
            return HistoryMatches(
                (
                    HistoryMatch(
                        messages=section.messages[window.start : window.stop],
                        conversation_id=section.label,
                        run_id=section.messages[match].run_id,
                        first_index=section.first_index + window.start,
                    )
                    for section, window, match in recent
                ),
                searched_messages=sum(len(section.messages) for section in sections),
                total_messages=total_messages,
            )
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
            total_messages=total_messages,
        )
