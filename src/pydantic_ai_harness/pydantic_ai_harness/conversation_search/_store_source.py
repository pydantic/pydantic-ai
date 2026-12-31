"""`ConversationStoreHistorySource`: search the history saved in a `ConversationStore`.

When the store has an active search index (`search_index=True`), search queries that index and loads only the
winning conversations; otherwise it reads through the store's public methods, so it works with every backend and
writes nothing.
"""

from __future__ import annotations

import copy
import inspect
import logging
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeAlias

import anyio.to_thread

from pydantic_ai._state_parts import drop_rewritten_state
from pydantic_ai.conversation_store import ConversationEntry, ConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._conversation_search_index import (
    IndexedSearchBackend,
    index_texts,
    query_tokens,
    rank_indexed_candidates,
    rendered_index_tokens,
    search_backend,
)
from pydantic_ai_harness._history_bm25 import Bm25Params
from pydantic_ai_harness.conversation_search._read import (
    BoundReadBackend,
    LocatedHistory,
    LocatedMessage,
    ReadableBackend,
    ReadableHistorySource,
    RunRef,
    SearchHit,
    StoreRef,
    dropped_part_indices,
    encode_store_ref,
    uses_base_search,
)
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
    format_message,
    newest_sections,
    rank_windows,
)

_Loaded = list[tuple[str, list[ModelMessage], int]]
"""`(conversation_id, messages, first_index)` of each conversation's own searchable messages, oldest first."""

_ConversationScopeResolver: TypeAlias = Callable[[RunContext[AgentDepsT]], str | Awaitable[str]]
"""Resolves the `ConversationStore` scope for one run from its `RunContext`."""

_logger = logging.getLogger(__name__)

_MAX_STAGE2_CONVERSATIONS = 50
"""Upper bound on conversations loaded in Stage 2 per indexed search, bounding RAM when many hits are rewritten."""


@dataclass(frozen=True)
class _PreparedConversation:
    """One loaded conversation's searchable entries after compaction and rewritten-state filtering."""

    entry_ids: tuple[str, ...]
    original_messages: tuple[ModelMessage, ...]
    messages: tuple[ModelMessage, ...]
    orig_positions: tuple[int, ...]
    positions: dict[str, int]
    title: str | None = None


def _unclaimed_messages(
    entries: list[ConversationEntry], seen: set[str], run_id: str | None
) -> tuple[list[ModelMessage], list[ModelMessage], list[str], int]:
    """The searchable messages of one history that no earlier history holds, their pre-state copies, entry ids, and first index.

    Adds the history's entry ids to `seen`. Histories share only their beginnings, so without `run_id` what is
    left is one unbroken tail, numbered from the first. With `run_id`, only that run's messages are returned.
    A `StatePart` value a later statement replaced under `on_change='rewrite'` is left out, as the agent's own
    requests leave it off, deciding against the whole history.
    """
    searchable = [(entry, message) for entry in entries for message in without_compaction_artifacts([entry.message])]
    # One message for each, so positions in the history still hold.
    kept = drop_rewritten_state([message for _, message in searchable], history=[entry.message for entry in entries])
    messages: list[ModelMessage] = []
    originals: list[ModelMessage] = []
    entry_ids: list[str] = []
    first_index = 0
    for position, ((entry, orig), message) in enumerate(zip(searchable, kept, strict=True)):
        if entry.id not in seen and run_id in (None, message.run_id):
            first_index = first_index if messages else position
            messages.append(message)
            originals.append(orig)
            entry_ids.append(entry.id)
    seen.update(entry.id for entry in entries)
    return messages, originals, entry_ids, first_index


def _prepare_conversation(
    entries: list[ConversationEntry], run_id: str | None, title: str | None = None
) -> _PreparedConversation:
    searchable = [(entry, message) for entry in entries for message in without_compaction_artifacts([entry.message])]
    kept = drop_rewritten_state([message for _, message in searchable], history=[entry.message for entry in entries])
    entry_ids: list[str] = []
    original_messages: list[ModelMessage] = []
    messages: list[ModelMessage] = []
    orig_positions: list[int] = []
    positions: dict[str, int] = {}
    for position, ((entry, orig), message) in enumerate(zip(searchable, kept, strict=True)):
        if run_id in (None, message.run_id):
            positions[entry.id] = len(messages)
            entry_ids.append(entry.id)
            original_messages.append(orig)
            messages.append(message)
            orig_positions.append(position)
    return _PreparedConversation(
        entry_ids=tuple(entry_ids),
        original_messages=tuple(original_messages),
        messages=tuple(messages),
        orig_positions=tuple(orig_positions),
        positions=positions,
        title=title,
    )


def _message_matches_terms(message: ModelMessage, terms: frozenset[str]) -> bool:
    base_text, state_texts = index_texts(message, format_message)
    if base_text and any(token in terms for token in rendered_index_tokens(base_text)):
        return True
    return any(text and any(token in terms for token in rendered_index_tokens(text)) for _, text in state_texts)


def _unclaimed_window_start(
    prepared: _PreparedConversation,
    entry_id: str,
    conv_id: str,
    owners: Mapping[str, str],
    *,
    conversation_id: str | None,
    context_lines: int,
) -> int:
    """Match the scan path's fork-context rule: clip context to entries owned by `conv_id`."""
    pos = prepared.positions.get(entry_id)
    if conversation_id is not None or context_lines == 0 or pos is None or pos == 0:
        return 0
    base = max(0, pos - context_lines)
    start = base
    for offset, prefix_id in enumerate(prepared.entry_ids[base:pos]):
        newest = owners.get(prefix_id)
        if newest is not None and newest != conv_id:
            start = base + offset + 1
    return start


def _match_from_owner(
    prepared: _PreparedConversation,
    entry_id: str,
    conversation_id: str,
    terms: frozenset[str],
    shown_entries: set[str],
    context_lines: int,
    min_start: int = 0,
) -> SearchHit | None:
    pos = prepared.positions.get(entry_id)
    if pos is None:
        return None
    if not _message_matches_terms(prepared.messages[pos], terms):
        return None
    start = max(min_start, pos - context_lines)
    stop = min(len(prepared.messages), pos + context_lines + 1)
    # Only mark neighbor entries as shown when their live display in this conversation still matches `terms`,
    # so a rewritten `StatePart` in a newer fork cannot suppress a still-live copy in an older fork.
    shown_entries.update(
        prepared.entry_ids[i]
        for i in range(start, stop)
        if i == pos or _message_matches_terms(prepared.messages[i], terms)
    )
    match = HistoryMatch(
        messages=prepared.messages[start:stop],
        conversation_id=conversation_id,
        run_id=prepared.messages[pos].run_id,
        first_index=prepared.orig_positions[start],
        timestamp=prepared.messages[pos].timestamp,
        title=prepared.title,
    )
    return SearchHit(
        match=match,
        ref=encode_store_ref(conversation_id, entry_id),
        match_offset=pos - start,
        original_match_message=prepared.original_messages[pos],
        dropped_part_indices=dropped_part_indices(prepared.original_messages[pos], prepared.messages[pos]),
    )


class ConversationStoreHistorySource(ReadableHistorySource, Generic[AgentDepsT]):
    """A `SearchableHistorySource` over a [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore].

    When `store` has its database search index enabled (`search_index=True`), each search queries the index for
    live in-scope candidates, scores them with in-scope BM25, and loads only the winning conversations.
    Otherwise, under `scope='all'`, each search loads conversations in scope from the most recently saved until
    it reaches `max_scanned_messages` messages, then ranks the newest `max_scanned_messages` with BM25, as the
    search over a `HistorySource` does. Either way it covers each conversation's current history, not the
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
            max_scanned_messages: How many of the newest in-scope messages one search scores when the store
                has no search index. Must be positive.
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
        """Return up to `limit` BM25-ranked matches for `query` from the in-scope history."""
        hits, searched_messages, total_messages = await self._search_hits(
            query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
        )
        return HistoryMatches(
            (hit.match for hit in hits), searched_messages=searched_messages, total_messages=total_messages
        )

    async def _search_hits(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> tuple[list[SearchHit], int, int | None]:
        scope = self._conversation_scope
        if callable(scope):
            raise UserError(
                '`ConversationStoreHistorySource` with a callable `conversation_scope` must be bound with '
                '`await source.for_run(ctx)` before calling `search()`.'
            )
        backend = search_backend(self._store)
        if backend is not None:
            return await self._search_indexed(
                backend,
                query,
                scope=scope,
                conversation_id=conversation_id,
                run_id=run_id,
                limit=limit,
                context_lines=context_lines,
            )
        loaded, originals, entry_ids, titles, stopped_early = await self._load(scope, conversation_id, run_id)
        # Rendering and ranking are CPU work, so they run off the event loop.
        return await anyio.to_thread.run_sync(
            self._rank, query, loaded, originals, entry_ids, titles, stopped_early, limit, context_lines
        )

    def _read_backend(self) -> ReadableBackend | None:
        if not uses_base_search(self, ConversationStoreHistorySource):
            return None
        return BoundReadBackend(self._search_hits, self._locate_ref)

    async def _locate_ref(self, ref: StoreRef | RunRef, conversation_id: str | None) -> LocatedHistory | None:
        if not isinstance(ref, StoreRef):
            return None
        return await self._locate(ref, conversation_id=conversation_id)

    async def _locate(self, ref: StoreRef, *, conversation_id: str | None) -> LocatedHistory | None:
        """Authorize and locate `ref` inside the store for `read_conversation_history`."""
        scope = self._conversation_scope
        if callable(scope):
            raise UserError(
                '`ConversationStoreHistorySource` with a callable `conversation_scope` must be bound with '
                '`await source.for_run(ctx)` before calling `read_conversation_history()`.'
            )
        if conversation_id is not None and ref.c != conversation_id:
            return None
        entries = await self._store.load_entries(ref.c, scope=scope)
        if entries is None:
            return None
        record = await self._store.read_record(ref.c)
        if record is None or (scope is not None and record.scope != scope):
            return None
        prepared = await anyio.to_thread.run_sync(_prepare_conversation, entries, None, record.title)
        pos = prepared.positions.get(ref.e)
        if pos is None:
            return None
        located_messages = [
            LocatedMessage(
                original=orig,
                kept=kept,
                dropped_parts=dropped_part_indices(orig, kept),
            )
            for orig, kept in zip(prepared.original_messages, prepared.messages, strict=True)
        ]
        return LocatedHistory(
            messages=located_messages,
            target_index=pos,
            direction=ref.d,
            conversation_id=ref.c,
            run_id=prepared.messages[pos].run_id,
            target_timestamp=prepared.messages[pos].timestamp,
            title=record.title,
            boundary_label='conversation',
            mint_ref=lambda idx, direction: encode_store_ref(ref.c, prepared.entry_ids[idx], direction),
        )

    async def _search_indexed(
        self,
        backend: IndexedSearchBackend,
        query: str,
        *,
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> tuple[list[SearchHit], int, int | None]:
        q_terms = query_tokens(query)
        result = await backend.query(q_terms, scope=scope, conversation_id=conversation_id, run_id=run_id)
        if result.total_live is None or result.indexed_live < result.total_live:
            total_desc = 'all' if result.total_live is None else str(result.total_live)
            _logger.warning(
                'Search index covers %d of %s in-scope messages; falling back to the scan path until '
                '`await store.reindex_search()` backfills unindexed entries '
                '(ensure every writer to this database sets `search_index=True`).',
                result.indexed_live,
                total_desc,
            )
            warnings.warn(
                'Search index is incomplete or stale; falling back to the scan path until '
                '`await store.reindex_search()` runs (ensure every writer to this database sets `search_index=True`).',
                UserWarning,
                stacklevel=2,
            )
            loaded, originals, entry_ids, titles, stopped_early = await self._load(scope, conversation_id, run_id)
            return await anyio.to_thread.run_sync(
                self._rank, query, loaded, originals, entry_ids, titles, stopped_early, limit, context_lines
            )
        if limit == 0 or not result.candidates:
            return [], result.indexed_live, result.total_live
        params = Bm25Params(k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B)
        ranked_ids = await anyio.to_thread.run_sync(rank_indexed_candidates, q_terms, result, params)
        hits = await self._materialize_matches(
            backend,
            ranked_ids,
            frozenset(q_terms),
            scope=scope,
            conversation_id=conversation_id,
            run_id=run_id,
            limit=limit,
            context_lines=context_lines,
        )
        return hits, result.indexed_live, result.total_live

    async def _materialize_matches(
        self,
        backend: IndexedSearchBackend,
        ranked_ids: list[str],
        terms: frozenset[str],
        *,
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> list[SearchHit]:
        matches: list[SearchHit] = []
        shown_entries: set[str] = set()
        loaded_cache: dict[str, _PreparedConversation | None] = {}
        max_stage2 = max(_MAX_STAGE2_CONVERSATIONS, limit)
        batch_size = max(limit, 10)
        for offset in range(0, len(ranked_ids), batch_size):
            batch = ranked_ids[offset : offset + batch_size]
            owners = (
                {entry_id: conversation_id for entry_id in batch}
                if conversation_id is not None
                else await backend.owning_conversations(batch, scope=scope)
            )
            await self._materialize_batch(
                backend,
                batch,
                owners,
                matches=matches,
                terms=terms,
                scope=scope,
                conversation_id=conversation_id,
                run_id=run_id,
                limit=limit,
                context_lines=context_lines,
                shown_entries=shown_entries,
                loaded_cache=loaded_cache,
                max_stage2=max_stage2,
            )
            if len(matches) == limit:
                return matches
        return matches

    async def _materialize_batch(
        self,
        backend: IndexedSearchBackend,
        batch: Sequence[str],
        owners: dict[str, str],
        *,
        matches: list[SearchHit],
        terms: frozenset[str],
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        shown_entries: set[str],
        loaded_cache: dict[str, _PreparedConversation | None],
        max_stage2: int,
    ) -> None:
        index = 0
        while index < len(batch) and len(matches) < limit:
            slice_entries, index = await self._load_slice(
                batch,
                index,
                limit - len(matches),
                owners,
                scope=scope,
                run_id=run_id,
                shown_entries=shown_entries,
                loaded_cache=loaded_cache,
                max_stage2=max_stage2,
            )
            if not slice_entries:
                return
            if conversation_id is None and context_lines > 0:
                await self._resolve_prefix_owners(
                    backend, slice_entries, owners, scope=scope, context_lines=context_lines
                )
            for entry_id, conv_id, prepared in slice_entries:
                if entry_id in shown_entries:
                    continue
                min_start = _unclaimed_window_start(
                    prepared,
                    entry_id,
                    conv_id,
                    owners,
                    conversation_id=conversation_id,
                    context_lines=context_lines,
                )
                match = await anyio.to_thread.run_sync(
                    _match_from_owner, prepared, entry_id, conv_id, terms, shown_entries, context_lines, min_start
                )
                if match is not None:
                    matches.append(match)

    async def _load_slice(
        self,
        batch: Sequence[str],
        start: int,
        need: int,
        owners: Mapping[str, str],
        *,
        scope: str | None,
        run_id: str | None,
        shown_entries: set[str],
        loaded_cache: dict[str, _PreparedConversation | None],
        max_stage2: int,
    ) -> tuple[list[tuple[str, str, _PreparedConversation]], int]:
        loaded: list[tuple[str, str, _PreparedConversation]] = []
        index = start
        while index < len(batch) and len(loaded) < need:
            entry_id = batch[index]
            index += 1
            if entry_id in shown_entries:
                continue
            conv_id = owners.get(entry_id)
            if conv_id is None:
                continue
            if conv_id not in loaded_cache and len(loaded_cache) >= max_stage2:
                continue
            prepared = await self._load_prepared(conv_id, scope=scope, run_id=run_id, cache=loaded_cache)
            if prepared is not None:
                loaded.append((entry_id, conv_id, prepared))
        return loaded, index

    async def _resolve_prefix_owners(
        self,
        backend: IndexedSearchBackend,
        slice_entries: Sequence[tuple[str, str, _PreparedConversation]],
        owners: dict[str, str],
        *,
        scope: str | None,
        context_lines: int,
    ) -> None:
        missing: list[str] = []
        seen_missing: set[str] = set()
        for entry_id, _, prepared in slice_entries:
            pos = prepared.positions.get(entry_id)
            if pos is None or pos == 0:
                continue
            for prefix_id in prepared.entry_ids[max(0, pos - context_lines) : pos]:
                if prefix_id not in owners and prefix_id not in seen_missing:
                    seen_missing.add(prefix_id)
                    missing.append(prefix_id)
        if missing:
            owners.update(await backend.owning_conversations(missing, scope=scope))

    async def _load_prepared(
        self,
        conversation_id: str,
        *,
        scope: str | None,
        run_id: str | None,
        cache: dict[str, _PreparedConversation | None],
    ) -> _PreparedConversation | None:
        if conversation_id in cache:
            return cache[conversation_id]
        entries = await self._store.load_entries(conversation_id, scope=scope)
        if entries is None:
            cache[conversation_id] = None
            return None
        record = await self._store.read_record(conversation_id)
        if record is None or (scope is not None and record.scope != scope):
            cache[conversation_id] = None
            return None
        prepared = await anyio.to_thread.run_sync(_prepare_conversation, entries, run_id, record.title)
        cache[conversation_id] = prepared
        return prepared

    async def _load_conversation(
        self, scope: str | None, conversation_id: str, run_id: str | None
    ) -> tuple[_Loaded, dict[str, list[ModelMessage]], dict[str, list[str]], dict[str, str | None], bool]:
        entries = await self._store.load_entries(conversation_id, scope=scope)
        if entries is None:
            return [], {}, {}, {}, False
        record = await self._store.read_record(conversation_id)
        if record is None or (scope is not None and record.scope != scope):
            return [], {}, {}, {}, False
        messages, originals, entry_ids, first_index = _unclaimed_messages(entries, set(), run_id)
        return (
            ([(conversation_id, messages, first_index)] if messages else []),
            {conversation_id: originals},
            {conversation_id: entry_ids},
            {conversation_id: record.title},
            False,
        )

    async def _load(
        self, scope: str | None, conversation_id: str | None, run_id: str | None
    ) -> tuple[_Loaded, dict[str, list[ModelMessage]], dict[str, list[str]], dict[str, str | None], bool]:
        if conversation_id is not None:
            return await self._load_conversation(scope, conversation_id, run_id)

        records = await self._store.list_conversations(scope=scope)
        # Break equal-timestamp ties deterministically so forks and the scan window stay stable across backends.
        records = sorted(records, key=lambda record: (record.updated_at, record.conversation_id), reverse=True)

        loaded: _Loaded = []
        originals_by_conv: dict[str, list[ModelMessage]] = {}
        entry_ids_by_conv: dict[str, list[str]] = {}
        titles: dict[str, str | None] = {}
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
            messages, originals, entry_ids, first_index = _unclaimed_messages(entries, seen, run_id)
            if messages:
                loaded.append((record.conversation_id, messages, first_index))
                originals_by_conv[record.conversation_id] = originals
                entry_ids_by_conv[record.conversation_id] = entry_ids
                titles[record.conversation_id] = record.title
                loaded_count += len(messages)
        loaded.reverse()
        return loaded, originals_by_conv, entry_ids_by_conv, titles, stopped_early

    def _rank(
        self,
        query: str,
        loaded: _Loaded,
        originals_by_conv: Mapping[str, list[ModelMessage]],
        entry_ids_by_conv: Mapping[str, list[str]],
        titles: Mapping[str, str | None],
        stopped_early: bool,
        limit: int,
        context_lines: int,
    ) -> tuple[list[SearchHit], int, int | None]:
        sections, total_messages = newest_sections(loaded, self._max_scanned_messages)
        params = Bm25Params(k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B)
        _, windows = rank_windows(query, sections, params, limit=limit, context_lines=context_lines)
        hits: list[SearchHit] = []
        for section, window, match, _ in windows:
            conv_id = section.label
            conv_ids = entry_ids_by_conv[conv_id]
            conv_origs = originals_by_conv[conv_id]
            # `newest_sections` may have trimmed older messages from the front of the oldest section.
            trim_offset = len(conv_ids) - len(section.messages)
            entry_id = conv_ids[trim_offset + match]
            orig_msg = conv_origs[trim_offset + match]
            kept_msg = section.messages[match]
            hits.append(
                SearchHit(
                    match=HistoryMatch(
                        messages=section.messages[window.start : window.stop],
                        conversation_id=conv_id,
                        run_id=kept_msg.run_id,
                        first_index=section.first_index + window.start,
                        timestamp=kept_msg.timestamp,
                        title=titles.get(conv_id),
                    ),
                    ref=encode_store_ref(conv_id, entry_id),
                    match_offset=match - window.start,
                    original_match_message=orig_msg,
                    dropped_part_indices=dropped_part_indices(orig_msg, kept_msg),
                )
            )
        return (
            hits,
            sum(len(section.messages) for section in sections),
            None if stopped_early else total_messages,
        )
