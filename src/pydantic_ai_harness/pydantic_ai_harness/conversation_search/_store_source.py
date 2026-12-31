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
from functools import partial
from typing import Generic, TypeAlias

import anyio.to_thread

from pydantic_ai._state_parts import drop_rewritten_state
from pydantic_ai.conversation_store import ConversationEntry, ConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequestPart, ModelResponsePart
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
from pydantic_ai_harness.conversation_search._browse import (
    MAX_BROWSE_CONVERSATIONS,
    BoundTimelineBackend,
    BrowseResult,
    HistoryTurn,
    TimelineBackend,
    TimeWindow,
    TurnKey,
    datetime_to_us,
    extract_turns,
    message_in_window,
    message_timestamp,
    turn_comes_after_cursor,
    turn_sort_key,
)
from pydantic_ai_harness.conversation_search._read import (
    BoundReadBackend,
    LocatedHistory,
    LocatedMessage,
    ReadableBackend,
    RunRef,
    SearchHit,
    StoreRef,
    encode_store_ref,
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

_MAX_BROWSE_LOADED_MESSAGES = 4_000
"""Upper bound on decoded messages retained across conversations for one `browse_conversation_history` call."""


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
    window: TimeWindow | None = None,
) -> SearchHit | None:
    pos = prepared.positions.get(entry_id)
    if pos is None:
        return None
    if window is not None and not message_in_window(prepared.messages[pos], window):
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
    )


def _uses_base_store_reads(store: ConversationStore) -> bool:
    """Whether `store` is an exact built-in indexed store class (never a subclass overriding reads)."""
    from pydantic_ai_harness.conversation_store import PostgresConversationStore, SqliteConversationStore

    return type(store) in (SqliteConversationStore, PostgresConversationStore)


class ConversationStoreHistorySource(Generic[AgentDepsT]):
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
        window: TimeWindow | None = None,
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
                window=window,
            )
        loaded, originals, entry_ids, first_indices, titles, stopped_early = await self._load(
            scope, conversation_id, run_id, window=window, context_lines=context_lines
        )
        # Rendering and ranking are CPU work, so they run off the event loop.
        return await anyio.to_thread.run_sync(
            self._rank,
            query,
            loaded,
            originals,
            entry_ids,
            first_indices,
            titles,
            stopped_early,
            limit,
            context_lines,
            window,
        )

    def _read_backend(self) -> ReadableBackend | None:
        if type(self) is not ConversationStoreHistorySource:
            return None
        return BoundReadBackend(self._search_hits, self._locate_ref)

    def _timeline_backend(self) -> TimelineBackend | None:
        if type(self) is not ConversationStoreHistorySource:
            return None
        return BoundTimelineBackend(self._search_hits_window, self._browse_turns)

    async def _search_hits_window(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        window: TimeWindow,
    ) -> tuple[list[SearchHit], int | None, int | None, str | None]:
        hits, searched_messages, total_messages = await self._search_hits(
            query,
            conversation_id=conversation_id,
            run_id=run_id,
            limit=limit,
            context_lines=context_lines,
            window=window,
        )
        return hits, searched_messages, total_messages, None

    async def _browse_turns(
        self,
        *,
        conversation_id: str | None,
        window: TimeWindow,
        before: TurnKey | None,
        limit: int,
        shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
        mint_refs: bool,
    ) -> BrowseResult:
        scope = self._conversation_scope
        if callable(scope):
            raise UserError(
                '`ConversationStoreHistorySource` with a callable `conversation_scope` must be bound with '
                '`await source.for_run(ctx)` before calling `browse_conversation_history()`.'
            )
        if conversation_id is None:
            indexed_result = await self._browse_indexed(
                scope, window=window, before=before, limit=limit, shown=shown, mint_refs=mint_refs
            )
            if indexed_result is not None:
                return indexed_result
        conv_ids, partial_scan, unindexed_partial = await self._select_unindexed_browse_conversations(
            scope, conversation_id, window
        )
        stop_window = window if (limit == 1 and before is None and not mint_refs) else None
        loaded_convs, msg_truncated = await self._load_browse_conversations(
            conv_ids, scope, conversation_id, stop_window=stop_window, shown=shown
        )
        return await anyio.to_thread.run_sync(
            _build_store_browse_result,
            loaded_convs,
            window,
            before,
            limit,
            shown,
            mint_refs,
            partial_scan or msg_truncated,
            unindexed_partial or msg_truncated,
        )

    async def _run_indexed_browse_batch(
        self,
        backend: IndexedSearchBackend,
        scope: str | None,
        *,
        window: TimeWindow,
        before: TurnKey | None,
        limit: int,
        batch_limit: int,
        shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
        mint_refs: bool,
    ) -> tuple[BrowseResult, list[tuple[str, list[ModelMessage], list[str], int, str | None]], bool, bool] | None:
        since_ts = window.since.timestamp() if window.since is not None else None
        until_ts = window.until.timestamp() if window.until is not None else None
        before_ts = (
            before.started_at_us / 1_000_000 if before is not None and before.started_at_us is not None else None
        )
        before_conv_id = before.tie_id if before_ts is not None and before is not None else None
        batch = await backend.browse_conversations(
            scope=scope,
            conversation_id=None,
            since=since_ts,
            until=until_ts,
            before=before_ts,
            before_conversation_id=before_conv_id,
            limit=batch_limit,
        )
        if batch is None:
            return None
        conv_ids, more_convs = batch
        stop_window = window if (limit == 1 and before is None and not mint_refs) else None
        loaded_convs, msg_truncated = await self._load_browse_conversations(
            conv_ids, scope, None, stop_window=stop_window, shown=shown
        )
        result = await anyio.to_thread.run_sync(
            _build_store_browse_result,
            loaded_convs,
            window,
            before,
            limit,
            shown,
            mint_refs,
            False,
            False,
        )
        return result, loaded_convs, more_convs, msg_truncated

    async def _browse_indexed(
        self,
        scope: str | None,
        *,
        window: TimeWindow,
        before: TurnKey | None,
        limit: int,
        shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
        mint_refs: bool,
    ) -> BrowseResult | None:
        """Browse using the store's SQL index in a compact first batch, expanding to `MAX_BROWSE_CONVERSATIONS` if needed."""
        backend = search_backend(self._store)
        if backend is None or not _uses_base_store_reads(self._store):
            return None
        initial_limit = 4 if (limit == 1 and before is None) else min(MAX_BROWSE_CONVERSATIONS, max(limit * 2, 40))
        batch_limit = initial_limit
        while True:
            batch = await self._run_indexed_browse_batch(
                backend,
                scope,
                window=window,
                before=before,
                limit=limit,
                batch_limit=batch_limit,
                shown=shown,
                mint_refs=mint_refs,
            )
            if batch is None:
                return None
            result, loaded_convs, more_convs, msg_truncated = batch
            if not _should_expand_indexed_browse(
                loaded_convs,
                result,
                window,
                limit=limit,
                more_convs=more_convs,
                msg_truncated=msg_truncated,
                initial_limit=batch_limit,
            ):
                break
            batch_limit = MAX_BROWSE_CONVERSATIONS
        if more_convs or msg_truncated:
            return BrowseResult(
                turns=result.turns,
                has_more=result.has_more or bool(result.turns),
                skipped_undated=result.skipped_undated,
                partial=msg_truncated or not result.turns,
                unindexed_partial=False,
            )
        return result

    async def _load_browse_conversations(
        self,
        conv_ids: Sequence[str],
        scope: str | None,
        conversation_id: str | None,
        *,
        stop_window: TimeWindow | None = None,
        shown: Callable[[ModelRequestPart | ModelResponsePart], bool] | None = None,
    ) -> tuple[list[tuple[str, list[ModelMessage], list[str], int, str | None]], bool]:
        loaded_convs: list[tuple[str, list[ModelMessage], list[str], int, str | None]] = []
        seen: set[str] = set()
        loaded_messages = 0
        truncated = False
        for conv_id in conv_ids:
            loaded = await self._load_one_browse_conversation(conv_id, scope, conversation_id is not None, seen)
            if loaded is None:
                continue
            msg_count = len(loaded[1])
            if loaded_messages > 0 and loaded_messages + msg_count > _MAX_BROWSE_LOADED_MESSAGES:
                truncated = True
                break
            loaded_convs.append(loaded)
            loaded_messages += msg_count
            if (
                stop_window is not None
                and shown is not None
                and any(message_in_window(m, stop_window) and any(shown(p) for p in m.parts) for m in loaded[1])
            ):
                break
        return loaded_convs, truncated

    async def _load_one_browse_conversation(
        self,
        conv_id: str,
        scope: str | None,
        single_conversation: bool,
        seen: set[str],
    ) -> tuple[str, list[ModelMessage], list[str], int, str | None] | None:
        entries = await self._store.load_entries(conv_id, scope=scope)
        if not entries:
            return None
        record = await self._store.read_record(conv_id)
        if record is None or (scope is not None and record.scope != scope):
            return None
        if single_conversation:
            prepared = await anyio.to_thread.run_sync(_prepare_conversation, entries, None, record.title)
            if not prepared.messages:
                return None
            return conv_id, list(prepared.messages), list(prepared.entry_ids), 0, record.title
        messages, _, entry_ids, first_index = await anyio.to_thread.run_sync(_unclaimed_messages, entries, seen, None)
        if not messages:
            return None
        return conv_id, messages, entry_ids, first_index, record.title

    async def _select_unindexed_browse_conversations(
        self, scope: str | None, conversation_id: str | None, window: TimeWindow
    ) -> tuple[list[str], bool, bool]:
        if conversation_id is not None:
            return [conversation_id], False, False
        records = await self._store.list_conversations(scope=scope)
        records = sorted(records, key=lambda r: (r.updated_at, r.conversation_id), reverse=True)
        non_empty = [
            r.conversation_id
            for r in records
            if r.head_id is not None and (window.since is None or r.updated_at >= window.since)
        ]
        partial_scan = len(non_empty) > MAX_BROWSE_CONVERSATIONS
        return non_empty[:MAX_BROWSE_CONVERSATIONS], partial_scan, partial_scan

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
            LocatedMessage(original=orig, kept=kept)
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
        window: TimeWindow | None = None,
    ) -> tuple[list[SearchHit], int, int | None]:
        q_terms = query_tokens(query)
        since_ts = window.since.timestamp() if window is not None and window.since is not None else None
        until_ts = window.until.timestamp() if window is not None and window.until is not None else None
        result = await backend.query(
            q_terms, scope=scope, conversation_id=conversation_id, run_id=run_id, since=since_ts, until=until_ts
        )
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
            loaded, originals, entry_ids, first_indices, titles, stopped_early = await self._load(
                scope, conversation_id, run_id, window=window, context_lines=context_lines
            )
            return await anyio.to_thread.run_sync(
                self._rank,
                query,
                loaded,
                originals,
                entry_ids,
                first_indices,
                titles,
                stopped_early,
                limit,
                context_lines,
                window,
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
            window=window,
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
        window: TimeWindow | None = None,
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
                window=window,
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
        window: TimeWindow | None = None,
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
                    _match_from_owner,
                    prepared,
                    entry_id,
                    conv_id,
                    terms,
                    shown_entries,
                    context_lines,
                    min_start,
                    window,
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
    ) -> tuple[
        _Loaded,
        dict[str, list[ModelMessage]],
        dict[str, list[str]],
        dict[str, int],
        dict[str, str | None],
        bool,
    ]:
        entries = await self._store.load_entries(conversation_id, scope=scope)
        if entries is None:
            return [], {}, {}, {}, {}, False
        record = await self._store.read_record(conversation_id)
        if record is None or (scope is not None and record.scope != scope):
            return [], {}, {}, {}, {}, False
        messages, originals, entry_ids, first_index = _unclaimed_messages(entries, set(), run_id)
        return (
            ([(conversation_id, messages, first_index)] if messages else []),
            {conversation_id: originals},
            {conversation_id: entry_ids},
            {conversation_id: first_index},
            {conversation_id: record.title},
            False,
        )

    async def _load(
        self,
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
        *,
        window: TimeWindow | None = None,
        context_lines: int = 0,
    ) -> tuple[
        _Loaded,
        dict[str, list[ModelMessage]],
        dict[str, list[str]],
        dict[str, int],
        dict[str, str | None],
        bool,
    ]:
        if conversation_id is not None:
            return await self._load_conversation(scope, conversation_id, run_id)

        records = await self._store.list_conversations(scope=scope)
        # Break equal-timestamp ties deterministically so forks and the scan window stay stable across backends.
        records = sorted(records, key=lambda record: (record.updated_at, record.conversation_id), reverse=True)

        active_window = (
            window if window is not None and (window.since is not None or window.until is not None) else None
        )
        loaded: _Loaded = []
        originals_by_conv: dict[str, list[ModelMessage]] = {}
        entry_ids_by_conv: dict[str, list[str]] = {}
        first_indices: dict[str, int] = {}
        titles: dict[str, str | None] = {}
        # A fork shares its entries with the conversation it came from. The most recently saved one keeps them.
        seen: set[str] = set()
        loaded_count = 0
        scanned_records = 0
        stopped_early = False
        for record in records:
            if _skip_unindexed_record(record, seen, active_window):
                continue
            if _unindexed_scan_cap_reached(loaded_count, self._max_scanned_messages, scanned_records, active_window):
                stopped_early = True
                break
            scanned_records += 1
            # `None` for another owner's conversation, as for one the store doesn't have.
            entries = await self._store.load_entries(record.conversation_id, scope=scope) or []
            trimmed = _trim_unindexed_messages(
                *_unclaimed_messages(entries, seen, run_id), active_window, context_lines
            )
            if trimmed is None:
                continue
            messages, originals, entry_ids, first_index, in_window_count = trimmed
            loaded_count += in_window_count
            loaded.append((record.conversation_id, messages, first_index))
            originals_by_conv[record.conversation_id] = originals
            entry_ids_by_conv[record.conversation_id] = entry_ids
            first_indices[record.conversation_id] = first_index
            titles[record.conversation_id] = record.title
        loaded.reverse()
        return loaded, originals_by_conv, entry_ids_by_conv, first_indices, titles, stopped_early

    def _rank(
        self,
        query: str,
        loaded: _Loaded,
        originals_by_conv: Mapping[str, list[ModelMessage]],
        entry_ids_by_conv: Mapping[str, list[str]],
        first_indices: Mapping[str, int],
        titles: Mapping[str, str | None],
        stopped_early: bool,
        limit: int,
        context_lines: int,
        window: TimeWindow | None = None,
    ) -> tuple[list[SearchHit], int, int | None]:
        sections, total_messages = newest_sections(
            loaded, self._max_scanned_messages, window=window, context_lines=context_lines
        )
        params = Bm25Params(k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B)
        _, windows = rank_windows(query, sections, params, limit=limit, context_lines=context_lines, window=window)
        hits: list[SearchHit] = []
        for section, window_range, match, _ in windows:
            conv_id = section.label
            conv_ids = entry_ids_by_conv[conv_id]
            conv_origs = originals_by_conv[conv_id]
            # `newest_sections` may have trimmed messages from the front (and/or back when windowed).
            trim_offset = section.first_index - first_indices[conv_id]
            entry_id = conv_ids[trim_offset + match]
            orig_msg = conv_origs[trim_offset + match]
            kept_msg = section.messages[match]
            hits.append(
                SearchHit(
                    match=HistoryMatch(
                        messages=section.messages[window_range.start : window_range.stop],
                        conversation_id=conv_id,
                        run_id=kept_msg.run_id,
                        first_index=section.first_index + window_range.start,
                        timestamp=kept_msg.timestamp,
                        title=titles.get(conv_id),
                    ),
                    ref=encode_store_ref(conv_id, entry_id),
                    match_offset=match - window_range.start,
                    original_match_message=orig_msg,
                )
            )
        searched = (
            sum(1 for section in sections for message in section.messages if message_in_window(message, window))
            if window is not None and (window.since is not None or window.until is not None)
            else sum(len(section.messages) for section in sections)
        )
        return (
            hits,
            searched,
            None if stopped_early else total_messages,
        )


def _should_expand_indexed_browse(
    loaded_convs: Sequence[tuple[str, list[ModelMessage], list[str], int, str | None]],
    result: BrowseResult,
    window: TimeWindow,
    *,
    limit: int,
    more_convs: bool,
    msg_truncated: bool,
    initial_limit: int,
) -> bool:
    if not more_convs or msg_truncated or initial_limit >= MAX_BROWSE_CONVERSATIONS:
        return False
    if not result.has_more:
        return not (limit == 1 and result.turns)
    batch_min_max_us = _min_conv_max_ts_us(loaded_convs, window)
    cursor_us = result.turns[-1].key.started_at_us if result.turns else None
    return (
        not (limit == 1 and result.turns)
        and batch_min_max_us is not None
        and (cursor_us is None or cursor_us < batch_min_max_us)
    )


def _min_conv_max_ts_us(
    loaded_convs: Sequence[tuple[str, list[ModelMessage], list[str], int, str | None]],
    window: TimeWindow,
) -> int | None:
    """Return the smallest per-conversation latest in-window message timestamp (us) across `loaded_convs`."""
    conv_maxes: list[int] = []
    for _, messages, _, _, _ in loaded_convs:
        ts_values = [
            datetime_to_us(ts)
            for msg in messages
            if (ts := message_timestamp(msg)) is not None and (window.until is None or ts < window.until)
        ]
        if ts_values:
            conv_maxes.append(max(ts_values))
    return min(conv_maxes) if conv_maxes else None


def _skip_unindexed_record(record: object, seen: set[str], window: TimeWindow | None) -> bool:
    head_id = getattr(record, 'head_id', None)
    if head_id is None or head_id in seen:
        return True
    if window is not None and window.since is not None:
        updated_at = getattr(record, 'updated_at', None)
        return updated_at is not None and updated_at < window.since
    return False


def _unindexed_scan_cap_reached(
    loaded_count: int, max_scanned: int, scanned_records: int, window: TimeWindow | None
) -> bool:
    return loaded_count >= max_scanned or (window is not None and scanned_records >= MAX_BROWSE_CONVERSATIONS)


def _trim_unindexed_messages(
    messages: list[ModelMessage],
    originals: list[ModelMessage],
    entry_ids: list[str],
    first_index: int,
    window: TimeWindow | None,
    context_lines: int,
) -> tuple[list[ModelMessage], list[ModelMessage], list[str], int, int] | None:
    """Drop empty conversations or trim windowed conversations to `[first_in_window - ctx, last_in_window + ctx]`.

    Returns `(messages, originals, entry_ids, first_index, counted)` where `counted` is the number of
    in-window messages (or `len(messages)` when unbounded) so surrounding context lines do not starve
    older in-window conversations against `max_scanned_messages`.
    """
    if not messages:
        return None
    if window is None:
        return messages, originals, entry_ids, first_index, len(messages)
    in_window = [idx for idx, msg in enumerate(messages) if message_in_window(msg, window)]
    if not in_window:
        return None
    lo = max(0, in_window[0] - context_lines)
    hi = min(len(messages), in_window[-1] + context_lines + 1)
    return messages[lo:hi], originals[lo:hi], entry_ids[lo:hi], first_index + lo, len(in_window)


def _mint_store_entry_ref(
    idx: int, *, conv_id: str, entry_ids: Sequence[str], first_index: int, mint_refs: bool
) -> str | None:
    return encode_store_ref(conv_id, entry_ids[idx - first_index]) if mint_refs else None


def _build_store_browse_result(
    loaded_convs: Sequence[tuple[str, list[ModelMessage], list[str], int, str | None]],
    window: TimeWindow,
    before: TurnKey | None,
    limit: int,
    shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
    mint_refs: bool,
    partial_scan: bool,
    unindexed_partial: bool = False,
) -> BrowseResult:
    all_turns: list[HistoryTurn] = []
    skipped_undated = 0
    for conv_id, messages, entry_ids, first_index, title in loaded_convs:
        run_ids = [msg.run_id for msg in messages]
        turns, skipped = extract_turns(
            messages,
            conversation_id=conv_id,
            run_id=None,
            title=title,
            window=window,
            shown=shown,
            mint_ref=partial(
                _mint_store_entry_ref,
                conv_id=conv_id,
                entry_ids=entry_ids,
                first_index=first_index,
                mint_refs=mint_refs,
            ),
            index_offset=first_index,
            run_ids=run_ids,
        )
        all_turns.extend(turns)
        skipped_undated += skipped
    filtered = [turn for turn in all_turns if turn_comes_after_cursor(turn.key, before)]
    filtered.sort(key=turn_sort_key, reverse=True)
    return BrowseResult(
        turns=filtered[:limit],
        has_more=len(filtered) > limit,
        skipped_undated=skipped_undated,
        partial=partial_scan,
        unindexed_partial=unindexed_partial,
    )
