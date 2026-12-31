"""Tests for `ConversationStoreHistorySource`.

Not VCR tests: the behavior is what the source reads from a store and how it ranks it, which no provider affects.
"""

from __future__ import annotations

import asyncio
import dataclasses
import re
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import ConversationEntry, ConversationStore, InMemoryConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StatePart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    UserSource,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.conversation_search import (
    CONVERSATION_SEARCH_KIND,
    ConversationSearch,
    ConversationStoreHistorySource,
    HistoryMatches,
    RunScopedHistorySource,
)
from pydantic_ai_harness.conversation_store import PostgresConversationStore, SqliteConversationStore
from tests.harness._postgres_sqlite import SqlitePool


def _turn(
    prompt: str, reply: str, *, run_id: str | None = None, timestamp: datetime | None = None
) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(prompt)], run_id=run_id, timestamp=timestamp),
        ModelResponse(parts=[TextPart(reply)], run_id=run_id, timestamp=timestamp or datetime(2026, 8, 4, tzinfo=UTC)),
    ]


async def _save(
    store: ConversationStore, conversation_id: str, messages: list[ModelMessage], *, scope: str | None = None
) -> Conversation:
    conversation = Conversation(messages=messages, conversation_id=conversation_id)
    await store.save(conversation, scope=scope)
    return conversation


def _texts(matches: HistoryMatches) -> list[tuple[str | None, int | None, list[str]]]:
    return [
        (
            match.conversation_id,
            match.first_index,
            [str(getattr(part, 'content', '')) for message in match.messages for part in message.parts],
        )
        for match in matches
    ]


async def _find(
    source: ConversationStoreHistorySource,
    query: str,
    *,
    conversation_id: str | None = None,
    run_id: str | None = None,
    context_lines: int = 0,
    limit: int = 10,
) -> HistoryMatches:
    return await source.search(
        query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
    )


@pytest.fixture(params=['memory', 'sqlite', 'sqlite_indexed', 'postgres_indexed'])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[ConversationStore]:
    if request.param == 'memory':
        yield InMemoryConversationStore()
        return
    if request.param == 'sqlite':
        yield SqliteConversationStore(database=tmp_path / 'chats.db')
        return
    if request.param == 'sqlite_indexed':
        yield SqliteConversationStore(database=tmp_path / 'chats_indexed.db', search_index=True)
        return
    pool = SqlitePool()
    try:
        yield PostgresConversationStore(pool, table='search', search_index=True)
    finally:
        pool.close()


@pytest.fixture(params=['sqlite_file', 'sqlite_conn', 'postgres'])
def indexed_pair(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[ConversationStore, ConversationStore]]:
    """`(indexed_store, unindexed_store)` sharing the same underlying DB for scan-vs-index parity and index tests."""
    if request.param == 'sqlite_file':
        db = tmp_path / 'indexed_pair.db'
        yield (
            SqliteConversationStore(database=db, search_index=True),
            SqliteConversationStore(database=db, search_index=False),
        )
        return
    if request.param == 'sqlite_conn':
        conn = sqlite3.connect(':memory:', check_same_thread=False)
        try:
            yield (
                SqliteConversationStore(connection=conn, search_index=True),
                SqliteConversationStore(connection=conn, search_index=False),
            )
        finally:
            conn.close()
        return
    pool = SqlitePool()
    try:
        yield (
            PostgresConversationStore(pool, table='pair', search_index=True),
            PostgresConversationStore(pool, table='pair', search_index=False),
        )
    finally:
        pool.close()


async def test_another_owners_conversation_is_not_searched(store: ConversationStore) -> None:
    await _save(store, 'mine', _turn('the zebra is mine', 'ok'), scope='ada')
    await _save(store, 'theirs', _turn('the zebra is theirs', 'ok'), scope='bob')
    await _save(store, 'nobodys', _turn('the zebra is unowned', 'ok'))
    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    assert [match.conversation_id for match in await _find(source, 'zebra')] == ['mine']
    # The same answer for another owner's conversation as for one that doesn't exist.
    for conversation_id in ('theirs', 'missing'):
        matches = await _find(source, 'zebra', conversation_id=conversation_id)
        assert (matches, matches.total_messages) == ([], 0)

    every_owner = ConversationStoreHistorySource(store, conversation_scope=None)
    assert sorted(str(match.conversation_id) for match in await _find(every_owner, 'zebra')) == [
        'mine',
        'nobodys',
        'theirs',
    ]


async def test_only_the_current_history_of_live_conversations_is_searched(store: ConversationStore) -> None:
    conversation = await _save(store, 'chat', _turn('hello', 'the zebra left'))
    rewritten = Conversation(
        messages=[conversation.messages[0], ModelResponse(parts=[TextPart('rewritten')])],
        conversation_id='chat',
        revision=conversation.revision,
    )
    await store.save(rewritten)
    await _save(store, 'gone', _turn('the zebra is deleted', 'ok'))
    await store.delete('gone')

    assert await _find(ConversationStoreHistorySource(store, conversation_scope=None), 'zebra') == []


def _secret(content: str) -> StatePart:
    return StatePart(key='secret', content=content, on_change='rewrite', source=UserSource())


async def test_a_value_a_later_statement_replaced_is_not_returned(store: ConversationStore) -> None:
    """A `StatePart` value `on_change='rewrite'` replaced is left off the agent's requests, so it isn't recalled."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]),
        ModelResponse(parts=[TextPart('x')]),
        ModelRequest(parts=[UserPromptPart('go'), _secret('NEWSECRET token')]),
        ModelResponse(parts=[TextPart('y')]),
    ]
    await _save(store, 'chat', messages)
    source = ConversationStoreHistorySource(store, conversation_scope=None)

    assert await _find(source, 'oldsecret') == []
    # The rest of the request that held it is still found, without the replaced value.
    assert _texts(await _find(source, 'start')) == snapshot([('chat', 0, ['start'])])
    assert _texts(await _find(source, 'newsecret')) == snapshot([('chat', 2, ['go', 'NEWSECRET token'])])


async def test_a_forks_shared_history_is_returned_once(store: ConversationStore) -> None:
    await _save(store, 'source', _turn('the zebra is shared', 'ok'), scope='ada')
    fork = await store.fork('source', new_conversation_id='fork', scope='ada')
    fork.messages.extend(_turn('a zebra in the fork', 'ok'))
    await store.save(fork)
    await store.fork('source', new_conversation_id='copy', scope='bob', source_scope=None)
    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    # `fork` was saved last, so it names the shared messages. `copy` is another owner's, so it never does.
    assert sorted(_texts(await _find(source, 'zebra'))) == snapshot(
        [('fork', 0, ['the zebra is shared']), ('fork', 2, ['a zebra in the fork'])]
    )
    assert _texts(await _find(source, 'zebra', conversation_id='source')) == snapshot(
        [('source', 0, ['the zebra is shared'])]
    )

    # Once the original is saved again it comes first, and the fork keeps only what it added.
    original = await store.load('source')
    assert original is not None
    original.messages.extend(_turn('more', 'ok'))
    await store.save(original)
    assert sorted(_texts(await _find(source, 'zebra', context_lines=1))) == snapshot(
        [('fork', 2, ['a zebra in the fork', 'ok']), ('source', 0, ['the zebra is shared', 'ok'])]
    )


async def test_run_id_limits_matches_and_their_context(store: ConversationStore) -> None:
    messages = [*_turn('zebra one', 'first', run_id='run-1'), *_turn('zebra two', 'second', run_id='run-2')]
    await _save(store, 'chat', messages)
    source = ConversationStoreHistorySource(store, conversation_scope=None)

    matches = await _find(source, 'zebra', run_id='run-2', context_lines=5)

    assert _texts(matches) == snapshot([('chat', 2, ['zebra two', 'second'])])
    assert [match.run_id for match in matches] == ['run-2']
    assert [match.run_id for match in await _find(source, 'zebra two', run_id='run-2')] == ['run-2']


async def test_limit_bounds_the_matches(store: ConversationStore) -> None:
    await _save(store, 'chat', [*_turn('zebra one', 'ok'), *_turn('zebra two', 'ok')])
    source = ConversationStoreHistorySource(store, conversation_scope=None)

    assert len(await _find(source, 'zebra')) == 2
    assert len(await _find(source, 'zebra', limit=1)) == 1


async def test_compaction_summaries_are_not_searched(store: ConversationStore) -> None:
    summary = ModelRequest(parts=[CompactionPart(content='zebra summary', kind='truncation')])
    await _save(store, 'chat', [summary, *_turn('the zebra', 'ok')])

    matches = await _find(ConversationStoreHistorySource(store, conversation_scope=None), 'zebra')

    assert _texts(matches) == snapshot([('chat', 0, ['the zebra'])])


async def test_a_query_with_no_words_matches_nothing() -> None:
    store = InMemoryConversationStore()
    await _save(store, 'chat', _turn('hello', 'ok'))

    assert await _find(ConversationStoreHistorySource(store, conversation_scope=None), '!!') == []


async def test_a_conversation_deleted_during_the_search_is_skipped() -> None:
    class _Deleting(InMemoryConversationStore):
        async def load_entries(
            self, conversation_id: str, *, limit: int | None = None, scope: str | None = None
        ) -> list[ConversationEntry] | None:
            await self.delete(conversation_id)
            return await super().load_entries(conversation_id, limit=limit, scope=scope)

    store = _Deleting()
    await _save(store, 'chat', _turn('the zebra', 'ok'))

    assert await _find(ConversationStoreHistorySource(store, conversation_scope=None), 'zebra') == []


async def _tool_answer(source: ConversationStoreHistorySource, query: str) -> str:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if isinstance(messages[-1].parts[-1], UserPromptPart):
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': query})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model), capabilities=[ConversationSearch(source, scope='conversation')])
    result = await agent.run('go', conversation_id='chat')
    [answer] = [
        part.model_response_str()
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    return answer


async def test_the_tool_says_when_older_messages_were_not_searched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai._agent_graph.now_utc', lambda: datetime(2026, 12, 31, 14, 40, tzinfo=UTC))
    store = InMemoryConversationStore()
    await _save(store, 'chat', [*_turn('the zebra', 'ok'), *_turn('the giraffe', 'ok')])
    source = ConversationStoreHistorySource(store, conversation_scope=None, max_scanned_messages=2)

    assert await _tool_answer(source, 'zebra') == snapshot("""\
Searched at: 2026-12-31 14:40 UTC

No matches for 'zebra' in the newest 2 of 4 persisted messages; older messages were not searched.\
""")
    giraffe = await _tool_answer(source, 'giraffe')
    assert re.sub(r' \| ref: [A-Za-z0-9_-]+', '', giraffe) == snapshot("""\
Searched at: 2026-12-31 14:40 UTC

Found 1 match(es) for 'giraffe' in the newest 2 of 4 persisted messages; older messages were not searched:

[conversation: chat | messages 2-3]
<recalled_entry role="user" step="0" authority="user">the giraffe</recalled_entry>
<recalled_entry role="assistant" step="1">ok</recalled_entry>\
""")


def test_max_scanned_messages_belongs_to_the_source() -> None:
    store = InMemoryConversationStore()
    with pytest.raises(ValueError, match='max_scanned_messages must be positive, got 0'):
        ConversationStoreHistorySource(store, conversation_scope=None, max_scanned_messages=0)

    source = ConversationStoreHistorySource(store, conversation_scope=None)
    with pytest.raises(UserError, match='cannot be set with a `SearchableHistorySource`'):
        ConversationSearch(source, scope='all', max_scanned_messages=5).get_toolset()


def _search_model(query: str) -> FunctionModel:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if isinstance(messages[-1].parts[-1], UserPromptPart):
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': query})])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(model)


def _tool_return(messages: list[ModelMessage]) -> str:
    [answer] = [
        part.model_response_str() for message in messages for part in message.parts if isinstance(part, ToolReturnPart)
    ]
    return answer


async def test_per_run_sync_and_async_scope_resolver_on_shared_agent(store: ConversationStore) -> None:
    await _save(store, 'ada-chat', _turn('the zebra belongs to ada', 'ok'), scope='ada')
    await _save(store, 'bob-chat', _turn('the zebra belongs to bob', 'ok'), scope='bob')

    sync_source: ConversationStoreHistorySource[str] = ConversationStoreHistorySource(
        store, conversation_scope=lambda ctx: ctx.deps
    )
    assert isinstance(sync_source, RunScopedHistorySource)
    sync_agent = Agent(
        _search_model('zebra'), deps_type=str, capabilities=[ConversationSearch(sync_source, scope='all')]
    )
    ada_sync, bob_sync = await asyncio.gather(
        sync_agent.run('find', deps='ada'),
        sync_agent.run('find', deps='bob'),
    )
    ada_text, bob_text = _tool_return(ada_sync.all_messages()), _tool_return(bob_sync.all_messages())
    assert 'ada-chat' in ada_text and 'bob-chat' not in ada_text
    assert 'bob-chat' in bob_text and 'ada-chat' not in bob_text

    # Interleave async resolvers on one shared Agent to verify concurrent tenant isolation.
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def resolve_scope(ctx: RunContext[str]) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()
        else:
            await entered.wait()
            release.set()
        return ctx.deps

    async_source: ConversationStoreHistorySource[str] = ConversationStoreHistorySource(
        store, conversation_scope=resolve_scope
    )
    async_agent = Agent(
        _search_model('zebra'), deps_type=str, capabilities=[ConversationSearch(async_source, scope='all')]
    )
    ada_async, bob_async = await asyncio.gather(
        async_agent.run('find', deps='ada'),
        async_agent.run('find', deps='bob'),
    )
    ada_async_text = _tool_return(ada_async.all_messages())
    bob_async_text = _tool_return(bob_async.all_messages())
    assert 'ada-chat' in ada_async_text and 'bob-chat' not in ada_async_text
    assert 'bob-chat' in bob_async_text and 'ada-chat' not in bob_async_text


@pytest.mark.parametrize('bad_scope', [None, '', '   ', 123])
async def test_callable_scope_fails_closed_on_invalid_return(bad_scope: object) -> None:
    store = InMemoryConversationStore()
    await _save(store, 'secret', _turn('the zebra is secret', 'ok'), scope='ada')
    source: ConversationStoreHistorySource[object] = ConversationStoreHistorySource(
        store,
        conversation_scope=lambda _ctx: bad_scope,  # pyright: ignore[reportArgumentType]
    )
    agent = Agent(_search_model('zebra'), deps_type=object, capabilities=[ConversationSearch(source, scope='all')])

    with pytest.raises(UserError, match='resolver must return a non-empty string'):
        await agent.run('find', deps=object())


async def test_direct_search_on_unbound_callable_scope_raises() -> None:
    store = InMemoryConversationStore()
    source: ConversationStoreHistorySource[str] = ConversationStoreHistorySource(
        store, conversation_scope=lambda ctx: ctx.deps
    )
    with pytest.raises(UserError, match=r'must be bound with `await source\.for_run\(ctx\)`'):
        await source.search('zebra', conversation_id=None, run_id=None, limit=10, context_lines=0)


async def test_for_run_preserves_subclass_and_static_scope() -> None:
    class _TaggedSource(ConversationStoreHistorySource[str]):
        tag = 'kept'

    store = InMemoryConversationStore()
    static_source = _TaggedSource(store, conversation_scope='ada')
    dynamic_source = _TaggedSource(store, conversation_scope=lambda ctx: ctx.deps)
    ctx = RunContext(deps='ada', model=_search_model('zebra'), usage=RunUsage())

    static_scope = await static_source.for_run(ctx)
    assert static_scope.source is static_source

    bound_scope = await dynamic_source.for_run(ctx)
    assert isinstance(bound_scope.source, _TaggedSource)
    assert bound_scope.source.tag == 'kept'
    assert bound_scope.source is not dynamic_source


async def test_static_empty_string_scope_remains_supported() -> None:
    store = InMemoryConversationStore()
    await _save(store, 'blank-owner', _turn('the zebra is here', 'ok'), scope='')
    source = ConversationStoreHistorySource(store, conversation_scope='')

    assert [match.conversation_id for match in await _find(source, 'zebra')] == ['blank-owner']


async def test_early_stop_skips_older_conversations_and_seen_forks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai._agent_graph.now_utc', lambda: datetime(2026, 12, 31, 14, 40, tzinfo=UTC))
    loaded_ids: list[str] = []

    class _TrackingStore(InMemoryConversationStore):
        async def load_entries(
            self, conversation_id: str, *, limit: int | None = None, scope: str | None = None
        ) -> list[ConversationEntry] | None:
            loaded_ids.append(conversation_id)
            return await super().load_entries(conversation_id, limit=limit, scope=scope)

    store = _TrackingStore()
    await _save(store, 'oldest', _turn('the zebra is oldest', 'ok'), scope='ada')
    await _save(store, 'middle', _turn('the zebra is middle', 'ok'), scope='ada')
    await _save(store, 'newest', _turn('the giraffe is newest', 'ok'), scope='ada')

    source = ConversationStoreHistorySource(store, conversation_scope='ada', max_scanned_messages=2)
    matches = await _find(source, 'giraffe')
    assert [match.conversation_id for match in matches] == ['newest']
    assert matches.searched_messages == 2
    assert matches.total_messages is None
    assert loaded_ids == ['newest']

    agent = Agent(_search_model('zebra'), capabilities=[ConversationSearch(source, scope='all')])
    result = await agent.run('find')
    assert _tool_return(result.all_messages()) == snapshot("""\
Searched at: 2026-12-31 14:40 UTC

No matches for 'zebra' in the newest 2 persisted messages the search reached; older messages were not searched.\
""")

    # Empty conversations (`head_id is None`) and already-seen forks (`head_id in seen`) are skipped without
    # calling `load_entries` or falsely marking the search as truncated.
    fork_store = _TrackingStore()
    await _save(fork_store, 'empty', [], scope='ada')
    await _save(fork_store, 'base', _turn('shared turn', 'ok'), scope='ada')
    fork = await fork_store.fork('base', new_conversation_id='fork', scope='ada')
    fork.messages.extend(_turn('fork turn', 'ok'))
    await fork_store.save(fork, scope='ada')

    loaded_ids.clear()
    fork_source = ConversationStoreHistorySource(fork_store, conversation_scope='ada', max_scanned_messages=4)
    fork_matches = await _find(fork_source, 'shared')
    assert [match.conversation_id for match in fork_matches] == ['fork']
    assert fork_matches.searched_messages == 4
    assert fork_matches.total_messages == 4
    assert loaded_ids == ['fork']


async def test_equal_updated_at_breaks_ties_deterministically() -> None:
    fixed = datetime(2026, 12, 1, tzinfo=UTC)

    class _ReversedTieStore(InMemoryConversationStore):
        reverse_ties = False

        async def read_records(self, *, scope: str | None = None, limit: int | None = None):
            records = [
                dataclasses.replace(record, updated_at=fixed)
                for record in await super().read_records(scope=scope, limit=limit)
            ]
            if self.reverse_ties:
                records.reverse()
            return records

    store = _ReversedTieStore()
    await _save(store, 'chat-a', _turn('the zebra is in a', 'ok'), scope='ada')
    await _save(store, 'chat-b', _turn('the zebra is in b', 'ok'), scope='ada')

    source = ConversationStoreHistorySource(store, conversation_scope='ada', max_scanned_messages=2)
    store.reverse_ties = False
    first = [match.conversation_id for match in await _find(source, 'zebra')]
    store.reverse_ties = True
    second = [match.conversation_id for match in await _find(source, 'zebra')]
    assert first == second == ['chat-b']


def _match_snapshot(
    hits: HistoryMatches,
) -> list[tuple[str | None, int | None, list[list[tuple[str, object, object]]]]]:
    """Extract conversation id, first index, and every part's content for strict scan-vs-index parity checks."""
    return [
        (
            match.conversation_id,
            match.first_index,
            [
                [
                    (type(part).__name__, getattr(part, 'content', None), getattr(part, 'tool_name', None))
                    for part in msg.parts
                ]
                for msg in match.messages
            ],
        )
        for match in hits
    ]


async def test_indexed_search_only_loads_winning_conversations(
    indexed_pair: tuple[ConversationStore, ConversationStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `search_index=True`, Stage 2 calls `load_entries` only for the winning conversation(s)."""
    indexed, _ = indexed_pair
    for i in range(15):
        await _save(indexed, f'noise-{i}', _turn(f'routine chatter number {i}', 'ok'), scope='ada')
    await _save(indexed, 'winner', _turn('rare_quokka_token needle', 'found'), scope='ada')

    loaded_ids: list[str] = []
    real_load = indexed.load_entries

    async def spy_load(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        loaded_ids.append(conversation_id)
        return await real_load(conversation_id, scope=scope)

    monkeypatch.setattr(indexed, 'load_entries', spy_load)
    source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
    hits = await _find(source, 'rare_quokka_token', limit=10, context_lines=1)
    assert [m.conversation_id for m in hits] == ['winner']
    assert loaded_ids == ['winner']


async def test_indexed_matches_scan_parity_on_compaction_tools_and_forks(
    indexed_pair: tuple[ConversationStore, ConversationStore],
) -> None:
    """Enabling `search_index=True` returns the same matches, message contents, and fork context as the scan path."""
    indexed, unindexed = indexed_pair
    messages: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content='compacted_phantom', kind='truncation')]),
        ModelRequest(parts=[UserPromptPart('shared_prefix_alpha')]),
        ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'tool_echo_zebra'})]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='search_conversation_history',
                    content='Found 1 match: tool_return_zebra',
                    tool_call_id='c1',
                )
            ]
        ),
        ModelResponse(parts=[TextPart('real_dolphin_answer')]),
    ]
    await _save(indexed, 'src', messages, scope='ada')
    fork = await indexed.fork('src', scope='ada')
    fork.messages.extend(_turn('older_fork_tail_puffin', 'ack'))
    await indexed.save(fork, scope='ada')
    # Save `src` again so `src` is newer than `fork`. `fork` is listed after `src`, so its context stays clipped.
    src_latest = await indexed.load('src', scope='ada')
    assert src_latest is not None
    src_latest.messages.extend(_turn('newer_src_tail', 'ack'))
    await indexed.save(src_latest, scope='ada')

    indexed_source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
    scan_source = ConversationStoreHistorySource(unindexed, conversation_scope='ada')

    for query in ('compacted_phantom', 'tool_echo_zebra', 'tool_return_zebra', 'older_fork_tail_puffin'):
        indexed_hits = await _find(indexed_source, query, limit=5, context_lines=2)
        scan_hits = await _find(scan_source, query, limit=5, context_lines=2)
        assert _match_snapshot(indexed_hits) == _match_snapshot(scan_hits)
        if query != 'compacted_phantom':
            assert len(indexed_hits) >= 1
    assert await _find(indexed_source, 'compacted_phantom', limit=5) == []
    fork_hits = await _find(indexed_source, 'older_fork_tail_puffin', limit=5, context_lines=2)
    assert len(fork_hits) == 1
    assert fork_hits[0].conversation_id == fork.conversation_id
    assert len(fork_hits[0].messages) == 2


async def test_indexed_state_part_rewrite_and_fork_supersession(
    indexed_pair: tuple[ConversationStore, ConversationStore],
) -> None:
    indexed, unindexed = indexed_pair
    # 1. Single conversation rewrites StatePart: old value must never be returned.
    await _save(
        indexed,
        'single',
        [
            ModelRequest(
                parts=[StatePart(key='plan', content='stale_single_secret', source=UserSource(), on_change='rewrite')]
            ),
            ModelRequest(
                parts=[StatePart(key='plan', content='fresh_single_plan', source=UserSource(), on_change='rewrite')]
            ),
            ModelResponse(parts=[TextPart('ok')]),
        ],
        scope='ada',
    )
    await _save(
        indexed,
        'only-self',
        [
            ModelRequest(
                parts=[StatePart(key='k2', content='vanished_token', source=UserSource(), on_change='rewrite')]
            ),
            ModelRequest(
                parts=[StatePart(key='k2', content='replaced_token', source=UserSource(), on_change='rewrite')]
            ),
            ModelResponse(parts=[TextPart('ok')]),
        ],
        scope='ada',
    )

    # 2. Fork parity: older fork keeps 'original_fork_plan', newer fork rewrites it to 'updated_fork_plan'.
    await _save(
        indexed,
        'fork-old',
        [
            ModelRequest(
                parts=[
                    UserPromptPart('starting'),
                    StatePart(key='roadmap', content='original_fork_plan', source=UserSource(), on_change='rewrite'),
                ]
            ),
            ModelResponse(parts=[TextPart('noted')]),
        ],
        scope='ada',
    )
    fork_new = await indexed.fork('fork-old', scope='ada')
    fork_new.messages.extend(
        [
            ModelRequest(
                parts=[
                    UserPromptPart('adjacent_cue'),
                    StatePart(key='roadmap', content='updated_fork_plan', source=UserSource(), on_change='rewrite'),
                ]
            ),
            ModelResponse(parts=[TextPart('updated')]),
        ]
    )
    await indexed.save(fork_new, scope='ada')

    # 3. Superseded StatePart words must NOT distort BM25 rank order or leak via tie-breaking.
    ts = datetime(2026, 8, 4, tzinfo=UTC)
    await _save(indexed, 'rank-a', _turn('rank_alpha filler', 'ok', timestamp=ts), scope='ada')
    await _save(indexed, 'rank-b', _turn('rank_beta filler', 'ok', timestamp=ts), scope='ada')
    await _save(indexed, 'rank-b-extra', _turn('rank_beta extra', 'ok', timestamp=ts), scope='ada')
    indexed_source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
    scan_source = ConversationStoreHistorySource(unindexed, conversation_scope='ada')

    await _save(
        indexed,
        'rank-superseded',
        [
            ModelRequest(
                parts=[
                    UserPromptPart('neutral'),
                    StatePart(
                        key='secret_rank',
                        content='rank_alpha rank_alpha rank_alpha',
                        source=UserSource(),
                        on_change='rewrite',
                    ),
                ],
                timestamp=ts,
            ),
            ModelRequest(
                parts=[StatePart(key='secret_rank', content='cleaned_out', source=UserSource(), on_change='rewrite')],
                timestamp=ts,
            ),
            ModelResponse(parts=[TextPart('ok')], timestamp=ts),
        ],
        scope='ada',
    )

    for query in (
        'stale_single_secret',
        'vanished_token',
        'fresh_single_plan',
        'original_fork_plan',
        'updated_fork_plan',
        'cleaned_out',
    ):
        assert [m.conversation_id for m in await _find(indexed_source, query, limit=5)] == [
            m.conversation_id for m in await _find(scan_source, query, limit=5)
        ]

    idx_ranked = await _find(indexed_source, 'rank_alpha rank_beta', limit=5)
    scn_ranked = await _find(scan_source, 'rank_alpha rank_beta', limit=5)
    assert idx_ranked[0].conversation_id == 'rank-a'
    assert scn_ranked[0].conversation_id == 'rank-a'
    assert {m.conversation_id for m in idx_ranked} == {m.conversation_id for m in scn_ranked}
    assert await _find(indexed_source, 'stale_single_secret', limit=5) == []
    assert await _find(indexed_source, 'vanished_token', limit=5) == []
    assert await _find(indexed_source, 'original_fork_plan', limit=5) == []
    assert [
        m.conversation_id
        for m in await _find(indexed_source, 'original_fork_plan', conversation_id='fork-old', limit=5)
    ] == ['fork-old']

    # Withdrawn state part replaces an earlier rewrite statement across runs.
    await _save(
        indexed,
        'withdrawn-chat',
        [
            ModelRequest(
                parts=[StatePart(key='ephemeral', content='ephemeral_lemur', source=UserSource(), on_change='rewrite')],
                run_id='r-keep',
            ),
            ModelRequest(
                parts=[StatePart(key='ephemeral', content='', source=UserSource(), on_change='rewrite', withdrawn=True)]
            ),
            ModelResponse(parts=[TextPart('done')]),
        ],
        scope='ada',
    )
    assert await _find(indexed_source, 'ephemeral_lemur', run_id='r-keep', limit=5) == []

    # Multi-term query hitting a surviving StatePart + scope=None over StatePart rows.
    assert 'rank-superseded' in {
        m.conversation_id for m in await _find(indexed_source, 'cleaned_out rank_beta', limit=5)
    }
    all_scope_state = ConversationStoreHistorySource(indexed, conversation_scope=None)
    assert [m.conversation_id for m in await _find(all_scope_state, 'cleaned_out', limit=5)] == ['rank-superseded']


async def test_indexed_edge_cases_operators_windows_batches_and_concurrent_delete(
    indexed_pair: tuple[ConversationStore, ConversationStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexed, _ = indexed_pair
    source = ConversationStoreHistorySource(indexed, conversation_scope='ada')

    # Empty store, punctuation-only query, and limit=0.
    empty = await _find(source, 'zebra', limit=5)
    assert empty == [] and empty.searched_messages == 0 and empty.total_messages == 0

    # FTS5/tsquery operator words, quotes, and timestamp=None / empty-part messages.
    await _save(
        indexed,
        'ops',
        [
            ModelRequest(parts=[UserPromptPart('AND OR NOT NEAR operator_word')], timestamp=None),
            ModelRequest(parts=[UserPromptPart('neighbor_one operator_word')], timestamp=None),
            ModelRequest(parts=[UserPromptPart('far_away_one')], timestamp=None),
            ModelRequest(parts=[], timestamp=None),
            ModelResponse(parts=[TextPart('ok')]),
        ],
        scope='ada',
    )
    assert await _find(source, '!!!', limit=5) == []
    assert await _find(source, '!!!', run_id='r-none', limit=5) == []
    assert await _find(source, '"foo" \'bar\'', limit=5) == []
    assert await _find(source, 'AND OR NOT NEAR', limit=0) == []
    op_hits = await _find(source, 'operator_word', limit=5, context_lines=2)
    assert len(op_hits) == 1 and op_hits[0].conversation_id == 'ops'
    assert len(await _find(source, 'operator_word', limit=5)) == 2
    assert await _find(source, 'AND OR NOT NEAR', limit=5) != []

    # Multi-batch materialization (>20 candidates) + concurrent conversation deletion between Stage 1 and Stage 2.
    for i in range(25):
        await _save(indexed, f'batch-{i}', _turn(f'shared_ibex item {i}', 'ok'), scope='ada')

    real_load = indexed.load_entries

    async def drop_first_loaded(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        if conversation_id == 'batch-24':
            return None
        return await real_load(conversation_id, scope=scope)

    monkeypatch.setattr(indexed, 'load_entries', drop_first_loaded)
    many = await _find(source, 'shared_ibex', limit=22)
    assert len(many) == 22
    assert all(m.conversation_id != 'batch-24' for m in many)

    async def empty_entries(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        return []

    monkeypatch.setattr(indexed, 'load_entries', empty_entries)
    assert await _find(source, 'shared_ibex', limit=5) == []


async def test_indexed_candidate_and_stage2_caps(
    indexed_pair: tuple[ConversationStore, ConversationStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexed, _ = indexed_pair
    # Oldest common-only hit + old rare hit + 2,001 newer common-word hits crossing the real 2,000 Stage-1 cap:
    # Stage-1 LIMIT 2,000 must drop `very-old-common` while IDF-weighted ordering keeps `old-rare` inside the cap.
    await _save(
        indexed,
        'very-old-common',
        [
            ModelRequest(
                parts=[UserPromptPart('common_term oldest_excluded')], timestamp=datetime(2024, 1, 1, tzinfo=UTC)
            )
        ],
        scope='ada',
    )
    await _save(
        indexed,
        'old-rare',
        _turn('rare_beluga archived note', 'ok', timestamp=datetime(2025, 1, 1, tzinfo=UTC)),
        scope='ada',
    )
    for conv_i in range(40):
        count = 51 if conv_i == 0 else 50
        await _save(
            indexed,
            f'bulk-common-{conv_i:02d}',
            [
                ModelRequest(
                    parts=[UserPromptPart(f'the common_term item_{conv_i}_{i}')],
                    timestamp=datetime(2026, 8, 4, tzinfo=UTC),
                )
                for i in range(count)
            ],
            scope='ada',
        )

    source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
    assert await _find(source, 'absent_alpha absent_beta', limit=5) == []
    assert [m.conversation_id for m in await _find(source, 'rare_beluga absent_beta', limit=5)] == ['old-rare']

    # Observe the 2,000 Stage-1 cap directly: 2,002 matching entries exist, yet only 2,000 newest are returned
    # and the oldest common-only entry is excluded.
    all_common = await _find(source, 'common_term', limit=2_005)
    assert len(all_common) == 2_000
    assert 'very-old-common' not in {m.conversation_id for m in all_common}

    rare_over_common = await _find(source, 'the rare_beluga', limit=5)
    assert rare_over_common[0].conversation_id == 'old-rare'
    assert rare_over_common.searched_messages == rare_over_common.total_messages == 2_004

    agent = Agent(_search_model('the rare_beluga'), capabilities=[ConversationSearch(source, scope='all')])
    tool_output = _tool_return((await agent.run('find')).all_messages())
    assert 'old-rare' in tool_output
    assert 'older messages were not searched' not in tool_output

    # Stage-2 conversation load cap (50): seed 2 older live conversations then 50 newer vanished conversations.
    await _save(indexed, 'real-a', [ModelRequest(parts=[UserPromptPart('ghost_cap_term')])], scope='ada')
    await _save(indexed, 'real-b', [ModelRequest(parts=[UserPromptPart('ghost_cap_term')])], scope='ada')
    for i in range(50):
        await _save(indexed, f'vanished-{i:02d}', [ModelRequest(parts=[UserPromptPart('ghost_cap_term')])], scope='ada')

    loaded_ids: list[str] = []
    real_load = indexed.load_entries

    async def count_loads(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        loaded_ids.append(conversation_id)
        return await real_load(conversation_id, scope=scope)

    monkeypatch.setattr(indexed, 'load_entries', count_loads)
    assert len(await _find(source, 'ghost_cap_term', limit=2)) == 2
    assert len(loaded_ids) == 2

    loaded_ids.clear()
    stage2_scaled = await _find(source, 'ghost_cap_term', limit=55)
    assert len(stage2_scaled) == 52
    assert stage2_scaled.total_messages == stage2_scaled.searched_messages

    async def drop_vanished(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        loaded_ids.append(conversation_id)
        return None

    monkeypatch.setattr(indexed, 'load_entries', drop_vanished)
    loaded_ids.clear()
    ghost_capped = await _find(source, 'ghost_cap_term', limit=2)
    assert len(loaded_ids) == 50
    assert ghost_capped.total_messages == ghost_capped.searched_messages


async def test_indexed_ranking_isolated_from_other_tenant_terms(
    indexed_pair: tuple[ConversationStore, ConversationStore],
) -> None:
    """Other tenants' messages must not shift a tenant's Stage-1 or Stage-2 tie-breaking order."""
    indexed, _ = indexed_pair
    ts = datetime(2026, 8, 4, tzinfo=UTC)
    await _save(indexed, 'ada-a', _turn('probe_alpha filler', 'ok', timestamp=ts), scope='ada')
    await _save(indexed, 'ada-b', _turn('probe_beta filler', 'ok', timestamp=ts), scope='ada')
    ada_source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
    before = [m.conversation_id for m in await _find(ada_source, 'probe_alpha probe_beta', limit=5)]
    assert before == ['ada-b', 'ada-a']

    # Seed bob's scope with `probe_beta` (in `ada-b`, ranked first): a global-DF leak would lower its IDF and flip order.
    for i in range(5):
        await _save(indexed, f'bob-{i}', _turn('probe_beta secret', 'ok', timestamp=ts), scope='bob')

    after = [m.conversation_id for m in await _find(ada_source, 'probe_alpha probe_beta', limit=5)]
    assert after == ['ada-b', 'ada-a']


async def test_indexed_state_part_survives_after_long_prompt(
    indexed_pair: tuple[ConversationStore, ConversationStore],
) -> None:
    """A surviving `StatePart` after a >32 KiB prompt is verified per-component in Stage 2 (not truncated away)."""
    indexed, _ = indexed_pair
    long_prompt = 'padding ' * 5_000  # > 32 KiB
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(long_prompt),
                StatePart(key='plan', content='surviving_tail_narwhal', source=UserSource(), on_change='rewrite'),
            ]
        ),
        ModelRequest(
            parts=[
                UserPromptPart('user_match_fox'),
                StatePart(key='note', content='unrelated_state_text', source=UserSource(), on_change='append'),
            ]
        ),
        ModelResponse(parts=[TextPart('ok')]),
    ]
    await _save(indexed, 'long-state', messages, scope='ada')
    source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
    assert [m.conversation_id for m in await _find(source, 'surviving_tail_narwhal', limit=5)] == ['long-state']
    assert [m.conversation_id for m in await _find(source, 'padding surviving_tail_narwhal', limit=5)] == ['long-state']
    assert [m.conversation_id for m in await _find(source, 'user_match_fox', limit=5)] == ['long-state']


async def test_indexed_stage2_drops_a_hit_rewritten_between_stages(
    indexed_pair: tuple[ConversationStore, ConversationStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 2 drops a Stage-1 hit whose loaded message no longer matches the query after a concurrent rewrite."""
    indexed, _ = indexed_pair
    await _save(indexed, 'rewritten-chat', _turn('user_match_fox', 'ok'), scope='ada')
    source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
    real_load = indexed.load_entries

    async def stale_load(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        loaded = await real_load(conversation_id, scope=scope)
        assert loaded is not None
        return [
            ConversationEntry(
                id=entry.id,
                parent_id=entry.parent_id,
                message=ModelRequest(parts=[UserPromptPart('rewritten_away')]),
            )
            for entry in loaded
        ]

    monkeypatch.setattr(indexed, 'load_entries', stale_load)
    assert await _find(source, 'user_match_fox', limit=5) == []


async def test_indexed_state_candidate_cap_and_merged_cap(
    indexed_pair: tuple[ConversationStore, ConversationStore],
) -> None:
    """State-only hits and merged base+state hits enforce the 2,000 Stage-1 cap cleanly."""
    indexed, _ = indexed_pair
    for conv_i in range(40):
        state_msgs: list[ModelMessage] = [
            ModelRequest(
                parts=[
                    StatePart(
                        key='k0' if i % 2 == 0 else 'k1',
                        content=(
                            'common_state_token rare_state_eagle'
                            if conv_i == 39 and i == 49
                            else 'common_state_token filler'
                        ),
                        source=UserSource(),
                        on_change='append',
                    )
                ]
            )
            for i in range(50)
        ]
        await _save(indexed, f'bulk-state-{conv_i:02d}', state_msgs, scope='ada')
    await _save(indexed, 'base-a', [ModelRequest(parts=[UserPromptPart('common_state_token base_a')])], scope='ada')
    await _save(indexed, 'base-b', [ModelRequest(parts=[UserPromptPart('common_state_token base_b')])], scope='ada')

    source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
    # Observe the 2,000 merged cap directly: 2,002 matching entries (2 base + 2,000 state) are capped to 2,000.
    single = await _find(source, 'common_state_token', limit=2_005)
    assert len(single) == 2_000
    assert single.searched_messages == single.total_messages == 2_002

    multi = await _find(source, 'common_state_token rare_state_eagle', limit=2_005)
    assert len(multi) == 2_000
    assert multi[0].conversation_id == 'bulk-state-39'

    # State-only entry with ONLY a rewritten StatePart (searchable_live becomes 0 after rewrite resolution).
    await _save(
        indexed,
        'only-rewritten-conv',
        [
            ModelRequest(
                parts=[StatePart(key='solo', content='vanished_solo_ibex', source=UserSource(), on_change='rewrite')]
            ),
            ModelRequest(
                parts=[StatePart(key='solo', content='replaced_solo', source=UserSource(), on_change='rewrite')]
            ),
        ],
        scope='ada',
    )
    assert await _find(source, 'vanished_solo_ibex', conversation_id='only-rewritten-conv', limit=5) == []


async def test_indexed_state_resolution_bounded_by_query_terms() -> None:
    """Non-matching `StatePart` rows are never fetched; matching queries only fetch metadata for matching keys."""
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                StatePart(
                    key=f'unrelated_{i}',
                    content=f'unrelated_state_noise_{i}',
                    source=UserSource(),
                    on_change='rewrite',
                )
            ]
        )
        for i in range(40)
    ]
    messages.append(
        ModelRequest(
            parts=[StatePart(key='target_key', content='state_needle_osprey', source=UserSource(), on_change='rewrite')]
        )
    )
    messages.extend(_turn('base_needle_falcon', 'ack'))

    conn = sqlite3.connect(':memory:', check_same_thread=False)
    sqlite_store = SqliteConversationStore(connection=conn, search_index=True)
    await _save(sqlite_store, 'big-state', messages, scope='ada')
    sqlite_source = ConversationStoreHistorySource(sqlite_store, conversation_scope='ada')

    traced_sql: list[str] = []
    conn.set_trace_callback(traced_sql.append)
    try:
        assert [m.conversation_id for m in await _find(sqlite_source, 'base_needle_falcon', limit=5)] == ['big-state']
        assert not any('/* pai:state_metadata */' in sql for sql in traced_sql)
        assert not any('/* pai:state_owners */' in sql for sql in traced_sql)

        traced_sql.clear()
        assert [m.conversation_id for m in await _find(sqlite_source, 'state_needle_osprey', limit=5)] == ['big-state']
        meta_queries = [sql for sql in traced_sql if '/* pai:state_metadata */' in sql]
        assert len(meta_queries) == 1
        assert 'target_key' in meta_queries[0]
        assert 'unrelated_0' not in meta_queries[0]
        assert len([sql for sql in traced_sql if '/* pai:state_owners */' in sql]) == 1
    finally:
        conn.set_trace_callback(None)
        conn.close()

    pool = SqlitePool()
    try:
        pg_store = PostgresConversationStore(pool, table='bounded', search_index=True)
        await _save(pg_store, 'big-state', messages, scope='ada')
        pg_source = ConversationStoreHistorySource(pg_store, conversation_scope='ada')

        pool.statements.clear()
        assert [m.conversation_id for m in await _find(pg_source, 'base_needle_falcon', limit=5)] == ['big-state']
        assert not any('/* pai:state_metadata */' in sql for sql in pool.statements)
        assert not any('/* pai:state_owners */' in sql for sql in pool.statements)

        pool.statements.clear()
        assert [m.conversation_id for m in await _find(pg_source, 'state_needle_osprey', limit=5)] == ['big-state']
        assert len([sql for sql in pool.statements if '/* pai:state_metadata */' in sql]) == 1
        assert len([sql for sql in pool.statements if '/* pai:state_owners */' in sql]) == 1
    finally:
        pool.close()


async def test_matches_carry_timestamp_and_title_and_exclude_search_echoes(store: ConversationStore) -> None:
    t0 = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)
    t1 = datetime(2026, 11, 18, 14, 32, tzinfo=UTC)
    t2 = datetime(2026, 11, 20, 16, 45, tzinfo=UTC)
    t3 = datetime(2026, 11, 21, 10, 0, tzinfo=UTC)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('opening context')], timestamp=t0),
        ModelRequest(parts=[UserPromptPart('billing QUARTZ decision')], timestamp=t1),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='search_conversation_history',
                    args={'query': 'ECHO_ONLY_NEEDLE'},
                    tool_call_id='s1',
                    tool_kind=CONVERSATION_SEARCH_KIND.id,
                )
            ],
            timestamp=t2,
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='search_conversation_history',
                    content='ECHO_ONLY_NEEDLE result',
                    tool_call_id='s1',
                    tool_kind=CONVERSATION_SEARCH_KIND.id,
                )
            ],
            timestamp=t3,
        ),
    ]
    await _save(store, 'billing', messages, scope='ada')
    await store.update('billing', title='Billing Migration', scope='ada')
    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    assert await _find(source, 'ECHO_ONLY_NEEDLE') == []
    for conv_filter in (None, 'billing'):
        # Match is at message 1 (t1) inside a 3-message window (messages 0-2), proving t1 is used rather than t0.
        matches = await _find(source, 'QUARTZ', conversation_id=conv_filter, context_lines=1)
        assert len(matches) == 1
        assert matches[0].first_index == 0
        assert len(matches[0].messages) == 3
        assert matches[0].timestamp == t1
        assert matches[0].title == 'Billing Migration'


@pytest.mark.parametrize('race', ['moved', 'deleted'])
@pytest.mark.parametrize('indexed', [False, True])
async def test_conversation_deleted_or_moved_between_entries_and_record_read_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, race: str, indexed: bool
) -> None:
    """If a conversation is deleted or moved between `load_entries` and `read_record`, no match or title leaks."""
    store = SqliteConversationStore(database=tmp_path / f'race_{race}_{indexed}.db', search_index=indexed)
    await _save(store, 'moving', _turn('top secret OPAL', 'ok'), scope='ada')
    await store.update('moving', title='Private Title', scope='ada')
    real_read_record = store.read_record
    seen = False

    async def raced_read_record(cid: str):
        nonlocal seen
        rec = await real_read_record(cid)
        if not seen:
            seen = True
            return rec
        if race == 'deleted' or rec is None:
            return None
        return dataclasses.replace(rec, scope='bob')

    monkeypatch.setattr(store, 'read_record', raced_read_record)
    source = ConversationStoreHistorySource(store, conversation_scope='ada')
    assert await _find(source, 'OPAL', conversation_id='moving') == []


async def test_search_index_version_invalidates_pre_echo_index_rows(tmp_path: Path) -> None:
    """Pre-echo index rows (old version holding echoed search tokens) trigger scan fallback and clear on reindex."""
    echo_messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('real JASPER note')]),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='search_conversation_history',
                    args={'query': 'STALE_ECHO'},
                    tool_call_id='s1',
                    tool_kind=CONVERSATION_SEARCH_KIND.id,
                )
            ]
        ),
    ]

    # SQLite backend
    db = tmp_path / 'stale_echo.db'
    sqlite_store = SqliteConversationStore(database=db, search_index=True)
    await _save(sqlite_store, 'c1', echo_messages, scope='ada')
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "UPDATE conversation_entry_search SET version = '1-7f883793978024d9', tokens = 'stale_echo', doc_len = 1 "
            "WHERE tokens = ''"
        )
        conn.commit()
    finally:
        conn.close()
    sqlite_source = ConversationStoreHistorySource(sqlite_store, conversation_scope='ada')
    with pytest.warns(UserWarning, match='incomplete or stale'):
        assert await _find(sqlite_source, 'STALE_ECHO') == []
    await sqlite_store.reindex_search()
    assert await _find(sqlite_source, 'STALE_ECHO') == []
    assert [m.conversation_id for m in await _find(sqlite_source, 'JASPER')] == ['c1']

    # PostgreSQL backend (via SqlitePool)
    pool = SqlitePool()
    try:
        pg_store = PostgresConversationStore(pool, table='stale', search_index=True)
        await _save(pg_store, 'c1', echo_messages, scope='ada')
        async with pool.acquire() as pg_conn:
            await pg_conn.execute(
                "UPDATE stale_conv_entry_search SET version = '1-7f883793978024d9', tokens = 'stale_echo', doc_len = 1 "
                "WHERE tokens = ''"
            )
        pg_source = ConversationStoreHistorySource(pg_store, conversation_scope='ada')
        with pytest.warns(UserWarning, match='incomplete or stale'):
            assert await _find(pg_source, 'STALE_ECHO') == []
        await pg_store.reindex_search()
        assert await _find(pg_source, 'STALE_ECHO') == []
        assert [m.conversation_id for m in await _find(pg_source, 'JASPER')] == ['c1']
    finally:
        pool.close()
