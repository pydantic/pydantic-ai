"""Tests for `ConversationStoreHistorySource`.

Not VCR tests: the behavior is what the source reads from a store and how it ranks it, which no provider affects.
"""

from __future__ import annotations

import asyncio
import dataclasses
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
    ConversationSearch,
    ConversationStoreHistorySource,
    HistoryMatches,
    RunScopedHistorySource,
)
from pydantic_ai_harness.conversation_store import SqliteConversationStore


def _turn(prompt: str, reply: str, *, run_id: str | None = None) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(prompt)], run_id=run_id),
        ModelResponse(parts=[TextPart(reply)], run_id=run_id),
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


@pytest.fixture(params=['memory', 'sqlite'])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> ConversationStore:
    if request.param == 'memory':
        return InMemoryConversationStore()
    return SqliteConversationStore(database=tmp_path / 'chats.db')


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


async def test_the_tool_says_when_older_messages_were_not_searched() -> None:
    store = InMemoryConversationStore()
    await _save(store, 'chat', [*_turn('the zebra', 'ok'), *_turn('the giraffe', 'ok')])
    source = ConversationStoreHistorySource(store, conversation_scope=None, max_scanned_messages=2)

    assert await _tool_answer(source, 'zebra') == snapshot(
        "No matches for 'zebra' in the newest 2 of 4 persisted messages; older messages were not searched."
    )
    assert await _tool_answer(source, 'giraffe') == snapshot("""\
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


async def test_early_stop_skips_older_conversations_and_seen_forks() -> None:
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
    assert _tool_return(result.all_messages()) == snapshot(
        "No matches for 'zebra' in the newest 2 persisted messages the search reached; older messages were not searched."
    )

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
