"""Tests for `ConversationSearch` over a `SearchableHistorySource`, and for the `RunScopedHistorySource` hook.

Not VCR tests: the behavior is how the tool calls a source and renders what it returns, which no provider affects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.conversation_search import (
    ConversationSearch,
    ConversationSearchToolset,
    HistoryMatch,
    RunScope,
    RunScopedHistorySource,
    SearchScope,
)
from pydantic_ai_harness.step_persistence import RunRecord


@dataclass
class _Call:
    query: str
    conversation_id: str | None
    run_id: str | None
    limit: int
    context_lines: int


@dataclass
class _IndexedSource:
    """A searchable source that also has the `HistorySource` methods, which the search must not call."""

    matches: list[HistoryMatch] = field(default_factory=list[HistoryMatch])
    calls: list[_Call] = field(default_factory=list[_Call])

    async def search(
        self, query: str, *, conversation_id: str | None, run_id: str | None, limit: int, context_lines: int
    ) -> Sequence[HistoryMatch]:
        self.calls.append(_Call(query, conversation_id, run_id, limit, context_lines))
        return self.matches

    async def list_runs(self) -> list[RunRecord]:
        raise AssertionError('a searchable source is not scanned')  # pragma: no cover

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        raise AssertionError('a searchable source is not scanned')  # pragma: no cover


async def _search(capability: ConversationSearch[None], args: dict[str, str]) -> str:
    """Run an agent that calls the search tool once, and return what the tool answered."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', args)])
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(FunctionModel(model), deps_type=type(None), capabilities=[capability]).run(
        'go', conversation_id='chat-1'
    )
    [answer] = [
        part.model_response_str()
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    return answer


class TestSearchableHistorySource:
    async def test_matches_from_the_source_are_rendered(self) -> None:
        source = _IndexedSource(
            [
                HistoryMatch(
                    messages=[
                        ModelRequest(parts=[UserPromptPart('where is the ZEBRA?')]),
                        ModelResponse(parts=[TextPart('x' * 600 + ' ZEBRA')]),
                    ],
                    conversation_id='chat-1',
                    run_id='run-1',
                    first_index=4,
                ),
                HistoryMatch(messages=[ModelResponse(parts=[])], conversation_id='chat-1'),
            ]
        )
        capability = ConversationSearch[None](source, scope='conversation', max_matches=3, context_lines=2)

        assert await _search(capability, {'query': 'zebra', 'run_id': 'run-1'}) == snapshot("""\
Found 2 match(es) for 'zebra':

[run: run-1 | conversation: chat-1]
[4] User: where is the ZEBRA?
[5] Assistant: ...xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx ZEBRA

---

[conversation: chat-1]
[no text content]\
""")
        assert source.calls == snapshot(
            [_Call(query='zebra', conversation_id='chat-1', run_id='run-1', limit=3, context_lines=2)]
        )

    async def test_conversation_scope_drops_other_conversations_and_extra_matches(self) -> None:
        source = _IndexedSource(
            [
                HistoryMatch(messages=[ModelRequest(parts=[UserPromptPart(text)])], conversation_id=conversation_id)
                for text, conversation_id in [('theirs', 'chat-2'), ('first', 'chat-1'), ('second', 'chat-1')]
            ]
        )
        capability = ConversationSearch[None](source, scope='conversation', max_matches=1)

        assert await _search(capability, {'query': 'q'}) == snapshot("""\
Found 1 match(es) for 'q':

[conversation: chat-1]
User: first\
""")

    @pytest.mark.parametrize(
        ('scope', 'requested', 'answer_start'),
        [('conversation', 'chat-1', 'No matches'), ('all', None, 'Found 1')],
    )
    async def test_a_match_without_a_conversation_needs_all_scope(
        self, scope: SearchScope, requested: str | None, answer_start: str
    ) -> None:
        source = _IndexedSource([HistoryMatch(messages=[], conversation_id=None)])

        answer = await _search(ConversationSearch[None](source, scope=scope), {'query': 'q'})

        assert [call.conversation_id for call in source.calls] == [requested]
        assert answer.startswith(answer_start)

    async def test_a_run_without_a_conversation_id_does_not_reach_the_source(self) -> None:
        # `Agent.run` always assigns a conversation id, so only a direct toolset call reaches this.
        source = _IndexedSource()
        toolset = ConversationSearchToolset[None](
            source, tool_id='t', max_matches=1, context_lines=0, scope='conversation'
        )
        ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

        answer = await toolset.search_conversation_history(ctx, 'q')

        assert answer.startswith('Conversation-scoped search needs a conversation id')
        assert source.calls == []

    async def test_the_tool_promises_no_ranking_method(self) -> None:
        model = TestModel(call_tools=[])
        await Agent(model, capabilities=[ConversationSearch(_IndexedSource(), scope='conversation')]).run('go')

        assert model.last_model_request_parameters is not None
        [tool] = model.last_model_request_parameters.function_tools
        assert 'BM25' not in f'{tool.description}{tool.parameters_json_schema}'
        assert (tool.name, tool.description, tool.parameters_json_schema) == snapshot(
            (
                'search_conversation_history',
                """\
Search persisted conversation history: earlier turns of this conversation (including messages that context compaction dropped from the live context) and past runs and saved conversations reachable under the configured scope.

When the conversation is compacted, older messages are replaced by a summary in the active context, but the persisted step history keeps the originals. Use this tool to find specific details the live context no longer carries.

Past runs can hold what was asked of the agent, its tool calls and their results, its final answers, and any feedback it received.

Results are ordered by relevance. A result may name the run it came from; pass `run_id` to search only one run, e.g. a run a compaction receipt references as its full transcript.

When to use:
- You need to recall exact details from earlier in the conversation
- The conversation summary or a compaction receipt lacks a detail you need
- You need specific code, file paths, or decisions from a past run

When NOT to use:
- The information is still in the current conversation context
- You need external or real-time information (use web tools instead)

This search covers only the current conversation; runs belonging to other conversations in the same store are not reachable.\
""",
                {
                    'additionalProperties': False,
                    'properties': {
                        'query': {
                            'description': 'Text to search for. At most 1,000 characters and 32 unique terms.',
                            'type': 'string',
                        },
                        'run_id': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'description': """\
Search only this run's history. Use it to resolve a run
another tool or a compaction receipt referenced.\
""",
                        },
                    },
                    'required': ['query'],
                    'type': 'object',
                },
            )
        )

    async def test_all_scope_keeps_labeled_matches(self) -> None:
        source = _IndexedSource(
            [
                HistoryMatch(
                    messages=[ModelRequest(parts=[UserPromptPart('theirs')])], conversation_id='chat-2', run_id='run-2'
                )
            ]
        )

        assert await _search(ConversationSearch[None](source, scope='all'), {'query': 'q'}) == snapshot("""\
Found 1 match(es) for 'q':

[run: run-2 | conversation: chat-2]
User: theirs\
""")

    async def test_a_run_id_drops_matches_from_other_runs(self) -> None:
        source = _IndexedSource(
            [
                HistoryMatch(
                    messages=[ModelRequest(parts=[UserPromptPart(text)])], conversation_id='chat-1', run_id=run_id
                )
                for text, run_id in [('other', 'run-2'), ('asked', 'run-1'), ('unlabeled', None)]
            ]
        )
        capability = ConversationSearch[None](source, scope='conversation')

        assert await _search(capability, {'query': 'q', 'run_id': 'run-1'}) == snapshot("""\
Found 2 match(es) for 'q':

[run: run-1 | conversation: chat-1]
User: asked

---

[conversation: chat-1]
User: unlabeled\
""")

    async def test_a_failing_search_fails_the_run(self) -> None:
        class FailingSource:
            async def search(
                self, query: str, *, conversation_id: str | None, run_id: str | None, limit: int, context_lines: int
            ) -> Sequence[HistoryMatch]:
                raise RuntimeError('index unavailable')

        with pytest.raises(RuntimeError, match='index unavailable'):
            await _search(ConversationSearch[None](FailingSource(), scope='all'), {'query': 'q'})

    async def test_query_bounds_apply_before_the_source_is_called(self) -> None:
        source = _IndexedSource()

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'x' * 1_001})])
            return ModelResponse(parts=[TextPart('done')])

        await Agent(FunctionModel(model), capabilities=[ConversationSearch(source, scope='all')]).run('go')

        assert source.calls == []

    @pytest.mark.parametrize(
        ('capability', 'options'),
        [
            (
                ConversationSearch[None](_IndexedSource(), scope='all', max_scanned_messages=10),
                '`max_scanned_messages`',
            ),
            (ConversationSearch[None](_IndexedSource(), scope='all', bm25_k1=1.2, bm25_b=0.5), '`bm25_k1`, `bm25_b`'),
        ],
    )
    def test_scan_options_are_rejected(self, capability: ConversationSearch[None], options: str) -> None:
        with pytest.raises(UserError) as exc_info:
            Agent(TestModel(), deps_type=type(None), capabilities=[capability])

        assert str(exc_info.value) == (
            f'{options} cannot be set with a `SearchableHistorySource`, which ranks its own matches.'
        )


class TenantSource:
    """A custom `RunScopedHistorySource` whose `for_run` awaits a lookup, as a per-tenant scope would."""

    def __init__(self, tenant: str | None = None) -> None:
        self.tenant = tenant
        self.searched: list[str | None] = []

    async def for_run(self, ctx: RunContext[None]) -> RunScope:
        await anyio.sleep(0)
        return RunScope(TenantSource(f'tenant-of-{ctx.conversation_id}'), notice='Searching your workspace only.')

    async def search(
        self, query: str, *, conversation_id: str | None, run_id: str | None, limit: int, context_lines: int
    ) -> list[HistoryMatch]:
        return [
            HistoryMatch(
                messages=[ModelRequest(parts=[UserPromptPart(content=f'{query} in {self.tenant}')])],
                conversation_id=None,
            )
        ]


class SyncScopedSource(TenantSource):
    def for_run(self, ctx: RunContext[None]) -> RunScope:  # type: ignore[override]
        return RunScope(self)  # pragma: no cover


def _ctx() -> RunContext[None]:
    return RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), conversation_id='c1')


@dataclass
class _PlainSource:
    """A `HistorySource` that records whether the search scanned it."""

    listed: bool = False

    async def list_runs(self) -> list[RunRecord]:
        self.listed = True  # pragma: no cover
        return []  # pragma: no cover

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        raise AssertionError('no run is listed')  # pragma: no cover


@dataclass
class _ScopedTo:
    """A searchable, run-scoped source that scopes every run to `inner`."""

    inner: _IndexedSource | _PlainSource

    async def for_run(self, ctx: RunContext[None]) -> RunScope:
        return RunScope(self.inner)

    async def search(
        self, query: str, *, conversation_id: str | None, run_id: str | None, limit: int, context_lines: int
    ) -> list[HistoryMatch]:
        raise AssertionError('the outer source is not searched')  # pragma: no cover


@dataclass
class _PlainScopedTo:
    """A plain, run-scoped `HistorySource` that scopes every run to `inner`."""

    inner: _IndexedSource

    async def for_run(self, ctx: RunContext[None]) -> RunScope:
        return RunScope(self.inner)

    async def list_runs(self) -> list[RunRecord]:
        raise AssertionError('the outer source is not scanned')  # pragma: no cover

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        raise AssertionError('the outer source is not scanned')  # pragma: no cover


class TestRunScopedHistorySource:
    async def test_an_async_for_run_scopes_each_search(self) -> None:
        source = TenantSource()
        assert isinstance(source, RunScopedHistorySource)
        toolset = ConversationSearchToolset(
            source, tool_id='conversation-search', max_matches=5, context_lines=1, scope='all'
        )
        rendered = await toolset.search_conversation_history(
            RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), conversation_id='c1'), 'courier'
        )
        first, rest = rendered.split('\n\n', 1)
        assert first == 'Searching your workspace only.'
        assert 'courier in tenant-of-c1' in rest

    async def test_a_scope_of_a_different_class_with_the_same_capability_is_searched(self) -> None:
        inner = _IndexedSource(
            [HistoryMatch(messages=[ModelRequest(parts=[UserPromptPart('found it')])], conversation_id=None)]
        )
        rendered = await ConversationSearchToolset[None](
            _ScopedTo(inner), tool_id='conversation-search', max_matches=5, context_lines=1, scope='all'
        ).search_conversation_history(_ctx(), 'found')
        assert 'found it' in rendered
        assert [call.query for call in inner.calls] == ['found']

    async def test_a_searchable_source_scoping_to_a_plain_source_is_refused(self) -> None:
        inner = _PlainSource()
        toolset = ConversationSearchToolset[None](
            _ScopedTo(inner), tool_id='conversation-search', max_matches=5, context_lines=1, scope='all'
        )
        with pytest.raises(UserError) as exc_info:
            await toolset.search_conversation_history(_ctx(), 'found')
        assert str(exc_info.value) == snapshot(
            '_ScopedTo.for_run returned a `RunScope` whose source, a _PlainSource, must support `SearchableHistorySource` like _ScopedTo.'
        )
        assert not inner.listed

    async def test_a_plain_source_scoping_to_a_searchable_source_is_refused(self) -> None:
        inner = _IndexedSource()
        toolset = ConversationSearchToolset[None](
            _PlainScopedTo(inner), tool_id='conversation-search', max_matches=5, context_lines=1, scope='all'
        )
        with pytest.raises(UserError) as exc_info:
            await toolset.search_conversation_history(_ctx(), 'found')
        assert str(exc_info.value) == snapshot(
            '_PlainScopedTo.for_run returned a `RunScope` whose source, a _IndexedSource, must be a plain `HistorySource` like _PlainScopedTo.'
        )
        assert not inner.calls

    def test_a_sync_for_run_is_refused(self) -> None:
        with pytest.raises(UserError, match=r'SyncScopedSource\.for_run must be an `async def`'):
            ConversationSearchToolset(
                SyncScopedSource(), tool_id='conversation-search', max_matches=5, context_lines=1, scope='all'
            )
