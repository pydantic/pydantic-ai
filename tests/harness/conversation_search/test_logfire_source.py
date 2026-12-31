"""Tests for `LogfireHistorySource`, with a fake query client: no Logfire calls.

The fake records each SQL query and returns canned rows, so the tests check both the scope every query carries and
how the returned run spans are turned into ranked matches.

Not VCR tests: the behavior is the SQL the source builds and how canned rows are rebuilt and ranked, with no model
request for a cassette to record.
"""

from __future__ import annotations

import json
import re
import sys
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import logfire
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import NoOpTracer

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    StatePart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    UserSource,
)
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction._summary import SUMMARY_PREFIX
from pydantic_ai_harness.conversation_search import (
    ConversationSearchToolset,
    LogfireHistorySource,
)

from ...conftest import IsDatetime, IsNow

RUN = '0193c4f2-7a1b-7c3d-8e4f-0a1b2c3d4e5f'
OTHER_RUN = '0193c4f2-7a1b-7c3d-8e4f-0a1b2c3d4ea9'


class FakeClient:
    def __init__(self, rows: list[dict[str, object]] | None = None) -> None:
        self.rows: list[dict[str, object]] = rows or []
        self.calls: list[tuple[str, int | None]] = []
        self.environments: list[str | list[str] | None] = []
        self.windows: list[tuple[datetime, datetime | None]] = []

    async def query_json_rows(
        self,
        sql: str,
        *,
        min_timestamp: datetime,
        max_timestamp: datetime | None = None,
        limit: int | None = None,
        environment: str | list[str] | None = None,
    ) -> Mapping[str, object]:
        assert min_timestamp.tzinfo is not None
        self.calls.append((sql, limit))
        self.windows.append((min_timestamp, max_timestamp))
        self.environments.append(environment)
        return {'columns': [], 'rows': self.rows}


_TERM = re.compile(r"strpos\(lower\(attributes->>'pydantic_ai.all_messages'\), '([^']*)'\) > 0")


def _selecting_terms(sql: str) -> list[str]:
    return list(dict.fromkeys(_TERM.findall(sql)))


@dataclass
class Conversation:
    conversation_id: str
    run_id: str
    ts: int
    text: str


class LogfireLikeClient(FakeClient):
    """Applies a search's selection the way Logfire would: the query's words, best run per conversation, the limit."""

    def __init__(self, conversations: list[Conversation]) -> None:
        super().__init__()
        self.conversations = conversations

    async def query_json_rows(
        self,
        sql: str,
        *,
        min_timestamp: datetime,
        max_timestamp: datetime | None = None,
        limit: int | None = None,
        environment: str | list[str] | None = None,
    ) -> Mapping[str, object]:
        await super().query_json_rows(sql, min_timestamp=min_timestamp, limit=limit)
        terms = _selecting_terms(sql)
        scored = [(sum(term in c.text.lower() for term in terms), c) for c in self.conversations]
        ranked = sorted((item for item in scored if item[0]), key=lambda item: (item[0], item[1].ts), reverse=True)
        rows: list[dict[str, object]] = [
            {'run_id': c.run_id, 'conversation_id': c.conversation_id, 'messages': [_user(c.text)]}
            for _, c in ranked[:limit]
        ]
        return {'rows': rows}


class _Remembered(StatePart, namespace='test_logfire_source', name='remembered', description='What was remembered.'):
    """A `StatePart` kind of its own, which a trace records under its own `capability_kind`."""


def _secret(content: str) -> StatePart:
    return StatePart(key='secret', content=content, on_change='rewrite', source=UserSource())


def _user(text: str) -> dict[str, object]:
    return {'role': 'user', 'parts': [{'type': 'text', 'content': text}]}


def _assistant(text: str) -> dict[str, object]:
    return {'role': 'assistant', 'parts': [{'type': 'text', 'content': text}]}


def _run(
    run_id: str, conversation_id: str | None, messages: Sequence[Mapping[str, object]], *, as_text: bool = False
) -> dict[str, object]:
    return {
        'run_id': run_id,
        'conversation_id': conversation_id,
        'messages': json.dumps(messages) if as_text else messages,
    }


def _ctx(
    conversation_id: str | None, *, agent: Agent[None, str] | None = None, traced: bool = True, content: bool = True
) -> RunContext[None]:
    return RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
        conversation_id=conversation_id,
        agent=agent,
        tracer=TracerProvider().get_tracer('test') if traced else NoOpTracer(),
        trace_include_content=content,
    )


def _toolset(source: LogfireHistorySource) -> ConversationSearchToolset[None]:
    return ConversationSearchToolset(source, tool_id='conversation-search', max_matches=5, context_lines=1, scope='all')


async def _history(messages: object) -> list[ModelMessage]:
    """Rebuild stored trace messages through the public `run_history`, with the run owning every message."""
    client = FakeClient([{'messages': messages, 'new_index': 0}])
    return await LogfireHistorySource(client, service_name='svc').run_history(run_id=RUN)


class TestTraceMessages:
    async def test_rebuilds_every_part_kind(self) -> None:
        raw: list[object] = [
            {'role': 'system', 'parts': [{'type': 'text', 'content': 'be brief'}]},
            {'role': 'user', 'parts': [{'type': 'text', 'content': 'ship it'}, {'type': 'image-url'}]},
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'thinking', 'content': 'hmm'},
                    {'type': 'text', 'content': {'not': 'a string'}},
                    {'type': 'tool_call', 'id': 'c1', 'name': 'ship', 'arguments': {'weight': 31}},
                    {'type': 'blob'},
                ],
            },
            {'role': 'user', 'parts': [{'type': 'tool_call_response', 'id': 'c1', 'name': 'ship', 'result': 'ok'}]},
            {'role': 'assistant', 'parts': []},
            {'role': 'user', 'parts': []},
            'not a message',
        ]
        messages = await _history(raw)
        assert messages == [
            # A system prompt is left out: see `test_leaves_out_system_prompts_but_compaction_summaries`.
            ModelRequest(parts=[]),
            ModelRequest(
                parts=[
                    UserPromptPart(content='ship it', timestamp=IsDatetime()),
                    UserPromptPart(content='[image-url]', timestamp=IsDatetime()),
                ]
            ),
            ModelResponse(
                parts=[
                    ThinkingPart(content='hmm'),
                    TextPart(content='{"not": "a string"}'),
                    ToolCallPart(tool_name='ship', args={'weight': 31}, tool_call_id='c1'),
                    TextPart(content='[blob]'),
                ],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[ToolReturnPart(tool_name='ship', content='ok', tool_call_id='c1', timestamp=IsDatetime())]
            ),
            ModelResponse(parts=[], timestamp=IsDatetime()),
            ModelRequest(parts=[]),
            ModelRequest(parts=[]),
        ]

    async def test_rebuilds_native_tool_calls_and_results(self) -> None:
        raw: list[object] = [
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'tool_call',
                        'id': 'w1',
                        'name': 'web_search',
                        'arguments': {'q': 'rates'},
                        'builtin': True,
                    },
                    {
                        'type': 'tool_call_response',
                        'id': 'w1',
                        'name': 'web_search',
                        'result': 'rates rose',
                        'builtin': True,
                    },
                ],
            }
        ]
        assert await _history(raw) == [
            ModelResponse(
                parts=[
                    NativeToolCallPart(tool_name='web_search', args={'q': 'rates'}, tool_call_id='w1'),
                    NativeToolReturnPart(
                        tool_name='web_search', content='rates rose', tool_call_id='w1', timestamp=IsDatetime()
                    ),
                ],
                timestamp=IsDatetime(),
            )
        ]

    async def test_tool_call_arguments_as_text_or_missing(self) -> None:
        raw: list[object] = [
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'tool_call', 'id': 'c1', 'name': 'a', 'arguments': '{"x": 1}'},
                    {'type': 'tool_call', 'id': 'c2', 'name': 'b', 'arguments': 3},
                ],
            }
        ]
        (response,) = await _history(raw)
        assert [(p.args, p.tool_call_id) for p in response.parts if isinstance(p, ToolCallPart)] == [
            ('{"x": 1}', 'c1'),
            (None, 'c2'),
        ]

    async def test_content_left_out_of_the_trace_reads_as_not_recorded(self) -> None:
        # What `include_content=False` records: the part structure, without `content`, `arguments` or `result`.
        raw: list[object] = [
            {'role': 'system', 'parts': [{'type': 'text'}]},
            {'role': 'user', 'parts': [{'type': 'text'}]},
            {
                'role': 'assistant',
                'parts': [{'type': 'thinking'}, {'type': 'text'}, {'type': 'tool_call', 'id': 'c1', 'name': 'lookup'}],
            },
            {'role': 'user', 'parts': [{'type': 'tool_call_response', 'id': 'c1', 'name': 'lookup'}]},
            {'role': 'assistant', 'parts': [{'type': 'tool_call_response', 'id': 'w1', 'name': 'web_search'}]},
        ]
        not_recorded = '[content not recorded]'
        assert await _history(raw) == [
            ModelRequest(parts=[]),
            ModelRequest(parts=[UserPromptPart(content=not_recorded, timestamp=IsDatetime())]),
            ModelResponse(
                parts=[
                    ThinkingPart(content=not_recorded),
                    TextPart(content=not_recorded),
                    ToolCallPart(tool_name='lookup', args={'arguments': not_recorded}, tool_call_id='c1'),
                ],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='lookup', content=not_recorded, tool_call_id='c1', timestamp=IsDatetime())
                ]
            ),
            ModelResponse(
                parts=[
                    NativeToolReturnPart(
                        tool_name='web_search', content=not_recorded, tool_call_id='w1', timestamp=IsDatetime()
                    )
                ],
                timestamp=IsDatetime(),
            ),
        ]

    async def test_a_recorded_run_reads_a_none_result_and_no_arguments_as_recorded(self) -> None:
        # With content included, instrumentation still leaves out `arguments` and `result` when they were `None`.
        raw: list[object] = [
            {'role': 'user', 'parts': [{'type': 'text', 'content': 'look it up'}]},
            {'role': 'assistant', 'parts': [{'type': 'tool_call', 'id': 'c1', 'name': 'lookup'}]},
            {'role': 'user', 'parts': [{'type': 'tool_call_response', 'id': 'c1', 'name': 'lookup'}]},
        ]
        _, response, returned = await _history(raw)
        assert response.parts == [ToolCallPart(tool_name='lookup', args=None, tool_call_id='c1')]
        assert returned.parts == [
            ToolReturnPart(tool_name='lookup', content=None, tool_call_id='c1', timestamp=IsDatetime())
        ]

    async def test_a_run_that_left_content_out_is_judged_on_all_its_messages(self) -> None:
        # The run's own messages hold no text, but an inherited one shows `include_content=False`.
        raw: list[object] = [
            {'role': 'user', 'parts': [{'type': 'text'}]},
            {'role': 'assistant', 'parts': [{'type': 'tool_call', 'id': 'c1', 'name': 'lookup'}]},
        ]
        client = FakeClient([{'messages': raw, 'new_index': 1}])
        (response,) = await LogfireHistorySource(client, service_name='svc').run_history(run_id=RUN)
        assert response.parts == [
            ToolCallPart(tool_name='lookup', args={'arguments': '[content not recorded]'}, tool_call_id='c1')
        ]

    async def test_leaves_out_records_of_state_changes(self) -> None:
        change = {'type': 'text', 'content': 'Tool availability changed: +lookup', 'kind': 'tool-availability-delta'}
        raw: list[object] = [{'role': 'user', 'parts': [change, {'type': 'text', 'content': 'ship it'}]}]
        assert await _history(raw) == [ModelRequest(parts=[UserPromptPart(content='ship it', timestamp=IsDatetime())])]

    async def test_leaves_out_statements_of_state(self) -> None:
        """No `StatePart` statement is recalled, of any kind: the trace records neither its key nor its `on_change`.

        So a value a later `on_change='rewrite'` statement replaced can't be found, as over the other sources
        (#19867), and no statement comes back as the user's words.
        """
        recorded = InstrumentationSettings().messages_to_otel_messages(
            [
                ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]),
                ModelResponse(parts=[TextPart('noted')]),
                ModelRequest(
                    parts=[
                        UserPromptPart('go'),
                        _secret('NEWSECRET token'),
                        _Remembered(key='prefs', content='TEAPREF token', source=UserSource()),
                    ]
                ),
            ]
        )
        history = await _history(recorded)
        assert [[getattr(part, 'content') for part in message.parts] for message in history] == [
            ['start'],
            ['noted'],
            ['go'],
        ]
        source = LogfireHistorySource(FakeClient([_run(RUN, 'c1', recorded)]), service_name='svc')
        for word in ('oldsecret', 'newsecret', 'teapref'):
            assert await source.search(word, conversation_id=None, run_id=None, limit=3, context_lines=1) == []

    async def test_leaves_out_system_prompts_but_compaction_summaries(self) -> None:
        """The trace doesn't record a system prompt's scope, so none is recalled, but a compaction summary saved as one.

        A request-scoped prompt (`scope='request'`) applied to its own request only, and the other sources leave it
        out (#19789). It's recorded exactly like the conversation's own, so both are left out.
        """
        summary = f'{SUMMARY_PREFIX}we agreed on freight'
        recorded = InstrumentationSettings().messages_to_otel_messages(
            [
                ModelRequest(
                    parts=[
                        SystemPromptPart('ALWAYSON rules'),
                        SystemPromptPart('ONCEONLY rules', scope='request'),
                        UserPromptPart('start'),
                    ]
                ),
                ModelRequest(parts=[SystemPromptPart(summary)]),
            ]
        )
        # The trace records a request's system prompts as a message of their own, which stays, empty.
        assert await _history(recorded) == [
            ModelRequest(parts=[]),
            ModelRequest(parts=[UserPromptPart(content='start', timestamp=IsDatetime())]),
            ModelRequest(parts=[SystemPromptPart(content=summary, timestamp=IsDatetime())]),
        ]
        source = LogfireHistorySource(FakeClient([_run(RUN, 'c1', recorded)]), service_name='svc')
        for word in ('alwayson', 'onceonly'):
            assert await source.search(word, conversation_id=None, run_id=None, limit=3, context_lines=1) == []

    async def test_ignores_what_is_not_a_message_list(self) -> None:
        assert await _history('not json') == []
        assert await _history(None) == []


class TestLogfireHistorySource:
    def test_needs_a_service_and_positive_max_runs(self) -> None:
        with pytest.raises(UserError, match='service_name'):
            LogfireHistorySource(FakeClient(), service_name='')
        with pytest.raises(UserError, match='max_runs'):
            LogfireHistorySource(FakeClient(), service_name='svc', max_runs=0)

    async def test_every_query_carries_the_scope(self) -> None:
        client = FakeClient()
        source = LogfireHistorySource(
            client, service_name="o'svc", agents=['support'], conversation_ids=['c2', 'c1', 'c1'], max_runs=7
        )
        await source.search('Courier weight', conversation_id='c1', run_id=OTHER_RUN, limit=3, context_lines=1)
        await source.list_runs()
        await source.run_history(run_id=OTHER_RUN)
        for sql, _ in client.calls:
            assert "service_name = 'o''svc'" in sql
            assert "attributes->>'gen_ai.agent.name' IN ('support')" in sql
            assert "attributes->>'gen_ai.conversation.id' IN ('c1', 'c2')" in sql
            # Runs are named by the agent's run id, which compaction receipts and other sources use, not the span id.
            assert "attributes->>'gen_ai.agent.call.id' <> ''" in sql
            assert 'span_id =' not in sql
        list_sql, history_sql = client.calls[1][0], client.calls[2][0]
        assert list_sql.startswith("SELECT attributes->>'gen_ai.agent.call.id' AS run_id,")
        assert f"(attributes->>'gen_ai.agent.call.id' = '{OTHER_RUN}')" in history_sql
        search_sql, search_limit = client.calls[0]
        assert search_sql.startswith(
            'SELECT run_id, conversation_id, messages, start_timestamp, new_index FROM ('
            "SELECT attributes->>'gen_ai.agent"
        )
        assert search_limit == 7
        assert "attributes->>'gen_ai.conversation.id' = 'c1'" in search_sql
        assert "(attributes->>'gen_ai.agent.call.id' = '0193c4f2-7a1b-7c3d-8e4f-0a1b2c3d4ea9')" in search_sql
        assert "strpos(lower(attributes->>'pydantic_ai.all_messages'), 'courier') > 0" in search_sql
        assert "strpos(lower(attributes->>'pydantic_ai.all_messages'), 'weight') > 0" in search_sql
        assert 'WHERE best = 1 ORDER BY hits DESC, start_timestamp DESC' in search_sql

    @pytest.mark.parametrize(
        'hostile',
        [
            "'",
            "''",
            "\\'",
            "' OR 1=1 --",
            "x') OR (service_name = 'other-svc",
            "'; SELECT * FROM records; --",
            "/* ' */ OR TRUE",
            '\u2019 OR \uff07 OR \u02bc',
            "\x00'\n",
        ],
    )
    async def test_hostile_input_never_changes_the_query(self, hostile: str) -> None:
        """Model and caller input only fills string literals: the query around them, with its scope, stays the same."""
        client = FakeClient()
        source = LogfireHistorySource(client, service_name='svc')
        words = f'courier {hostile}'
        await source.search(words, conversation_id=hostile, run_id=OTHER_RUN, limit=3, context_lines=0)
        # A run id that isn't a canonical UUID is rejected, so it makes no query.
        await source.search(words, conversation_id=None, run_id=hostile, limit=3, context_lines=0)
        await source.run_history(run_id=hostile)
        if '\\' in hostile or any(ch < ' ' for ch in hostile):
            # A backslash or control character can't be quoted safely in every SQL dialect, so it makes no query.
            assert client.calls == []
            return
        ((sql, _),) = client.calls

        terms = _selecting_terms(sql)
        assert terms[0] == 'courier'
        assert all(re.fullmatch(r'\w+', term) for term in terms)
        assert f"(attributes->>'gen_ai.conversation.id' = '{hostile.replace(chr(39), chr(39) * 2)}')" in sql

        # The same number of plain words and a plain id give the same query once the literals are blanked out.
        plain = FakeClient()
        await LogfireHistorySource(plain, service_name='svc').search(
            ' '.join(f'word{i}' for i in range(len(terms))),
            conversation_id='c1',
            run_id=OTHER_RUN,
            limit=3,
            context_lines=0,
        )
        literal = re.compile(r"'(?:[^']|'')*'")
        assert literal.sub('?', sql) == literal.sub('?', plain.calls[0][0])
        assert re.search(r"WHERE \(span_name LIKE 'invoke_agent%' AND service_name = 'svc' AND [^()]*\) AND \(", sql)

    async def test_short_words_do_not_select_runs(self) -> None:
        client = FakeClient()
        source = LogfireHistorySource(client, service_name='svc')
        await source.search('what did we do on retry', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert _selecting_terms(client.calls[0][0]) == ['what', 'did', 'retry']

    async def test_the_trace_formats_own_words_do_not_select_runs(self) -> None:
        client = FakeClient()
        source = LogfireHistorySource(client, service_name='svc')
        await source.search(
            'what did the user name the courier', conversation_id=None, run_id=None, limit=3, context_lines=0
        )
        await source.search('user text', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert _selecting_terms(client.calls[0][0]) == ['what', 'did', 'the', 'courier']
        assert _selecting_terms(client.calls[1][0]) == ['user', 'text']

    async def test_short_words_select_only_when_no_longer_word_remains(self) -> None:
        client = FakeClient()
        source = LogfireHistorySource(client, service_name='svc')
        await source.search('we do', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert _selecting_terms(client.calls[0][0]) == ['we', 'do']

    async def test_rare_words_beat_recent_common_ones(self) -> None:
        """An older conversation holding the rare words is read even when newer ones fill `max_runs` on a common word."""
        conversations = [Conversation(f'c{i}', f's{i}', 100 + i, f'about the plan {i}') for i in range(25)]
        conversations.append(Conversation('old', 'old', 1, 'about the retry policy: back off'))
        client = LogfireLikeClient(conversations)
        source = LogfireHistorySource(client, service_name='svc', max_runs=20)
        matches = await source.search(
            'what did we decide about the retry policy', conversation_id=None, run_id=None, limit=1, context_lines=0
        )
        assert [m.conversation_id for m in matches] == ['old']

    async def test_an_empty_allowlist_searches_nothing(self) -> None:
        client = FakeClient()
        await LogfireHistorySource(client, service_name='svc', conversation_ids=[]).list_runs()
        assert 'AND FALSE' in client.calls[0][0]

    async def test_a_query_without_terms_makes_no_call(self) -> None:
        client = FakeClient()
        source = LogfireHistorySource(client, service_name='svc')
        assert await source.search('  !! ', conversation_id=None, run_id=None, limit=3, context_lines=1) == []
        assert client.calls == []

    async def test_ranks_messages_and_never_repeats_one(self) -> None:
        client = FakeClient(
            [
                _run(
                    'run-2',
                    'c1',
                    [
                        _user('hello'),
                        _assistant('orders over 30 kg use freight'),
                        _user('freight freight'),
                        _assistant('ok'),
                    ],
                    as_text=True,
                ),
                _run('run-3', None, [_user('unrelated'), _assistant('freight once')]),
            ]
        )
        source = LogfireHistorySource(client, service_name='svc')
        matches = await source.search('freight', conversation_id=None, run_id=None, limit=5, context_lines=1)
        assert [(m.run_id, m.conversation_id, m.first_index, len(m.messages)) for m in matches] == [
            ('run-2', 'c1', 1, 3),
            ('run-3', None, 0, 2),
        ]

    async def test_runs_without_a_conversation_id_are_each_their_own_conversation(self) -> None:
        # Instrumentation records a missing conversation id as '', so the query reads '' as none: each such run is
        # its own partition (by span id), not one partition that keeps a single run.
        client = FakeClient([_run(RUN, '', [_user('alpha one')]), _run(OTHER_RUN, '', [_user('alpha two')])])
        source = LogfireHistorySource(client, service_name='svc')
        matches = await source.search('alpha', conversation_id=None, run_id=None, limit=5, context_lines=0)
        assert sorted((m.run_id, m.conversation_id) for m in matches) == [(RUN, None), (OTHER_RUN, None)]
        sql = client.calls[0][0]
        assert "PARTITION BY coalesce(nullif(attributes->>'gen_ai.conversation.id', ''), span_id)" in sql
        assert "nullif(attributes->>'gen_ai.conversation.id', '') AS conversation_id" in sql
        client.rows = [{'run_id': RUN, 'conversation_id': '', 'start_timestamp': '2026-12-11T10:00:00Z'}]
        (run,) = await source.list_runs()
        assert run.conversation_id is None
        assert "nullif(attributes->>'gen_ai.conversation.id', '') AS conversation_id" in client.calls[1][0]

    async def test_stops_at_the_limit(self) -> None:
        client = FakeClient([_run('run-1', 'c1', [_user('alpha'), _user('x'), _user('y'), _user('alpha alpha')])])
        source = LogfireHistorySource(client, service_name='svc')
        matches = await source.search('alpha', conversation_id=None, run_id=None, limit=1, context_lines=0)
        assert len(matches) == 1

    async def test_no_runs_no_matches(self) -> None:
        source = LogfireHistorySource(
            FakeClient(
                [_run('run-1', 'c1', []), {'run_id': 'run-2', 'conversation_id': 'c2', 'messages': '{not json'}]
            ),
            service_name='svc',
        )
        assert await source.search('alpha', conversation_id=None, run_id=None, limit=3, context_lines=0) == []

    async def test_every_query_reaches_back_as_far_as_lookback(self) -> None:
        """The window bounds which past runs a search can reach: 30 days by default, or `lookback`."""
        client = FakeClient()
        await LogfireHistorySource(client, service_name='svc').list_runs()
        source = LogfireHistorySource(client, service_name='svc', lookback=timedelta(days=1))
        await source.search('weight', conversation_id=None, run_id=None, limit=3, context_lines=0)
        await source.list_runs()
        await source.run_history(run_id=OTHER_RUN)
        (default, default_end), *one_day = client.windows
        assert (default + timedelta(days=30), default_end) == (IsNow(tz=UTC), None)
        assert [(start + timedelta(days=1), end) for start, end in one_day] == [(IsNow(tz=UTC), None)] * 3

    async def test_list_runs(self) -> None:
        client = FakeClient(
            [{'run_id': 's1', 'conversation_id': 'c1', 'agent_name': 'a', 'start_timestamp': '2026-12-11T10:00:00Z'}]
        )
        runs = await LogfireHistorySource(client, service_name='svc').list_runs()
        assert [(r.run_id, r.conversation_id, r.agent_name, r.started_at) for r in runs] == [
            ('s1', 'c1', 'a', datetime(2026, 12, 11, 10, tzinfo=UTC))
        ]

    async def test_list_runs_keeps_the_newest_when_capped(self) -> None:
        newest_first: list[dict[str, object]] = [
            {'run_id': f's{i}', 'start_timestamp': f'2026-12-11T1{i}:00:00Z'} for i in (2, 1)
        ]
        client = FakeClient(newest_first)
        runs = await LogfireHistorySource(client, service_name='svc').list_runs()
        ((sql, limit),) = client.calls
        assert sql.endswith('ORDER BY start_timestamp DESC')
        assert limit == 10_000
        assert [r.run_id for r in runs] == ['s1', 's2']

    async def test_run_history_returns_the_runs_own_messages(self) -> None:
        client = FakeClient([{'messages': [_user('old'), _user('new')], 'new_index': '1'}])
        history = await LogfireHistorySource(client, service_name='svc').run_history(run_id=RUN)
        assert history == [ModelRequest(parts=[UserPromptPart(content='new', timestamp=IsDatetime())])]
        assert await LogfireHistorySource(FakeClient(), service_name='svc').run_history(run_id=OTHER_RUN) == []

    @pytest.mark.parametrize(
        'run_id',
        [
            "x' OR 1=1 --",
            '00000000000000a1',
            RUN + '\\',
            RUN.upper(),
            RUN.replace('-', ''),
            '{' + RUN + '}',
            'urn:uuid:' + RUN,
            'run-1',
        ],
    )
    async def test_a_run_id_that_is_not_a_canonical_uuid_matches_nothing_without_a_query(self, run_id: str) -> None:
        client = FakeClient([_run(RUN, 'c1', [_user('alpha')])])
        source = LogfireHistorySource(client, service_name='svc')
        assert await source.search('alpha', conversation_id=None, run_id=run_id, limit=3, context_lines=0) == []
        assert await source.run_history(run_id=run_id) == []
        assert client.calls == []

    async def test_through_conversation_search(self) -> None:
        client = FakeClient([_run('run-2', 'c1', [_user('which courier for 31 kg?'), _assistant('use freight')])])
        toolset = ConversationSearchToolset(
            LogfireHistorySource(client, service_name='svc'),
            tool_id='conversation-search',
            max_matches=5,
            context_lines=1,
            scope='conversation',
        )
        rendered = await toolset.search_conversation_history(_ctx('c1'), 'courier')
        assert rendered.startswith('Found')
        assert 'which courier for 31 kg?' in rendered
        assert "attributes->>'gen_ai.conversation.id' = 'c1'" in client.calls[0][0]
        # An agent without a name is recorded, and searched, as 'agent'.
        assert "attributes->>'gen_ai.agent.name' IN ('agent')" in client.calls[0][0]

    async def test_searches_the_running_agents_own_runs_by_default(self) -> None:
        client = FakeClient()
        toolset = _toolset(LogfireHistorySource(client, service_name='svc'))
        await toolset.search_conversation_history(_ctx(None, agent=Agent(TestModel(), name='triage')), 'courier')
        assert "attributes->>'gen_ai.agent.name' IN ('triage')" in client.calls[0][0]
        await LogfireHistorySource(client, service_name='svc').list_runs()
        assert 'AND FALSE' in client.calls[1][0]

    @pytest.mark.parametrize('conversation_id', ['', "x\\' OR 1=1) --\n", 'c1\\', 'c1\n', 'c1\x00'])
    async def test_invalid_conversation_id_matches_nothing_without_a_query(self, conversation_id: str) -> None:
        client = FakeClient([_run(RUN, 'c1', [_user('alpha')])])
        source = LogfireHistorySource(client, service_name='svc', agents='all')
        assert (
            await source.search('alpha', conversation_id=conversation_id, run_id=None, limit=3, context_lines=0) == []
        )
        assert client.calls == []

    def test_configured_values_it_cannot_quote_are_refused(self) -> None:
        with pytest.raises(UserError, match='backslash or control character'):
            LogfireHistorySource(FakeClient(), service_name='svc', conversation_ids=['c\\1'])

    @pytest.mark.parametrize('conversation_ids', [[''], ['c1', ''], ['', 'c1', 'c2']])
    def test_an_empty_conversation_id_is_refused(self, conversation_ids: list[str]) -> None:
        # Runs without a conversation id record it as '', so allowing '' would allow all of them.
        with pytest.raises(UserError, match='must not contain an empty conversation id'):
            LogfireHistorySource(FakeClient(), service_name='svc', agents='all', conversation_ids=conversation_ids)

    def test_a_single_name_string_is_refused(self) -> None:
        with pytest.raises(TypeError, match=re.escape("use `['researcher']`")):
            LogfireHistorySource(FakeClient(), service_name='svc', agents='researcher')
        with pytest.raises(TypeError, match=re.escape("use `['c1']`")):
            LogfireHistorySource(FakeClient(), service_name='svc', conversation_ids='c1')
        with pytest.raises(TypeError, match=re.escape("use `['all']`")):
            LogfireHistorySource(FakeClient(), service_name='svc', conversation_ids='all')

    def test_a_client_without_a_service_name_is_refused(self) -> None:
        with pytest.raises(UserError, match='service_name'):
            LogfireHistorySource(FakeClient())

    async def test_agents_all_or_named(self) -> None:
        client = FakeClient()
        ctx = _ctx(None, agent=Agent(TestModel(), name='triage'))
        for agents in ('all', ['triage', 'triage-v1', 'triage']):
            source = LogfireHistorySource(client, service_name='svc', agents=agents)
            await _toolset(source).search_conversation_history(ctx, 'courier')
        assert 'gen_ai.agent.name' not in client.calls[0][0]
        assert "attributes->>'gen_ai.agent.name' IN ('triage', 'triage-v1')" in client.calls[1][0]

    @pytest.mark.parametrize(
        ('traced', 'content', 'notice'),
        [(False, True, 'This run is not traced'), (True, False, 'leave out message content'), (True, True, None)],
    )
    async def test_says_when_this_run_is_not_being_recorded(
        self, traced: bool, content: bool, notice: str | None
    ) -> None:
        client = FakeClient([_run(RUN, 'c1', [_user('which courier?')])])
        toolset = _toolset(LogfireHistorySource(client, service_name='svc'))
        rendered = await toolset.search_conversation_history(_ctx(None, traced=traced, content=content), 'courier')
        if notice is None:
            assert rendered.startswith('Found')
        else:
            first, rest = rendered.split('\n\n', 1)
            assert notice in first
            assert rest.startswith('Found')

    async def test_overlapping_windows_never_repeat_a_message(self) -> None:
        texts = ['x', 'alpha', 'y', 'alpha', 'z']
        client = FakeClient([_run('run-1', 'c1', [_user(t) for t in texts])])
        source = LogfireHistorySource(client, service_name='svc')
        matches = await source.search('alpha', conversation_id=None, run_id=None, limit=5, context_lines=1)
        positions = [m.first_index + i for m in matches for i in range(len(m.messages)) if m.first_index is not None]
        assert sorted(positions) == [0, 1, 2, 3, 4]
        assert len(positions) == len(set(positions))

    async def test_a_later_match_stops_before_an_earlier_window(self) -> None:
        # 'alpha alpha' at 2 ranks first and shows 1 to 3; the match at 0 must stop at 1, not reach over it.
        texts = ['alpha', 'x', 'alpha alpha', 'y']
        client = FakeClient([_run(RUN, 'c1', [_user(t) for t in texts])])
        source = LogfireHistorySource(client, service_name='svc', agents='all')
        matches = await source.search('alpha', conversation_id=None, run_id=None, limit=5, context_lines=1)
        assert [(m.first_index, len(m.messages)) for m in matches] == [(1, 3), (0, 1)]

    async def test_text_only_thinking_holds_is_not_matched(self) -> None:
        thinking: dict[str, object] = {'role': 'assistant', 'parts': [{'type': 'thinking', 'content': 'use freight'}]}
        client = FakeClient([_run('run-1', 'c1', [_user('hi'), thinking])])
        source = LogfireHistorySource(client, service_name='svc')
        matches = await source.search('freight', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert matches == []

    async def test_empty_entries_keep_message_positions(self) -> None:
        empty: dict[str, object] = {'role': 'user', 'parts': []}
        client = FakeClient([{'messages': [empty, _user('first own'), empty, _user('second own')], 'new_index': 1}])
        source = LogfireHistorySource(client, service_name='svc')
        assert await source.run_history(run_id=RUN) == [
            ModelRequest(parts=[UserPromptPart(content='first own', timestamp=IsDatetime())]),
            ModelRequest(parts=[]),
            ModelRequest(parts=[UserPromptPart(content='second own', timestamp=IsDatetime())]),
        ]
        client.rows = [_run('run-1', 'c1', [empty, _user('alpha'), empty, _user('beta')])]
        matches = await source.search('beta', conversation_id=None, run_id=None, limit=1, context_lines=0)
        assert [m.first_index for m in matches] == [3]


class OwnedClient(FakeClient):
    """Stands in for `AsyncLogfireQueryClient` when the source builds its own client from Logfire's configuration."""

    made: list[OwnedClient] = []

    def __init__(self, read_token: str, base_url: str | None = None) -> None:
        super().__init__([{**_run(RUN, 'c1', [_user('alpha')]), 'start_timestamp': '2026-12-11T10:00:00Z'}])
        self.read_token = read_token
        self.base_url = base_url
        self.closed = False
        OwnedClient.made.append(self)

    async def __aenter__(self) -> OwnedClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True


class TestFromLogfireConfiguration:
    @pytest.fixture(autouse=True)
    def owned_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A stand-in `logfire.query_client` module, so these tests also run on the lowest `logfire` the extra allows.
        query_client = types.ModuleType('logfire.query_client')
        monkeypatch.setattr(query_client, 'AsyncLogfireQueryClient', OwnedClient, raising=False)
        monkeypatch.setitem(sys.modules, 'logfire.query_client', query_client)
        # `logfire.configure()` reads these when an argument is `None`, so a developer's shell or `.env` would
        # otherwise decide what each test configures.
        for name in ('LOGFIRE_API_KEY', 'LOGFIRE_SERVICE_NAME', 'LOGFIRE_ENVIRONMENT'):
            monkeypatch.delenv(name, raising=False)
        OwnedClient.made = []

    def _instance(
        self, *, service_name: str | None = None, environment: str | None = None, api_key: str | None = None
    ) -> logfire.Logfire:
        return logfire.configure(
            local=True,
            send_to_logfire=False,
            console=False,
            service_name=service_name,
            environment=environment,
            api_key=api_key,
        )

    async def test_uses_the_instance_key_service_and_environment(self) -> None:
        instance = self._instance(service_name='support', environment='prod', api_key='pylf_v1_eu_key')
        source = LogfireHistorySource(logfire_instance=instance)
        matches = await source.search('alpha', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert [m.run_id for m in matches] == [RUN]
        (client,) = OwnedClient.made
        assert client.read_token == 'pylf_v1_eu_key'
        assert client.base_url == 'https://logfire-eu.pydantic.dev'
        assert client.closed
        assert client.environments == [['prod']]
        assert "service_name = 'support'" in client.calls[0][0]

    async def test_no_arguments_uses_the_default_instance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        instance = self._instance(service_name='support', environment='prod', api_key='pylf_v1_us_key')
        monkeypatch.setattr(logfire, 'DEFAULT_LOGFIRE_INSTANCE', instance)
        source = LogfireHistorySource(agents='all')
        await source.list_runs()
        (client,) = OwnedClient.made
        assert client.read_token == 'pylf_v1_us_key'
        assert client.environments == [['prod']]
        assert "service_name = 'support'" in client.calls[0][0]

    async def test_an_explicit_environment_widens_the_search(self) -> None:
        instance = self._instance(service_name='support', environment='prod', api_key='pylf_v1_us_key')
        source = LogfireHistorySource(logfire_instance=instance, environment=['prod', 'staging'])
        await source.list_runs()
        assert OwnedClient.made[0].environments == [['prod', 'staging']]

    async def test_no_environment_searches_runs_without_one(self) -> None:
        source = LogfireHistorySource(logfire_instance=self._instance(service_name='s', api_key='pylf_v1_us_key'))
        await source.list_runs()
        assert OwnedClient.made[0].environments == [['']]

    async def test_an_empty_environment_list_searches_nothing(self) -> None:
        client = FakeClient([_run(RUN, 'c1', [_user('alpha')])])
        source = LogfireHistorySource(client, service_name='svc', environment=[], agents='all')
        assert await source.search('alpha', conversation_id=None, run_id=None, limit=3, context_lines=0) == []
        assert await source.list_runs() == []
        assert client.calls == []

    async def test_without_an_api_key_says_what_to_set(self) -> None:
        source = LogfireHistorySource(logfire_instance=self._instance(service_name='support'))
        with pytest.raises(UserError, match=r'LOGFIRE_API_KEY.*project:read_otlp.*write token can only send'):
            await source.list_runs()

    async def test_needs_a_service_name_from_somewhere(self) -> None:
        source = LogfireHistorySource(logfire_instance=self._instance(api_key='pylf_v1_us_key'))
        with pytest.raises(UserError, match='service_name'):
            await source.list_runs()
        with pytest.raises(UserError, match='service_name'):
            LogfireHistorySource(FakeClient(), service_name='')

    async def test_a_given_client_follows_the_configured_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = FakeClient()
        monkeypatch.setattr(
            logfire, 'DEFAULT_LOGFIRE_INSTANCE', self._instance(service_name='s', environment='staging')
        )
        await LogfireHistorySource(client, service_name='svc', agents='all').list_runs()
        assert client.environments == [['staging']]
        monkeypatch.setattr(logfire, 'DEFAULT_LOGFIRE_INSTANCE', self._instance(service_name='s'))
        await LogfireHistorySource(client, service_name='svc', agents='all').list_runs()
        assert client.environments[-1] is None

    async def test_a_given_client_keeps_its_own_scope(self) -> None:
        client = FakeClient()
        instance = self._instance(service_name='support', environment='prod')
        await LogfireHistorySource(client, logfire_instance=instance).list_runs()
        assert client.environments == [['prod']]
        assert "service_name = 'support'" in client.calls[0][0]
        await LogfireHistorySource(client, service_name='svc', environment='dev').list_runs()
        assert client.environments[-1] == ['dev']

    async def test_without_logfire_installed_names_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, 'logfire', None)
        source = LogfireHistorySource(agents='all')
        with pytest.raises(UserError, match=re.escape('pip install "pydantic-ai-harness[logfire]" "logfire>=5.0.0"')):
            await source.list_runs()

    async def test_a_logfire_without_the_query_client_names_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        instance = self._instance(service_name='support', api_key='pylf_v1_us_key')
        monkeypatch.setitem(sys.modules, 'logfire.query_client', None)
        source = LogfireHistorySource(logfire_instance=instance, agents='all')
        with pytest.raises(UserError, match=re.escape('needs `logfire>=5.0.0`')):
            await source.list_runs()

    async def test_a_logfire_before_5_names_the_version(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Logfire4Client:
            """`logfire` 4.x's client, whose `query_json_rows` takes no `environment`."""

            async def query_json_rows(
                self, sql: str, min_timestamp: datetime | None = None, limit: int | None = None
            ) -> dict[str, object]:
                raise NotImplementedError

        monkeypatch.setattr(sys.modules['logfire.query_client'], 'AsyncLogfireQueryClient', Logfire4Client)
        source = LogfireHistorySource(
            logfire_instance=self._instance(service_name='support', api_key='pylf_v1_us_key'), agents='all'
        )
        with pytest.raises(UserError, match=re.escape('uv add "pydantic-ai-harness[logfire]" "logfire>=5.0.0"')):
            await source.list_runs()

    async def test_a_given_client_works_without_logfire_installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, 'logfire', None)
        client = FakeClient([{**_run(RUN, 'c1', [_user('alpha')]), 'start_timestamp': '2026-12-11T10:00:00Z'}])
        source = LogfireHistorySource(client, service_name='svc', agents='all')
        matches = await source.search('alpha', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert [m.run_id for m in matches] == [RUN]
        assert matches[0].timestamp == datetime(2026, 12, 11, 10, 0, tzinfo=UTC)
        assert client.environments and all(environment is None for environment in client.environments)

    async def test_timestamps_apply_only_to_new_messages_and_handle_invalid_values(self) -> None:
        dropped_state = {'role': 'user', 'parts': [{'state_statement': True, 'type': 'text', 'content': 'ignored'}]}
        client = FakeClient(
            [
                {
                    **_run(RUN, 'c1', [dropped_state, _user('inherited alpha'), _user('fresh beta')]),
                    'start_timestamp': '2026-12-11T10:30:00Z',
                    'new_index': 2,
                },
                {
                    **_run(OTHER_RUN, 'c2', [_user('badstamp gamma')]),
                    'start_timestamp': 'not-a-timestamp',
                },
                {
                    **_run('0193c4f2-7a1b-7c3d-8e4f-0a1b2c3d4eab', 'c3', [_user('nostamp delta')]),
                    'start_timestamp': '',
                },
                {
                    **_run('0193c4f2-7a1b-7c3d-8e4f-0a1b2c3d4eac', 'c4', [_user('badindex epsilon')]),
                    'start_timestamp': '2026-12-11T10:30:00Z',
                    'new_index': 'not-an-int',
                },
            ]
        )
        source = LogfireHistorySource(client, service_name='svc', agents='all')
        inherited = await source.search('alpha', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert len(inherited) == 1 and inherited[0].timestamp is None
        fresh = await source.search('beta', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert len(fresh) == 1 and fresh[0].timestamp == datetime(2026, 12, 11, 10, 30, tzinfo=UTC)
        bad = await source.search('gamma', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert len(bad) == 1 and bad[0].timestamp is None
        empty = await source.search('delta', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert len(empty) == 1 and empty[0].timestamp is None
        bad_index = await source.search('epsilon', conversation_id=None, run_id=None, limit=3, context_lines=0)
        assert len(bad_index) == 1 and bad_index[0].timestamp is None
