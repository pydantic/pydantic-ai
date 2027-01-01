"""Tests for dynamic per-call `scope` hooks (`HistoryAccess` and `ScopeHook`) on `ConversationSearch`.

Not VCR tests: these tests pin exact dynamic-scope instructions, tool descriptions, effective-scope headers,
`HistoryAccess` validation, async-context-manager enforcement, lock ordering against concurrent membership changes,
query-deadline cleanup semantics, ref/cursor re-authorization on scope narrowing, per-call source overrides,
concurrent multi-tenant isolation, durable replay, and `AgentSpec` schema parity directly against synthetic stores
and scripted `FunctionModel` runs, none of which require a recorded provider exchange.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from types import TracebackType
from typing import get_type_hints

import anyio
import anyio.lowlevel
import pytest
from inline_snapshot import snapshot
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import TypeAdapter

from pydantic_ai import Agent, AgentSpec, RunContext
from pydantic_ai.capabilities import Instrumentation, Toolset
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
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
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import ConversationSearch
from pydantic_ai_harness.conversation_search import (
    CONVERSATION_BROWSE_KIND,
    CONVERSATION_READ_KIND,
    CONVERSATION_SEARCH_KIND,
    ConversationSearchToolset,
    ConversationStoreHistorySource,
    HistoryAccess,
    HistoryMatch,
    RunScope,
    SnapshotHistorySource,
)
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, InMemoryStepStore, RunRecord
from tests.harness._recording_durability import RecordingDurability

_REF_RE = re.compile(r'ref: ([A-Za-z0-9_-]+)')
_CURSOR_RE = re.compile(r'cursor="([A-Za-z0-9_-]+)"')
_NOT_FOUND = 'Entry not found or not accessible. Search again if the conversation was compacted or updated.'


@dataclass
class _AccessDeps:
    mode: str
    tenant: str = 'ada'


def _ctx(
    conversation_id: str | None = None,
    *,
    deps: _AccessDeps | None = None,
    messages: list[ModelMessage] | None = None,
) -> RunContext[_AccessDeps]:
    return RunContext[_AccessDeps](
        deps=deps or _AccessDeps(mode='all'),
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=messages or [],
        run_step=0,
        conversation_id=conversation_id,
    )


def _none_ctx(conversation_id: str | None = None) -> RunContext[None]:
    return RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
        conversation_id=conversation_id,
    )


async def _seed_conversations(store: InMemoryConversationStore) -> None:
    ts1 = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)
    ts2 = datetime(2026, 11, 11, 10, 0, tzinfo=UTC)
    ts3 = datetime(2026, 11, 12, 11, 0, tzinfo=UTC)
    await store.save(
        Conversation(
            conversation_id='private-ada',
            messages=[
                ModelRequest(parts=[UserPromptPart('SECRET_ALPHA deployment plan', timestamp=ts1)], timestamp=ts1),
                ModelResponse(parts=[TextPart('We chose Render for SECRET_ALPHA.')], timestamp=ts1),
            ],
        ),
        scope='ada',
    )
    await store.save(
        Conversation(
            conversation_id='shared-thread',
            messages=[
                ModelRequest(parts=[UserPromptPart('SHARED_BETA kickoff question', timestamp=ts2)], timestamp=ts2),
                ModelResponse(parts=[TextPart('SHARED_BETA notes ready.')], timestamp=ts2),
            ],
        ),
        scope='ada',
    )
    await store.save(
        Conversation(
            conversation_id='slack-c123',
            messages=[
                ModelRequest(parts=[UserPromptPart('CHANNEL_GAMMA release checklist', timestamp=ts3)], timestamp=ts3),
                ModelResponse(parts=[TextPart('CHANNEL_GAMMA approved.')], timestamp=ts3),
            ],
        ),
        scope='slack:C123',
    )


class _ForbiddenSource:
    """Plain `HistorySource` that fails the test if any read method is called."""

    async def list_runs(self) -> list[RunRecord]:
        raise AssertionError('source.list_runs must not be called when access is none')  # pragma: no cover

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        raise AssertionError('source.run_history must not be called when access is none')  # pragma: no cover


class _ForbiddenSearchableSource:
    """`SearchableHistorySource` that fails the test if searched."""

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> Sequence[HistoryMatch]:
        raise AssertionError('source.search must not be called when access is none')  # pragma: no cover


class _YieldingPlainSource:
    """Plain `HistorySource` that yields to the event loop once so 0-second deadlines trigger deterministically."""

    async def list_runs(self) -> list[RunRecord]:
        await anyio.lowlevel.checkpoint()
        return []  # pragma: no cover

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        await anyio.lowlevel.checkpoint()  # pragma: no cover
        return []  # pragma: no cover


class _YieldingSearchableSource:
    """`SearchableHistorySource` that yields to the event loop once."""

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> Sequence[HistoryMatch]:
        await anyio.lowlevel.checkpoint()
        return []  # pragma: no cover


class _AsyncCallableHook:
    async def __call__(self, ctx: RunContext[None]) -> HistoryAccess:
        return HistoryAccess(scope='all')  # pragma: no cover


class _SyncForRunSource:
    def __init__(self, inner: SnapshotHistorySource) -> None:
        self._inner = inner

    async def list_runs(self) -> list[RunRecord]:
        return await self._inner.list_runs()  # pragma: no cover

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        return await self._inner.run_history(run_id=run_id)  # pragma: no cover

    def for_run(self, ctx: RunContext[None]) -> RunScope:
        return RunScope(self._inner)  # pragma: no cover


class _WrongKindForRunSource:
    def __init__(self, bad: _ForbiddenSearchableSource) -> None:
        self._bad = bad

    async def list_runs(self) -> list[RunRecord]:
        return []  # pragma: no cover

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        return []  # pragma: no cover

    async def for_run(self, ctx: RunContext[None]) -> RunScope:
        return RunScope(self._bad)


class _NoticedRunScopedSource:
    """Wraps a `ConversationStoreHistorySource` and records whether `for_run` executed inside the hook's lock."""

    def __init__(
        self,
        inner: ConversationStoreHistorySource[None],
        *,
        notice: str,
        lock_state: list[bool],
        observed_in_lock: list[bool],
    ) -> None:
        self._inner = inner
        self._notice = notice
        self._lock_state = lock_state
        self._observed_in_lock = observed_in_lock

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> Sequence[HistoryMatch]:
        return await self._inner.search(  # pragma: no cover
            query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
        )

    async def for_run(self, ctx: RunContext[None]) -> RunScope:
        self._observed_in_lock.append(self._lock_state[0])
        return RunScope(self._inner, notice=self._notice)


class _SuppressingCM:
    """Async context manager that suppresses exceptions raised inside its body."""

    def __init__(self, access: HistoryAccess) -> None:
        self._access = access

    async def __aenter__(self) -> HistoryAccess:
        return self._access

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        return exc is not None


class _RaisingExitCM:
    """Async context manager whose `__aexit__` raises a caller error after the query returns."""

    def __init__(self, access: HistoryAccess, error: Exception) -> None:
        self._access = access
        self._error = error

    async def __aenter__(self) -> HistoryAccess:
        return self._access

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        raise self._error


class TestDynamicScopeValidationAndSchemas:
    def test_history_access_validation(self) -> None:
        store = InMemoryConversationStore()
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        with pytest.raises(ValueError, match="scope must be 'all', 'conversation', or 'none'"):
            HistoryAccess(scope='invalid')  # type: ignore[arg-type]
        with pytest.raises(UserError, match='cannot carry a `source`'):
            HistoryAccess(scope='none', source=source)

    def test_construction_rejects_async_def_and_static_none(self) -> None:
        store = InMemoryConversationStore()
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')

        async def _async_hook(ctx: RunContext[None]) -> HistoryAccess:
            return HistoryAccess(scope='all')  # pragma: no cover

        async def _undecorated_async_gen(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='all')  # pragma: no cover

        with pytest.raises(UserError, match='not an `async def` function'):
            ConversationSearch(source, scope=_async_hook)  # type: ignore[arg-type]
        with pytest.raises(UserError, match='not an `async def` function'):
            ConversationSearch(source, scope=_undecorated_async_gen)  # type: ignore[arg-type]
        with pytest.raises(UserError, match='not an `async def` function'):
            ConversationSearch(source, scope=_AsyncCallableHook())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="`scope` must be 'all' or 'conversation'"):
            ConversationSearch(source, scope='none')  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="`scope` must be 'all' or 'conversation'"):
            ConversationSearch(source, scope=123)  # type: ignore[arg-type]

    async def test_runtime_hook_return_and_yield_validation(self) -> None:
        store = InMemoryConversationStore()
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')

        ts_plain = ConversationSearchToolset[None](
            source,
            tool_id='plain',
            max_matches=5,
            context_lines=0,
            scope=lambda _ctx: HistoryAccess(scope='all'),  # type: ignore[arg-type, return-value]
        )
        with pytest.raises(UserError, match='must return an async context manager'):
            await ts_plain.search_conversation_history(_none_ctx(), 'alpha')

        async def _coro() -> HistoryAccess:
            return HistoryAccess(scope='all')  # pragma: no cover

        ts_coro = ConversationSearchToolset[None](
            source,
            tool_id='coro',
            max_matches=5,
            context_lines=0,
            scope=lambda _ctx: _coro(),  # type: ignore[arg-type, return-value]
        )
        with pytest.raises(UserError, match='must return an async context manager'):
            await ts_coro.search_conversation_history(_none_ctx(), 'alpha')

        @asynccontextmanager
        async def _bad_yield(_ctx: RunContext[None]) -> AsyncGenerator[object]:
            yield 'all'

        ts_bad_yield = ConversationSearchToolset[None](
            source,
            tool_id='bad-yield',
            max_matches=5,
            context_lines=0,
            scope=_bad_yield,  # type: ignore[arg-type]
        )
        with pytest.raises(UserError, match='must yield a `HistoryAccess`, got str'):
            await ts_bad_yield.search_conversation_history(_none_ctx(), 'alpha')

    def test_instructions_descriptions_and_agent_spec_schema(self) -> None:
        store = InMemoryConversationStore()
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        entered: list[str] = []

        @asynccontextmanager
        async def _hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            entered.append('entered')  # pragma: no cover
            yield HistoryAccess(scope='all')  # pragma: no cover

        cap_when = ConversationSearch(source, scope=_hook, allow_read=True, allow_browse=True)
        cap_always = ConversationSearch(
            source, scope=_hook, search_when='always', domain='support', allow_read=True, allow_browse=True
        )
        assert cap_when.get_instructions() == snapshot(
            'The `search_conversation_history` tool searches earlier turns and past runs available to this run, '
            'including what compaction dropped from your context. Search them when the task depends on earlier work. '
            "Even when a task looks fully specified, check first if it names someone or something there's history "
            'with. Coverage depends on the current run and may change between calls; each result states what was '
            'searched.'
        )
        assert cap_always.get_instructions() == snapshot(
            'Before acting, use `search_conversation_history` to search earlier turns and past support runs '
            'available to this run, including what compaction dropped from your context, for what earlier work '
            'taught you. Coverage depends on the current run and may change between calls; each result states what '
            'was searched.'
        )
        # Building instructions and tool definitions never invokes the hook.
        toolset = cap_when.get_toolset()
        assert isinstance(toolset, ConversationSearchToolset)
        search_desc = toolset.tools['search_conversation_history'].description
        read_desc = toolset.tools['read_conversation_history'].description
        browse_desc = toolset.tools['browse_conversation_history'].description
        assert (
            search_desc is not None
            and 'Coverage (this conversation, all in-scope conversations, or none) is decided per call' in search_desc
        )
        assert (
            read_desc is not None
            and 'Access is checked per call and may be limited to this conversation or unavailable.' in read_desc
        )
        assert (
            browse_desc is not None
            and 'Coverage (this conversation, all in-scope conversations, or none) is decided per call' in browse_desc
        )
        assert entered == []

        # Static instructions stay unchanged.
        static_cap = ConversationSearch(source, scope='conversation')
        assert static_cap.get_instructions() == snapshot(
            'The `search_conversation_history` tool searches earlier turns and past runs of this conversation, '
            'including what compaction dropped from your context. Search them when the task depends on earlier work. '
            "Even when a task looks fully specified, check first if it names someone or something there's history "
            'with.'
        )

        # AgentSpec schema generation succeeds (omitting ConversationSearch because `source` is not spec-representable),
        # and `_ScopeSchema` publishes only the string literals while dropping the callable hook branch.
        schema = AgentSpec.model_json_schema_with_capabilities([ConversationSearch])
        assert 'spec_params_ConversationSearch' not in schema['$defs']
        scope_annotation = get_type_hints(ConversationSearch, include_extras=True)['scope']
        assert TypeAdapter(scope_annotation).json_schema() == snapshot(
            {'enum': ['conversation', 'all'], 'type': 'string'}
        )


class TestDynamicScopeAuthorizationAndNarrowing:
    async def test_model_request_without_tool_call_never_enters_hook(self) -> None:
        store = InMemoryConversationStore()
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        entered: list[str] = []

        @asynccontextmanager
        async def _hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            entered.append('entered')  # pragma: no cover
            yield HistoryAccess(scope='all')  # pragma: no cover

        agent = Agent(
            TestModel(call_tools=[], custom_output_text='plain answer'),
            deps_type=None,
            capabilities=[ConversationSearch(source, scope=_hook, allow_read=True, allow_browse=True)],
        )
        result = await agent.run('hello')
        assert result.output == 'plain answer'
        assert entered == []

    async def test_none_scope_denies_all_three_tools_without_touching_source_and_excludes_echoes(self) -> None:
        @asynccontextmanager
        async def _deny_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='none')

        ts = ConversationSearchToolset[None](
            _ForbiddenSource(),
            tool_id='deny-plain',
            max_matches=5,
            context_lines=0,
            scope=_deny_hook,
            allow_read=True,
            allow_browse=True,
        )
        valid_ref = 'eyJ2IjoxLCJrIjoiY3MiLCJjIjoiYzEiLCJlIjoiZTEiLCJkIjoiYXJvdW5kIn0'
        assert await ts.search_conversation_history(_none_ctx('c1'), 'anything') == snapshot(
            'Conversation history is not available here.'
        )
        assert await ts.read_conversation_history(_none_ctx('c1'), valid_ref) == snapshot(
            'Conversation history is not available here.'
        )
        assert await ts.browse_conversation_history(_none_ctx('c1')) == snapshot(
            'Conversation history is not available here.'
        )

        # Explicit notice on `HistoryAccess(scope='none', notice=...)` is preserved.
        @asynccontextmanager
        async def _noticed_deny(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='none', notice='Private recall is disabled in guest threads.')

        ts_noticed = ConversationSearchToolset[None](
            _ForbiddenSource(),
            tool_id='deny-noticed',
            max_matches=5,
            context_lines=0,
            scope=_noticed_deny,
            allow_read=True,
            allow_browse=True,
        )
        assert await ts_noticed.search_conversation_history(_none_ctx('c1'), 'anything') == snapshot(
            'Private recall is disabled in guest threads.\n\nConversation history is not available here.'
        )

        # Denied tool calls inside an Agent run carry the search/read/browse tool kinds, return uniform text, and never echo.
        store = InMemoryConversationStore()
        step = [0]

        def _call_all_three(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step[0] += 1
            if step[0] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('search_conversation_history', {'query': 'DENIED_ECHO_TOKEN'}),
                        ToolCallPart('read_conversation_history', {'ref': valid_ref}),
                        ToolCallPart('browse_conversation_history', {}),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(_call_all_three),
            deps_type=None,
            capabilities=[
                ConversationSearch(
                    ConversationStoreHistorySource[None](store, conversation_scope='ada'),
                    scope=_deny_hook,
                    allow_read=True,
                    allow_browse=True,
                )
            ],
        )
        res = await agent.run('try recalling')
        tool_returns = [part for msg in res.all_messages() for part in msg.parts if isinstance(part, ToolReturnPart)]
        first_req = res.all_messages()[0]
        assert isinstance(first_req, ModelRequest) and first_req.timestamp is not None
        ts_utc = first_req.timestamp.astimezone(UTC)
        weekday = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')[ts_utc.weekday()]
        assert [ret.model_response_str() for ret in tool_returns] == [
            f'Searched at: {ts_utc:%Y-%m-%d %H:%M} UTC\n\nConversation history is not available here.',
            'Conversation history is not available here.',
            f'Browsed at: {ts_utc:%Y-%m-%d %H:%M} UTC ({weekday})\n\nConversation history is not available here.',
        ]
        kinds = {
            part.tool_kind
            for msg in res.all_messages()
            for part in msg.parts
            if isinstance(part, ToolCallPart | ToolReturnPart)
        }
        assert kinds == {
            CONVERSATION_SEARCH_KIND.id,
            CONVERSATION_READ_KIND.id,
            CONVERSATION_BROWSE_KIND.id,
        }
        await store.save(Conversation(conversation_id='denied-chat', messages=res.all_messages()), scope='ada')
        check_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='check-echo',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_browse=True,
        )
        assert (await check_ts.search_conversation_history(_none_ctx('denied-chat'), 'DENIED_ECHO_TOKEN')).startswith(
            "No matches for 'DENIED_ECHO_TOKEN'"
        )

    async def test_mid_run_narrowing_refuses_earlier_refs_and_cursors_and_fails_closed_without_conv_id(self) -> None:
        store = InMemoryConversationStore()
        await _seed_conversations(store)
        source = ConversationStoreHistorySource[_AccessDeps](store, conversation_scope='ada')

        @asynccontextmanager
        async def _hook(ctx: RunContext[_AccessDeps]) -> AsyncGenerator[HistoryAccess]:
            if ctx.deps.mode == 'none':
                yield HistoryAccess(scope='none')
            elif ctx.deps.mode == 'conversation':
                yield HistoryAccess(scope='conversation')
            else:
                yield HistoryAccess(scope='all')

        ts = ConversationSearchToolset[_AccessDeps](
            source,
            tool_id='narrow',
            max_matches=5,
            context_lines=0,
            scope=_hook,
            allow_read=True,
            allow_browse=True,
        )

        # Under 'all', search finds `private-ada` and mints a ref; browse shows both conversations.
        all_ctx = _ctx('shared-thread', deps=_AccessDeps(mode='all'))
        search_all = await ts.search_conversation_history(all_ctx, 'SECRET_ALPHA')
        assert search_all.startswith('Scope: all in-scope conversations.\n\n')
        assert 'SECRET_ALPHA' in search_all
        ref_match = _REF_RE.search(search_all)
        assert ref_match is not None
        private_ref = ref_match.group(1)

        read_all = await ts.read_conversation_history(all_ctx, private_ref)
        assert read_all.startswith('Scope: all in-scope conversations.\n\n')
        assert 'We chose Render for SECRET_ALPHA.' in read_all

        # Seed enough turns to mint a browse cursor under 'all', then replay that cursor under 'conversation'.
        for idx in range(25):
            ts_turn = datetime(2026, 11, 1, idx % 24, idx, tzinfo=UTC)
            await store.save(
                Conversation(
                    conversation_id=f'bulk-{idx}',
                    messages=[
                        ModelRequest(parts=[UserPromptPart(f'BULK_ITEM_{idx}', timestamp=ts_turn)], timestamp=ts_turn),
                        ModelResponse(parts=[TextPart(f'BULK_REPLY_{idx}')], timestamp=ts_turn),
                    ],
                ),
                scope='ada',
            )
        browse_all = await ts.browse_conversation_history(all_ctx)
        assert browse_all.startswith('Scope: all in-scope conversations.\n\n')
        cursor_match = _CURSOR_RE.search(browse_all)
        assert cursor_match is not None
        all_cursor = cursor_match.group(1)

        # Now membership changes mid-run: thread becomes shared -> hook yields 'conversation'.
        conv_ctx = _ctx('shared-thread', deps=_AccessDeps(mode='conversation'))
        narrow_search = await ts.search_conversation_history(conv_ctx, 'SECRET_ALPHA')
        assert narrow_search.startswith('Scope: this conversation only.\n\n')
        assert 'We chose Render' not in narrow_search

        narrow_read = await ts.read_conversation_history(conv_ctx, private_ref)
        assert narrow_read == f'Scope: this conversation only.\n\n{_NOT_FOUND}'

        narrow_browse = await ts.browse_conversation_history(conv_ctx, cursor=all_cursor)
        assert narrow_browse.startswith('Scope: this conversation only.\n\n')
        assert 'BULK_ITEM_' not in narrow_browse and 'SECRET_ALPHA' not in narrow_browse

        # Narrowing further to 'none' denies even the same conversation and earlier refs.
        none_ctx = _ctx('shared-thread', deps=_AccessDeps(mode='none'))
        assert (
            await ts.read_conversation_history(none_ctx, private_ref) == 'Conversation history is not available here.'
        )

        # `'conversation'` with no `conversation_id` fails closed across all 3 tools (never falls back to `'all'`).
        no_id_ctx = _ctx(None, deps=_AccessDeps(mode='conversation'))
        assert (await ts.search_conversation_history(no_id_ctx, 'SECRET_ALPHA')).startswith(
            'Scope: this conversation only.\n\nConversation-scoped search needs a conversation id'
        )
        assert (await ts.read_conversation_history(no_id_ctx, private_ref)).startswith(
            'Scope: this conversation only.\n\nConversation-scoped read needs a conversation id'
        )
        assert (await ts.browse_conversation_history(no_id_ctx)).startswith(
            'Scope: this conversation only.\n\nConversation-scoped browse needs a conversation id'
        )

        # Read with a long message under dynamic scope stays within 8,000 characters.
        long_ts = datetime(2026, 11, 13, 12, 0, tzinfo=UTC)
        await store.save(
            Conversation(
                conversation_id='long-dynamic',
                messages=[
                    ModelRequest(
                        parts=[UserPromptPart('LONG_DYN ' + 'z' * 12_000, timestamp=long_ts)], timestamp=long_ts
                    )
                ],
            ),
            scope='ada',
        )

        # Read (window + part) and browse with an oversized notice (>1,000 chars) clip the notice and stay <= 8,000 chars.
        @asynccontextmanager
        async def _huge_notice_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='all', notice='N' * 9_000)

        huge_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='huge-notice',
            max_matches=5,
            context_lines=0,
            scope=_huge_notice_hook,
            allow_read=True,
            allow_browse=True,
        )
        long_search = await huge_ts.search_conversation_history(_none_ctx('shared-thread'), 'LONG_DYN')
        long_ref = _REF_RE.search(long_search)
        assert long_ref is not None
        assert '...' in long_search
        long_read = await huge_ts.read_conversation_history(_none_ctx('shared-thread'), long_ref.group(1))
        long_part = await huge_ts.read_conversation_history(_none_ctx('shared-thread'), long_ref.group(1), part=0)
        long_browse = await huge_ts.browse_conversation_history(_none_ctx('shared-thread'))
        assert long_read.startswith('Scope: all in-scope conversations.\n\n')
        assert len(long_read) <= 8_000
        assert len(long_part) <= 8_000
        assert len(long_browse) <= 8_000

        # Ref minted under one override source ('ada') is rejected when a later call swaps override source to 'slack:C123'.
        @asynccontextmanager
        async def _slack_only_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(
                scope='all',
                source=ConversationStoreHistorySource[None](store, conversation_scope='slack:C123'),
            )

        slack_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='slack-only',
            max_matches=5,
            context_lines=0,
            scope=_slack_only_hook,
            allow_read=True,
        )
        assert await slack_ts.read_conversation_history(_none_ctx('shared-thread'), private_ref) == (
            f'Scope: all in-scope conversations.\n\n{_NOT_FOUND}'
        )

    async def test_source_override_for_run_under_lock_notice_order_and_validation(self) -> None:
        store = InMemoryConversationStore()
        await _seed_conversations(store)
        default_source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        lock_state = [False]
        observed_in_lock: list[bool] = []
        channel_inner = ConversationStoreHistorySource[None](store, conversation_scope='slack:C123')
        noticed_source = _NoticedRunScopedSource(
            channel_inner,
            notice='Source notice: channel archive.',
            lock_state=lock_state,
            observed_in_lock=observed_in_lock,
        )

        @asynccontextmanager
        async def _channel_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            lock_state[0] = True
            try:
                yield HistoryAccess(
                    scope='all',
                    source=noticed_source,
                    notice='Hook notice: Slack #releases.',
                )
            finally:
                lock_state[0] = False

        ts = ConversationSearchToolset[None](
            default_source,
            tool_id='override',
            max_matches=5,
            context_lines=0,
            scope=_channel_hook,
            allow_read=False,
            allow_browse=False,
        )
        out = await ts.search_conversation_history(_none_ctx('c1'), 'CHANNEL_GAMMA')
        assert observed_in_lock == [True]
        assert lock_state == [False]
        assert out.startswith(
            'Scope: all in-scope conversations.\n\nHook notice: Slack #releases.\n\nSource notice: channel archive.\n\n'
        )
        assert 'CHANNEL_GAMMA' in out and 'SECRET_ALPHA' not in out

        # Validation: mismatched source kind (plain HistorySource yielded for SearchableHistorySource toolset).
        @asynccontextmanager
        async def _wrong_kind_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='all', source=SnapshotHistorySource(InMemoryStepStore()))

        ts_wrong = ConversationSearchToolset[None](
            default_source, tool_id='wrong-kind', max_matches=5, context_lines=0, scope=_wrong_kind_hook
        )
        with pytest.raises(UserError, match='must support `SearchableHistorySource`'):
            await ts_wrong.search_conversation_history(_none_ctx(), 'alpha')

        # Validation: override with non-async `for_run` on plain HistorySource toolset.
        step_source = SnapshotHistorySource(InMemoryStepStore())

        @asynccontextmanager
        async def _sync_for_run_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='all', source=_SyncForRunSource(step_source))

        ts_sync_for_run = ConversationSearchToolset[None](
            step_source, tool_id='sync-for-run', max_matches=5, context_lines=0, scope=_sync_for_run_hook
        )
        with pytest.raises(UserError, match='must be an `async def` returning a `RunScope`'):
            await ts_sync_for_run.search_conversation_history(_none_ctx(), 'alpha')

        # Validation: override whose `for_run` returns a mismatched kind.
        @asynccontextmanager
        async def _wrong_for_run_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='all', source=_WrongKindForRunSource(_ForbiddenSearchableSource()))

        ts_wrong_for_run = ConversationSearchToolset[None](
            step_source, tool_id='wrong-for-run', max_matches=5, context_lines=0, scope=_wrong_for_run_hook
        )
        with pytest.raises(UserError, match='must be a plain `HistorySource`'):
            await ts_wrong_for_run.search_conversation_history(_none_ctx(), 'alpha')

        # Validation: override that does not support `allow_read` or `allow_browse` raises `UserError`.
        @asynccontextmanager
        async def _unreadable_override(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='all', source=_ForbiddenSearchableSource())

        ts_read = ConversationSearchToolset[None](
            default_source,
            tool_id='override-read',
            max_matches=5,
            context_lines=0,
            scope=_unreadable_override,
            allow_read=True,
        )
        with pytest.raises(UserError, match='`allow_read=True` is not supported'):
            await ts_read.search_conversation_history(_none_ctx(), 'alpha')

        ts_browse = ConversationSearchToolset[None](
            default_source,
            tool_id='override-browse',
            max_matches=5,
            context_lines=0,
            scope=_unreadable_override,
            allow_browse=True,
        )
        with pytest.raises(UserError, match='`allow_browse=True` is not supported'):
            await ts_browse.search_conversation_history(_none_ctx(), 'alpha')

        # Override with a `RunScopedHistorySource` wrapper whose inner source supports read & browse works cleanly.
        @asynccontextmanager
        async def _wrapper_override(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(scope='all', source=noticed_source)

        ts_wrapper_both = ConversationSearchToolset[None](
            default_source,
            tool_id='override-wrapper-both',
            max_matches=5,
            context_lines=0,
            scope=_wrapper_override,
            allow_read=True,
            allow_browse=True,
        )
        browsed = await ts_wrapper_both.browse_conversation_history(_none_ctx('c1'))
        assert browsed.startswith('Scope: all in-scope conversations.\n\nSource notice: channel archive.\n\n')
        assert 'CHANNEL_GAMMA' in browsed and 'SECRET_ALPHA' not in browsed

        # Override with a plain, non-`RunScopedHistorySource` source uses the override and preserves `HistoryAccess.notice`.
        default_step_store = InMemoryStepStore()
        override_step_store = InMemoryStepStore()
        ts_step = datetime(2026, 11, 14, 15, 0, tzinfo=UTC)
        await default_step_store.register_run(
            RunRecord(run_id='r-default', conversation_id='c-default', started_at=ts_step)
        )
        await default_step_store.save_snapshot(
            ContinuableSnapshot(
                run_id='r-default',
                step_index=0,
                messages=[
                    ModelRequest(parts=[UserPromptPart('DEFAULT_PLAIN_ONLY', timestamp=ts_step)], timestamp=ts_step)
                ],
            )
        )
        await override_step_store.register_run(
            RunRecord(run_id='r-override', conversation_id='c-override', started_at=ts_step)
        )
        await override_step_store.save_snapshot(
            ContinuableSnapshot(
                run_id='r-override',
                step_index=0,
                messages=[
                    ModelRequest(
                        parts=[UserPromptPart('OVERRIDE_PLAIN_ONLY question', timestamp=ts_step)], timestamp=ts_step
                    ),
                    ModelResponse(parts=[TextPart('OVERRIDE_PLAIN_REPLY')], timestamp=ts_step),
                ],
            )
        )

        @asynccontextmanager
        async def _plain_override_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            yield HistoryAccess(
                scope='all',
                source=SnapshotHistorySource(override_step_store),
                notice='Hook notice: plain override store.',
            )

        ts_plain_override = ConversationSearchToolset[None](
            SnapshotHistorySource(default_step_store),
            tool_id='plain-override',
            max_matches=5,
            context_lines=0,
            scope=_plain_override_hook,
            allow_read=True,
            allow_browse=True,
        )
        plain_search = await ts_plain_override.search_conversation_history(_none_ctx('c1'), 'OVERRIDE_PLAIN_ONLY')
        assert plain_search.startswith('Scope: all in-scope conversations.\n\nHook notice: plain override store.\n\n')
        assert 'OVERRIDE_PLAIN_ONLY' in plain_search and 'DEFAULT_PLAIN_ONLY' not in plain_search
        plain_ref = _REF_RE.search(plain_search)
        assert plain_ref is not None
        plain_read = await ts_plain_override.read_conversation_history(_none_ctx('c1'), plain_ref.group(1))
        assert plain_read.startswith('Scope: all in-scope conversations.\n\nHook notice: plain override store.\n\n')
        assert 'OVERRIDE_PLAIN_REPLY' in plain_read
        plain_browse = await ts_plain_override.browse_conversation_history(_none_ctx('c1'))
        assert plain_browse.startswith('Scope: all in-scope conversations.\n\nHook notice: plain override store.\n\n')
        assert 'OVERRIDE_PLAIN_ONLY' in plain_browse and 'DEFAULT_PLAIN_ONLY' not in plain_browse


class TestDynamicScopeLockingTimeoutsAndDurability:
    async def test_membership_change_waits_for_query_and_hook_exit(self) -> None:
        """A concurrent membership change acquiring the exclusive lock cannot overtake an in-flight search."""
        store = InMemoryConversationStore()
        await _seed_conversations(store)
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        lock = anyio.Lock()
        query_started = anyio.Event()
        allow_query_finish = anyio.Event()
        events: list[str] = []

        class _GatedSearchSource:
            async def search(
                self,
                query: str,
                *,
                conversation_id: str | None,
                run_id: str | None,
                limit: int,
                context_lines: int,
            ) -> Sequence[HistoryMatch]:
                events.append('query_start')
                query_started.set()
                await allow_query_finish.wait()
                res = await source.search(
                    query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
                )
                events.append('query_end')
                return res

        @asynccontextmanager
        async def _locked_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            async with lock:
                events.append('lock_acquired')
                try:
                    yield HistoryAccess(scope='all')
                finally:
                    events.append('lock_releasing')

        ts = ConversationSearchToolset[None](
            _GatedSearchSource(),
            tool_id='locked',
            max_matches=5,
            context_lines=0,
            scope=_locked_hook,
        )

        async def _run_search() -> None:
            out = await ts.search_conversation_history(_none_ctx('c1'), 'SECRET_ALPHA')
            assert 'SECRET_ALPHA' in out

        async def _membership_change() -> None:
            await query_started.wait()
            events.append('membership_waiting')
            allow_query_finish.set()
            async with lock:
                events.append('membership_changed')

        async with anyio.create_task_group() as tg:
            tg.start_soon(_run_search)
            tg.start_soon(_membership_change)

        assert events == [
            'lock_acquired',
            'query_start',
            'membership_waiting',
            'query_end',
            'lock_releasing',
            'membership_changed',
        ]

    async def test_query_timeout_completes_cleanup_in_aexit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr('pydantic_ai_harness.conversation_search._toolset.SEARCH_DEADLINE_SECONDS', 0)
        cleaned_up: list[str] = []

        @asynccontextmanager
        async def _cleanup_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            try:
                yield HistoryAccess(scope='all')
            finally:
                # Awaiting inside cleanup must succeed (not be cancelled by the expired query deadline).
                await anyio.lowlevel.checkpoint()
                cleaned_up.append('cleaned_up')

        ts_plain = ConversationSearchToolset[None](
            _YieldingPlainSource(),
            tool_id='to-plain',
            max_matches=5,
            context_lines=0,
            scope=_cleanup_hook,
            allow_read=True,
            allow_browse=True,
        )
        valid_run_ref = 'eyJ2IjoxLCJrIjoicnVuIiwiciI6InIxIiwiaSI6MCwiaCI6IjAwMDAwMDAwMDAwMDAwMDAiLCJkIjoiYXJvdW5kIn0'
        search_out = await ts_plain.search_conversation_history(_none_ctx('c1'), 'needle')
        read_out = await ts_plain.read_conversation_history(_none_ctx('c1'), valid_run_ref)
        browse_out = await ts_plain.browse_conversation_history(_none_ctx('c1'))
        assert 'The search stopped after 0 seconds without finishing' in search_out
        assert read_out == 'The history read stopped after 0 seconds without finishing.'
        assert browse_out == 'The history browse stopped after 0 seconds without finishing.'
        assert cleaned_up == ['cleaned_up', 'cleaned_up', 'cleaned_up']

        # Also cover searchable timeout message path.
        ts_searchable = ConversationSearchToolset[None](
            _YieldingSearchableSource(),
            tool_id='to-search',
            max_matches=5,
            context_lines=0,
            scope=_cleanup_hook,
        )
        searchable_out = await ts_searchable.search_conversation_history(_none_ctx('c1'), 'needle')
        assert 'The history search did not answer in time.' in searchable_out
        assert len(cleaned_up) == 4

    async def test_exit_errors_parent_cancellation_and_hook_lock_timeout(self) -> None:
        store = InMemoryConversationStore()
        await _seed_conversations(store)
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')

        # Lock-acquisition timeouts belong to the hook (e.g. `anyio.fail_after(...)`) and propagate without querying.
        @asynccontextmanager
        async def _lock_timeout_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            with anyio.fail_after(0):
                await anyio.lowlevel.checkpoint()
            yield HistoryAccess(scope='all')  # pragma: no cover

        ts_lock_timeout = ConversationSearchToolset[None](
            _ForbiddenSource(), tool_id='lock-timeout', max_matches=5, context_lines=0, scope=_lock_timeout_hook
        )
        with pytest.raises(TimeoutError):
            await ts_lock_timeout.search_conversation_history(_none_ctx('c1'), 'SECRET_ALPHA')

        # External parent cancellation mid-query runs hook-shielded cleanup before propagating cancellation.
        parent_cancelled_cleanup: list[str] = []
        entered_query = anyio.Event()

        class _BlockingSearchSource:
            async def search(
                self,
                query: str,
                *,
                conversation_id: str | None,
                run_id: str | None,
                limit: int,
                context_lines: int,
            ) -> Sequence[HistoryMatch]:
                entered_query.set()
                await anyio.sleep_forever()
                return []  # pragma: no cover

        @asynccontextmanager
        async def _parent_cancel_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            try:
                yield HistoryAccess(scope='all')
            finally:
                with anyio.CancelScope(shield=True):
                    await anyio.lowlevel.checkpoint()
                    parent_cancelled_cleanup.append('cleaned_on_parent_cancel')

        ts_parent_cancel = ConversationSearchToolset[None](
            _BlockingSearchSource(), tool_id='parent-cancel', max_matches=5, context_lines=0, scope=_parent_cancel_hook
        )
        with anyio.CancelScope() as parent_scope:

            async def _cancel_parent() -> None:
                await entered_query.wait()
                parent_scope.cancel()

            async with anyio.create_task_group() as tg:
                tg.start_soon(ts_parent_cancel.search_conversation_history, _none_ctx('c1'), 'needle')
                tg.start_soon(_cancel_parent)
        assert parent_scope.cancelled_caught
        assert parent_cancelled_cleanup == ['cleaned_on_parent_cancel']

        # Native `asyncio.Task.cancel()` during a blocked query propagates `CancelledError`.
        asyncio_entered = asyncio.Event()

        class _BlockingPlainSource:
            async def list_runs(self) -> list[RunRecord]:
                asyncio_entered.set()
                await asyncio.Future[None]()
                return []  # pragma: no cover

            async def run_history(self, *, run_id: str) -> list[ModelMessage]:
                return []  # pragma: no cover

        ts_asyncio_cancel = ConversationSearchToolset[None](
            _BlockingPlainSource(), tool_id='asyncio-cancel', max_matches=5, context_lines=0, scope=_parent_cancel_hook
        )
        task = asyncio.create_task(ts_asyncio_cancel.search_conversation_history(_none_ctx('c1'), 'needle'))
        await asyncio_entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert parent_cancelled_cleanup == ['cleaned_on_parent_cancel', 'cleaned_on_parent_cancel']

        # Failed `__aexit__` discards the query result and propagates the error.
        ts_raise_exit = ConversationSearchToolset[None](
            source,
            tool_id='raise-exit',
            max_matches=5,
            context_lines=0,
            scope=lambda _ctx: _RaisingExitCM(HistoryAccess(scope='all'), RuntimeError('membership version changed')),
        )
        with pytest.raises(RuntimeError, match='membership version changed'):
            await ts_raise_exit.search_conversation_history(_none_ctx('c1'), 'SECRET_ALPHA')

        # Hook error in `__aenter__` propagates cleanly (never falls back to static scope).
        @asynccontextmanager
        async def _failing_enter(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            raise RuntimeError('db pool unavailable')
            yield HistoryAccess(scope='all')  # pragma: no cover

        ts_fail_enter = ConversationSearchToolset[None](
            source, tool_id='fail-enter', max_matches=5, context_lines=0, scope=_failing_enter
        )
        with pytest.raises(RuntimeError, match='db pool unavailable'):
            await ts_fail_enter.search_conversation_history(_none_ctx('c1'), 'SECRET_ALPHA')

    async def test_query_timeout_propagates_cleanup_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr('pydantic_ai_harness.conversation_search._toolset.SEARCH_DEADLINE_SECONDS', 0)

        @asynccontextmanager
        async def _failing_cleanup_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            try:
                yield HistoryAccess(scope='all')
            finally:
                raise RuntimeError('cleanup error')

        ts_fail_cleanup = ConversationSearchToolset[None](
            _YieldingPlainSource(), tool_id='fail-rb', max_matches=5, context_lines=0, scope=_failing_cleanup_hook
        )
        with pytest.raises(RuntimeError, match='cleanup error'):
            await ts_fail_cleanup.search_conversation_history(_none_ctx('c1'), 'needle')

    async def test_hook_suppressing_query_exception_raises_user_error(self) -> None:
        class _BrokenSource:
            async def list_runs(self) -> list[RunRecord]:
                raise RuntimeError('boom')

            async def run_history(self, *, run_id: str) -> list[ModelMessage]:
                return []  # pragma: no cover

        ts_suppress_err = ConversationSearchToolset[None](
            _BrokenSource(),
            tool_id='sup-err',
            max_matches=5,
            context_lines=0,
            scope=lambda _ctx: _SuppressingCM(HistoryAccess(scope='all')),
        )
        with pytest.raises(UserError, match='suppressed an exception without returning a result'):
            await ts_suppress_err.search_conversation_history(_none_ctx('c1'), 'needle')

    async def test_self_cancelling_hook_absorbing_operate_raises_user_error(self) -> None:
        @asynccontextmanager
        async def _self_cancelling_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            with anyio.move_on_after(0):
                yield HistoryAccess(scope='all')

        ts_self_cancel = ConversationSearchToolset[None](
            _YieldingPlainSource(), tool_id='self-cancel', max_matches=5, context_lines=0, scope=_self_cancelling_hook
        )
        with pytest.raises(UserError, match='suppressed an exception without returning a result'):
            await ts_self_cancel.search_conversation_history(_none_ctx('c1'), 'needle')

    async def test_dynamic_scope_runs_inside_durable_operation_and_skips_hook_on_replay(self) -> None:
        store = InMemoryConversationStore()
        ts0 = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
        await store.save(
            Conversation(
                conversation_id='c1',
                messages=[
                    ModelRequest(parts=[UserPromptPart('DURABLE_NEEDLE question', timestamp=ts0)], timestamp=ts0),
                    ModelResponse(parts=[TextPart('DURABLE_NEEDLE answer')], timestamp=ts0),
                ],
            ),
            scope='ada',
        )
        hook_calls: list[str] = []

        @asynccontextmanager
        async def _hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            hook_calls.append('entered')
            yield HistoryAccess(scope='all')

        def _search_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
                return ModelResponse(parts=[TextPart(last.parts[-1].model_response_str())])
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'DURABLE_NEEDLE'})])

        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        durability = RecordingDurability()
        agent = Agent(
            FunctionModel(_search_model),
            deps_type=None,
            name='dyn_agent',
            capabilities=[
                ConversationSearch(source, scope=_hook),
                durability,
            ],
        )
        first = await agent.run('find durable needle')
        assert 'Scope: all in-scope conversations.' in first.output
        assert 'DURABLE_NEEDLE answer' in first.output
        assert hook_calls == ['entered']
        assert 'dyn_agent__capability__conversation_search.search' in [name for name, _ in durability.calls]

        # On replay, the journaled value returns directly without entering the hook.
        replay_durability = RecordingDurability(
            journal={
                'dyn_agent__capability__conversation_search.search': {
                    'value': 'Scope: all in-scope conversations.\n\nReplayed result.',
                    'usage_delta': {},
                }
            }
        )
        replay_agent = Agent(
            FunctionModel(_search_model),
            deps_type=None,
            name='dyn_agent',
            capabilities=[
                ConversationSearch(source, scope=_hook),
                replay_durability,
            ],
        )
        replayed = await replay_agent.run('find durable needle')
        assert 'Replayed result.' in replayed.output
        assert hook_calls == ['entered']

    async def test_hook_holding_anyio_task_group_across_yield_on_success(self) -> None:
        store = InMemoryConversationStore()
        await _seed_conversations(store)
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        cleanup_log: list[str] = []

        @asynccontextmanager
        async def _task_group_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            try:
                async with anyio.create_task_group() as tg:
                    tg.start_soon(anyio.sleep_forever)
                    try:
                        yield HistoryAccess(scope='all')
                    finally:
                        tg.cancel_scope.cancel()
            finally:
                await anyio.lowlevel.checkpoint()
                cleanup_log.append('tg_cleaned')

        ts_tg = ConversationSearchToolset[None](
            source, tool_id='tg-hook', max_matches=5, context_lines=0, scope=_task_group_hook
        )
        assert 'SECRET_ALPHA' in await ts_tg.search_conversation_history(_none_ctx('c1'), 'SECRET_ALPHA')
        assert cleanup_log == ['tg_cleaned']

    async def test_hook_holding_anyio_task_group_across_yield_on_query_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr('pydantic_ai_harness.conversation_search._toolset.SEARCH_DEADLINE_SECONDS', 0)
        cleanup_log: list[str] = []

        @asynccontextmanager
        async def _task_group_hook(ctx: RunContext[None]) -> AsyncGenerator[HistoryAccess]:
            try:
                async with anyio.create_task_group() as tg:
                    tg.start_soon(anyio.sleep_forever)
                    try:
                        yield HistoryAccess(scope='all')
                    finally:
                        tg.cancel_scope.cancel()
            finally:
                await anyio.lowlevel.checkpoint()
                cleanup_log.append('tg_cleaned')

        ts_tg_timeout = ConversationSearchToolset[None](
            _YieldingPlainSource(), tool_id='tg-to', max_matches=5, context_lines=0, scope=_task_group_hook
        )
        assert 'The search stopped after 0 seconds' in await ts_tg_timeout.search_conversation_history(
            _none_ctx('c1'), 'needle'
        )
        assert cleanup_log == ['tg_cleaned']

    async def test_static_scope_keeps_long_run_scope_notice_unclipped(self) -> None:
        store = InMemoryConversationStore()
        await _seed_conversations(store)
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        long_static_notice = 'STATIC_NOTICE_' + ('x' * 1_500) + '_END'
        static_noticed = _NoticedRunScopedSource(
            source, notice=long_static_notice, lock_state=[False], observed_in_lock=[]
        )
        ts_static = ConversationSearchToolset[None](
            static_noticed, tool_id='static-notice', max_matches=5, context_lines=0, scope='all'
        )
        static_out = await ts_static.search_conversation_history(_none_ctx('c1'), 'SECRET_ALPHA')
        assert long_static_notice in static_out

    async def test_concurrent_multi_tenant_agent_runs_isolate_history_via_scope_hook(self) -> None:
        """One shared `Agent` with a `scope` hook reading `ctx.deps` isolates tenants under concurrent `asyncio.gather`."""
        store = InMemoryConversationStore()
        ts0 = datetime(2026, 11, 18, 9, 0, tzinfo=UTC)
        await store.save(
            Conversation(
                conversation_id='ada-chat',
                messages=[
                    ModelRequest(parts=[UserPromptPart('PROJECT_TOKEN ADA_ONLY_SECRET', timestamp=ts0)], timestamp=ts0),
                    ModelResponse(parts=[TextPart('Ada private notes ADA_ONLY_SECRET.')], timestamp=ts0),
                ],
            ),
            scope='ada',
        )
        await store.save(
            Conversation(
                conversation_id='bob-chat',
                messages=[
                    ModelRequest(parts=[UserPromptPart('PROJECT_TOKEN BOB_ONLY_SECRET', timestamp=ts0)], timestamp=ts0),
                    ModelResponse(parts=[TextPart('Bob private notes BOB_ONLY_SECRET.')], timestamp=ts0),
                ],
            ),
            scope='bob',
        )
        await store.save(
            Conversation(
                conversation_id='carol-current',
                messages=[
                    ModelRequest(
                        parts=[UserPromptPart('PROJECT_TOKEN CAROL_CURRENT_SECRET', timestamp=ts0)], timestamp=ts0
                    ),
                    ModelResponse(parts=[TextPart('Carol current thread CAROL_CURRENT_SECRET.')], timestamp=ts0),
                ],
            ),
            scope='carol',
        )
        await store.save(
            Conversation(
                conversation_id='carol-other',
                messages=[
                    ModelRequest(
                        parts=[UserPromptPart('PROJECT_TOKEN CAROL_OTHER_SECRET', timestamp=ts0)], timestamp=ts0
                    ),
                    ModelResponse(parts=[TextPart('Carol other thread CAROL_OTHER_SECRET.')], timestamp=ts0),
                ],
            ),
            scope='carol',
        )

        @asynccontextmanager
        async def _tenant_hook(ctx: RunContext[_AccessDeps]) -> AsyncGenerator[HistoryAccess]:
            # Interleave concurrent runs while deciding per-call access from `ctx.deps`.
            await anyio.lowlevel.checkpoint()
            if ctx.deps.mode == 'none':
                yield HistoryAccess(scope='none')
                return
            scope = 'conversation' if ctx.deps.mode == 'conversation' else 'all'
            yield HistoryAccess(
                scope=scope,
                source=ConversationStoreHistorySource[_AccessDeps](store, conversation_scope=ctx.deps.tenant),
            )

        def _recall_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tool_returns = [
                part.model_response_str()
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart)
            ]
            if not tool_returns:
                return ModelResponse(
                    parts=[
                        ToolCallPart('search_conversation_history', {'query': 'PROJECT_TOKEN'}),
                        ToolCallPart('browse_conversation_history', {}),
                    ]
                )
            if len(tool_returns) == 2:
                ref_match = _REF_RE.search(tool_returns[0])
                if ref_match is not None:
                    return ModelResponse(parts=[ToolCallPart('read_conversation_history', {'ref': ref_match.group(1)})])
            return ModelResponse(parts=[TextPart('\n===\n'.join(tool_returns))])

        default_source = ConversationStoreHistorySource[_AccessDeps](store, conversation_scope='unused-default')
        shared_agent = Agent(
            FunctionModel(_recall_model),
            deps_type=_AccessDeps,
            capabilities=[ConversationSearch(default_source, scope=_tenant_hook, allow_read=True, allow_browse=True)],
        )

        ada_res, bob_res, carol_res, denied_res = await asyncio.gather(
            shared_agent.run('recall', deps=_AccessDeps(mode='all', tenant='ada'), conversation_id='ada-new'),
            shared_agent.run('recall', deps=_AccessDeps(mode='all', tenant='bob'), conversation_id='bob-new'),
            shared_agent.run(
                'recall', deps=_AccessDeps(mode='conversation', tenant='carol'), conversation_id='carol-current'
            ),
            shared_agent.run('recall', deps=_AccessDeps(mode='none', tenant='ada'), conversation_id='ada-chat'),
        )

        assert 'ADA_ONLY_SECRET' in ada_res.output
        assert 'BOB_ONLY_SECRET' not in ada_res.output
        assert 'CAROL_CURRENT_SECRET' not in ada_res.output
        assert 'CAROL_OTHER_SECRET' not in ada_res.output

        assert 'BOB_ONLY_SECRET' in bob_res.output
        assert 'ADA_ONLY_SECRET' not in bob_res.output
        assert 'CAROL_CURRENT_SECRET' not in bob_res.output

        assert 'CAROL_CURRENT_SECRET' in carol_res.output
        assert 'CAROL_OTHER_SECRET' not in carol_res.output
        assert 'ADA_ONLY_SECRET' not in carol_res.output
        assert 'BOB_ONLY_SECRET' not in carol_res.output

        assert denied_res.output.count('Conversation history is not available here.') == 2
        assert 'ADA_ONLY_SECRET' not in denied_res.output

    @pytest.mark.parametrize('include_content', [False, True])
    async def test_dynamic_scope_annotates_execute_tool_span_regardless_of_content_capture(
        self, include_content: bool
    ) -> None:
        store = InMemoryConversationStore()
        await _seed_conversations(store)
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))

        @asynccontextmanager
        async def _hook(ctx: RunContext[_AccessDeps]) -> AsyncGenerator[HistoryAccess]:
            if ctx.deps.mode == 'none':
                yield HistoryAccess(scope='none')
            elif ctx.deps.mode == 'conversation':
                yield HistoryAccess(scope='conversation')
            else:
                yield HistoryAccess(scope='all')

        def _call_all_three(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = [
                part.model_response_str()
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart)
            ]
            if not returns:
                return ModelResponse(
                    parts=[
                        ToolCallPart('search_conversation_history', {'query': 'SECRET_ALPHA'}),
                        ToolCallPart('browse_conversation_history', {}),
                    ]
                )
            if len(returns) == 2:
                ref_match = _REF_RE.search(returns[0])
                ref = (
                    ref_match.group(1)
                    if ref_match is not None
                    else 'eyJ2IjoxLCJrIjoiY3MiLCJjIjoiYzEiLCJlIjoiZTEiLCJkIjoiYXJvdW5kIn0'
                )
                return ModelResponse(parts=[ToolCallPart('read_conversation_history', {'ref': ref})])
            return ModelResponse(parts=[TextPart('done')])

        source = ConversationStoreHistorySource[_AccessDeps](store, conversation_scope='ada')
        agent = Agent(
            FunctionModel(_call_all_three),
            deps_type=_AccessDeps,
            capabilities=[
                Instrumentation(InstrumentationSettings(tracer_provider=provider, include_content=include_content)),
                ConversationSearch(source, scope=_hook, allow_read=True, allow_browse=True),
            ],
        )

        for mode in ('all', 'conversation', 'none'):
            exporter.clear()
            await agent.run('recall', deps=_AccessDeps(mode=mode), conversation_id='shared-thread')
            tool_spans = [s for s in exporter.get_finished_spans() if s.name.startswith('execute_tool')]
            assert len(tool_spans) == 3
            assert [(s.attributes or {}).get('pydantic_ai.conversation_search.scope') for s in tool_spans] == [
                mode,
                mode,
                mode,
            ]

    @pytest.mark.parametrize('through_toolset_capability', [False, True])
    async def test_a_toolset_registered_on_its_own_annotates_execute_tool_span(
        self, through_toolset_capability: bool
    ) -> None:
        store = InMemoryConversationStore()
        await _seed_conversations(store)
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))

        @asynccontextmanager
        async def _hook(ctx: RunContext[_AccessDeps]) -> AsyncGenerator[HistoryAccess]:
            if ctx.deps.mode == 'none':
                yield HistoryAccess(scope='none')
            elif ctx.deps.mode == 'conversation':
                yield HistoryAccess(scope='conversation')
            else:
                yield HistoryAccess(scope='all')

        def _call_all_three(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = [
                part.model_response_str()
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart)
            ]
            if not returns:
                return ModelResponse(
                    parts=[
                        ToolCallPart('search_conversation_history', {'query': 'SECRET_ALPHA'}),
                        ToolCallPart('browse_conversation_history', {}),
                    ]
                )
            if len(returns) == 2:
                ref_match = _REF_RE.search(returns[0])
                ref = (
                    ref_match.group(1)
                    if ref_match is not None
                    else 'eyJ2IjoxLCJrIjoiY3MiLCJjIjoiYzEiLCJlIjoiZTEiLCJkIjoiYXJvdW5kIn0'
                )
                return ModelResponse(parts=[ToolCallPart('read_conversation_history', {'ref': ref})])
            return ModelResponse(parts=[TextPart('done')])

        toolset = ConversationSearchToolset[_AccessDeps](
            ConversationStoreHistorySource[_AccessDeps](store, conversation_scope='ada'),
            tool_id='standalone-scope-span',
            max_matches=5,
            context_lines=0,
            scope=_hook,
            allow_read=True,
            allow_browse=True,
        )
        agent = Agent(
            FunctionModel(_call_all_three),
            deps_type=_AccessDeps,
            capabilities=[
                Instrumentation(InstrumentationSettings(tracer_provider=provider, include_content=False)),
                *([Toolset[_AccessDeps](toolset)] if through_toolset_capability else []),
            ],
            toolsets=[] if through_toolset_capability else [toolset],
        )

        for mode in ('all', 'conversation', 'none'):
            exporter.clear()
            await agent.run('recall', deps=_AccessDeps(mode=mode), conversation_id='shared-thread')
            tool_spans = [s for s in exporter.get_finished_spans() if s.name.startswith('execute_tool')]
            assert len(tool_spans) == 3
            assert [(s.attributes or {}).get('pydantic_ai.conversation_search.scope') for s in tool_spans] == [
                mode,
                mode,
                mode,
            ]
