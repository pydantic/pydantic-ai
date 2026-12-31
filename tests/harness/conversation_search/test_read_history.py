"""Tests for `read_conversation_history` on `ConversationSearch`."""

from __future__ import annotations

import base64
import html
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import PrefixTools, PrepareTools
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StatePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import ConversationSearch, StepPersistence, ToolOutputLimits
from pydantic_ai_harness.conversation_search import (
    CONVERSATION_READ_KIND,
    CONVERSATION_SEARCH_KIND,
    ConversationSearchToolset,
    ConversationStoreHistorySource,
    HistoryMatch,
    LogfireHistorySource,
    RunScope,
    SnapshotHistorySource,
    SqliteIndexedHistorySource,
)
from pydantic_ai_harness.conversation_store import SqliteConversationStore
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, InMemoryStepStore, RunRecord, SqliteStepStore
from pydantic_ai_harness.tool_output_limits import Band, Truncate
from tests.harness._recording_durability import RecordingDurability, SerializedContextDurability

_NOT_FOUND = 'Entry not found or not accessible. Search again if the conversation was compacted or updated.'
_REF_RE = re.compile(r'ref: ([A-Za-z0-9_-]+)')
_NEXT_OFFSET_RE = re.compile(r'Next: `[^`]*part=(\d+), offset=(\d+)\)`')
_DEEP_MATCH_RE = re.compile(
    r'Deep match in (?:message \d+ )?part (\d+) \((\d+) chars\): call `([a-z_]+)\(ref="([A-Za-z0-9_-]+)", part=(\d+), offset=(\d+)\)`'
)


def _ctx(conversation_id: str | None = None, *, messages: list[ModelMessage] | None = None) -> RunContext[None]:
    return RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=messages or [],
        run_step=0,
        conversation_id=conversation_id,
    )


def _encode_json_ref(payload: object) -> str:
    raw = json.dumps(payload, separators=(',', ':')).encode('utf-8')
    return base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')


def _extract_first_ref(rendered: str) -> str:
    match = _REF_RE.search(rendered)
    assert match is not None, f'No ref found in:\n{rendered}'
    return match.group(1)


def _extract_nav_ref(rendered: str, prefix: str) -> str:
    match = re.search(
        rf'^{re.escape(prefix)}[^\n]*read_conversation_history\(ref="([A-Za-z0-9_-]+)"\)', rendered, re.MULTILINE
    )
    assert match is not None, f'No {prefix!r} ref in:\n{rendered}'
    return match.group(1)


def _state(value: str, *, key: str = 'secret') -> StatePart:
    return StatePart(kind='pydantic_ai.state', key=key, content=value, on_change='rewrite')


async def _seed_step_run(
    store: InMemoryStepStore | SqliteStepStore,
    run_id: str,
    messages: list[ModelMessage],
    *,
    conversation_id: str | None = None,
    minute: int = 1,
) -> None:
    await store.register_run(
        RunRecord(
            run_id=run_id,
            conversation_id=conversation_id,
            started_at=datetime(2026, 11, 18, 14, minute, tzinfo=UTC),
        )
    )
    await store.save_snapshot(ContinuableSnapshot(run_id=run_id, step_index=0, messages=messages))


class _FakeLogfireClient:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows
        self.sqls: list[str] = []

    async def query_json_rows(
        self,
        sql: str,
        *,
        min_timestamp: datetime | None = None,
        limit: int | None = None,
        environment: Sequence[str] | None = None,
    ) -> dict[str, object]:
        self.sqls.append(sql)
        # Filter simply by run_id and conversation_id if present in SQL predicates.
        matched: list[dict[str, object]] = []
        for row in self._rows:
            run_id = str(row['run_id'])
            conv_id = row.get('conversation_id')
            if "attributes->>'gen_ai.agent.call.id' = '" in sql and f"'{run_id}'" not in sql:
                continue
            if "attributes->>'gen_ai.conversation.id' = '" in sql and f"'{conv_id}'" not in sql:
                continue
            matched.append(row)
        return {'rows': matched[: limit or len(matched)]}


class _TenantListOnlyHistorySource:
    """Plain `HistorySource` whose tenant boundary lives ONLY in `list_runs()`; `run_history()` does not filter."""

    def __init__(self, allowed_runs: list[RunRecord], histories: Mapping[str, list[ModelMessage]]) -> None:
        self._allowed = allowed_runs
        self._histories = histories
        self.requested_run_ids: list[str] = []

    async def list_runs(self) -> list[RunRecord]:
        return list(self._allowed)

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        self.requested_run_ids.append(run_id)
        return list(self._histories.get(run_id, []))


class TestReadAcrossBackends:
    @pytest.mark.parametrize('search_index', [False, True], ids=['scan', 'sqlite-index'])
    async def test_conversation_store_search_read_scroll_and_title(self, tmp_path: Path, search_index: bool) -> None:
        store = SqliteConversationStore(database=tmp_path / 'chats.db', search_index=search_index)
        t0 = datetime(2026, 11, 18, 14, 0, tzinfo=UTC)
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(f'turn {i} note {"QUARTZ" if i == 6 else "filler"}')], timestamp=t0)
            if i % 2 == 0
            else ModelResponse(parts=[TextPart(f'reply {i} detail')], timestamp=t0)
            for i in range(12)
        ]
        await store.save(Conversation(conversation_id='chat-1', messages=messages), scope='ada')
        await store.update('chat-1', title='Quarterly Ops Review', scope='ada')
        source = ConversationStoreHistorySource[None](store, conversation_scope='ada')
        toolset = ConversationSearchToolset[None](
            source, tool_id='conversation-search', max_matches=5, context_lines=1, scope='all'
        )
        assert 'read_conversation_history' in toolset.tools

        searched = await toolset.search_conversation_history(_ctx(), 'QUARTZ')
        assert 'title: "Quarterly Ops Review"' in searched
        ref = _extract_first_ref(searched)

        page = await toolset.read_conversation_history(_ctx(), ref)
        assert len(page) <= 8_000
        assert 'title: "Quarterly Ops Review"' in page
        assert 'matched 2026-11-18 14:00 UTC' in page
        assert 'messages 4-8' in page
        assert 'Earlier (before message 4):' in page
        assert 'Later (after message 8):' in page

        # Scrolling Earlier does not repeat message 4; reaches start of conversation cleanly.
        earlier_ref = _extract_nav_ref(page, 'Earlier')
        earlier_page = await toolset.read_conversation_history(_ctx(), earlier_ref)
        assert 'messages 0-3' in earlier_page
        assert '(start of this conversation)' in earlier_page
        assert 'turn 4 note' not in earlier_page
        assert 'turn 0 note' in earlier_page

        # Scrolling Later does not repeat message 8; reaches end of conversation cleanly.
        later_ref = _extract_nav_ref(page, 'Later')
        later_page = await toolset.read_conversation_history(_ctx(), later_ref)
        assert 'messages 9-11' in later_page
        assert '(end of this conversation)' in later_page
        assert 'turn 8 note' not in later_page
        assert 'reply 11 detail' in later_page

    async def test_snapshot_and_sqlite_indexed_sources_share_refs_and_enforce_rewritten_state(
        self, tmp_path: Path
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'steps.db')
        t0 = datetime(2026, 11, 18, 14, 30, tzinfo=UTC)
        r1_msgs: list[ModelMessage] = [
            ModelRequest(
                parts=[_state('OLDSECRET'), UserPromptPart('the AMBER configuration is 42')],
                timestamp=t0,
            ),
            ModelResponse(parts=[TextPart('confirmed AMBER')], timestamp=t0),
        ]
        r2_msgs: list[ModelMessage] = [
            *r1_msgs,
            ModelRequest(parts=[_state('NEWSECRET'), UserPromptPart('updated secret')], timestamp=t0),
        ]
        await _seed_step_run(store, 'r1', r1_msgs, conversation_id='c1', minute=1)
        await _seed_step_run(store, 'r2', r2_msgs, conversation_id='c1', minute=2)

        snap_ts = ConversationSearchToolset[None](
            SnapshotHistorySource(store), tool_id='snap', max_matches=5, context_lines=0, scope='all'
        )
        fts_ts = ConversationSearchToolset[None](
            SqliteIndexedHistorySource(store), tool_id='fts', max_matches=5, context_lines=0, scope='all'
        )
        snap_ref = _extract_first_ref(await snap_ts.search_conversation_history(_ctx(), 'configuration'))
        fts_ref = _extract_first_ref(await fts_ts.search_conversation_history(_ctx(), 'configuration'))
        assert snap_ref == fts_ref

        for ts in (snap_ts, fts_ts):
            page = await ts.read_conversation_history(_ctx(), snap_ref)
            assert 'the AMBER configuration is 42' in page
            assert 'OLDSECRET' not in page
            # Rewritten part 0 is hidden; stable part 1 stays readable directly.
            assert await ts.read_conversation_history(_ctx(), snap_ref, part=0) == _NOT_FOUND
            part1 = await ts.read_conversation_history(_ctx(), snap_ref, part=1)
            assert 'the AMBER configuration is 42' in part1

    async def test_logfire_source_search_and_read_with_new_index_timestamp_rules(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_uuid = '11111111-1111-1111-1111-111111111111'
        rows: list[dict[str, object]] = [
            {
                'run_id': run_uuid,
                'conversation_id': 'c1',
                'start_timestamp': '2026-11-18T14:32:00Z',
                'new_index': 2,
                'messages': json.dumps(
                    [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'inherited OLDER_NEEDLE'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'inherited reply'}]},
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'current FRESH_NEEDLE'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'current reply'}]},
                    ]
                ),
            }
        ]
        clock = [datetime(2026, 11, 18, 14, 32, 0, tzinfo=UTC)]
        monkeypatch.setattr('pydantic_ai.messages._now_utc', lambda: clock[0])

        client = _FakeLogfireClient(rows)
        source = LogfireHistorySource(client, service_name='svc', environment='prod', agents='all')
        toolset = ConversationSearchToolset[None](
            source, tool_id='lf', max_matches=5, context_lines=0, scope='conversation'
        )
        # Direct `source.search(...)` still returns public `HistoryMatch` objects.
        direct = await source.search('FRESH_NEEDLE', conversation_id='c1', run_id=None, limit=5, context_lines=0)
        assert len(direct) == 1 and direct[0].conversation_id == 'c1'

        # Current run message (>= new_index) keeps timestamp; inherited (< new_index) omits it.
        fresh_ref = _extract_first_ref(await toolset.search_conversation_history(_ctx('c1'), 'FRESH_NEEDLE'))
        clock[0] = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)
        fresh_page = await toolset.read_conversation_history(_ctx('c1'), fresh_ref)
        assert 'matched 2026-11-18 14:32 UTC' in fresh_page
        assert 'current FRESH_NEEDLE' in fresh_page

        older_ref = _extract_first_ref(await toolset.search_conversation_history(_ctx('c1'), 'OLDER_NEEDLE'))
        older_page = await toolset.read_conversation_history(_ctx('c1'), older_ref)
        assert 'matched ' not in older_page
        assert 'inherited OLDER_NEEDLE' in older_page

        # Assistant message in Logfire round-trips reliably even when `now_utc()` advances between search and read.
        clock[0] = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)
        asst_ref = _extract_first_ref(await toolset.search_conversation_history(_ctx('c1'), 'current reply'))
        clock[0] = datetime(2026, 12, 5, 18, 30, 0, tzinfo=UTC)
        asst_page = await toolset.read_conversation_history(_ctx('c1'), asst_ref)
        assert 'current reply' in asst_page

        # Verify a rebuilt `ModelResponse` containing a `NativeToolReturnPart` and a `ModelRequest` with a
        # non-timestamped part (`CompactionPart`) produce identical fingerprints regardless of timestamp drift.
        from pydantic_ai.messages import CompactionPart, NativeToolReturnPart

        class _ClockDriftSource:
            async def list_runs(self) -> list[RunRecord]:
                return [RunRecord(run_id='drift-r1', conversation_id='c1')]

            async def run_history(self, *, run_id: str) -> list[ModelMessage]:
                now = clock[0]
                return [
                    ModelRequest(
                        parts=[
                            CompactionPart(content='prior'),
                            UserPromptPart('DRIFT_REQ', timestamp=now),
                        ],
                        timestamp=now,
                    ),
                    ModelResponse(
                        parts=[
                            TextPart('DRIFT_REPLY_HIT'),
                            NativeToolReturnPart(
                                tool_name='web_search',
                                content='native payload',
                                tool_call_id='nt2',
                                timestamp=now,
                            ),
                        ],
                        timestamp=now,
                    ),
                ]

        drift_ts = ConversationSearchToolset[None](
            _ClockDriftSource(), tool_id='drift', max_matches=5, context_lines=0, scope='conversation'
        )
        clock[0] = datetime(2026, 12, 10, 1, 0, 0, tzinfo=UTC)
        drift_req_ref = _extract_first_ref(await drift_ts.search_conversation_history(_ctx('c1'), 'DRIFT_REQ'))
        drift_resp_ref = _extract_first_ref(await drift_ts.search_conversation_history(_ctx('c1'), 'DRIFT_REPLY_HIT'))
        clock[0] = datetime(2026, 12, 20, 23, 59, 0, tzinfo=UTC)
        assert 'DRIFT_REQ' in await drift_ts.read_conversation_history(_ctx('c1'), drift_req_ref)
        assert 'DRIFT_REPLY_HIT' in await drift_ts.read_conversation_history(_ctx('c1'), drift_resp_ref)

        # Verify `_locate` sorts newest-first (`ORDER BY start_timestamp DESC`) and handles tool_return/tool_call round-trips.
        assert any('ORDER BY start_timestamp DESC' in sql for sql in client.sqls)

        # Cross-conversation, non-UUID run_id, unquotable conversation_id, missing row, and stale hash all fail closed.
        assert await toolset.read_conversation_history(_ctx('c2'), fresh_ref) == _NOT_FOUND
        assert await toolset.read_conversation_history(_ctx('bad\\conv'), fresh_ref) == _NOT_FOUND
        bad_uuid_ref = _encode_json_ref({'v': 1, 'k': 'run', 'r': 'not-a-uuid', 'i': 0, 'h': '0' * 16, 'd': 'around'})
        assert await toolset.read_conversation_history(_ctx('c1'), bad_uuid_ref) == _NOT_FOUND
        stale_hash_ref = _encode_json_ref({'v': 1, 'k': 'run', 'r': run_uuid, 'i': 0, 'h': 'f' * 16, 'd': 'around'})
        assert await toolset.read_conversation_history(_ctx('c1'), stale_hash_ref) == _NOT_FOUND
        missing_uuid_ref = _encode_json_ref(
            {'v': 1, 'k': 'run', 'r': '22222222-2222-2222-2222-222222222222', 'i': 0, 'h': '0' * 16, 'd': 'around'}
        )
        assert await toolset.read_conversation_history(_ctx('c1'), missing_uuid_ref) == _NOT_FOUND


class TestReadSecurityAndValidation:
    async def test_forged_refs_across_scopes_tenants_and_sources_fail_closed(self, tmp_path: Path) -> None:
        store = InMemoryConversationStore()
        await store.save(
            Conversation(conversation_id='ada-chat', messages=[ModelRequest(parts=[UserPromptPart('ADA_SECRET')])]),
            scope='ada',
        )
        await store.save(
            Conversation(conversation_id='bob-chat', messages=[ModelRequest(parts=[UserPromptPart('BOB_SECRET')])]),
            scope='bob',
        )
        ada_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='ada',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        bob_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='bob'),
            tool_id='bob',
            max_matches=5,
            context_lines=0,
            scope='conversation',
        )
        ada_ref = _extract_first_ref(await ada_ts.search_conversation_history(_ctx(), 'ADA_SECRET'))
        bob_ref = _extract_first_ref(await bob_ts.search_conversation_history(_ctx('bob-chat'), 'BOB_SECRET'))

        # Cross-tenant ref fails closed with uniform message.
        assert await bob_ts.read_conversation_history(_ctx('ada-chat'), ada_ref) == _NOT_FOUND
        # Cross-conversation under scope='conversation' fails closed.
        assert await bob_ts.read_conversation_history(_ctx('other-chat'), bob_ref) == _NOT_FOUND
        # Missing conversation_id under scope='conversation' fails closed with guidance.
        assert 'Conversation-scoped read needs a conversation id' in await bob_ts.read_conversation_history(
            _ctx(None), bob_ref
        )
        # Missing entry or deleted conversation fails closed.
        bad_entry_ref = _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'ada-chat', 'e': 'no-such-entry', 'd': 'around'})
        assert await ada_ts.read_conversation_history(_ctx(), bad_entry_ref) == _NOT_FOUND
        bad_conv_ref = _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'no-such-conv', 'e': 'e1', 'd': 'around'})
        assert await ada_ts.read_conversation_history(_ctx(), bad_conv_ref) == _NOT_FOUND
        # Cross-kind ref (RunRef sent to ConversationStoreHistorySource) fails closed.
        run_ref = _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r1', 'i': 0, 'h': '0' * 16, 'd': 'around'})
        assert await ada_ts.read_conversation_history(_ctx(), run_ref) == _NOT_FOUND

        # Race where record moves to another scope between `load_entries` and `read_record` fails closed.
        orig_read_record = store.read_record
        calls = 0

        async def _raced_read_record(conversation_id: str) -> Any:
            nonlocal calls
            calls += 1
            rec = await orig_read_record(conversation_id)
            if calls == 2:
                return None
            return rec

        store.read_record = _raced_read_record  # type: ignore[method-assign]
        assert await ada_ts.read_conversation_history(_ctx(), ada_ref) == _NOT_FOUND
        store.read_record = orig_read_record  # type: ignore[method-assign]

        # Tenant filter enforced ONLY in `list_runs()` on a plain `HistorySource` cannot be bypassed by forged `run_id`.
        allowed_run = RunRecord(run_id='r-allowed', conversation_id='c-ada')
        source = _TenantListOnlyHistorySource(
            [allowed_run],
            {
                'r-allowed': [ModelRequest(parts=[UserPromptPart('allowed text')])],
                'r-forbidden': [ModelRequest(parts=[UserPromptPart('TOP_SECRET_OTHER_TENANT')])],
            },
        )
        list_ts = ConversationSearchToolset[None](
            source, tool_id='list-only', max_matches=5, context_lines=0, scope='all'
        )
        forged_run_ref = _encode_json_ref(
            {'v': 1, 'k': 'run', 'r': 'r-forbidden', 'i': 0, 'h': '0' * 16, 'd': 'around'}
        )
        assert await list_ts.read_conversation_history(_ctx(), forged_run_ref) == _NOT_FOUND
        assert 'r-forbidden' not in source.requested_run_ids
        # Cross-kind StoreRef sent to plain HistorySource fails closed.
        assert await list_ts.read_conversation_history(_ctx(), ada_ref) == _NOT_FOUND
        # Stale fingerprint on allowed run fails closed.
        stale_allowed = _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r-allowed', 'i': 0, 'h': 'f' * 16, 'd': 'around'})
        assert await list_ts.read_conversation_history(_ctx(), stale_allowed) == _NOT_FOUND

        # SqliteIndexedHistorySource cross-conversation & cross-kind refs fail closed.
        step_store = SqliteStepStore(database=tmp_path / 'sec.db')
        await _seed_step_run(step_store, 'r1', [ModelRequest(parts=[UserPromptPart('alpha')])], conversation_id='c1')
        fts_ts = ConversationSearchToolset[None](
            SqliteIndexedHistorySource(step_store),
            tool_id='fts-sec',
            max_matches=5,
            context_lines=0,
            scope='conversation',
        )
        fts_ref = _extract_first_ref(await fts_ts.search_conversation_history(_ctx('c1'), 'alpha'))
        assert await fts_ts.read_conversation_history(_ctx('c2'), fts_ref) == _NOT_FOUND
        assert await fts_ts.read_conversation_history(_ctx('c1'), ada_ref) == _NOT_FOUND
        stale_fts = _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r1', 'i': 0, 'h': 'a' * 16, 'd': 'around'})
        assert await fts_ts.read_conversation_history(_ctx('c1'), stale_fts) == _NOT_FOUND

    async def test_unbound_callable_scope_and_mismatched_run_scope_raise_user_error(self) -> None:
        store = InMemoryConversationStore()
        await store.save(
            Conversation(conversation_id='c1', messages=[ModelRequest(parts=[UserPromptPart('hello')])]),
            scope='ada',
        )

        # Callable conversation_scope works through for_run on read.
        def _resolve(ctx: RunContext[str]) -> str:
            return ctx.deps

        scoped_source = ConversationStoreHistorySource[str](store, conversation_scope=_resolve)
        ts = ConversationSearchToolset[str](
            scoped_source, tool_id='scoped', max_matches=5, context_lines=0, scope='all'
        )
        ada_ctx = RunContext[str](deps='ada', model=TestModel(), usage=RunUsage(), messages=[])
        bob_ctx = RunContext[str](deps='bob', model=TestModel(), usage=RunUsage(), messages=[])
        ref = _extract_first_ref(await ts.search_conversation_history(ada_ctx, 'hello'))
        assert 'hello' in await ts.read_conversation_history(ada_ctx, ref)
        assert await ts.read_conversation_history(bob_ctx, ref) == _NOT_FOUND

        # Calling `_locate` directly on an unbound callable source raises UserError.
        class _BypassRunScope(ConversationStoreHistorySource[str]):
            async def for_run(self, ctx: RunContext[str]) -> RunScope:
                return RunScope(self)

        bypass_ts = ConversationSearchToolset[str](
            _BypassRunScope(store, conversation_scope=_resolve),
            tool_id='bypass',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        with pytest.raises(UserError, match='for_run'):
            await bypass_ts.read_conversation_history(ada_ctx, ref)

        # A RunScopedHistorySource returning the wrong kind of source on read raises UserError.
        class _BadRunScope(ConversationStoreHistorySource[str]):
            async def for_run(self, ctx: RunContext[str]) -> RunScope:
                return RunScope(SnapshotHistorySource(InMemoryStepStore()))

        bad_ts = ConversationSearchToolset[str](
            _BadRunScope(store, conversation_scope='ada'), tool_id='bad', max_matches=5, context_lines=0, scope='all'
        )
        with pytest.raises(UserError, match='support `SearchableHistorySource`'):
            await bad_ts.read_conversation_history(ada_ctx, ref)

    async def test_malformed_refs_and_invalid_arguments(self) -> None:
        store = InMemoryConversationStore()
        await store.save(
            Conversation(
                conversation_id='c1',
                messages=[
                    ModelRequest(parts=[UserPromptPart('hello world'), UserPromptPart('')]),
                    ModelResponse(parts=[ThinkingPart('hidden thought')]),
                ],
            ),
            scope='ada',
        )
        ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='val',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        valid_ref = _extract_first_ref(await ts.search_conversation_history(_ctx(), 'hello'))

        bad_refs = [
            '',
            'a',  # len % 4 == 1
            'A' * 1025,  # > MAX_REF_CHARS
            '!!!not-base64!!!',
            base64.urlsafe_b64encode(b'\xff\xfe').decode('ascii').rstrip('='),  # invalid utf-8
            base64.urlsafe_b64encode(b'not-json').decode('ascii').rstrip('='),
            _encode_json_ref({'v': 2, 'k': 'cs', 'c': 'c1', 'e': 'e1', 'd': 'around'}),  # wrong version
            _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'c1', 'e': 'e1', 'd': 'around', 'extra': 1}),  # extra field
            _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r1', 'i': '0', 'h': '0' * 16}),  # strict int violated
            _encode_json_ref({'v': 1, 'k': 'unknown', 'c': 'c1'}),  # unknown discriminator
            _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'c1\x00evil', 'e': 'e1', 'd': 'around'}),  # NUL byte rejected
            _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r1\x00evil', 'i': 0, 'h': '0' * 16}),  # NUL byte rejected
        ]
        for bad in bad_refs:
            assert (await ts.read_conversation_history(_ctx(), bad)).startswith('Malformed ref.')

        assert await ts.read_conversation_history(_ctx(), valid_ref, offset=-1) == '`offset` must be non-negative.'
        assert (
            await ts.read_conversation_history(_ctx(), valid_ref, offset=5)
            == 'Pass `part` alongside `offset` to read a specific part from a character offset.'
        )
        assert await ts.read_conversation_history(_ctx(), valid_ref, part=-1) == _NOT_FOUND
        assert await ts.read_conversation_history(_ctx(), valid_ref, part=99) == _NOT_FOUND
        assert (
            await ts.read_conversation_history(_ctx(), valid_ref, part=0, offset=11)
            == 'Offset 11 is past the end of part 0 (11 chars).'
        )
        # Empty part has no rendered element, so part=1 returns not found.
        assert await ts.read_conversation_history(_ctx(), valid_ref, part=1, offset=0) == _NOT_FOUND
        # Thinking-only message renders placeholder on window read and not-found on part=0.
        entries = await store.load_entries('c1', scope='ada')
        assert entries is not None
        thinking_ref = _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'c1', 'e': entries[1].id, 'd': 'around'})
        assert '[no text content]' in await ts.read_conversation_history(_ctx(), thinking_ref)
        assert await ts.read_conversation_history(_ctx(), thinking_ref, part=0) == _NOT_FOUND


class TestDeepMatchPagingBudgetAndSubclasses:
    async def test_deep_match_hint_and_exact_part_reassembly_within_8000_chars(self) -> None:
        store = InMemoryConversationStore()
        # Include XML characters (`<`, `>`, `&`) and >45k chars to exercise capped jump hints, escaping, and exact reassembly.
        payload = ''.join(f'[line {i:04d} <a&b> payload] ' for i in range(1_900))
        marker_pos = 30_000
        payload = payload[:marker_pos] + ' DEEP_QUASAR_TOKEN ' + payload[marker_pos:]
        assert len(payload) > 48_000

        # Put a rewritten StatePart at part 0 so part 1's index stays 1 (not shifted to 0).
        await store.save(
            Conversation(
                conversation_id='big',
                messages=[
                    ModelRequest(
                        parts=[
                            _state('STALE_VAL'),
                            ToolReturnPart(tool_name='run_ci', content=payload, tool_call_id='c1'),
                        ]
                    ),
                    ModelRequest(parts=[_state('CURRENT_VAL'), UserPromptPart('done')]),
                ],
            ),
            scope='ada',
        )
        ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='big',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        searched = await ts.search_conversation_history(_ctx(), 'DEEP_QUASAR_TOKEN')
        hint_match = _DEEP_MATCH_RE.search(searched)
        assert hint_match is not None, f'Expected deep match hint in:\n{searched}'
        part_idx = int(hint_match.group(1))
        hint_ref = hint_match.group(4)
        hint_offset = int(hint_match.group(6))
        assert part_idx == 1
        assert hint_offset > 15_000

        # Jumping straight to the deep match offset finds the marker in one call, bounded to 8,000 chars.
        jumped = await ts.read_conversation_history(_ctx(), hint_ref, part=part_idx, offset=hint_offset)
        assert len(jumped) <= 8_000
        assert 'DEEP_QUASAR_TOKEN' in jumped
        assert 'Previous: ' in jumped
        assert 'Window: ' in jumped

        # Reading from offset 0 through every `Next:` offset reassembles the exact original payload with zero gaps.
        reassembled: list[str] = []
        offset = 0
        pages = 0
        while True:
            page = await ts.read_conversation_history(_ctx(), hint_ref, part=part_idx, offset=offset)
            assert len(page) <= 8_000
            if offset == 0:
                assert 'further offsets:' in page
            pages += 1
            body = page.split('\n\n', 1)[1]
            inner = re.search(r'<recalled_entry[^>]*>(.*)</recalled_entry>', body, re.DOTALL)
            assert inner is not None
            chunk = inner.group(1)
            if chunk.startswith('[cut] '):
                chunk = chunk[len('[cut] ') :]
            if chunk.endswith(' [cut]'):
                chunk = chunk[: -len(' [cut]')]
            reassembled.append(html.unescape(chunk))
            next_match = _NEXT_OFFSET_RE.search(page)
            if next_match is None:
                break
            next_offset = int(next_match.group(2))
            assert next_offset > offset
            offset = next_offset
        assert pages >= 5
        assert ''.join(reassembled) == payload

        # Window read on the oversized message also stays <= 8,000 chars and emits a part cut hint.
        window = await ts.read_conversation_history(_ctx(), hint_ref)
        assert len(window) <= 8_000
        assert 'Part 1 cut at char ' in window
        assert 'STALE_VAL' not in window

    async def test_many_parts_target_neighbor_stubs_and_oversized_ref_graceful_handling(self) -> None:
        store = InMemoryConversationStore()
        # Message 0: tiny prompt; Message 1: huge neighbor (omitted stub); Message 2: empty thinking neighbor;
        # Message 3: target with 35 parts (>8k total); Message 4: huge right neighbor (fails stub when budget tight).
        many_parts = [UserPromptPart(f'part-{i:02d} ' + 'x' * 350) for i in range(35)]
        await store.save(
            Conversation(
                conversation_id='dense',
                messages=[
                    ModelRequest(parts=[UserPromptPart('tiny opening')]),
                    ModelResponse(parts=[TextPart('HUGE_LEFT ' + 'L' * 8_500)]),
                    ModelResponse(parts=[ThinkingPart('empty neighbor')]),
                    ModelRequest(parts=many_parts),
                    ModelResponse(parts=[ThinkingPart('hidden'), TextPart('short MIXED_PART'), TextPart('M' * 8_500)]),
                    ModelRequest(parts=[UserPromptPart('tail after mixed')]),
                ],
            ),
            scope='ada',
        )
        ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='dense',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        target_ref = _extract_first_ref(await ts.search_conversation_history(_ctx(), 'part-00'))
        page = await ts.read_conversation_history(_ctx(), target_ref)
        assert len(page) <= 8_000
        assert 'omitted: pass `part=' in page

        # Oversized target with hidden ThinkingPart + short TextPart + huge TextPart keeps short part whole and cuts only huge part.
        mixed_ref = _extract_first_ref(await ts.search_conversation_history(_ctx(), 'MIXED_PART'))
        mixed_page = await ts.read_conversation_history(_ctx(), mixed_ref)
        assert len(mixed_page) <= 8_000
        assert 'short MIXED_PART' in mixed_page
        assert 'Part 2 cut at char ' in mixed_page

        # Reading from message 0 hits message 1 as an omitted stub (since message 1 is 8.5k) and skips thinking msg 2.
        m0_ref = _extract_first_ref(await ts.search_conversation_history(_ctx(), 'tiny opening'))
        m0_page = await ts.read_conversation_history(_ctx(), m0_ref)
        assert len(m0_page) <= 8_000
        assert '[message 1 omitted (' in m0_page

        # A conversation_id so long that its encoded ref exceeds MAX_REF_CHARS (1024) gracefully omits `ref:`.
        giant_id = 'c' * 900
        await store.save(
            Conversation(conversation_id=giant_id, messages=[ModelRequest(parts=[UserPromptPart('GIANT_ID_HIT')])]),
            scope='ada',
        )
        giant_searched = await ts.search_conversation_history(_ctx(), 'GIANT_ID_HIT')
        assert 'GIANT_ID_HIT' in giant_searched
        assert 'ref: ' not in giant_searched

        # Exact-boundary StoreRef: `d="after"` (5 chars) fits in 1024 chars while `d="around"`/`"before"` (6 chars) overflows -> None.
        await store.save(
            Conversation(conversation_id='probe', messages=[ModelRequest(parts=[UserPromptPart('probe')])]),
            scope='ada',
        )
        probe_entries = await store.load_entries('probe', scope='ada')
        assert probe_entries is not None
        sample_entry_id = probe_entries[0].id
        base_len = len(
            json.dumps({'v': 1, 'k': 'cs', 'c': '', 'e': sample_entry_id, 'd': 'after'}, separators=(',', ':'))
        )
        exact_conv_id = 'b' * (768 - base_len)
        await store.save(
            Conversation(
                conversation_id=exact_conv_id,
                messages=[
                    ModelRequest(parts=[UserPromptPart('before boundary')]),
                    ModelResponse(parts=[TextPart('boundary target')]),
                    ModelResponse(parts=[TextPart('HUGE_BOUNDARY ' + 'Z' * 8_500)]),
                    ModelRequest(parts=[UserPromptPart('after boundary')]),
                ],
            ),
            scope='ada',
        )
        exact_entries = await store.load_entries(exact_conv_id, scope='ada')
        assert exact_entries is not None
        boundary_ref = _encode_json_ref({'v': 1, 'k': 'cs', 'c': exact_conv_id, 'e': exact_entries[1].id, 'd': 'after'})
        assert len(boundary_ref) == 1024
        b_page = await ts.read_conversation_history(_ctx(), boundary_ref)
        assert 'boundary target' in b_page
        assert '[message 2 omitted (' in b_page and 'call `read_conversation_history' not in b_page
        b_part = await ts.read_conversation_history(_ctx(), boundary_ref, part=0, offset=0)
        assert 'boundary target' in b_part and 'Window: ' not in b_part
        # Reading oversized message 2 with `target_ref is None` truncates cleanly within 8,000 chars without cut hints.
        huge_boundary_ref = _encode_json_ref(
            {'v': 1, 'k': 'cs', 'c': exact_conv_id, 'e': exact_entries[2].id, 'd': 'after'}
        )
        hb_page = await ts.read_conversation_history(_ctx(), huge_boundary_ref)
        assert len(hb_page) <= 8_000 and 'HUGE_BOUNDARY' in hb_page and 'Part 0 cut' not in hb_page

        # Exact-boundary RunRef: `i=5` with `d="after"` fits in 1024 chars, while `later_ref` (`i=10`, 2 digits) overflows -> None.
        step_store = InMemoryStepStore()
        base_run_len = len(
            json.dumps({'v': 1, 'k': 'run', 'r': '', 'i': 5, 'h': '0' * 16, 'd': 'after'}, separators=(',', ':'))
        )
        exact_run_id = 'r' * (768 - base_run_len)
        run_msgs: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(f'msg {i} {"BOUNDARY_RUN_HIT" if i == 5 else "fill"}')])
            for i in range(12)
        ]
        await _seed_step_run(step_store, exact_run_id, run_msgs, conversation_id='c-bound')
        run_ts = ConversationSearchToolset[None](
            SnapshotHistorySource(step_store), tool_id='rbound', max_matches=5, context_lines=0, scope='all'
        )
        # Mint an exact 1024-char `after` ref targeting index 5 (window shows 5-9; `later` at index 10 overflows 1024 -> omitted).
        short_step = InMemoryStepStore()
        await _seed_step_run(short_step, 's', run_msgs, conversation_id='c-bound')
        short_ts = ConversationSearchToolset[None](
            SnapshotHistorySource(short_step), tool_id='sbound', max_matches=5, context_lines=0, scope='all'
        )
        short_ref = _extract_first_ref(await short_ts.search_conversation_history(_ctx(), 'BOUNDARY_RUN_HIT'))
        decoded_short = json.loads(base64.urlsafe_b64decode(short_ref + '=' * ((4 - len(short_ref) % 4) % 4)))
        run_boundary_ref = _encode_json_ref(
            {'v': 1, 'k': 'run', 'r': exact_run_id, 'i': 5, 'h': decoded_short['h'], 'd': 'after'}
        )
        assert len(run_boundary_ref) == 1024
        rb_page = await run_ts.read_conversation_history(_ctx(), run_boundary_ref)
        assert 'messages 5-9' in rb_page
        assert 'Later (' not in rb_page and 'Earlier (' not in rb_page

    async def test_custom_and_overridden_searchable_sources_stay_search_only(self) -> None:
        class _CustomSearchable:
            async def search(
                self,
                query: str,
                *,
                conversation_id: str | None,
                run_id: str | None,
                limit: int,
                context_lines: int,
            ) -> list[HistoryMatch]:
                return [
                    HistoryMatch(
                        messages=[ModelRequest(parts=[UserPromptPart('custom hit')])],
                        conversation_id='c1',
                        run_id='r1',
                    )
                ]

        # Custom class implementing BOTH SearchableHistorySource and HistorySource stays search-only.
        class _DualCustom(_CustomSearchable):
            async def list_runs(self) -> list[RunRecord]:
                return []  # pragma: no cover

            async def run_history(self, *, run_id: str) -> list[ModelMessage]:
                return []  # pragma: no cover

        # Subclass of built-in source overriding `search()` (e.g. redacting results) stays search-only.
        store = InMemoryConversationStore()
        await store.save(
            Conversation(conversation_id='c1', messages=[ModelRequest(parts=[UserPromptPart('secret redaction')])]),
            scope='ada',
        )

        class _RedactingStoreSource(ConversationStoreHistorySource[None]):
            async def search(
                self,
                query: str,
                *,
                conversation_id: str | None,
                run_id: str | None,
                limit: int,
                context_lines: int,
            ) -> list[HistoryMatch]:  # type: ignore[override]
                return [
                    HistoryMatch(
                        messages=[ModelRequest(parts=[UserPromptPart('[REDACTED]')])],
                        conversation_id='c1',
                    )
                ]

        class _RedactingMixin:
            async def search(
                self,
                query: str,
                *,
                conversation_id: str | None,
                run_id: str | None,
                limit: int,
                context_lines: int,
            ) -> list[HistoryMatch]:
                return [
                    HistoryMatch(
                        messages=[ModelRequest(parts=[UserPromptPart('[MIXIN_REDACTED]')])],
                        conversation_id='c1',
                    )
                ]

        class _MixinStoreSource(_RedactingMixin, ConversationStoreHistorySource[None]):
            pass

        for source in (
            _CustomSearchable(),
            _DualCustom(),
            _RedactingStoreSource(store, conversation_scope='ada'),
            _MixinStoreSource(store, conversation_scope='ada'),
        ):
            ts = ConversationSearchToolset[None](source, tool_id='ro', max_matches=5, context_lines=0, scope='all')
            assert 'read_conversation_history' not in ts.tools
            out = await ts.search_conversation_history(_ctx(), 'secret')
            assert 'ref: ' not in out

        # Even if a RunScopedHistorySource returns a subclass overriding `search()`, read fails closed.
        class _SwappingRunScope(ConversationStoreHistorySource[None]):
            async def for_run(self, ctx: RunContext[None]) -> RunScope:
                return RunScope(_RedactingStoreSource(store, conversation_scope='ada'))

        swap_ts = ConversationSearchToolset[None](
            _SwappingRunScope(store, conversation_scope='ada'),
            tool_id='swap',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        out = await swap_ts.search_conversation_history(_ctx(), 'secret')
        assert '[REDACTED]' in out and 'ref: ' not in out
        forged = _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'c1', 'e': 'e1', 'd': 'around'})
        assert await swap_ts.read_conversation_history(_ctx(), forged) == _NOT_FOUND

    async def test_filter_tools_prefix_tools_tool_output_limits_echo_hygiene_and_durability(
        self, tmp_path: Path
    ) -> None:
        store = SqliteConversationStore(database=tmp_path / 'agent.db', search_index=True)
        long_log = 'prefix ' * 700 + 'UNIQUE_BUILD_ERROR_999 ' + 'suffix ' * 700
        await store.save(
            Conversation(
                conversation_id='old-chat',
                messages=[
                    ModelRequest(parts=[UserPromptPart('check ci')]),
                    ModelRequest(parts=[ToolReturnPart(tool_name='ci', content=long_log, tool_call_id='ci1')]),
                ],
            ),
            scope='ada',
        )
        await store.update('old-chat', title='Build Failure', scope='ada')

        # 1. FilterTools hiding read_conversation_history causes search to omit `ref:` and deep-match hints.
        filter_seen: list[str] = []

        def _filter_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
                filter_seen.append(last.parts[-1].model_response_str())
                return ModelResponse(parts=[TextPart('done')])
            assert [t.name for t in info.function_tools] == ['search_conversation_history']
            return ModelResponse(
                parts=[ToolCallPart('search_conversation_history', {'query': 'UNIQUE_BUILD_ERROR_999'})]
            )

        filtered_agent = Agent(
            FunctionModel(_filter_model),
            capabilities=[
                ConversationSearch(ConversationStoreHistorySource[None](store, conversation_scope='ada'), scope='all'),
                PrepareTools(lambda _ctx, defs: [d for d in defs if d.name != 'read_conversation_history']),
            ],
        )
        await filtered_agent.run('find build error')
        assert len(filter_seen) == 1
        assert 'ref: ' not in filter_seen[0]
        assert 'Deep match' not in filter_seen[0]

        # 2. PrefixTools + ToolOutputLimits exemption + durable_operation('read') + read echo exclusion.
        read_returns: list[str] = []
        durability = RecordingDurability()

        def _prefix_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
                content = last.parts[-1].model_response_str()
                if last.parts[-1].tool_name == 'mem_search_conversation_history':
                    hint = _DEEP_MATCH_RE.search(content)
                    assert hint is not None
                    assert hint.group(3) == 'mem_read_conversation_history'
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                'mem_read_conversation_history',
                                {'ref': hint.group(4), 'part': int(hint.group(5)), 'offset': int(hint.group(6))},
                            )
                        ]
                    )
                read_returns.append(content)
                return ModelResponse(parts=[TextPart('verified')])
            return ModelResponse(
                parts=[ToolCallPart('mem_search_conversation_history', {'query': 'UNIQUE_BUILD_ERROR_999'})]
            )

        agent = Agent(
            FunctionModel(_prefix_model),
            name='read-agent',
            capabilities=[
                durability,
                ToolOutputLimits(bands=[Band(over=2_000, action=Truncate(max_chars=400))]),
                PrefixTools(
                    ConversationSearch(
                        ConversationStoreHistorySource[None](store, conversation_scope='ada'), scope='all'
                    ),
                    prefix='mem',
                ),
            ],
        )
        result = await agent.run('find build error')
        assert result.output == 'verified'
        assert len(read_returns) == 1
        # Exempt from ToolOutputLimits(max_chars=400): returns the full read page (> 2,000 chars, <= 8,000 chars).
        assert 2_000 < len(read_returns[0]) <= 8_000
        assert 'mem_read_conversation_history(ref="' in read_returns[0]
        assert 'UNIQUE_BUILD_ERROR_999' in read_returns[0]
        assert any('read' in name for name, _ in durability.calls)

        # Verify tool_kind stamps on saved history and confirm read tool calls/returns do not echo in future searches.
        read_calls = [
            p
            for m in result.all_messages()
            for p in m.parts
            if isinstance(p, ToolCallPart) and p.tool_name == 'mem_read_conversation_history'
        ]
        read_rets = [
            p
            for m in result.all_messages()
            for p in m.parts
            if isinstance(p, ToolReturnPart) and p.tool_name == 'mem_read_conversation_history'
        ]
        assert read_calls and read_calls[0].tool_kind == CONVERSATION_READ_KIND.id
        assert read_rets and read_rets[0].tool_kind == CONVERSATION_READ_KIND.id

        # Save the follow-up conversation (which contains the read return holding UNIQUE_BUILD_ERROR_999) and search it alone.
        await store.save(
            Conversation(conversation_id='new-chat', messages=result.all_messages()),
            scope='ada',
        )
        ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='echo',
            max_matches=5,
            context_lines=0,
            scope='conversation',
        )
        assert (await ts.search_conversation_history(_ctx('new-chat'), 'UNIQUE_BUILD_ERROR_999')).startswith(
            "No matches for 'UNIQUE_BUILD_ERROR_999'"
        )

    async def test_read_deadline_timeout_returns_graceful_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _SlowSource:
            async def list_runs(self) -> list[RunRecord]:
                await anyio.Event().wait()
                return []  # pragma: no cover

            async def run_history(self, *, run_id: str) -> list[ModelMessage]:
                return []  # pragma: no cover

        monkeypatch.setattr(
            'pydantic_ai_harness.conversation_search._toolset.SEARCH_DEADLINE_SECONDS',
            0.01,
        )
        ts = ConversationSearchToolset[None](_SlowSource(), tool_id='slow', max_matches=5, context_lines=0, scope='all')
        ref = _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r1', 'i': 0, 'h': '0' * 16, 'd': 'around'})
        out = await ts.read_conversation_history(_ctx(), ref)
        assert out == 'The history read stopped after 0.01 seconds without finishing.'

    async def test_plain_history_source_deep_match_and_step_persistence_end_to_end(self) -> None:
        store = InMemoryStepStore()
        long_prompt = 'filler ' * 1_000 + 'DEEP_STEP_MARKER ' + 'tail ' * 500
        await _seed_step_run(store, 'r1', [ModelRequest(parts=[UserPromptPart(long_prompt)])], conversation_id='c1')
        ts = ConversationSearchToolset[None](
            SnapshotHistorySource(store), tool_id='step', max_matches=5, context_lines=0, scope='conversation'
        )
        searched = await ts.search_conversation_history(_ctx('c1'), 'DEEP_STEP_MARKER')
        hint = _DEEP_MATCH_RE.search(searched)
        assert hint is not None
        page = await ts.read_conversation_history(
            _ctx('c1'), hint.group(4), part=int(hint.group(5)), offset=int(hint.group(6))
        )
        assert 'DEEP_STEP_MARKER' in page
        assert len(page) <= 8_000
        # Confirm CONVERSATION_SEARCH_KIND & CONVERSATION_READ_KIND are distinct exported kinds.
        assert CONVERSATION_READ_KIND.id != CONVERSATION_SEARCH_KIND.id
        # StepPersistence end-to-end ensures read calls/returns never echo back and PrepareTools hides refs on HistorySource too.
        hidden_seen: list[str] = []

        def _hide_step_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
                hidden_seen.append(last.parts[-1].model_response_str())
                return ModelResponse(parts=[TextPart('ok')])
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'DEEP_STEP_MARKER'})])

        agent = Agent(
            FunctionModel(_hide_step_model),
            capabilities=[
                StepPersistence(store=store),
                ConversationSearch(SnapshotHistorySource(store), scope='conversation'),
                PrepareTools(lambda _ctx, defs: [d for d in defs if d.name != 'read_conversation_history']),
            ],
        )
        assert (await agent.run('hi', conversation_id='c1')).output == 'ok'
        assert len(hidden_seen) == 1 and 'ref: ' not in hidden_seen[0]

    async def test_allow_read_false_budget_hardening_invalid_ids_and_dual_prefixed_instances(self) -> None:
        store = InMemoryConversationStore()
        await store.save(
            Conversation(
                conversation_id='c1',
                messages=[ModelRequest(parts=[UserPromptPart('optout QUARTZ')])],
            ),
            scope='ada',
        )
        # 1. `allow_read=False` disables `read_conversation_history` and omits `ref:`.
        cap_off = ConversationSearch(
            ConversationStoreHistorySource[None](store, conversation_scope='ada'), scope='all', allow_read=False
        )
        ts_off = cap_off.get_toolset()
        assert ts_off is not None and isinstance(ts_off, ConversationSearchToolset)
        assert 'read_conversation_history' not in ts_off.tools
        off_out = await ts_off.search_conversation_history(_ctx(), 'QUARTZ')
        assert 'optout QUARTZ' in off_out and 'ref: ' not in off_out

        # 2. Oversized conversation_id (10k chars) and oversized element attribute (9k-char tool_name) stay <= 8,000 chars.
        step_store = InMemoryStepStore()
        huge_conv_id = 'v' * 10_000
        huge_tool_name = 't' * 9_000
        await _seed_step_run(
            step_store,
            'r-huge-meta',
            [
                ModelRequest(
                    parts=[
                        ToolReturnPart(tool_name=huge_tool_name, content='HUGE_META_NEEDLE value', tool_call_id='c1')
                    ]
                )
            ],
            conversation_id=huge_conv_id,
        )
        meta_ts = ConversationSearchToolset[None](
            SnapshotHistorySource(step_store), tool_id='meta', max_matches=5, context_lines=0, scope='all'
        )
        meta_ref = _extract_first_ref(await meta_ts.search_conversation_history(_ctx(), 'HUGE_META_NEEDLE'))
        meta_window = await meta_ts.read_conversation_history(_ctx(), meta_ref)
        assert len(meta_window) <= 8_000
        assert 'element metadata exceeds the 8000-character read limit' in meta_window
        meta_part = await meta_ts.read_conversation_history(_ctx(), meta_ref, part=0, offset=0)
        assert len(meta_part) <= 8_000
        assert 'element metadata exceeds the 8000-character read limit' in meta_part

        # 3. Invalid empty run_id / conversation_id never crashes search (`ValidationError` -> `ref` omitted).
        bad_id_source = _TenantListOnlyHistorySource(
            [RunRecord(run_id='', conversation_id='c-empty')],
            {'': [ModelRequest(parts=[UserPromptPart('EMPTY_RUN_ID_HIT')])]},
        )
        bad_ts = ConversationSearchToolset[None](
            bad_id_source, tool_id='badid', max_matches=5, context_lines=0, scope='all'
        )
        bad_out = await bad_ts.search_conversation_history(_ctx(), 'EMPTY_RUN_ID_HIT')
        assert 'EMPTY_RUN_ID_HIT' in bad_out and 'ref: ' not in bad_out

        # Also exercise empty conversation_id on store ref minting.
        empty_conv_store = InMemoryConversationStore()
        await empty_conv_store.save(
            Conversation(conversation_id='', messages=[ModelRequest(parts=[UserPromptPart('EMPTY_CONV_HIT')])]),
            scope='ada',
        )
        empty_conv_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](empty_conv_store, conversation_scope='ada'),
            tool_id='emptyconv',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        empty_conv_out = await empty_conv_ts.search_conversation_history(_ctx(), 'EMPTY_CONV_HIT')
        assert 'EMPTY_CONV_HIT' in empty_conv_out and 'ref: ' not in empty_conv_out

        # 4. Two prefixed ConversationSearch instances each route search hints & read nav to their own sibling tool.
        store_a = InMemoryConversationStore()
        store_b = InMemoryConversationStore()
        deep_a = 'pad ' * 1_500 + 'NEEDLE_ALPHA ' + 'end ' * 500
        deep_b = 'pad ' * 1_500 + 'NEEDLE_BETA ' + 'end ' * 500
        await store_a.save(
            Conversation(conversation_id='ca', messages=[ModelRequest(parts=[UserPromptPart(deep_a)])]), scope='ada'
        )
        await store_b.save(
            Conversation(conversation_id='cb', messages=[ModelRequest(parts=[UserPromptPart(deep_b)])]), scope='ada'
        )
        seen_by_tool: dict[str, str] = {}

        def _dual_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
                ret = last.parts[-1]
                content = ret.model_response_str()
                seen_by_tool[ret.tool_name] = content
                if ret.tool_name == 'alpha_search_conversation_history':
                    hint = _DEEP_MATCH_RE.search(content)
                    assert hint is not None and hint.group(3) == 'alpha_read_conversation_history'
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                'alpha_read_conversation_history',
                                {'ref': hint.group(4), 'part': int(hint.group(5)), 'offset': int(hint.group(6))},
                            )
                        ]
                    )
                if ret.tool_name == 'alpha_read_conversation_history':
                    return ModelResponse(
                        parts=[ToolCallPart('beta_search_conversation_history', {'query': 'NEEDLE_BETA'})]
                    )
                if ret.tool_name == 'beta_search_conversation_history':
                    hint = _DEEP_MATCH_RE.search(content)
                    assert hint is not None and hint.group(3) == 'beta_read_conversation_history'
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                'beta_read_conversation_history',
                                {'ref': hint.group(4), 'part': int(hint.group(5)), 'offset': int(hint.group(6))},
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart('both ok')])
            return ModelResponse(parts=[ToolCallPart('alpha_search_conversation_history', {'query': 'NEEDLE_ALPHA'})])

        dual_agent = Agent(
            FunctionModel(_dual_model),
            name='dual-prefix-agent',
            capabilities=[
                SerializedContextDurability(isolated=True),
                PrefixTools(
                    ConversationSearch(
                        ConversationStoreHistorySource[None](store_a, conversation_scope='ada'),
                        scope='all',
                        id='search-a',
                        tool_id='search-a',
                    ),
                    prefix='alpha',
                ),
                PrefixTools(
                    ConversationSearch(
                        ConversationStoreHistorySource[None](store_b, conversation_scope='ada'),
                        scope='all',
                        id='search-b',
                        tool_id='search-b',
                    ),
                    prefix='beta',
                ),
            ],
        )
        res = await dual_agent.run('check both')
        assert res.output == 'both ok'
        assert 'alpha_read_conversation_history(ref="' in seen_by_tool['alpha_read_conversation_history']
        assert 'beta_read_conversation_history(ref="' in seen_by_tool['beta_read_conversation_history']
        assert 'NEEDLE_ALPHA' in seen_by_tool['alpha_read_conversation_history']
        assert 'NEEDLE_BETA' in seen_by_tool['beta_read_conversation_history']

        # 5. Isolated durable activity (`DurableRunContext`: no `tool_manager`, `_tool_names_by_kind` present) falls back to kind lookup.
        from pydantic_ai.durable_exec import DurableRunContext

        iso_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store_a, conversation_scope='ada'),
            tool_id='search-iso',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        captured_serialized: list[dict[str, Any]] = []

        def _iso_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
                return ModelResponse(parts=[TextPart('iso ok')])
            return ModelResponse(parts=[ToolCallPart('capture_ctx', {})])

        iso_agent = Agent(
            FunctionModel(_iso_model),
            name='iso-prefix-agent',
            capabilities=[
                PrefixTools(
                    ConversationSearch(
                        ConversationStoreHistorySource[None](store_a, conversation_scope='ada'),
                        scope='all',
                        id='search-iso',
                        tool_id='search-iso',
                    ),
                    prefix='iso',
                )
            ],
        )

        @iso_agent.tool
        async def capture_ctx(ctx: RunContext[None]) -> str:
            captured_serialized.append(DurableRunContext.serialize_run_context(ctx))
            return 'captured'

        assert (await iso_agent.run('iso check')).output == 'iso ok'
        durable_ctx = DurableRunContext.deserialize_run_context(captured_serialized[0], deps=None)
        iso_out = await iso_ts.search_conversation_history(durable_ctx, 'NEEDLE_ALPHA')
        assert 'iso_read_conversation_history(ref="' in iso_out

        # 6. Deep match hints are capped at 3 per message even when 5 huge parts all match deeply.
        five_parts = [
            ToolReturnPart(
                tool_name=f't{i}', content='pad ' * 1_500 + 'CAPPED_DEEP_TOKEN ' + 'end ' * 200, tool_call_id=f'c{i}'
            )
            for i in range(5)
        ]
        cap_store = InMemoryConversationStore()
        await cap_store.save(
            Conversation(conversation_id='cap', messages=[ModelRequest(parts=five_parts)]), scope='ada'
        )
        cap_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](cap_store, conversation_scope='ada'),
            tool_id='cap',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        cap_out = await cap_ts.search_conversation_history(_ctx(), 'CAPPED_DEEP_TOKEN')
        assert len(_DEEP_MATCH_RE.findall(cap_out)) == 3

        # 7. `PrefixTools` wrapping a `CombinedCapability` (producing a `CombinedToolset`) still resolves sibling read tool.
        from pydantic_ai.capabilities import CombinedCapability

        combo_seen: list[str] = []

        def _combo_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
                combo_seen.append(last.parts[-1].model_response_str())
                return ModelResponse(parts=[TextPart('combo ok')])
            return ModelResponse(parts=[ToolCallPart('grp_search_conversation_history', {'query': 'NEEDLE_ALPHA'})])

        combo_agent = Agent(
            FunctionModel(_combo_model),
            capabilities=[
                PrefixTools(
                    CombinedCapability(
                        [
                            ConversationSearch(
                                ConversationStoreHistorySource[None](store_a, conversation_scope='ada'),
                                scope='all',
                                id='search-combo',
                                tool_id='search-combo',
                            )
                        ]
                    ),
                    prefix='grp',
                )
            ],
        )
        assert (await combo_agent.run('combo check')).output == 'combo ok'
        assert len(combo_seen) == 1 and 'grp_read_conversation_history(ref="' in combo_seen[0]

        # 8. Two differently prefixed `ConversationSearchToolset`s with `tool_id=None` each resolve their own sibling read tool.
        from pydantic_ai.toolsets import PrefixedToolset

        idless_seen: dict[str, str] = {}

        def _idless_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            assert isinstance(last, ModelRequest)
            for part in last.parts:
                if isinstance(part, ToolReturnPart):
                    idless_seen[part.tool_name] = part.model_response_str()
            if 'one_search_conversation_history' not in idless_seen:
                return ModelResponse(
                    parts=[
                        ToolCallPart('one_search_conversation_history', {'query': 'NEEDLE_ALPHA'}),
                        ToolCallPart('two_search_conversation_history', {'query': 'NEEDLE_BETA'}),
                    ]
                )
            return ModelResponse(parts=[TextPart('idless ok')])

        idless_agent = Agent(
            FunctionModel(_idless_model),
            toolsets=[
                PrefixedToolset(
                    ConversationSearchToolset[None](
                        ConversationStoreHistorySource[None](store_a, conversation_scope='ada'),
                        tool_id=None,
                        max_matches=5,
                        context_lines=0,
                        scope='all',
                    ),
                    prefix='one',
                ),
                PrefixedToolset(
                    ConversationSearchToolset[None](
                        ConversationStoreHistorySource[None](store_b, conversation_scope='ada'),
                        tool_id=None,
                        max_matches=5,
                        context_lines=0,
                        scope='all',
                    ),
                    prefix='two',
                ),
            ],
        )
        assert (await idless_agent.run('check idless')).output == 'idless ok'
        assert 'one_read_conversation_history(ref="' in idless_seen['one_search_conversation_history']
        assert 'two_read_conversation_history(ref="' in idless_seen['two_search_conversation_history']
