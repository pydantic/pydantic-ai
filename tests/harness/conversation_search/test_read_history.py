"""Tests for `read_conversation_history` on `ConversationSearch`.

Not VCR tests: these tests pin exact formatting, monotonic `step` numbering, the 8,000-character page budget,
`context_id` system-prompt replacement across read windows, stateless `ref` validation, tenant/scope fail-closed
guards, deep-match hint caps, and `SqliteIndexedHistorySource` index-backed slice reads directly against synthetic
stores and scripted `FunctionModel` runs, none of which require a recorded provider exchange.
"""

from __future__ import annotations

import base64
import contextlib
import html
import json
import re
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import PrefixTools, PrepareTools
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import ConversationRecord, InMemoryConversationStore
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CapabilitySource,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolReturnPart,
    StatePart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UnknownCapabilityPart,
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
    HistoryMatches,
    LogfireHistorySource,
    RunScope,
    SnapshotHistorySource,
    SqliteIndexedHistorySource,
)
from pydantic_ai_harness.conversation_search._fts import (
    _SqliteSearchIndex,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.conversation_store import SqliteConversationStore
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, InMemoryStepStore, RunRecord, SqliteStepStore
from pydantic_ai_harness.tool_output_limits import Band, Truncate
from tests.harness._recording_durability import RecordingDurability, SerializedContextDurability

_NOT_FOUND = 'Entry not found or not accessible. Search again if the conversation was compacted or updated.'
_REF_RE = re.compile(r'ref: ([A-Za-z0-9_-]+)')
_EARLIER_RE = re.compile(r'Earlier \(before message (\d+)\): `read_conversation_history\(ref="([A-Za-z0-9_-]+)"\)`')
_LATER_RE = re.compile(r'Later \(after message (\d+)\): `read_conversation_history\(ref="([A-Za-z0-9_-]+)"\)`')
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
        max_timestamp: datetime | None = None,
        limit: int | None = None,
        environment: str | list[str] | None = None,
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
            source, tool_id='conversation-search', max_matches=5, context_lines=1, scope='all', allow_read=True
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
            SnapshotHistorySource(store), tool_id='snap', max_matches=5, context_lines=0, scope='all', allow_read=True
        )
        fts_ts = ConversationSearchToolset[None](
            SqliteIndexedHistorySource(store),
            tool_id='fts',
            max_matches=5,
            context_lines=0,
            scope='all',
            allow_read=True,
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
            source, tool_id='lf', max_matches=5, context_lines=0, scope='conversation', allow_read=True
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
            _ClockDriftSource(), tool_id='drift', max_matches=5, context_lines=0, scope='conversation', allow_read=True
        )
        clock[0] = datetime(2026, 12, 10, 1, 0, 0, tzinfo=UTC)
        drift_req_ref = _extract_first_ref(await drift_ts.search_conversation_history(_ctx('c1'), 'DRIFT_REQ'))
        drift_resp_ref = _extract_first_ref(await drift_ts.search_conversation_history(_ctx('c1'), 'DRIFT_REPLY_HIT'))
        clock[0] = datetime(2026, 12, 20, 23, 59, 0, tzinfo=UTC)
        assert 'DRIFT_REQ' in await drift_ts.read_conversation_history(_ctx('c1'), drift_req_ref)
        assert 'DRIFT_REPLY_HIT' in await drift_ts.read_conversation_history(_ctx('c1'), drift_resp_ref)

        # Verify `_locate` sorts newest-first (`ORDER BY start_timestamp DESC`) and handles tool_return/tool_call round-trips.
        assert any('ORDER BY start_timestamp DESC' in sql for sql in client.sqls)

        # Cross-conversation, cross-kind ref, non-UUID run_id, unquotable conversation_id, missing row, and stale hash all fail closed.
        assert await toolset.read_conversation_history(_ctx('c2'), fresh_ref) == _NOT_FOUND
        store_ref = _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'c1', 'e': 'e1', 'd': 'around'})
        assert await toolset.read_conversation_history(_ctx('c1'), store_ref) == _NOT_FOUND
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
            allow_read=True,
        )
        bob_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='bob'),
            tool_id='bob',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_read=True,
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

        # Race where record moves to another tenant's scope (or disappears) between `load_entries` and `read_record` fails closed.
        class _RacedRecordStore(InMemoryConversationStore):
            def __init__(self, *, mode: str) -> None:
                super().__init__()
                self._mode = mode
                self.armed = False
                self._reads = 0

            async def read_record(self, conversation_id: str) -> ConversationRecord | None:
                rec = await super().read_record(conversation_id)
                if not self.armed:
                    return rec
                self._reads += 1
                if self._reads == 2 and rec is not None:
                    return replace(rec, scope='bob') if self._mode == 'moved' else None
                return rec

        for race_mode in ('moved', 'missing'):
            raced_store = _RacedRecordStore(mode=race_mode)
            await raced_store.save(
                Conversation(
                    conversation_id='c-ada', messages=[ModelRequest(parts=[UserPromptPart('ADA_SECRET_KEY')])]
                ),
                scope='ada',
            )
            raced_ts = ConversationSearchToolset[None](
                ConversationStoreHistorySource[None](raced_store, conversation_scope='ada'),
                tool_id=f'raced-{race_mode}',
                max_matches=5,
                context_lines=0,
                scope='all',
                allow_read=True,
            )
            raced_ref = _extract_first_ref(await raced_ts.search_conversation_history(_ctx(), 'ADA_SECRET_KEY'))
            raced_store.armed = True
            assert await raced_ts.read_conversation_history(_ctx(), raced_ref) == _NOT_FOUND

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
            source, tool_id='list-only', max_matches=5, context_lines=0, scope='all', allow_read=True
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
            allow_read=True,
        )
        fts_ref = _extract_first_ref(await fts_ts.search_conversation_history(_ctx('c1'), 'alpha'))
        assert await fts_ts.read_conversation_history(_ctx('c2'), fts_ref) == _NOT_FOUND
        assert await fts_ts.read_conversation_history(_ctx('c1'), ada_ref) == _NOT_FOUND
        stale_fts = _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r1', 'i': 0, 'h': 'a' * 16, 'd': 'around'})
        assert await fts_ts.read_conversation_history(_ctx('c1'), stale_fts) == _NOT_FOUND

    async def test_unbound_callable_scope_and_mismatched_run_scope_raise_user_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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
            scoped_source, tool_id='scoped', max_matches=5, context_lines=0, scope='all', allow_read=True
        )
        ada_ctx = RunContext[str](deps='ada', model=TestModel(), usage=RunUsage(), messages=[])
        bob_ctx = RunContext[str](deps='bob', model=TestModel(), usage=RunUsage(), messages=[])
        ref = _extract_first_ref(await ts.search_conversation_history(ada_ctx, 'hello'))
        assert 'hello' in await ts.read_conversation_history(ada_ctx, ref)
        assert await ts.read_conversation_history(bob_ctx, ref) == _NOT_FOUND

        # A `for_run` returning an unbound callable `ConversationStoreHistorySource` raises UserError on read.
        bypass_source = ConversationStoreHistorySource[str](store, conversation_scope=_resolve)

        async def _return_unbound(_ctx: RunContext[str]) -> RunScope:
            return RunScope(scoped_source)

        monkeypatch.setattr(bypass_source, 'for_run', _return_unbound)
        bypass_ts = ConversationSearchToolset[str](
            bypass_source, tool_id='bypass', max_matches=5, context_lines=0, scope='all', allow_read=True
        )
        with pytest.raises(UserError, match='for_run'):
            await bypass_ts.read_conversation_history(ada_ctx, ref)

        # A `for_run` returning the wrong kind of source on read raises UserError.
        bad_source = ConversationStoreHistorySource[str](store, conversation_scope='ada')

        async def _return_wrong_kind(_ctx: RunContext[str]) -> RunScope:
            return RunScope(SnapshotHistorySource(InMemoryStepStore()))

        monkeypatch.setattr(bad_source, 'for_run', _return_wrong_kind)
        bad_ts = ConversationSearchToolset[str](
            bad_source, tool_id='bad', max_matches=5, context_lines=0, scope='all', allow_read=True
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
            allow_read=True,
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
            allow_read=True,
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
            allow_read=True,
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
            SnapshotHistorySource(step_store),
            tool_id='rbound',
            max_matches=5,
            context_lines=0,
            scope='all',
            allow_read=True,
        )
        # Mint an exact 1024-char `after` ref targeting index 5 (window shows 5-9; `later` at index 10 overflows 1024 -> omitted).
        short_step = InMemoryStepStore()
        await _seed_step_run(short_step, 's', run_msgs, conversation_id='c-bound')
        short_ts = ConversationSearchToolset[None](
            SnapshotHistorySource(short_step),
            tool_id='sbound',
            max_matches=5,
            context_lines=0,
            scope='all',
            allow_read=True,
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

    async def test_custom_and_overridden_searchable_sources_reject_allow_read_and_stay_search_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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
            ) -> HistoryMatches:
                return HistoryMatches(
                    [
                        HistoryMatch(
                            messages=[ModelRequest(parts=[UserPromptPart('[REDACTED]')])],
                            conversation_id='c1',
                        )
                    ],
                    searched_messages=1,
                    total_messages=1,
                )

        class _MixinStoreSource(ConversationStoreHistorySource[None]):
            async def search(
                self,
                query: str,
                *,
                conversation_id: str | None,
                run_id: str | None,
                limit: int,
                context_lines: int,
            ) -> HistoryMatches:
                return HistoryMatches(
                    [
                        HistoryMatch(
                            messages=[ModelRequest(parts=[UserPromptPart('[MIXIN_REDACTED]')])],
                            conversation_id='c1',
                        )
                    ],
                    searched_messages=1,
                    total_messages=1,
                )

        class _RedactingFtsSource(SqliteIndexedHistorySource):
            async def search(
                self,
                query: str,
                *,
                conversation_id: str | None,
                run_id: str | None,
                limit: int,
                context_lines: int,
                conversation_ids: Collection[str] | None = None,
            ) -> list[HistoryMatch]:
                return [
                    HistoryMatch(
                        messages=[ModelRequest(parts=[UserPromptPart('[MIXIN_REDACTED]')])],
                        conversation_id='c1',
                    )
                ]

        class _RedactingLogfireSource(LogfireHistorySource):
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

        class _SilentSubStoreSource(ConversationStoreHistorySource[None]):
            pass

        forged = _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'c1', 'e': 'e1', 'd': 'around'})
        for source in (
            _CustomSearchable(),
            _DualCustom(),
            _RedactingStoreSource(store, conversation_scope='ada'),
            _MixinStoreSource(store, conversation_scope='ada'),
            _SilentSubStoreSource(store, conversation_scope='ada'),
            _RedactingFtsSource(SqliteStepStore(database=':memory:')),
            _RedactingLogfireSource(_FakeLogfireClient([]), service_name='svc', environment='prod', agents='all'),
        ):
            name = type(source).__name__
            with pytest.raises(UserError, match=name):
                ConversationSearch(source, scope='all', allow_read=True)
            with pytest.raises(UserError, match=name):
                ConversationSearchToolset[None](
                    source, tool_id='ro', max_matches=5, context_lines=0, scope='all', allow_read=True
                )
            # Default `allow_read=False` works search-only, and direct `read_conversation_history` calls refuse.
            ts = ConversationSearchToolset[None](source, tool_id='ro', max_matches=5, context_lines=0, scope='all')
            assert 'read_conversation_history' not in ts.tools
            out = await ts.search_conversation_history(_ctx(), 'secret')
            assert 'ref: ' not in out
            with pytest.raises(UserError, match='allow_read=True'):
                await ts.read_conversation_history(_ctx(), forged)

        # Even if `for_run` returns a subclass overriding `search()`, search and read both fail closed.
        swap_source = ConversationStoreHistorySource[None](store, conversation_scope='ada')

        async def _return_redacting(_ctx: RunContext[None]) -> RunScope:
            return RunScope(_RedactingStoreSource(store, conversation_scope='ada'))

        monkeypatch.setattr(swap_source, 'for_run', _return_redacting)
        swap_ts = ConversationSearchToolset[None](
            swap_source, tool_id='swap', max_matches=5, context_lines=0, scope='all', allow_read=True
        )
        out = await swap_ts.search_conversation_history(_ctx(), 'secret')
        assert '[REDACTED]' in out and 'ref: ' not in out
        assert await swap_ts.read_conversation_history(_ctx(), forged) == _NOT_FOUND

    async def test_prepare_tools_hiding_read_omits_refs_and_deep_hints(self, tmp_path: Path) -> None:
        store = SqliteConversationStore(database=tmp_path / 'filter.db', search_index=True)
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
                ConversationSearch(
                    ConversationStoreHistorySource[None](store, conversation_scope='ada'), scope='all', allow_read=True
                ),
                PrepareTools(lambda _ctx, defs: [d for d in defs if d.name != 'read_conversation_history']),
            ],
        )
        await filtered_agent.run('find build error')
        assert len(filter_seen) == 1
        assert 'ref: ' not in filter_seen[0]
        assert 'Deep match' not in filter_seen[0]

    async def test_prefix_tools_tool_output_limits_exemption_durability_and_echo_hygiene(self, tmp_path: Path) -> None:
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
            name='searcher',
            capabilities=[
                durability,
                ToolOutputLimits(bands=[Band(over=2_000, action=Truncate(max_chars=400))]),
                PrefixTools(
                    ConversationSearch(
                        ConversationStoreHistorySource[None](store, conversation_scope='ada'),
                        scope='all',
                        allow_read=True,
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
        assert 'searcher__capability__conversation_search.read' in [name for name, _ in durability.calls]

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
            allow_read=True,
        )
        assert (await ts.search_conversation_history(_ctx('new-chat'), 'UNIQUE_BUILD_ERROR_999')).startswith(
            "No matches for 'UNIQUE_BUILD_ERROR_999'"
        )

    async def test_read_deadline_timeout_returns_graceful_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _YieldingSource:
            async def list_runs(self) -> list[RunRecord]:
                await anyio.lowlevel.checkpoint()
                return []  # pragma: no cover

            async def run_history(self, *, run_id: str) -> list[ModelMessage]:
                return []  # pragma: no cover

        monkeypatch.setattr(
            'pydantic_ai_harness.conversation_search._toolset.SEARCH_DEADLINE_SECONDS',
            0,
        )
        ts = ConversationSearchToolset[None](
            _YieldingSource(), tool_id='slow', max_matches=5, context_lines=0, scope='all', allow_read=True
        )
        ref = _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r1', 'i': 0, 'h': '0' * 16, 'd': 'around'})
        out = await ts.read_conversation_history(_ctx(), ref)
        assert out == 'The history read stopped after 0 seconds without finishing.'

    async def test_plain_history_source_deep_match_and_step_persistence_end_to_end(self) -> None:
        store = InMemoryStepStore()
        long_prompt = 'filler ' * 1_000 + 'DEEP_STEP_MARKER ' + 'tail ' * 500
        await _seed_step_run(store, 'r1', [ModelRequest(parts=[UserPromptPart(long_prompt)])], conversation_id='c1')
        ts = ConversationSearchToolset[None](
            SnapshotHistorySource(store),
            tool_id='step',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_read=True,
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
                ConversationSearch(SnapshotHistorySource(store), scope='conversation', allow_read=True),
                PrepareTools(lambda _ctx, defs: [d for d in defs if d.name != 'read_conversation_history']),
            ],
        )
        assert (await agent.run('hi', conversation_id='c1')).output == 'ok'
        assert len(hidden_seen) == 1 and 'ref: ' not in hidden_seen[0]

    async def test_allow_read_default_false_preserves_single_tool_surface(self) -> None:
        store = InMemoryConversationStore()
        await store.save(
            Conversation(
                conversation_id='c1',
                messages=[ModelRequest(parts=[UserPromptPart('optout QUARTZ')])],
            ),
            scope='ada',
        )
        cap_default: ConversationSearch[None] = ConversationSearch(
            ConversationStoreHistorySource[None](store, conversation_scope='ada'), scope='all'
        )
        ts_default = cap_default.get_toolset()
        assert isinstance(ts_default, ConversationSearchToolset)
        assert 'read_conversation_history' not in ts_default.tools
        direct_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='default-direct',
            max_matches=5,
            context_lines=0,
            scope='all',
        )
        default_out = await direct_ts.search_conversation_history(_ctx(), 'QUARTZ')
        assert 'optout QUARTZ' in default_out and 'ref: ' not in default_out
        with pytest.raises(UserError, match='allow_read=True'):
            await direct_ts.read_conversation_history(
                _ctx(), _encode_json_ref({'v': 1, 'k': 'cs', 'c': 'c1', 'e': 'e1', 'd': 'around'})
            )

    async def test_oversized_ids_and_metadata_stay_within_read_budget(self) -> None:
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
            SnapshotHistorySource(step_store),
            tool_id='meta',
            max_matches=5,
            context_lines=0,
            scope='all',
            allow_read=True,
        )
        meta_ref = _extract_first_ref(await meta_ts.search_conversation_history(_ctx(), 'HUGE_META_NEEDLE'))
        meta_window = await meta_ts.read_conversation_history(_ctx(), meta_ref)
        assert len(meta_window) <= 8_000
        assert 'element metadata exceeds the 8000-character read limit' in meta_window
        meta_part = await meta_ts.read_conversation_history(_ctx(), meta_ref, part=0, offset=0)
        assert len(meta_part) <= 8_000
        assert 'element metadata exceeds the 8000-character read limit' in meta_part

    async def test_empty_ids_omit_refs_without_failing_search(self) -> None:
        bad_id_source = _TenantListOnlyHistorySource(
            [RunRecord(run_id='', conversation_id='c-empty')],
            {'': [ModelRequest(parts=[UserPromptPart('EMPTY_RUN_ID_HIT')])]},
        )
        bad_ts = ConversationSearchToolset[None](
            bad_id_source, tool_id='badid', max_matches=5, context_lines=0, scope='all', allow_read=True
        )
        bad_out = await bad_ts.search_conversation_history(_ctx(), 'EMPTY_RUN_ID_HIT')
        assert 'EMPTY_RUN_ID_HIT' in bad_out and 'ref: ' not in bad_out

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
            allow_read=True,
        )
        empty_conv_out = await empty_conv_ts.search_conversation_history(_ctx(), 'EMPTY_CONV_HIT')
        assert 'EMPTY_CONV_HIT' in empty_conv_out and 'ref: ' not in empty_conv_out

    async def test_durable_run_context_and_prefixed_isolated_durability_resolve_read_tool(self) -> None:
        store_a = InMemoryConversationStore()
        deep_a = 'pad ' * 1_500 + 'NEEDLE_ALPHA ' + 'end ' * 500
        await store_a.save(
            Conversation(conversation_id='ca', messages=[ModelRequest(parts=[UserPromptPart(deep_a)])]), scope='ada'
        )
        iso_ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store_a, conversation_scope='ada'),
            tool_id='search-iso',
            max_matches=5,
            context_lines=0,
            scope='all',
            allow_read=True,
        )
        captured_serialized: list[dict[str, object]] = []

        def _iso_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1]
            if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
                return ModelResponse(parts=[TextPart('iso ok')])
            return ModelResponse(parts=[ToolCallPart('capture_ctx', {})])

        iso_agent = Agent(
            FunctionModel(_iso_model),
            deps_type=None,
            name='iso-prefix-agent',
            capabilities=[
                PrefixTools(
                    ConversationSearch(
                        ConversationStoreHistorySource[None](store_a, conversation_scope='ada'),
                        scope='all',
                        allow_read=True,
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

        hidden_durable_ctx = DurableRunContext.deserialize_run_context(
            {**captured_serialized[0], '_tool_names_by_kind': {}}, deps=None
        )
        hidden_durable_out = await iso_ts.search_conversation_history(hidden_durable_ctx, 'NEEDLE_ALPHA')
        assert 'NEEDLE_ALPHA' in hidden_durable_out and 'ref: ' not in hidden_durable_out
        valid_ref = _extract_first_ref(await iso_ts.search_conversation_history(_ctx(), 'NEEDLE_ALPHA'))
        hidden_read_out = await iso_ts.read_conversation_history(hidden_durable_ctx, valid_ref)
        assert 'NEEDLE_ALPHA' in hidden_read_out and 'read_conversation_history(ref=' not in hidden_read_out
        hidden_part_out = await iso_ts.read_conversation_history(hidden_durable_ctx, valid_ref, part=0, offset=0)
        assert 'Next:' not in hidden_part_out and 'Window:' not in hidden_part_out

        seen_by_tool: dict[str, str] = {}

        def _prefixed_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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
                return ModelResponse(parts=[TextPart('prefixed ok')])
            return ModelResponse(parts=[ToolCallPart('alpha_search_conversation_history', {'query': 'NEEDLE_ALPHA'})])

        prefixed_agent = Agent(
            FunctionModel(_prefixed_model),
            name='prefixed-read-agent',
            capabilities=[
                SerializedContextDurability(isolated=True),
                PrefixTools(
                    ConversationSearch(
                        ConversationStoreHistorySource[None](store_a, conversation_scope='ada'),
                        scope='all',
                        allow_read=True,
                        id='search-a',
                        tool_id='search-a',
                    ),
                    prefix='alpha',
                ),
            ],
        )
        assert (await prefixed_agent.run('check prefixed')).output == 'prefixed ok'
        assert 'alpha_read_conversation_history(ref="' in seen_by_tool['alpha_read_conversation_history']
        assert 'NEEDLE_ALPHA' in seen_by_tool['alpha_read_conversation_history']

    async def test_deep_match_hints_capped_at_three_per_message(self) -> None:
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
            allow_read=True,
        )
        cap_out = await cap_ts.search_conversation_history(_ctx(), 'CAPPED_DEEP_TOKEN')
        assert len(_DEEP_MATCH_RE.findall(cap_out)) == 3

    async def test_rendered_format_snapshots_search_window_and_part_page(self) -> None:
        step_store = InMemoryStepStore()
        ts0 = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
        msgs: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('msg 0', timestamp=ts0)], timestamp=ts0),
            ModelResponse(parts=[TextPart('msg 1')], timestamp=ts0),
            ModelRequest(parts=[UserPromptPart('msg 2', timestamp=ts0)], timestamp=ts0),
            ModelResponse(parts=[TextPart('SNAP_TARGET_TEXT')], timestamp=ts0),
            ModelRequest(parts=[UserPromptPart('msg 4', timestamp=ts0)], timestamp=ts0),
            ModelResponse(parts=[TextPart('msg 5')], timestamp=ts0),
            ModelRequest(parts=[UserPromptPart('msg 6', timestamp=ts0)], timestamp=ts0),
        ]
        await _seed_step_run(step_store, 'r-snap', msgs, conversation_id='c-snap')
        ts = ConversationSearchToolset[None](
            SnapshotHistorySource(step_store),
            tool_id='snap',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_read=True,
        )
        searched = await ts.search_conversation_history(_ctx('c-snap'), 'SNAP_TARGET_TEXT')
        assert searched == snapshot("""\
Found 1 match(es) for 'SNAP_TARGET_TEXT' in 7 persisted messages:

[score: 1.9 | matched 2026-11-18 12:00 UTC | run: r-snap | conversation: c-snap | message 3 | ref: eyJ2IjoxLCJrIjoicnVuIiwiciI6InItc25hcCIsImkiOjMsImgiOiI4NWM5NjhjMWQ2MzQyNjcyIiwiZCI6ImFyb3VuZCJ9]
<recalled_entry role="assistant" step="1">SNAP_TARGET_TEXT</recalled_entry>\
""")
        ref = _extract_first_ref(searched)
        window_page = await ts.read_conversation_history(_ctx('c-snap'), ref)
        assert window_page == snapshot("""\
[matched 2026-11-18 12:00 UTC | run: r-snap | conversation: c-snap | messages 1-5]
Earlier (before message 1): `read_conversation_history(ref="eyJ2IjoxLCJrIjoicnVuIiwiciI6InItc25hcCIsImkiOjAsImgiOiIzYzEwM2NiNjZhNzJkZjBmIiwiZCI6ImJlZm9yZSJ9")`
Later (after message 5): `read_conversation_history(ref="eyJ2IjoxLCJrIjoicnVuIiwiciI6InItc25hcCIsImkiOjYsImgiOiIwOTg4ZmEzYzk4MWQ5MTQ3IiwiZCI6ImFmdGVyIn0")`

<recalled_entry role="assistant" step="1">msg 1</recalled_entry>
<recalled_entry role="user" step="1" authority="user">msg 2</recalled_entry>
<recalled_entry role="assistant" step="2">SNAP_TARGET_TEXT</recalled_entry>
<recalled_entry role="user" step="2" authority="user">msg 4</recalled_entry>
<recalled_entry role="assistant" step="3">msg 5</recalled_entry>\
""")
        assert await ts.read_conversation_history(_ctx('c-snap'), ref, part=0, offset=5) == snapshot("""\
[matched 2026-11-18 12:00 UTC | run: r-snap | conversation: c-snap | message 3]
Part 0 (chars 5-16 of 16):
Previous: `read_conversation_history(ref="eyJ2IjoxLCJrIjoicnVuIiwiciI6InItc25hcCIsImkiOjMsImgiOiI4NWM5NjhjMWQ2MzQyNjcyIiwiZCI6ImFyb3VuZCJ9", part=0, offset=0)`
Window: `read_conversation_history(ref="eyJ2IjoxLCJrIjoicnVuIiwiciI6InItc25hcCIsImkiOjMsImgiOiI4NWM5NjhjMWQ2MzQyNjcyIiwiZCI6ImFyb3VuZCJ9")`

<recalled_entry role="assistant" step="1" truncated="start">[cut] TARGET_TEXT</recalled_entry>\
""")

    async def test_read_window_omits_replaced_context_id_system_prompt(self) -> None:
        step_store = InMemoryStepStore()
        ts0 = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
        msgs: list[ModelMessage] = [
            ModelRequest(
                parts=[
                    SystemPromptPart('OLD_POLICY_VERSION', context_id='policy', timestamp=ts0),
                    UserPromptPart('first question', timestamp=ts0),
                ],
                timestamp=ts0,
            ),
            ModelResponse(parts=[TextPart('POLICY_ANCHOR reply')], timestamp=ts0),
            ModelRequest(
                parts=[
                    SystemPromptPart('NEW_POLICY_VERSION', context_id='policy', timestamp=ts0),
                    UserPromptPart('second question', timestamp=ts0),
                ],
                timestamp=ts0,
            ),
        ]
        await _seed_step_run(step_store, 'r-ctx', msgs, conversation_id='c-ctx')
        ts = ConversationSearchToolset[None](
            SnapshotHistorySource(step_store),
            tool_id='ctx',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_read=True,
        )
        ref = _extract_first_ref(await ts.search_conversation_history(_ctx('c-ctx'), 'POLICY_ANCHOR'))
        page = await ts.read_conversation_history(_ctx('c-ctx'), ref)
        assert 'NEW_POLICY_VERSION' in page
        assert 'OLD_POLICY_VERSION' not in page
        assert 'step="0"' in page and 'step="1"' in page

        # Same-message replaced `SystemPromptPart(context_id=...)` is omitted on clipped windows and `part=` reads.
        clipped_store = InMemoryStepStore()
        await _seed_step_run(
            clipped_store,
            'r-same-ctx',
            [
                ModelRequest(
                    parts=[
                        SystemPromptPart('STALE_SAME_MSG_POLICY', context_id='same', timestamp=ts0),
                        SystemPromptPart('LIVE_SAME_MSG_POLICY ' + 'x' * 9_000, context_id='same', timestamp=ts0),
                    ],
                    timestamp=ts0,
                )
            ],
            conversation_id='c-same-ctx',
        )
        same_ts = ConversationSearchToolset[None](
            SnapshotHistorySource(clipped_store),
            tool_id='same-ctx',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_read=True,
        )
        same_ref = _extract_first_ref(
            await same_ts.search_conversation_history(_ctx('c-same-ctx'), 'LIVE_SAME_MSG_POLICY')
        )
        same_window = await same_ts.read_conversation_history(_ctx('c-same-ctx'), same_ref)
        assert 'LIVE_SAME_MSG_POLICY' in same_window and 'STALE_SAME_MSG_POLICY' not in same_window
        assert await same_ts.read_conversation_history(_ctx('c-same-ctx'), same_ref, part=0, offset=0) == _NOT_FOUND
        assert 'LIVE_SAME_MSG_POLICY' in await same_ts.read_conversation_history(
            _ctx('c-same-ctx'), same_ref, part=1, offset=0
        )

        # A request-scoped `SystemPromptPart` with the same `context_id` does not supersede an earlier persistent one.
        req_store = InMemoryStepStore()
        await _seed_step_run(
            req_store,
            'r-req-ctx',
            [
                ModelRequest(
                    parts=[
                        SystemPromptPart('PERSISTENT_CTX_POLICY', context_id='same', timestamp=ts0),
                        SystemPromptPart('REQUEST_ONLY_POLICY', context_id='same', scope='request', timestamp=ts0),
                        UserPromptPart('REQUEST_SCOPE_ANCHOR ' + 'x' * 9_000, timestamp=ts0),
                    ],
                    timestamp=ts0,
                )
            ],
            conversation_id='c-req-ctx',
        )
        req_ts = ConversationSearchToolset[None](
            SnapshotHistorySource(req_store),
            tool_id='req-ctx',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_read=True,
        )
        req_ref = _extract_first_ref(
            await req_ts.search_conversation_history(_ctx('c-req-ctx'), 'REQUEST_SCOPE_ANCHOR')
        )
        req_window = await req_ts.read_conversation_history(_ctx('c-req-ctx'), req_ref)
        assert 'PERSISTENT_CTX_POLICY' in req_window
        assert 'PERSISTENT_CTX_POLICY' in await req_ts.read_conversation_history(
            _ctx('c-req-ctx'), req_ref, part=0, offset=0
        )

    async def test_read_revived_unknown_state_part(self) -> None:
        """Unimported `StatePart` subclasses stored as `UnknownCapabilityPart` survive clipped, `part=`, and deep reads."""
        ts0 = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)

        def _unknown_state(content: str, *, record_id: str, key: str = 'plan') -> UnknownCapabilityPart:
            return UnknownCapabilityPart(
                kind='unimported-state',
                content=content,
                source=CapabilitySource('unimported', authority='operator'),
                record_id=record_id,
                timestamp=ts0,
                data={
                    'base_kind': 'pydantic_ai.state',
                    'key': key,
                    'base_hash': None,
                    'change': None,
                    'on_change': 'rewrite',
                    'withdrawn': False,
                    'description': None,
                },
            )

        store = InMemoryConversationStore()
        long_statement = 'REVIVED_HEAD ' + ('a' * 5_000) + ' REVIVED_DEEP_TOKEN ' + ('b' * 4_500)
        await store.save(
            Conversation(
                conversation_id='c-revived',
                messages=[
                    ModelRequest(
                        parts=[
                            _unknown_state('STALE_UNKNOWN_STATE', record_id='rec-stale', key='rewritten'),
                            _unknown_state('SHORT_LIVE_STATE', record_id='rec-short', key='short'),
                            UserPromptPart('SHORT_ANCHOR', timestamp=ts0),
                            _unknown_state('TRAILING_STALE_STATE', record_id='rec-stale-2', key='rewritten'),
                        ],
                        timestamp=ts0,
                    ),
                    ModelRequest(
                        parts=[
                            _unknown_state('CURRENT_REWRITTEN_STATE', record_id='rec-current', key='rewritten'),
                            _unknown_state(long_statement, record_id='rec-long', key='plan'),
                        ],
                        timestamp=ts0,
                    ),
                ],
            ),
            scope='ada',
        )
        ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](store, conversation_scope='ada'),
            tool_id='revived',
            max_matches=5,
            context_lines=0,
            scope='all',
            allow_read=True,
        )

        # Short message fits in full window: live revived statement renders framed with `key="short"`, stale one is dropped.
        short_ref = _extract_first_ref(await ts.search_conversation_history(_ctx('other'), 'SHORT_ANCHOR'))
        short_window = await ts.read_conversation_history(_ctx('other'), short_ref)
        assert 'key="short"' in short_window and 'SHORT_LIVE_STATE' in short_window
        assert 'STALE_UNKNOWN_STATE' not in short_window
        assert await ts.read_conversation_history(_ctx('other'), short_ref, part=0, offset=0) == _NOT_FOUND
        short_part = await ts.read_conversation_history(_ctx('other'), short_ref, part=1, offset=0)
        assert 'key="short"' in short_part and 'SHORT_LIVE_STATE' in short_part
        # Sibling part after dropped index 0 keeps its original `part=2` index.
        assert 'SHORT_ANCHOR' in await ts.read_conversation_history(_ctx('other'), short_ref, part=2, offset=0)

        # Long revived statement triggers deep-match hint, renders framed in clipped window, and pages via `part=1`.
        search_out = await ts.search_conversation_history(_ctx('other'), 'REVIVED_DEEP_TOKEN')
        deep = _DEEP_MATCH_RE.search(search_out)
        assert deep is not None
        assert int(deep.group(1)) == 1
        long_ref = deep.group(4)
        clipped = await ts.read_conversation_history(_ctx('other'), long_ref)
        assert 'key="plan"' in clipped and 'REVIVED_HEAD' in clipped
        assert 'key="rewritten"' in clipped and 'CURRENT_REWRITTEN_STATE' in clipped
        deep_page = await ts.read_conversation_history(
            _ctx('other'), long_ref, part=int(deep.group(5)), offset=int(deep.group(6))
        )
        assert 'key="plan"' in deep_page and 'REVIVED_DEEP_TOKEN' in deep_page

    async def test_sqlite_indexed_source_locates_slice_from_index(self, tmp_path: Path) -> None:
        db_path = tmp_path / 'fts_slice.db'
        step_store = SqliteStepStore(database=db_path)
        ts0 = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
        msgs: list[ModelMessage] = [
            ModelRequest(
                parts=[
                    _state('STALE_PLAN_VALUE') if i == 6 else UserPromptPart(f'turn {i}', timestamp=ts0),
                    UserPromptPart(f'SLICE_MARKER_{i}', timestamp=ts0),
                ],
                timestamp=ts0,
            )
            if i % 2 == 0
            else ModelResponse(parts=[TextPart(f'SLICE_MARKER_{i}')], timestamp=ts0)
            for i in range(14)
        ]
        await _seed_step_run(step_store, 'r-long', msgs, conversation_id='c-long')
        await _seed_step_run(
            step_store,
            'r-rewrite',
            [
                ModelRequest(
                    parts=[_state('CURRENT_PLAN_VALUE'), UserPromptPart('updated', timestamp=ts0)], timestamp=ts0
                )
            ],
            conversation_id='c-long',
        )
        ts = ConversationSearchToolset[None](
            SqliteIndexedHistorySource(step_store),
            tool_id='fts-slice',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_read=True,
        )
        ref = _extract_first_ref(await ts.search_conversation_history(_ctx('c-long'), 'SLICE_MARKER_6'))
        page = await ts.read_conversation_history(_ctx('c-long'), ref)
        assert 'messages 4-8' in page
        assert 'SLICE_MARKER_6' in page
        assert 'STALE_PLAN_VALUE' not in page
        earlier_match = _EARLIER_RE.search(page)
        later_match = _LATER_RE.search(page)
        assert earlier_match is not None and later_match is not None
        earlier_page = await ts.read_conversation_history(_ctx('c-long'), earlier_match.group(2))
        assert 'messages 0-3' in earlier_page and '(start of this run)' in earlier_page
        later_page = await ts.read_conversation_history(_ctx('c-long'), later_match.group(2))
        assert 'messages 9-13' in later_page and '(end of this run)' in later_page

        # Out-of-bounds index fails closed without loading messages.
        oob_ref = _encode_json_ref({'v': 1, 'k': 'run', 'r': 'r-long', 'i': 99, 'h': '0' * 16, 'd': 'around'})
        assert await ts.read_conversation_history(_ctx('c-long'), oob_ref) == _NOT_FOUND

        # Corrupting a stored message payload triggers `_Undecodable` and returns uniform `_NOT_FOUND`.
        corrupt_db = tmp_path / 'fts_corrupt.db'
        corrupt_store = SqliteStepStore(database=corrupt_db)
        await _seed_step_run(corrupt_store, 'r-corrupt', msgs[:2], conversation_id='c-corrupt')
        corrupt_ts = ConversationSearchToolset[None](
            SqliteIndexedHistorySource(corrupt_store),
            tool_id='fts-corrupt',
            max_matches=5,
            context_lines=0,
            scope='conversation',
            allow_read=True,
        )
        corrupt_ref = _extract_first_ref(
            await corrupt_ts.search_conversation_history(_ctx('c-corrupt'), 'SLICE_MARKER_0')
        )
        with contextlib.closing(sqlite3.connect(corrupt_db)) as conn:
            conn.execute('UPDATE snapshot_messages SET message = \'{"kind": "request"}\'')
            conn.commit()
        assert await corrupt_ts.read_conversation_history(_ctx('c-corrupt'), corrupt_ref) == _NOT_FOUND

        # A run deleted and re-registered under another conversation between metadata lookup and window load fails closed.
        fts_source = SqliteIndexedHistorySource(step_store)
        fts_ts = ConversationSearchToolset[None](
            fts_source, tool_id='fts-race', max_matches=5, context_lines=0, scope='conversation', allow_read=True
        )

        class _RacingSqliteSearchIndex(_SqliteSearchIndex):
            async def windows(
                self, run_id: str, spans: Sequence[tuple[int, int]]
            ) -> list[tuple[list[tuple[str, str]], list[ModelMessage]]]:
                res = await super().windows(run_id, spans)

                def _delete_run() -> None:
                    with contextlib.closing(sqlite3.connect(db_path)) as conn:
                        conn.execute('DELETE FROM runs WHERE run_id = ?', (run_id,))
                        conn.commit()

                await anyio.to_thread.run_sync(_delete_run)
                await step_store.register_run(RunRecord(run_id=run_id, conversation_id='other-conv', started_at=ts0))
                return res

        fts_source._index = _RacingSqliteSearchIndex(step_store)  # pyright: ignore[reportPrivateUsage]
        assert await fts_ts.read_conversation_history(_ctx('c-long'), ref) == _NOT_FOUND
