"""Tests for `SqliteIndexedHistorySource`, driven through the search tool.

It must find what the scan finds, so the parity test compares it with a `SnapshotHistorySource`
over an `InMemoryStepStore` seeded identically.

Not VCR tests: the behavior is local SQLite index upkeep and excerpt rendering, with no model
request for a cassette to cover.
"""

from __future__ import annotations

import base64
import importlib
import re
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

import anyio
import pydantic
import pytest

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    AgentInstructionSource,
    BinaryContent,
    CompactionPart,
    InstructionDeltaPart,
    InstructionId,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    StatePart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UnknownCapabilityPart,
    UserPromptPart,
    UserSource,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY
from pydantic_ai_harness.conversation_search import (
    ConversationSearchToolset,
    SearchScope,
    SnapshotHistorySource,
    SqliteIndexedHistorySource,
)
from pydantic_ai_harness.media import FileMediaStore
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    SnapshotState,
    SqliteStepStore,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT


def _user(content: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=content)])


def _reply(content: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=content)], timestamp=_started(0))


def _secret(value: str) -> StatePart:
    return StatePart(key='secret', content=value, on_change='rewrite', source=UserSource(), timestamp=_started(0))


def _started(minute: int) -> datetime:
    """Distinct start times, so both stores list runs in the same order."""
    return datetime(2026, 1, 1, 0, minute, tzinfo=UTC)


async def _seed_run(
    store: InMemoryStepStore | SqliteStepStore,
    run_id: str,
    *snapshots: list[ModelMessage],
    conversation_id: str | None = None,
    minute: int = 0,
) -> None:
    await store.register_run(RunRecord(run_id=run_id, conversation_id=conversation_id, started_at=_started(minute)))
    for step_index, messages in enumerate(snapshots):
        await store.save_snapshot(ContinuableSnapshot(run_id=run_id, step_index=step_index, messages=messages))


async def _seed(store: InMemoryStepStore | SqliteStepStore) -> None:
    """Conversations exercising dedup, merged requests, instruction changes, clipping, an empty run, and state."""
    user = _user('the ZEBRA passphrase is 42, and snake_case names stay whole')
    call = ModelResponse(
        parts=[ToolCallPart(tool_name='finish', args={'task': 'zebra'}, tool_call_id='t1')],
        timestamp=_started(0),
    )
    tool_return = ModelRequest(parts=[ToolReturnPart(tool_name='finish', content='ok', tool_call_id='t1')])
    changed = replace(
        tool_return,
        parts=[
            *tool_return.parts,
            InstructionDeltaPart(id=InstructionId(AgentInstructionSource(), name='state'), content='status FINISHED'),
        ],
    )
    long_text = 'filler ' * 120 + 'the café OCELOT sits past the cutoff ' + 'tail ' * 40
    await _seed_run(store, 'r1', [user, call], [user, call, tool_return], conversation_id='c1', minute=1)
    # `r2` continues `r1`: its inherited head stays out, its instruction change stays in.
    await _seed_run(store, 'r2', [user, call, changed, _reply(long_text)], conversation_id='c1', minute=2)
    again = _user('and zebra again')
    await _seed_run(store, 'r3', [user, call, changed, _reply(long_text), again], conversation_id='c1', minute=3)
    # `merged` continues `r3` after a compaction dropped its long reply, so core merged the requests around it.
    merged = ModelRequest(parts=[*changed.parts, *again.parts])
    await _seed_run(store, 'merged', [user, call, merged, _reply('zebra ok')], conversation_id='c1', minute=7)
    await _seed_run(store, 'empty', conversation_id='c1', minute=4)
    # Characters inside a word that FTS5's tokenizer keeps but the scan's splits on: a combining
    # accent, as macOS file names carry it, and a private-use character.
    await _seed_run(
        store,
        'decomposed',
        [_user('open nai\u0308ve cafe\u0301.txt and foo\ue000bar, then _ = 1')],
        conversation_id='c1',
        minute=6,
    )
    await _seed_run(
        store,
        'other',
        [_user('a zebra secret from another conversation'), _reply('zebra zebra zebra ok')],
        conversation_id='c2',
        minute=5,
    )
    # `stated` states a value that `restated` replaces, so it is neither found nor counted in the ranking.
    stated = [ModelRequest(parts=[UserPromptPart('my zebra plan'), _secret('OLDSECRET zebra zebra')]), _reply('ok')]
    await _seed_run(store, 'stated', stated, conversation_id='c3', minute=8)
    restated = [*stated, ModelRequest(parts=[_secret('NEWSECRET zebra')]), _reply('noted')]
    await _seed_run(store, 'restated', restated, conversation_id='c3', minute=9)


def _toolset(
    store: InMemoryStepStore | SqliteStepStore, *, scope: SearchScope = 'all', context_lines: int = 5
) -> ConversationSearchToolset[None]:
    """Indexed search over a `SqliteStepStore`, the scan over an `InMemoryStepStore`."""
    source = SqliteIndexedHistorySource(store) if isinstance(store, SqliteStepStore) else SnapshotHistorySource(store)
    return ConversationSearchToolset(
        source, tool_id='conversation-search', max_matches=10, context_lines=context_lines, scope=scope
    )


def _ctx(conversation_id: str | None = None) -> RunContext[None]:
    return RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
        conversation_id=conversation_id,
    )


async def _search(
    toolset: ConversationSearchToolset[None],
    query: str,
    *,
    conversation_id: str | None = None,
    run_id: str | None = None,
) -> str:
    return await toolset.search_conversation_history(_ctx(conversation_id), query, run_id=run_id)


def _excerpts(rendered: str) -> list[str]:
    """The result blocks of either kind of search, without scores or the header."""
    if not rendered.startswith('Found'):
        return []
    body = rendered.split(':\n\n', 1)[1]
    return re.sub(r'\[score: [\d.]+ \| ', '[', body).split('\n\n---\n\n')


def _rows(database: Path, sql: str, parameters: tuple[object, ...] = ()) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(database)
    try:
        return conn.execute(sql, parameters).fetchall()
    finally:
        conn.close()


async def _write(database: Path, sql: str, parameters: tuple[object, ...] = ()) -> None:
    """Commit one statement from a worker thread, as another process would, without blocking the event loop."""

    def write() -> None:
        conn = sqlite3.connect(database)
        with conn:
            conn.execute(sql, parameters)
        conn.close()

    await anyio.to_thread.run_sync(write)


_QUERIES = (
    'ZEBRA',
    'zebra passphrase',
    'ok',
    'FINISHED',
    'ocelot',
    'cafe',
    'café',
    'snake_case',
    'snake',
    'nai',
    'foo',
    '_',
    'and',
    'NEAR(zebra ok)',
    'zebra*',
    'text:zebra',
    '^zebra',
    'zebra OR -ok',
    '"',
    '"zebra',
    "zebra's",
    '',
    '   ',
    'nothing-matches',
    'oldsecret',
    'newsecret',
    'secret',
)


def _interleave(monkeypatch: pytest.MonkeyPatch, statement: str, action: Callable[[], Awaitable[None]]) -> None:
    """Run another client once, just before the search worker executes a matching SQLite statement."""

    async def run_action() -> None:
        await action()

    connect = sqlite3.connect
    fired = False

    def open_connection(
        database: Path,
        *,
        isolation_level: Literal['DEFERRED', 'EXCLUSIVE', 'IMMEDIATE'] | None = 'DEFERRED',
        timeout: float = 5.0,
        check_same_thread: bool = True,
    ) -> sqlite3.Connection:
        conn = connect(database, isolation_level=isolation_level, timeout=timeout, check_same_thread=check_same_thread)

        def trace(sql: str) -> None:
            # Called as the statement starts, before it reads or takes a lock.
            nonlocal fired
            if fired or statement not in sql:
                return
            fired = True
            try:
                anyio.from_thread.run(run_action)
            except BaseException:
                # SQLite ignores errors raised here; interrupting fails the statement instead.
                conn.interrupt()

        conn.set_trace_callback(trace)
        return conn

    monkeypatch.setattr(sqlite3, 'connect', open_connection)


@pytest.fixture(scope='module')
async def seeded(tmp_path_factory: pytest.TempPathFactory) -> tuple[InMemoryStepStore, SqliteStepStore, Path]:
    """Both stores holding `_seed`, with every run indexed, for tests that only search them."""
    database = tmp_path_factory.mktemp('seeded') / 'sessions.db'
    memory = InMemoryStepStore()
    sqlite = SqliteStepStore(database=database)
    await _seed(memory)
    await _seed(sqlite)
    # Only a search of scope `all` with no `run_id` indexes every run, and narrower searches need the other runs indexed
    # to leave them out. This one builds the index, so compare it too.
    cold = await _search(_toolset(sqlite), 'ZEBRA')
    assert _excerpts(cold) == _excerpts(await _search(_toolset(memory), 'ZEBRA'))
    return memory, sqlite, database


class TestSqliteIndexedHistorySource:
    # One case per scope, conversation, and run, so that each stays within CI's per-test time budget. One xdist worker
    # runs them all, so `seeded` is set up once.
    @pytest.mark.xdist_group('sqlite_search_parity')
    @pytest.mark.parametrize(
        ('scope', 'conversation_id', 'run_id'),
        [
            ('all', None, None),
            ('conversation', 'c1', None),
            ('conversation', 'c2', None),
            ('conversation', 'c1', 'r3'),
            ('conversation', 'c1', 'other'),
            ('all', None, 'empty'),
            ('conversation', 'c3', None),
            ('conversation', 'c3', 'stated'),
            ('all', None, 'stated'),
        ],
    )
    async def test_finds_what_the_scan_finds(
        self,
        seeded: tuple[InMemoryStepStore, SqliteStepStore, Path],
        scope: SearchScope,
        conversation_id: str | None,
        run_id: str | None,
    ) -> None:
        """Every query, scope, `run_id`, and context width gives the scan's excerpts in its order.

        The queries include FTS5 query syntax, which must be searched as text, not interpreted.
        """
        memory, sqlite, database = seeded

        for context_lines in (0, 2):
            scanned = _toolset(memory, scope=scope, context_lines=context_lines)
            indexed = _toolset(sqlite, scope=scope, context_lines=context_lines)
            for query in _QUERIES:
                expected = await _search(scanned, query, conversation_id=conversation_id, run_id=run_id)
                actual = await _search(indexed, query, conversation_id=conversation_id, run_id=run_id)
                assert _excerpts(actual) == _excerpts(expected), (scope, conversation_id, run_id, query)

        indexed_runs = _rows(database, 'SELECT run_id FROM conversation_search_runs ORDER BY run_id')
        assert indexed_runs == [
            ('decomposed',),
            ('empty',),
            ('merged',),
            ('other',),
            ('r1',),
            ('r2',),
            ('r3',),
            ('restated',),
            ('stated',),
        ]

    async def test_a_match_holds_the_original_messages(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db')
        message = ModelRequest(
            parts=[ToolReturnPart(tool_name='finish', content='the DENIED detail', tool_call_id='t1', outcome='denied')]
        )
        await _seed_run(store, 'r1', [message])

        matches = await SqliteIndexedHistorySource(store).search(
            'denied', conversation_id=None, run_id='r1', limit=1, context_lines=0
        )

        assert len(matches) == 1
        assert matches[0].messages == [message]

    async def test_searches_past_the_scan_limit(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db')
        await _seed_run(store, 'r1', [_user('the OKAPI note'), *[_user(f'turn {i}') for i in range(2_000)]])

        assert 'the OKAPI note' in await _search(_toolset(store, context_lines=0), 'okapi')

    async def test_a_zero_limit_returns_nothing(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db')
        await _seed_run(store, 'r1', [_user('the OKAPI note')])

        matches = await SqliteIndexedHistorySource(store).search(
            'okapi', conversation_id=None, run_id=None, limit=0, context_lines=0
        )

        assert matches == []

    async def test_other_conversations_neither_appear_nor_move_the_ranking(self, tmp_path: Path) -> None:
        """FTS5's own `bm25()` would take statistics from every conversation in the table."""
        store = SqliteStepStore(database=tmp_path / 'sessions.db')
        # Within `c1` the short message ranks first. Counted with `c2`'s long messages, whose length
        # makes the average long, the longer message with the repeated term would rank first.
        long_repeat = _user('heron heron ' + 'filler ' * 28)
        await _seed_run(store, 'mine', [long_repeat, _user('lone heron')], conversation_id='c1', minute=1)
        await _seed_run(
            store,
            'theirs',
            [_user('heron SECRET'), *[_user('word ' * 150) for _ in range(20)]],
            conversation_id='c2',
            minute=2,
        )

        actual = await _search(_toolset(store, scope='conversation', context_lines=0), 'heron', conversation_id='c1')

        assert actual.index('lone heron') < actual.index('heron heron')
        assert 'SECRET' not in actual
        assert 'theirs' not in actual
        out_of_scope = await _search(
            _toolset(store, scope='conversation'), 'heron', conversation_id='c1', run_id='theirs'
        )
        assert out_of_scope == "No matches for 'heron' in persisted history."

    async def test_new_snapshots_and_runs_reach_the_next_search(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db')
        toolset = _toolset(store)
        await _seed_run(store, 'r1', [_user('first turn')], minute=1)
        assert 'No matches' in await _search(toolset, 'pelican')

        await store.save_snapshot(
            ContinuableSnapshot(run_id='r1', step_index=1, messages=[_user('first turn'), _reply('a PELICAN')])
        )
        await _seed_run(store, 'r2', [_user('another pelican')], minute=2)

        rendered = await _search(toolset, 'pelican', run_id=None)
        assert rendered.count(' | run: ') == 1 and rendered.count('[run: ') == 1
        assert 'a PELICAN' in rendered
        assert 'another pelican' in rendered

    async def test_pruned_snapshots_leave_the_index(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db', max_snapshots_per_run=1)
        toolset = _toolset(store)
        await _seed_run(store, 'r1', [_user('the IBIS original')], minute=1)
        assert 'the IBIS original' in await _search(toolset, 'ibis')

        await store.save_snapshot(ContinuableSnapshot(run_id='r1', step_index=1, messages=[_user('a summary')]))

        assert 'No matches' in await _search(toolset, 'ibis')

    async def test_deleting_a_run_deletes_its_indexed_text(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('a private LYNX detail')], conversation_id='c1', minute=1)
        await _seed_run(store, 'r2', [_user('a public lynx detail')], conversation_id='c2', minute=2)
        assert (await _search(_toolset(store), 'lynx')).count('[run:') == 2

        conn = sqlite3.connect(database)
        with conn:
            conn.execute("DELETE FROM snapshots WHERE run_id = 'r1'")
            conn.execute("DELETE FROM runs WHERE run_id = 'r1'")
        conn.close()

        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_messages WHERE run_id = 'r1'") == [(0,)]
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_runs WHERE run_id = 'r1'") == [(0,)]
        assert _rows(
            database, 'SELECT COUNT(*) FROM conversation_search_fts WHERE conversation_search_fts MATCH ?', ('private',)
        ) == [(0,)]
        assert _rows(database, 'SELECT words FROM conversation_search_documents') == [('user a public lynx detail',)]
        assert 'private' not in await _search(_toolset(store), 'lynx')

    async def test_threaded_runs_store_each_message_once(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        turns: list[ModelMessage] = [_user(f'turn {i}') for i in range(20)]
        for run in range(10):
            await _seed_run(store, f'r{run}', turns[: 2 * (run + 1)], conversation_id='c1', minute=run)

        assert 'turn 7' in await _search(_toolset(store, context_lines=0), 'turn')

        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_documents') == [(20,)]
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_messages') == [(110,)]

    @pytest.mark.parametrize('metadata', [None, {'app': 1}], ids=['no-metadata', 'app-metadata'])
    async def test_an_input_guardrails_screening_record_keeps_a_requests_stored_key(
        self, tmp_path: Path, metadata: dict[str, int] | None
    ) -> None:
        """`InputGuardrail` records what it screened on a supplied request, which the run it came from saved without.

        The two copies are stored apart, as their JSON differs, but the record is left out of the key the index stores
        for each, as `message_hash` leaves it out, so both are the same message to search.
        """
        database = tmp_path / 'sessions.db'
        sqlite = SqliteStepStore(database=database)
        memory = InMemoryStepStore()
        request = ModelRequest(parts=[UserPromptPart('the screened OKAPI request')], metadata=metadata)
        record = {'input_guardrail': {'policy': [['_CapabilityInstructionPart', 'r1', '', 'digest']]}}
        screened = replace(request, metadata={**(metadata or {}), '__pydantic_ai__': record})
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', [request, _reply('ok')], conversation_id='c1', minute=1)
            await _seed_run(
                store, 'r2', [screened, _reply('ok'), _user('and the okapi again')], conversation_id='c1', minute=2
            )

        rendered = await _same_as_the_scan(memory, sqlite, 'okapi', conversation_id='c1')
        assert rendered.count('the screened OKAPI request') == 1
        keys = _rows(
            database,
            'SELECT s.hash FROM conversation_search_stored s JOIN snapshot_messages m ON m.sha256 = s.sha256 '
            'WHERE m.message LIKE ?',
            ('%the screened OKAPI request%',),
        )
        assert len(keys) == 2
        assert len(set(keys)) == 1

    async def test_deleting_a_run_keeps_the_documents_other_runs_hold(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        alpha, beta, gamma = _user('alpha'), _user('beta'), _user('gamma')
        await _seed_run(store, 'r1', [alpha], conversation_id='c1', minute=1)
        await _seed_run(store, 'r2', [alpha, beta], conversation_id='c1', minute=2)
        await _seed_run(store, 'r3', [alpha, beta, gamma], conversation_id='c1', minute=3)
        assert 'gamma' in await _search(_toolset(store, context_lines=0), 'gamma')

        for run_id, remaining in (('r3', ['user alpha', 'user beta']), ('r2', ['user alpha']), ('r1', [])):
            await _write(database, 'DELETE FROM snapshots WHERE run_id = ?', (run_id,))
            await _write(database, 'DELETE FROM runs WHERE run_id = ?', (run_id,))
            words = _rows(database, 'SELECT words FROM conversation_search_documents ORDER BY words')
            assert words == [(word,) for word in remaining]

    async def test_an_existing_database_is_indexed_once(self, tmp_path: Path) -> None:
        """A database written before the index existed is indexed by its first search, and only then."""
        database = tmp_path / 'sessions.db'
        await _seed(SqliteStepStore(database=database))
        memory = InMemoryStepStore()
        await _seed(memory)
        expected = _excerpts(await _search(_toolset(memory), 'zebra'))

        # Each toolset over its own store instance stands in for another process on the same file.
        assert _excerpts(await _search(_toolset(SqliteStepStore(database=database)), 'zebra')) == expected
        documents = _rows(database, 'SELECT id, words FROM conversation_search_documents ORDER BY id')
        assert _excerpts(await _search(_toolset(SqliteStepStore(database=database)), 'zebra')) == expected
        assert _rows(database, 'SELECT id, words FROM conversation_search_documents ORDER BY id') == documents

        # Rows another build rendered are rebuilt, including a document that several runs hold.
        conn = sqlite3.connect(database)
        with conn:
            conn.execute(
                "UPDATE conversation_search_documents SET words = 'user stale' WHERE words LIKE 'user the zebra%'"
            )
            conn.execute('UPDATE conversation_search_runs SET format_version = 0')
        conn.close()
        stale = 'SELECT COUNT(*) FROM conversation_search_fts WHERE conversation_search_fts MATCH ?'
        assert _rows(database, stale, ('stale',)) == [(1,)]
        assert _excerpts(await _search(_toolset(SqliteStepStore(database=database)), 'zebra')) == expected
        rebuilt = _rows(database, 'SELECT id, words FROM conversation_search_documents ORDER BY id')
        # Documents only the rebuilt run held get new ids; the shared one keeps its row.
        assert sorted(str(row[1]) for row in rebuilt) == sorted(str(row[1]) for row in documents)
        assert [row for row in rebuilt if str(row[1]).startswith('user the zebra')] == [
            row for row in documents if str(row[1]).startswith('user the zebra')
        ]
        assert _rows(database, stale, ('stale',)) == [(0,)]

    @pytest.mark.parametrize('shared', [False, True], ids=['separate-sources', 'same-source'])
    async def test_concurrent_searches_share_one_database(self, tmp_path: Path, shared: bool) -> None:
        toolset = _toolset(SqliteStepStore(database=tmp_path / 'sessions.db')) if shared else None
        database = tmp_path / 'sessions.db'
        await _seed(SqliteStepStore(database=database))
        memory = InMemoryStepStore()
        await _seed(memory)
        expected = _excerpts(await _search(_toolset(memory), 'zebra ok'))
        results: list[list[str]] = []

        async def search() -> None:
            client = toolset or _toolset(SqliteStepStore(database=database))
            results.append(_excerpts(await _search(client, 'zebra ok')))

        async with anyio.create_task_group() as tg:
            for _ in range(4):
                tg.start_soon(search)

        assert results == [expected] * 4

    async def test_a_conversation_search_does_not_wait_for_a_refresh_of_every_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A search of one conversation runs while a search of every run on the same source is still indexing."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed(store)
        memory = InMemoryStepStore()
        await _seed(memory)
        source = SqliteIndexedHistorySource(store)
        scoped, everything = (
            ConversationSearchToolset(
                source, tool_id='conversation-search', max_matches=10, context_lines=5, scope=scope
            )
            for scope in ('conversation', 'all')
        )
        expected = _excerpts(await _search(_toolset(memory, scope='conversation'), 'zebra', conversation_id='c2'))
        found: list[list[str]] = []

        async def search_one_conversation() -> None:
            # Before the fix, this waited for the refresh it runs inside, which waits for it in turn.
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                found.append(_excerpts(await _search(scoped, 'zebra', conversation_id='c2')))

        # The refresh of every run is loading its first run's snapshots.
        _interleave(monkeypatch, 'SELECT seq, messages FROM snapshots', search_one_conversation)
        assert 'ZEBRA' in await _search(everything, 'zebra')

        assert found == [expected]
        assert 'zebra secret' in found[0][0]

    async def test_a_run_indexed_meanwhile_is_kept(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Another process indexing the same run first leaves its rows in place."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the MOOSE note')], minute=1)

        async def race() -> None:
            await _search(_toolset(SqliteStepStore(database=database)), 'moose')
            await _write(database, 'UPDATE conversation_search_documents SET length = 99')

        _interleave(monkeypatch, 'SELECT seq, messages FROM snapshots', race)

        assert 'the MOOSE note' in await _search(_toolset(store), 'moose')
        assert _rows(database, 'SELECT length FROM conversation_search_documents') == [(99,)]

    async def test_format_rebuild_retries_shared_words_after_a_skipped_write(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        shared = _user('the shared OTTER')
        for i in (1, 2):
            await _seed_run(store, f'r{i}', [shared], conversation_id=f'c{i}', minute=i)
        assert 'OTTER' in await _search(_toolset(store), 'otter')
        await _write(database, "UPDATE conversation_search_runs SET format_version = 'old'")
        await _write(database, "UPDATE conversation_search_documents SET words = 'obsolete', length = 1")

        async def delete_first_run() -> None:
            await _write(database, "DELETE FROM runs WHERE run_id = 'r1'")

        _interleave(monkeypatch, 'BEGIN IMMEDIATE', delete_first_run)
        assert 'OTTER' in await _search(_toolset(store), 'otter')
        assert _rows(database, 'SELECT run_id FROM conversation_search_runs') == [('r2',)]
        documents = _rows(database, 'SELECT words, length FROM conversation_search_documents')
        assert documents == [('user the shared otter', 4)]

    async def test_a_newer_index_is_not_overwritten_by_an_older_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A search that loaded a run before a newer snapshot keeps the newer rows another process wrote."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the first turn')], minute=1)
        await _search(_toolset(store), 'warmup', run_id='absent')

        async def race() -> None:
            await store.save_snapshot(
                ContinuableSnapshot(
                    run_id='r1', step_index=1, messages=[_user('the first turn'), _reply('the YAK reply')]
                )
            )
            await _search(_toolset(SqliteStepStore(database=database)), 'yak')

        _interleave(monkeypatch, 'BEGIN IMMEDIATE', race)

        assert 'the YAK reply' in await _search(_toolset(store), 'yak')

    async def test_a_run_deleted_while_indexing_stays_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the BISON note')], minute=1)
        await _search(_toolset(store), 'warmup', run_id='absent')

        async def race() -> None:
            await _write(database, 'DELETE FROM runs WHERE run_id = ?', ('r1',))

        _interleave(monkeypatch, 'BEGIN IMMEDIATE', race)

        assert 'No matches' in await _search(_toolset(store), 'bison')
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_messages') == [(0,)]
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_documents') == [(0,)]

    async def test_a_run_id_reused_in_another_conversation_stays_out_of_scope(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run deleted and re-registered elsewhere after this search scoped its runs is not read back."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('my MARMOT note')], conversation_id='c1', minute=1)
        await _search(_toolset(store), 'warmup', run_id='absent')

        async def race() -> None:
            await _write(database, "DELETE FROM runs WHERE run_id = 'r1'")
            await _seed_run(store, 'r1', [_user('their MARMOT secret')], conversation_id='c2', minute=2)
            await _search(_toolset(store, scope='conversation'), 'marmot', conversation_id='c2')

        _interleave(monkeypatch, 'BEGIN IMMEDIATE', race)

        rendered = await _search(_toolset(store, scope='conversation'), 'marmot', conversation_id='c1')
        assert 'secret' not in rendered
        assert 'secret' in str(_rows(database, 'SELECT words FROM conversation_search_documents'))

    async def test_a_run_reregistered_while_indexing_keeps_none_of_the_old_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Text loaded for a run that was then deleted and its id reused is not written under the new run."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the deleted WOMBAT secret')], conversation_id='c1', minute=1)
        await _search(_toolset(store), 'warmup', run_id='absent')

        async def race() -> None:
            await _write(database, "DELETE FROM snapshots WHERE run_id = 'r1'")
            await _write(database, "DELETE FROM runs WHERE run_id = 'r1'")
            await store.register_run(RunRecord(run_id='r1', conversation_id='c2', started_at=_started(2)))

        _interleave(monkeypatch, 'BEGIN IMMEDIATE', race)
        await _search(_toolset(store, scope='conversation'), 'wombat', conversation_id='c1')
        # Checked before the next search, whose refresh would replace any rows written here.
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_messages') == [(0,)]

        rendered = await _search(_toolset(store, scope='conversation'), 'wombat', conversation_id='c2')
        assert 'secret' not in rendered

    async def test_a_window_shifted_by_pruning_after_ranking_is_dropped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db', max_snapshots_per_run=1)
        await _seed_run(store, 'r1', [_user('an opening'), _user('the TAPIR note')])
        assert 'TAPIR' in await _search(_toolset(store), 'tapir')

        async def race() -> None:
            await store.save_snapshot(
                ContinuableSnapshot(run_id='r1', step_index=1, messages=[_user('the TAPIR note')])
            )

        _interleave(monkeypatch, 'SELECT seq, messages FROM snapshots', race)

        assert 'No matches' in await _search(_toolset(store, context_lines=0), 'tapir')

    async def test_a_window_of_a_run_id_reused_after_ranking_is_dropped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the TAPIR note')], conversation_id='c1', minute=1)
        assert 'TAPIR' in await _search(_toolset(store), 'tapir')

        async def race() -> None:
            # The same text under the same id, now another conversation's: only the registration differs.
            await _write(database, "DELETE FROM runs WHERE run_id = 'r1'")
            await store.register_run(RunRecord(run_id='r1', conversation_id='c2', started_at=_started(2)))

        _interleave(monkeypatch, 'SELECT seq, messages FROM snapshots', race)

        rendered = await _search(_toolset(store, scope='conversation'), 'tapir', conversation_id='c1')

        assert 'No matches' in rendered

    async def test_binary_content_is_not_copied_into_the_index(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        data = b'PELICANBYTES' * 8
        prompt = UserPromptPart(content=['the PELICAN picture', BinaryContent(data=data, media_type='image/png')])
        await _seed_run(store, 'r1', [ModelRequest(parts=[prompt])])

        assert 'the PELICAN picture' in await _search(_toolset(store), 'pelican')
        stored = str(_rows(database, 'SELECT * FROM conversation_search_documents'))
        assert 'pelicanbytes' not in stored.lower()
        assert base64.b64encode(data).decode() not in stored

    async def test_a_run_id_holding_a_nul_raises(self, tmp_path: Path) -> None:
        """Older SQLite cuts a JSON string at a NUL, which would let `other\x00x` select `other`'s rows."""
        store = SqliteStepStore(database=tmp_path / 'sessions.db')
        await _seed_run(store, 'other\x00x', [_user('my HYENA note')])

        with pytest.raises(ValueError, match='NUL'):
            await _search(_toolset(store), 'hyena')


async def _same_as_the_scan(
    memory: InMemoryStepStore,
    sqlite: SqliteStepStore,
    query: str,
    *,
    conversation_id: str | None = None,
    run_id: str | None = None,
    context_lines: int = 0,
) -> str:
    """The indexed search's result, once checked against the scan's for the same search."""
    scope: SearchScope = 'all' if conversation_id is None else 'conversation'
    expected = await _search(
        _toolset(memory, scope=scope, context_lines=context_lines),
        query,
        conversation_id=conversation_id,
        run_id=run_id,
    )
    actual = await _search(
        _toolset(sqlite, scope=scope, context_lines=context_lines),
        query,
        conversation_id=conversation_id,
        run_id=run_id,
    )
    assert _excerpts(actual) == _excerpts(expected), (query, conversation_id, run_id)
    return actual


class TestRewrittenState:
    """A value `on_change='rewrite'` replaced is left off the agent's requests, so the index doesn't bring it back."""

    async def test_a_value_a_later_run_replaced_is_not_found(self, tmp_path: Path) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        first = [ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]), _reply('x')]
        later = [*first, ModelRequest(parts=[_secret('NEWSECRET token'), UserPromptPart('go')]), _reply('y')]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', first, conversation_id='c1', minute=1)
        # Indexed before the value was replaced: the replacement needs no run indexed again.
        assert 'OLDSECRET token' in await _same_as_the_scan(memory, sqlite, 'oldsecret')
        for store in (memory, sqlite):
            await _seed_run(store, 'r2', later, conversation_id='c1', minute=2)

        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret')).startswith('No matches')
        # The rest of the request that held it is still found.
        start = await _same_as_the_scan(memory, sqlite, 'start', run_id='r1')
        assert any('start' in block for block in _excerpts(start))
        # Narrowed to the run that holds it, the replacement in the later run still leaves it out.
        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret', run_id='r1')).startswith('No matches')
        assert 'NEWSECRET token' in await _same_as_the_scan(memory, sqlite, 'newsecret')
        # Both carry `token`: only the current value's message is found.
        assert 'OLDSECRET' not in await _same_as_the_scan(memory, sqlite, 'token')
        # A later run that inherits the current value unchanged repeats it, and the copy doesn't replace it.
        for store in (memory, sqlite):
            await _seed_run(store, 'r3', [*later, _reply('z')], conversation_id='c1', minute=3)
        assert 'NEWSECRET token' in await _same_as_the_scan(memory, sqlite, 'newsecret')
        assert 'NEWSECRET token' in await _same_as_the_scan(memory, sqlite, 'newsecret', run_id='r2')

    async def test_a_value_a_later_run_withdrew_is_not_found(self, tmp_path: Path) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        first = [ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]), _reply('x')]
        withdrawal = StatePart(
            key='secret', content='', withdrawn=True, on_change='rewrite', source=UserSource(), timestamp=_started(0)
        )
        later = [*first, ModelRequest(parts=[withdrawal, UserPromptPart('go')]), _reply('y')]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', first, conversation_id='c1', minute=1)
        assert 'OLDSECRET token' in await _same_as_the_scan(memory, sqlite, 'oldsecret')
        for store in (memory, sqlite):
            await _seed_run(store, 'r2', later, conversation_id='c1', minute=2)

        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret')).startswith('No matches')
        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret', run_id='r1')).startswith('No matches')
        start = await _same_as_the_scan(memory, sqlite, 'start', run_id='r1')
        assert any('start' in block for block in _excerpts(start))
        # The withdrawal itself isn't shown either.
        assert 'secret' not in await _same_as_the_scan(memory, sqlite, 'go', context_lines=1)

    async def test_a_value_replaced_in_the_same_run_is_not_shown_around_another_match(self, tmp_path: Path) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]),
            _reply('the LOTUS reply'),
            _user('more'),
            ModelRequest(parts=[_secret('NEWSECRET token')]),
            _reply('done'),
        ]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', messages, conversation_id='c1', minute=1)

        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret')).startswith('No matches')
        # The window around the match holds the request that stated the old value, but not the one that replaced it.
        rendered = await _same_as_the_scan(memory, sqlite, 'lotus', context_lines=1)
        assert 'the LOTUS reply' in rendered
        assert 'start' in rendered
        assert 'SECRET' not in rendered
        [match] = await SqliteIndexedHistorySource(sqlite).search(
            'lotus', conversation_id=None, run_id=None, limit=1, context_lines=1
        )
        # One message for each in the run, so the positions still hold.
        assert match.first_index == 0
        assert match.messages == [replace(messages[0], parts=messages[0].parts[:1]), *messages[1:3]]

    async def test_another_conversations_statement_does_not_replace_a_value(self, tmp_path: Path) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        for store in (memory, sqlite):
            await _seed_run(
                store, 'r1', [_user('start'), ModelRequest(parts=[_secret('OLDSECRET token')])], conversation_id='c1'
            )
            await _seed_run(
                store,
                'r2',
                [_user('other'), ModelRequest(parts=[_secret('NEWSECRET token')])],
                conversation_id='c2',
                minute=1,
            )

        assert 'OLDSECRET token' in await _same_as_the_scan(memory, sqlite, 'oldsecret')
        assert 'OLDSECRET token' in await _same_as_the_scan(memory, sqlite, 'oldsecret', run_id='r1')
        assert 'OLDSECRET token' in await _same_as_the_scan(memory, sqlite, 'oldsecret', conversation_id='c1')

    async def test_runs_without_a_conversation_count_as_one(self, tmp_path: Path) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        first = [ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]), _reply('x')]
        other: list[ModelMessage] = [_user('other'), ModelRequest(parts=[_secret('NEWSECRET token')])]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', first, minute=1)
            # Continues no run here, but has no conversation id either.
            await _seed_run(store, 'r2', other, minute=2)
            latest: list[ModelMessage] = [_user('third'), ModelRequest(parts=[_secret('LATEST token')])]
            await _seed_run(store, 'r3', latest, conversation_id='c2', minute=3)

        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret')).startswith('No matches')
        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret', run_id='r1')).startswith('No matches')
        assert 'NEWSECRET token' in await _same_as_the_scan(memory, sqlite, 'newsecret', run_id='r2')
        # Another conversation's statement replaces neither.
        assert 'LATEST token' in await _same_as_the_scan(memory, sqlite, 'latest')

    async def test_a_fork_keeps_the_value_its_source_replaced_later(self, tmp_path: Path) -> None:
        """A fork shares the message stating the value, and its document, with its source, but not the replacement."""
        database = tmp_path / 'sessions.db'
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=database)
        first = [ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]), _reply('x')]
        later = [*first, ModelRequest(parts=[_secret('NEWSECRET token')]), _reply('y')]
        for store in (memory, sqlite):
            await _seed_run(store, 'source', first, conversation_id='c1', minute=1)
            await _seed_run(store, 'fork', [*first, _user('a follow-up')], conversation_id='fork', minute=2)
            await _seed_run(store, 'replaced', later, conversation_id='c1', minute=3)

        assert 'OLDSECRET token' in await _same_as_the_scan(memory, sqlite, 'oldsecret', conversation_id='fork')
        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret', conversation_id='c1')).startswith('No matches')
        # Across every conversation, the fork's copy is inherited history, and its source replaced it.
        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret')).startswith('No matches')
        matches = await SqliteIndexedHistorySource(sqlite).search(
            'oldsecret', conversation_id=None, run_id=None, limit=10, context_lines=0, conversation_ids=['fork']
        )
        assert [match.run_id for match in matches] == ['fork']
        # One document, which every run holding the message points at.
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_documents WHERE words LIKE 'user start%'") == [
            (1,)
        ]

    # The index decodes the stored messages again, which warns each time.
    @pytest.mark.filterwarnings("ignore:Unknown capability part kind 'elsewhere.secret':UserWarning")
    async def test_a_value_stored_by_a_kind_this_process_has_not_imported_is_replaced(self, tmp_path: Path) -> None:
        """A statement of a `StatePart` kind this process hasn't imported loads as an unknown part, and still counts."""

        def unloaded(value: str) -> ModelRequest:
            dumped = ModelMessagesTypeAdapter.dump_python([ModelRequest(parts=[_secret(value)])], mode='json')
            dumped[0]['parts'][0]['kind'] = 'elsewhere.secret'
            with pytest.warns(UserWarning, match="Unknown capability part kind 'elsewhere.secret'"):
                [message] = ModelMessagesTypeAdapter.validate_python(dumped)
            assert isinstance(message, ModelRequest) and isinstance(message.parts[0], UnknownCapabilityPart)
            return message

        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        first: list[ModelMessage] = [_user('start'), unloaded('OLDSECRET token'), _reply('x')]
        later = [*first, unloaded('NEWSECRET token'), _reply('y')]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', first, conversation_id='c1', minute=1)
            await _seed_run(store, 'r2', later, conversation_id='c1', minute=2)

        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret')).startswith('No matches')
        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret', run_id='r1')).startswith('No matches')
        assert 'NEWSECRET token' in await _same_as_the_scan(memory, sqlite, 'newsecret')

    @pytest.mark.parametrize('withdraw', [False, True], ids=['replaced', 'withdrawn'])
    async def test_a_run_id_search_indexes_the_rest_of_the_conversation_first(
        self, tmp_path: Path, withdraw: bool
    ) -> None:
        """The first search of a fresh index is narrowed to the run holding the value, not the run replacing it."""
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        first = [ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]), _reply('x')]
        replacement = (
            StatePart(key='secret', content='', withdrawn=True, on_change='rewrite', source=UserSource())
            if withdraw
            else _secret('NEWSECRET token')
        )
        later = [*first, ModelRequest(parts=[replacement]), _reply('y')]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', first, conversation_id='c1', minute=1)
            await _seed_run(store, 'r2', later, conversation_id='c1', minute=2)

        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret', run_id='r1')).startswith('No matches')
        assert _rows(tmp_path / 'sessions.db', 'SELECT run_id FROM conversation_search_runs ORDER BY run_id') == [
            ('r1',),
            ('r2',),
        ]

    async def test_a_redacted_copy_leaves_the_original_findable(self, tmp_path: Path) -> None:
        """A copy that keeps the `record_id`, as the documented redaction does, is a statement of its own."""
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        original = _secret('OLDSECRET token')
        redacted = replace(original, content='[redacted]', change=None, base_hash=None)
        first = [ModelRequest(parts=[UserPromptPart('start'), original]), _reply('x')]
        later = [*first, ModelRequest(parts=[redacted, UserPromptPart('go')]), _reply('y')]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', first, conversation_id='c1', minute=1)
            await _seed_run(store, 'r2', later, conversation_id='c1', minute=2)

        assert 'OLDSECRET token' in await _same_as_the_scan(memory, sqlite, 'oldsecret')
        assert any('[redacted]' in block for block in _excerpts(await _same_as_the_scan(memory, sqlite, 'redacted')))

    async def test_another_conversations_statement_with_the_same_record_id_does_not_keep_a_value(
        self, tmp_path: Path
    ) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        original = _secret('OLDSECRET token')
        first = [ModelRequest(parts=[UserPromptPart('start'), original]), _reply('x')]
        later = [*first, ModelRequest(parts=[_secret('NEWSECRET token')]), _reply('y')]
        # The same words under another key, indexed last, so its row would hold this key for both.
        elsewhere = replace(original, key='other')
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', first, conversation_id='c1', minute=1)
            await _seed_run(store, 'r2', later, conversation_id='c1', minute=2)
            other: list[ModelMessage] = [_user('other'), ModelRequest(parts=[elsewhere])]
            await _seed_run(store, 'r3', other, conversation_id='c2', minute=3)

        rendered = await _same_as_the_scan(memory, sqlite, 'oldsecret')
        assert 'run: r3' in rendered
        assert 'run: r1' not in rendered
        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret', conversation_id='c1')).startswith('No matches')

    async def test_a_rewrite_ends_the_earlier_appended_values_of_its_key(self, tmp_path: Path) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        appended = StatePart(key='secret', content='OLDSECRET token', source=UserSource(), timestamp=_started(0))
        first = [ModelRequest(parts=[UserPromptPart('start'), appended]), _reply('x')]
        later = [*first, ModelRequest(parts=[_secret('NEWSECRET token')]), _reply('y')]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', first, conversation_id='c1', minute=1)
            await _seed_run(store, 'r2', later, conversation_id='c1', minute=2)

        assert (await _same_as_the_scan(memory, sqlite, 'oldsecret')).startswith('No matches')
        assert 'NEWSECRET token' in await _same_as_the_scan(memory, sqlite, 'newsecret')

    async def test_a_statement_repeated_within_a_message_is_found_as_the_scan_finds_it(self, tmp_path: Path) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        repeated = StatePart(key='note', content='NEWSECRET token', source=UserSource(), timestamp=_started(0))
        messages: list[ModelMessage] = [
            ModelRequest(parts=[repeated, repeated, UserPromptPart('one token')]),
            _user('another token token token'),
            _reply('x'),
        ]
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', messages, conversation_id='c1', minute=1)

        # Both copies are in the message the scan scores and shows, so both count in the ranking too.
        assert (await _same_as_the_scan(memory, sqlite, 'token')).count('NEWSECRET token') == 2

    async def test_statement_words_are_kept_apart_from_documents(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        statement = _secret('OLDSECRET token')
        await _seed_run(store, 'r1', [ModelRequest(parts=[UserPromptPart('start'), statement])], conversation_id='c1')
        assert 'OLDSECRET token' in await _search(_toolset(store), 'oldsecret')

        assert _rows(database, 'SELECT words FROM conversation_search_documents') == [('user start',)]
        statements = (
            'SELECT record_id, kind, key, on_change, withdrawn, length, words FROM conversation_search_statements'
        )
        assert _rows(database, statements) == [
            (statement.record_id, 'pydantic_ai.state', 'secret', 'rewrite', 0, 4, 'pydantic_ai state oldsecret token')
        ]
        assert _rows(
            database,
            'SELECT COUNT(*) FROM conversation_search_statement_fts WHERE conversation_search_statement_fts MATCH ?',
            ('oldsecret',),
        ) == [(1,)]

        # Deleting the run removes the statement with its document.
        await _write(database, "DELETE FROM snapshots WHERE run_id = 'r1'")
        await _write(database, "DELETE FROM runs WHERE run_id = 'r1'")
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_statements') == [(0,)]
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_document_statements') == [(0,)]
        assert _rows(
            database,
            'SELECT COUNT(*) FROM conversation_search_statement_fts WHERE conversation_search_statement_fts MATCH ?',
            ('oldsecret',),
        ) == [(0,)]

    async def test_an_index_of_an_earlier_format_is_rebuilt_without_replaced_values(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        first = [ModelRequest(parts=[UserPromptPart('start'), _secret('OLDSECRET token')]), _reply('x')]
        await _seed_run(store, 'r1', first, conversation_id='c1', minute=1)
        later = [*first, ModelRequest(parts=[_secret('NEWSECRET token')])]
        await _seed_run(store, 'r2', later, conversation_id='c1', minute=2)
        assert (await _search(_toolset(store), 'oldsecret')).startswith('No matches')
        # What an earlier format left behind: each statement's words in its message's document, and none apart.
        await _write(database, "UPDATE conversation_search_documents SET words = words || ' oldsecret', length = 3")
        await _write(database, 'DELETE FROM conversation_search_document_statements')
        await _write(database, "UPDATE conversation_search_runs SET format_version = '4-old.1'")
        await _write(database, "UPDATE conversation_search_meta SET value = '4-old' WHERE key = 'format'")

        assert (await _search(_toolset(SqliteStepStore(database=database)), 'oldsecret')).startswith('No matches')
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_documents WHERE words LIKE '%oldsecret%'") == [
            (0,)
        ]
        assert 'NEWSECRET token' in await _search(_toolset(store), 'newsecret')


class TestUnsupportedSetups:
    def test_a_store_subclass(self, tmp_path: Path) -> None:
        class _Store(SqliteStepStore):
            pass

        with pytest.raises(UserError, match='needs a `SqliteStepStore`, not `_Store`'):
            SqliteIndexedHistorySource(_Store(database=tmp_path / 'sessions.db'))

    def test_a_callers_connection(self, tmp_path: Path) -> None:
        conn = sqlite3.connect(tmp_path / 'sessions.db', check_same_thread=False)
        with pytest.raises(UserError, match='not `connection=`'):
            SqliteIndexedHistorySource(SqliteStepStore(connection=conn))
        conn.close()

    def test_an_external_media_store(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db', media_store=FileMediaStore(tmp_path / 'media'))
        with pytest.raises(UserError, match='default `media_store` or `None`'):
            SqliteIndexedHistorySource(store)

    async def test_inline_media_is_supported(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db', media_store=None)
        await _seed_run(store, 'r1', [_user('the GECKO note')])

        assert 'the GECKO note' in await _search(_toolset(store), 'gecko')


class TestIndexErrors:
    async def test_a_locked_database_raises_and_the_next_search_works(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed(store)
        toolset = _toolset(store)
        writer = sqlite3.connect(database, isolation_level=None)
        writer.execute('BEGIN IMMEDIATE')
        connect = sqlite3.connect

        def connect_without_waiting(database: Path, *, isolation_level: None, timeout: float) -> sqlite3.Connection:
            return connect(database, isolation_level=isolation_level, timeout=0)

        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, 'connect', connect_without_waiting)
            with pytest.raises(sqlite3.OperationalError, match='database is locked'):
                await _search(toolset, 'zebra')
        writer.execute('ROLLBACK')
        writer.close()

        assert 'ZEBRA' in await _search(toolset, 'zebra')

    @pytest.mark.parametrize('action', ['ABORT', 'ROLLBACK'])
    async def test_a_failed_index_write_raises_its_own_error(self, tmp_path: Path, action: str) -> None:
        """On a full disk or an I/O error SQLite rolls the whole transaction back itself (`ROLLBACK`).

        The rollback that follows must not replace that error with its own "no transaction is active".
        """
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the GECKO note')], minute=1)
        toolset = _toolset(store)
        assert 'the GECKO note' in await _search(toolset, 'gecko')
        # Fails the next index write, leaving the transaction open or already rolled back.
        await _write(
            database,
            'CREATE TRIGGER full_disk BEFORE INSERT ON conversation_search_messages '
            f"BEGIN SELECT RAISE({action}, 'database or disk is full'); END",
        )
        await _seed_run(store, 'r2', [_user('another GECKO note')], minute=2)

        with pytest.raises(sqlite3.DatabaseError, match='database or disk is full'):
            await _search(toolset, 'gecko')


def _response(*texts: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text) for text in texts], timestamp=_started(0))


async def _seed_edits(store: InMemoryStepStore | SqliteStepStore) -> None:
    """Snapshots a compaction rewrote: a request merged into a new one, a reply edited, an empty reply."""
    opening = _user('the opening')
    reply = _response('one MANGO', 'two')
    await _seed_run(
        store,
        'edited',
        [opening, reply],
        # A compaction merged the opening into a request with a new aside, ahead of the kept reply.
        [ModelRequest(parts=[*opening.parts, UserPromptPart(content='the KIWI aside')]), reply],
        # The reply was edited: its first part kept, a new one added, and an empty reply after it.
        [
            opening,
            _response('one MANGO', 'three PAPAYA'),
            ModelResponse(parts=[], timestamp=_started(0)),
            _user('next'),
        ],
        conversation_id='c1',
        minute=1,
    )
    await _seed_run(store, 'later', [opening, reply, _user('a later MANGO question')], conversation_id='c1', minute=2)


async def _parity(
    tmp_path: Path, seed: Callable[[InMemoryStepStore | SqliteStepStore], Awaitable[None]], queries: Sequence[str]
) -> SqliteStepStore:
    memory = InMemoryStepStore()
    sqlite = SqliteStepStore(database=tmp_path / 'sessions.db')
    await seed(memory)
    await seed(sqlite)
    for run_id in (None, 'edited'):
        for query in queries:
            expected = await _search(_toolset(memory, context_lines=1), query, run_id=run_id)
            actual = await _search(_toolset(sqlite, context_lines=1), query, run_id=run_id)
            assert _excerpts(actual) == _excerpts(expected), (run_id, query)
    return sqlite


class TestStoredMessages:
    """The index derives each stored message once, and rebuilds runs' records from the store's references."""

    async def test_compaction_edits_match_the_scan(self, tmp_path: Path) -> None:
        store = await _parity(tmp_path, _seed_edits, ('mango', 'papaya', 'kiwi', 'opening', 'next'))
        # Rebuild from persisted keys without any decoded layouts in the new source.
        expected = await _search(_toolset(store), 'mango')
        await _write(tmp_path / 'sessions.db', "UPDATE conversation_search_runs SET format_version = 'old'")
        assert await _search(_toolset(store), 'mango') == expected

    async def test_a_first_index_derives_the_store_front_to_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sqlite = SqliteStepStore(database=tmp_path / 'sessions.db')
        for i in range(50):
            messages: list[ModelMessage] = [_user(f'mango {i} {j}') for j in range(5)]
            await _seed_run(sqlite, str(i), messages, minute=i)
        # Only an interrupted snapshot holds this message, so no run's record derives its keys.
        await sqlite.register_run(RunRecord(run_id='held', started_at=_started(50)))
        held: list[ModelMessage] = [_user('a draft only an interrupted step holds')]
        await sqlite.save_snapshot(ContinuableSnapshot(run_id='held', step_index=0, messages=held, state='interrupted'))
        # More stored messages than one 200-message batch derives.
        (total,) = _rows(tmp_path / 'sessions.db', 'SELECT COUNT(*) FROM snapshot_messages')[0]
        assert total == 251
        before_any_run: list[object] = []

        async def count_derived() -> None:
            (derived,) = _rows(tmp_path / 'sessions.db', 'SELECT COUNT(*) FROM conversation_search_stored')[0]
            before_any_run.append(derived)

        _interleave(monkeypatch, 'SELECT seq, messages FROM snapshots', count_derived)

        assert 'mango' in await _search(_toolset(sqlite), 'mango')
        # Every stored message, over more than one batch, had its keys before the first run loaded.
        assert before_any_run == [total]
        (stored,) = _rows(tmp_path / 'sessions.db', 'SELECT COUNT(*) FROM conversation_search_stored')[0]
        assert stored == total
        # A message that does not decode is left for the run holding it.
        await _write(tmp_path / 'sessions.db', 'DELETE FROM conversation_search_stored')
        await _write(tmp_path / 'sessions.db', 'UPDATE snapshot_messages SET message = \'{"kind": "request"}\'')
        await _write(tmp_path / 'sessions.db', "UPDATE conversation_search_runs SET format_version = 'other'")
        assert 'No matches' in await _search(_toolset(sqlite), 'mango')

    async def test_conversation_ids_keep_the_history_a_fork_shares_with_one_left_out(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db')
        question, answer = _user('the shared HERON question'), _reply('an answer')
        await _seed_run(store, 'source', [question, answer], conversation_id='archived', minute=1)
        await _seed_run(store, 'fork', [question, answer, _user('a follow-up')], conversation_id='fork', minute=2)
        source = SqliteIndexedHistorySource(store)

        everything = await source.search('heron', conversation_id=None, run_id=None, limit=10, context_lines=0)
        fork_only = await source.search(
            'heron', conversation_id=None, run_id=None, limit=10, context_lines=0, conversation_ids=['fork']
        )
        nothing = await source.search(
            'heron', conversation_id=None, run_id=None, limit=10, context_lines=0, conversation_ids=[]
        )

        # Across every conversation the fork's copy is inherited history; without its source, it is the fork's own.
        assert [match.run_id for match in everything] == ['source']
        assert [(match.run_id, match.conversation_id) for match in fork_only] == [('fork', 'fork')]
        assert nothing == []
        with pytest.raises(TypeError, match='not one id as a string'):
            await source.search(
                'heron', conversation_id=None, run_id=None, limit=10, context_lines=0, conversation_ids='fork'
            )
        with pytest.raises(UserError, match='either `conversation_id` or `conversation_ids`'):
            await source.search(
                'heron', conversation_id='fork', run_id=None, limit=10, context_lines=0, conversation_ids=['fork']
            )

    async def test_a_fork_renders_again_what_it_shares_with_a_run_of_an_older_format(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        question, answer = _user('the shared HERON question'), _reply('an answer')
        await _seed_run(store, 'a1', [question, answer], conversation_id='A', minute=1)
        assert 'HERON' in await _search(_toolset(store, scope='conversation'), 'heron', conversation_id='A')
        # What an older release that rendered messages differently left behind.
        await _write(database, "UPDATE conversation_search_documents SET words = 'stale', length = 1")
        await _write(database, "UPDATE conversation_search_runs SET format_version = 'old.1'")
        await _write(database, "UPDATE conversation_search_meta SET value = 'old' WHERE key = 'format'")
        await _seed_run(store, 'b1', [question, answer, _user('a follow-up')], conversation_id='B', minute=2)

        # Searching only the fork renders the documents it shares with A again, though A's runs are out of scope.
        rendered = await _search(_toolset(store, scope='conversation'), 'heron', conversation_id='B')

        assert 'the shared HERON question' in rendered
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_documents WHERE words = 'stale'") == [(0,)]

    async def test_an_index_holding_a_request_scoped_system_prompt_is_rebuilt(self, tmp_path: Path) -> None:
        """An index a release that searched request-scoped prompts wrote stops matching them once it is rebuilt."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        request = ModelRequest(
            parts=[SystemPromptPart(content='the QUINCE budget', scope='request'), UserPromptPart(content='a question')]
        )
        await _seed_run(store, 'r1', [request, _reply('an answer')], minute=1)
        assert 'No matches' in await _search(_toolset(store), 'quince')
        # What a release that indexed request-scoped prompts left behind.
        await _write(database, "UPDATE conversation_search_documents SET words = words || ' quince'")
        assert 'No matches' not in await _search(_toolset(store), 'quince')
        await _write(database, "UPDATE conversation_search_runs SET format_version = 'old.1'")
        await _write(database, "UPDATE conversation_search_meta SET value = 'old' WHERE key = 'format'")

        assert 'No matches' in await _search(_toolset(store), 'quince')
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_documents WHERE words LIKE '%quince%'") == [
            (0,)
        ]
        assert 'a question' in await _search(_toolset(store), 'question')

    async def test_a_stored_message_that_stops_decoding_is_left_out_not_raised(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the broken EEL note')], minute=1)
        await _seed_run(store, 'r2', [_user('the healthy EEL note')], minute=2)
        assert 'the broken EEL note' in await _search(_toolset(store), 'eel')
        # Its keys are kept, so later decodes run outside the snapshot read that skips one that fails.
        await _write(
            database,
            'UPDATE snapshot_messages SET message = \'{"kind": "request", "parts": [{"part_kind": "bogus"}]}\' '
            'WHERE sha256 IN (SELECT r.sha256 FROM snapshot_message_refs r JOIN snapshots s ON s.seq = r.snapshot_seq '
            "WHERE s.run_id = 'r1')",
        )
        await _write(database, "UPDATE conversation_search_runs SET snapshot_count = 0 WHERE run_id = 'r1'")

        rendered = await _search(_toolset(store), 'eel')

        assert 'the healthy EEL note' in rendered
        assert 'broken' not in rendered
        # Its words are put together from its parts' words the index keeps, so it is only decoded to be shown.
        assert 'Run r1 left stale' not in caplog.text
        assert 'Matches in run r1 left out' in caplog.text

    async def test_a_message_holding_the_same_part_twice_is_found_as_the_scan_finds_it(self, tmp_path: Path) -> None:
        memory = InMemoryStepStore()
        sqlite = SqliteStepStore(database=tmp_path / 'sessions.db')
        part = UserPromptPart(content='the repeated EMU note')
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', [ModelRequest(parts=[part, part]), _reply('noted')], minute=1)

        expected = _excerpts(await _search(_toolset(memory, context_lines=0), 'emu'))

        assert _excerpts(await _search(_toolset(sqlite, context_lines=0), 'emu')) == expected
        assert expected

    async def test_a_part_too_large_to_keep_is_decoded_again(self, tmp_path: Path) -> None:
        """A message whose compaction note is removed is cut from its parts' keys, and a large part is decoded again."""
        memory = InMemoryStepStore()
        sqlite = SqliteStepStore(database=tmp_path / 'sessions.db')
        report = UserPromptPart(content='the big OKAPI report ' + 'filler ' * 10_000)
        request = ModelRequest(parts=[report, CompactionPart(content='older turns were left out', kind='truncation')])
        for store in (memory, sqlite):
            await _seed_run(store, 'r1', [request, _reply('noted')], minute=1)

        expected = _excerpts(await _search(_toolset(memory, context_lines=0), 'okapi'))

        assert _excerpts(await _search(_toolset(sqlite, context_lines=0), 'okapi')) == expected
        assert 'the big OKAPI report' in expected[0]

    async def test_a_conversation_search_derives_only_its_own_messages(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        for i in range(50):
            await _seed_run(store, str(i), [_user(f'kiwi {i}')], conversation_id='c1', minute=i)
        await _seed_run(store, 'other', [_user('another conversation')], conversation_id='c2', minute=50)

        assert 'kiwi' in await _search(_toolset(store, scope='conversation'), 'kiwi', conversation_id='c1')
        # The store is not read front to back first, which would derive the other conversation's message too.
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_stored') == [(50,)]

    async def test_a_sqlite_error_while_loading_a_run_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the IBEX note')], minute=1)

        async def fail() -> None:
            raise RuntimeError('the read is interrupted')

        _interleave(monkeypatch, 'FROM conversation_search_stored WHERE sha256 IN', fail)

        with pytest.raises(sqlite3.OperationalError, match='interrupted'):
            await _search(_toolset(store), 'ibex')
        # The run was not indexed without its message, so the next search finds it.
        assert 'the IBEX note' in await _search(_toolset(store), 'ibex')

    async def test_keys_outlive_a_process_but_not_the_stored_message(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the SALMON note')], minute=1)
        assert 'SALMON' in await _search(_toolset(store), 'salmon')
        # Hashes only, no text.
        assert 'salmon' not in str(_rows(database, 'SELECT * FROM conversation_search_stored')).lower()

        # Another process renders the run again from the stored keys.
        await _write(database, "UPDATE conversation_search_runs SET format_version = 'other'")
        assert 'SALMON' in await _search(_toolset(SqliteStepStore(database=database)), 'salmon')

        await _write(database, "DELETE FROM snapshots WHERE run_id = 'r1'")
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_stored') == [(0,)]

    async def test_snapshots_that_do_not_decode_are_skipped(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'missing', [_user('a missing EEL')], minute=1)
        broken: list[ModelMessage] = [_user('a broken EEL'), _user('another broken EEL')]
        await _seed_run(store, 'broken', broken, minute=2)
        await _seed_run(store, 'shared', broken, minute=5)
        await _seed_run(store, 'fine', [_user('a fine EEL')], minute=3)
        await _seed_run(store, 'short', [_user('a short EEL'), _user('and more')], minute=4)
        await _write(
            database,
            'DELETE FROM snapshot_message_refs WHERE position = 1 AND snapshot_seq IN '
            "(SELECT seq FROM snapshots WHERE run_id = 'short')",
        )
        (missing,) = _rows(
            database,
            'SELECT r.sha256 FROM snapshot_message_refs r JOIN snapshots s ON s.seq = r.snapshot_seq '
            "WHERE s.run_id = 'missing'",
        )
        await _write(database, 'DELETE FROM snapshot_messages WHERE sha256 = ?', missing)
        await _write(
            database,
            'UPDATE snapshot_messages SET message = \'{"kind": "request", "parts": [{"part_kind": "bogus"}]}\' '
            'WHERE sha256 IN (SELECT r.sha256 FROM snapshot_message_refs r JOIN snapshots s ON s.seq = r.snapshot_seq '
            "WHERE s.run_id = 'broken')",
        )

        rendered = await _search(_toolset(store), 'eel')

        assert 'a fine EEL' in rendered
        assert 'missing' not in rendered and 'broken' not in rendered and 'short' not in rendered
        assert 'Skipping unparsable snapshot row for run missing' in caplog.text
        assert 'Skipping unparsable snapshot row for run broken' in caplog.text
        assert 'Skipping unparsable snapshot row for run shared' in caplog.text

    async def test_a_snapshot_written_inline_is_searched(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await store.register_run(RunRecord(run_id='old', conversation_id='c1', started_at=_started(1)))
        messages: list[ModelMessage] = [_user('an inline HERON'), _reply('noted')]
        history = ModelMessagesTypeAdapter.dump_json(messages).decode()
        for step_index, stored in enumerate((history, '[{"kind": "bogus"}]', '"not a history"')):
            await _write(
                database,
                'INSERT INTO snapshots (run_id, step_index, conversation_id, timestamp, state, messages) '
                "VALUES ('old', ?, 'c1', '2026-01-01T00:00:00+00:00', 'complete', ?)",
                (step_index, stored),
            )

        matches = await SqliteIndexedHistorySource(store).search(
            'heron', conversation_id=None, run_id='old', limit=1, context_lines=1
        )

        assert [match.messages for match in matches] == [messages]
        assert 'Skipping unparsable snapshot row for run old' in caplog.text

    async def test_externalized_text_is_indexed(self, tmp_path: Path) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db', media_threshold_bytes=8)
        await _seed_run(store, 'r1', [_user('a long OTTER note that the store keeps outside the message')], minute=1)

        assert 'a long OTTER note' in await _search(_toolset(store), 'otter')

    async def test_concurrent_searches_restore_externalized_text_with_the_default_pool_taken(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """More concurrent searches than worker threads all finish, though each restores text on the default pool.

        The index runs on worker threads of its own, so a search waiting to restore text never holds the default
        pool's only thread, which the restore needs.
        """
        store = SqliteStepStore(database=tmp_path / 'sessions.db', media_threshold_bytes=8)
        for i in range(8):
            await _seed_run(
                store, f'r{i}', [_user(f'a long OTTER note {i} that the store keeps outside')], conversation_id=f'c{i}'
            )
        monkeypatch.setattr(anyio.to_thread.current_default_thread_limiter(), 'total_tokens', 1)
        toolset = _toolset(store, scope='conversation')
        found: dict[str, str] = {}

        async def search(conversation_id: str) -> None:
            found[conversation_id] = await _search(toolset, 'otter', conversation_id=conversation_id)

        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                for i in range(8):
                    tg.start_soon(search, f'c{i}')

        assert all(f'a long OTTER note {i}' in found[f'c{i}'] for i in range(8))

    async def test_a_sqlite_error_reading_externalized_text_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db', media_threshold_bytes=8)
        await _seed_run(store, 'r1', [_user('a long BADGER note that the store keeps outside the message')], minute=1)

        async def fail() -> None:
            raise RuntimeError('the media read is interrupted')

        _interleave(monkeypatch, 'SELECT bytes FROM', fail)

        with pytest.raises(sqlite3.OperationalError, match='interrupted'):
            await _search(_toolset(store), 'badger')
        # Neither skipped as undecodable nor indexed without the message: the next search finds it.
        assert 'a long BADGER note' in await _search(_toolset(store), 'badger')

    async def test_a_sqlite_error_in_the_front_to_back_pass_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = SqliteStepStore(database=tmp_path / 'sessions.db', media_threshold_bytes=8)
        for i in range(50):
            await _seed_run(store, str(i), [_user(f'a long LYNX note {i} that the store keeps outside it')], minute=i)

        async def fail() -> None:
            raise RuntimeError('the media read is interrupted')

        _interleave(monkeypatch, 'SELECT bytes FROM', fail)

        with pytest.raises(sqlite3.OperationalError, match='interrupted'):
            await _search(_toolset(store), 'lynx')
        assert 'a long LYNX note' in await _search(_toolset(store), 'lynx')

    async def test_a_document_dropped_while_loading_leaves_the_run_for_the_next_search(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        shared = _user('the shared WALRUS')
        await _seed_run(store, 'r1', [shared], minute=1)
        await _seed_run(store, 'r2', [shared], minute=2)
        assert 'WALRUS' in await _search(_toolset(store), 'walrus')
        await store.save_snapshot(ContinuableSnapshot(run_id='r2', step_index=1, messages=[shared, _reply('ok')]))

        async def race() -> None:
            # `r1` held the document, so `r2` loaded without its words; now `r1` is gone.
            await _write(database, "DELETE FROM snapshots WHERE run_id = 'r1'")
            await _write(database, "DELETE FROM runs WHERE run_id = 'r1'")

        _interleave(monkeypatch, 'BEGIN IMMEDIATE', race)
        indexed = "SELECT snapshot_count FROM conversation_search_runs WHERE run_id = 'r2'"
        # The write rolled back, so the run keeps its earlier rows and stays stale.
        assert 'the shared WALRUS' in await _search(_toolset(store), 'walrus')
        assert _rows(database, indexed) == [(1,)]

        assert 'the shared WALRUS' in await _search(_toolset(store), 'walrus')
        assert _rows(database, indexed) == [(2,)]

    async def test_messages_pruned_while_loading_words_are_read_from_the_loaded_snapshots(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Another process pruning a run's messages between reading its snapshots and its words fails no search."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the CRANE original')], minute=1)
        assert 'the CRANE original' in await _search(_toolset(store), 'crane')
        # Rendered again from the stored keys, so the words are read from the index, not kept from decoding the keys.
        await _write(database, "UPDATE conversation_search_runs SET format_version = 'other'")

        async def race() -> None:
            await _write(database, "DELETE FROM snapshots WHERE run_id = 'r1'")
            assert _rows(database, 'SELECT COUNT(*) FROM snapshot_messages') == [(0,)]
            # Releasing the message took its parts' words along.
            assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_parts') == [(0,)]

        _interleave(monkeypatch, 'FROM conversation_search_parts WHERE key IN', race)

        # The run is indexed as loaded; its window no longer matches the pruned run, so it is dropped.
        assert 'No matches' in await _search(_toolset(SqliteStepStore(database=database)), 'crane')
        assert 'No matches' in await _search(_toolset(SqliteStepStore(database=database)), 'crane')
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_messages WHERE run_id = 'r1'") == [(0,)]

    async def test_keys_of_a_message_released_while_loading_are_not_kept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keys derived for a message the store releases before they are written leave no row behind."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the PLOVER note')], minute=1)
        await _search(_toolset(store), 'warmup', run_id='absent')

        async def race() -> None:
            # Another process prunes the run, which releases the message whose keys this load derived.
            await _write(database, "DELETE FROM snapshots WHERE run_id = 'r1'")

        _interleave(monkeypatch, 'BEGIN IMMEDIATE', race)

        assert 'No matches' in await _search(_toolset(store), 'plover')
        assert _rows(database, 'SELECT COUNT(*) FROM snapshot_messages') == [(0,)]
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_stored') == [(0,)]

    def test_format_probes_cover_every_current_part_tag(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        dump = ModelMessagesTypeAdapter.dump_json
        seen: dict[str, set[str]] = {'request': set(), 'response': set()}

        def observe(messages: list[ModelMessage]) -> bytes:
            for message in messages:
                union = ModelRequestPart if isinstance(message, ModelRequest) else ModelResponsePart
                discriminator = get_args(union)[1].discriminator
                seen[message.kind].update(discriminator(part) for part in message.parts)
            return dump(messages)

        monkeypatch.setattr(ModelMessagesTypeAdapter, 'dump_json', observe)
        SqliteIndexedHistorySource(SqliteStepStore(database=tmp_path / 'sessions.db'))
        # Legacy retries load as a tool return or retry feedback, never under their old tags.
        legacy = {'retry-prompt', 'legacy-retry-tool-return', 'legacy-retry-feedback'}
        for kind, union in [('request', ModelRequestPart), ('response', ModelResponsePart)]:
            tags = {
                item.tag
                for member in get_args(get_args(union)[0])
                for item in get_args(member)
                if isinstance(item, pydantic.Tag)
            }
            assert seen[kind] == tags - legacy

    async def test_keys_are_derived_again_when_a_release_hashes_messages_differently(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keys kept from one release are derived again by a release that serializes messages differently.

        A later run of the conversation stores its inherited messages again, stamped, so their keys are derived by
        the new release. Kept keys from the old one would no longer match, and the inherited history would be found
        twice.
        """
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        question, answer = _user('the IGUANA question'), _reply('an answer')
        await _seed_run(store, 'r1', [question, answer], conversation_id='c1', minute=1)
        assert (await _search(_toolset(store, context_lines=0), 'iguana')).count('[run:') == 1
        before = {row[0]: row[1] for row in _rows(database, 'SELECT sha256, hash FROM conversation_search_stored')}
        assert len(before) == 2

        format_sql = "SELECT value FROM conversation_search_meta WHERE key = 'format'"
        previous = _rows(database, format_sql)
        dump = ModelMessagesTypeAdapter.dump_json

        def later_release(messages: list[ModelMessage]) -> bytes:
            return dump(messages) + b' '

        monkeypatch.setattr(ModelMessagesTypeAdapter, 'dump_json', later_release)
        await _seed_run(
            store,
            'r2',
            [replace(question, run_id='r2'), answer, _user('a follow-up')],
            conversation_id='c1',
            minute=2,
        )

        rendered = await _search(_toolset(SqliteStepStore(database=database), context_lines=0), 'iguana')

        assert rendered.count('[run:') == 1
        after = {row[0]: row[1] for row in _rows(database, 'SELECT sha256, hash FROM conversation_search_stored')}
        assert before.keys() < after.keys()
        assert all(after[sha256] != hash_ for sha256, hash_ in before.items())
        assert _rows(database, format_sql) != previous

    async def test_the_index_is_rendered_again_when_a_release_renders_messages_differently(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the QUOKKA question'), _reply('an answer')], minute=1)
        assert 'QUOKKA' in await _search(_toolset(store), 'quokka')
        format_sql = "SELECT value FROM conversation_search_meta WHERE key = 'format'"
        previous = _rows(database, format_sql)

        def later_release(message: ModelMessage) -> str:
            # A release whose rendering of every message differs, here by an extra word.
            return 'the quokka newword'

        monkeypatch.setattr('pydantic_ai_harness.conversation_search._fts.format_message', later_release)

        assert 'QUOKKA' in await _search(_toolset(SqliteStepStore(database=database)), 'quokka')
        assert _rows(database, format_sql) != previous
        stale_sql = "SELECT COUNT(*) FROM conversation_search_documents WHERE words NOT LIKE '%newword%'"
        assert _rows(database, stale_sql) == [(0,)]

    async def test_the_index_is_rebuilt_when_a_release_tells_compaction_parts_apart_differently(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the WALLABY question'), _reply('an answer')], minute=1)
        assert 'WALLABY' in await _search(_toolset(store), 'wallaby')
        format_sql = "SELECT value FROM conversation_search_meta WHERE key = 'format'"
        previous = _rows(database, format_sql)

        def later_release(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
            # A release that recognizes no compaction parts at all.
            return list(messages)

        monkeypatch.setattr('pydantic_ai_harness.conversation_search._fts.without_compaction_artifacts', later_release)

        assert 'WALLABY' in await _search(_toolset(SqliteStepStore(database=database)), 'wallaby')
        assert _rows(database, format_sql) != previous

    async def test_sources_on_two_releases_never_mix_their_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A long-lived source notices another release took the index over, and keeps only keys of its own release."""
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the TAPIR question'), _reply('an answer')], conversation_id='c1', minute=1)
        older = _toolset(store, context_lines=0)
        assert (await _search(older, 'tapir')).count('[run:') == 1
        before = {row[0]: row[1] for row in _rows(database, 'SELECT sha256, hash FROM conversation_search_stored')}
        format_sql = "SELECT value FROM conversation_search_meta WHERE key = 'format'"
        previous = _rows(database, format_sql)

        dump = ModelMessagesTypeAdapter.dump_json

        def later_release(messages: list[ModelMessage]) -> bytes:
            return dump(messages) + b' '

        with monkeypatch.context() as patch:
            patch.setattr(ModelMessagesTypeAdapter, 'dump_json', later_release)
            newer = _toolset(SqliteStepStore(database=database), context_lines=0)
            assert (await _search(newer, 'tapir')).count('[run:') == 1
        assert _rows(database, format_sql) != previous

        # The older source, still alive, takes the index back instead of adding its keys to the newer release's.
        await _seed_run(store, 'r2', [_user('a TAPIR follow-up')], conversation_id='c1', minute=2)
        assert (await _search(older, 'tapir')).count('[run:') == 2
        assert _rows(database, format_sql) == previous
        after = {row[0]: row[1] for row in _rows(database, 'SELECT sha256, hash FROM conversation_search_stored')}
        assert {sha256: after.get(sha256) for sha256 in before} == before

    async def test_a_run_loaded_while_another_release_takes_the_index_over_is_not_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the first NUMBAT note')], minute=1)
        assert 'NUMBAT' in await _search(_toolset(store), 'numbat')
        format_sql = "SELECT value FROM conversation_search_meta WHERE key = 'format'"
        ours = _rows(database, format_sql)
        await _seed_run(store, 'r2', [_user('the second NUMBAT note')], minute=2)

        async def take_over() -> None:
            # What a process on a release that serializes messages differently does when it finds this format.
            await _write(database, 'DELETE FROM conversation_search_stored')
            await _write(database, "UPDATE conversation_search_meta SET value = 'other' WHERE key = 'format'")

        _interleave(monkeypatch, 'BEGIN IMMEDIATE', take_over)
        source = _toolset(store)
        await _search(source, 'numbat')

        # The run loaded under the other release's keys is left stale, not recorded under this format.
        assert _rows(database, "SELECT run_id FROM conversation_search_runs WHERE run_id = 'r2'") == []
        # The next search takes the index back and records it.
        assert 'the second NUMBAT note' in await _search(source, 'numbat')
        assert _rows(database, format_sql) == ours

    async def test_parts_that_differ_only_in_key_order_are_told_apart(self, tmp_path: Path) -> None:
        """Reordered tool-call arguments hash differently, as in the scan, so neither copy hides the other."""
        memory = InMemoryStepStore()
        sqlite = SqliteStepStore(database=tmp_path / 'sessions.db')
        question = _user('look it up')
        first, again = ({'animal': 'wombat', 'n': 1}, {'n': 1, 'animal': 'wombat'})
        for store in (memory, sqlite):
            for minute, args in enumerate((first, again), start=1):
                call = ModelResponse(
                    parts=[ToolCallPart(tool_name='look', args=args, tool_call_id='t1')],
                    timestamp=_started(0),
                )
                await _seed_run(store, f'r{minute}', [question, call], conversation_id='c1', minute=minute)

        expected = _excerpts(await _search(_toolset(memory, context_lines=0), 'wombat'))

        assert _excerpts(await _search(_toolset(sqlite, context_lines=0), 'wombat')) == expected
        # Each run's call is its own: the second is not the first's inherited copy.
        assert len(expected) == 2


_PART_QUERIES = ('lark', 'robin', 'pipit', 'wren', 'finch', 'oldsecret', 'newsecret', 'event', 'status', 'answer')
_PART_RUNS = ('grown', 'continued', 'restated', 'dynamic', 'regenerated')


async def _seed_part_copies(store: InMemoryStepStore | SqliteStepStore) -> None:
    """Copies compaction edited of a request growing a part at a time, with bookkeeping and a statement in it.

    Also a request left with nothing but bookkeeping once its summary is taken out, one left with nothing at all, and
    a dynamic system prompt generated again with a new timestamp.
    """
    delta = InstructionDeltaPart(id=InstructionId(AgentInstructionSource(), name='state'), content='status ROBIN')
    opening = ModelRequest(parts=[UserPromptPart(content='the opening LARK question'), _secret('OLDSECRET lark')])
    ids = [f't{index}' for index in range(4)]
    call = ModelResponse(
        parts=[ToolCallPart(tool_name='watch', args={'bird': 'lark'}, tool_call_id=id_) for id_ in ids],
        timestamp=_started(0),
    )
    events = [
        ToolReturnPart(tool_name='watch', content=f'the LARK event {index}', tool_call_id=id_, timestamp=_started(0))
        for index, id_ in enumerate(ids)
    ]
    growing = [[opening, call, ModelRequest(parts=[*events[:count], delta])] for count in range(1, len(events) + 1)]
    grown, answer = growing[-1][-1], _response('the LARK answer')
    summary = CompactionPart(content='a summary of the LARK talk', metadata={SUMMARY_METADATA_KEY: True})
    # A summary merged with the opening and a new aside, ahead of the kept tail.
    merged = ModelRequest(parts=[summary, *opening.parts, UserPromptPart(content='a new PIPIT aside')])
    await _seed_run(
        store, 'grown', *growing, [opening, call, grown, answer], [merged, call, grown, answer], conversation_id='c1'
    )
    note = CompactionPart(content='older turns were left out', kind='truncation')
    noted = ModelRequest(parts=[note, UserPromptPart(content='the next WREN question')])
    # One left with nothing, one with nothing but bookkeeping, once what compaction wrote is taken out.
    head = [ModelRequest(parts=[note]), ModelRequest(parts=[summary, delta]), grown, answer, noted]
    await _seed_run(store, 'continued', head, [*head, _reply('a WREN reply')], conversation_id='c1', minute=2)
    restated = ModelRequest(parts=[_secret('NEWSECRET lark')])
    await _seed_run(
        store, 'restated', [opening, call, grown, answer, restated, _reply('noted')], conversation_id='c1', minute=3
    )
    rules = SystemPromptPart(content='the FINCH rules', dynamic_ref='rules', timestamp=_started(1))
    first = ModelRequest(parts=[rules, UserPromptPart(content='go')])
    await _seed_run(store, 'dynamic', [first, _reply('ok')], conversation_id='c2', minute=4)
    again = ModelRequest(parts=[replace(rules, timestamp=_started(2)), UserPromptPart(content='go')])
    await _seed_run(
        store, 'regenerated', [again, _reply('ok'), _user('more FINCH please')], conversation_id='c2', minute=5
    )


async def _same_excerpts(memory: InMemoryStepStore, sqlite: SqliteStepStore, run_ids: Sequence[str | None]) -> None:
    for run_id in run_ids:
        for query in _PART_QUERIES:
            expected = await _search(_toolset(memory, context_lines=1), query, run_id=run_id)
            actual = await _search(_toolset(sqlite, context_lines=1), query, run_id=run_id)
            assert _excerpts(actual) == _excerpts(expected), (run_id, query)


class TestPartWords:
    """Documents and edited copies are put together from each part's words, kept once per part."""

    async def test_edited_copies_match_the_scan(self, tmp_path: Path) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        await _seed_part_copies(memory)
        await _seed_part_copies(sqlite)

        await _same_excerpts(memory, sqlite, (None, *_PART_RUNS))

        assert 'the LARK event 3' in await _search(_toolset(sqlite, context_lines=0), 'event')
        assert 'No matches' in await _search(_toolset(sqlite), 'oldsecret')

    async def test_a_copy_left_with_only_bookkeeping_is_the_stored_message_it_equals(self, tmp_path: Path) -> None:
        """A copy cut down to an instruction change has the keys of a stored request holding just that change."""
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        delta = InstructionDeltaPart(id=InstructionId(AgentInstructionSource(), name='state'), content='status MAGPIE')
        summary = CompactionPart(content='a summary', metadata={SUMMARY_METADATA_KEY: True})
        question = _user('a question')
        for store in (memory, sqlite):
            await _seed_run(
                store,
                'r1',
                [question, ModelRequest(parts=[delta])],
                # The summary is taken out, leaving a copy equal to the request before.
                [question, ModelRequest(parts=[summary, delta]), _reply('an answer')],
                minute=1,
            )

        expected = await _search(_toolset(memory, context_lines=0), 'magpie')
        actual = await _search(_toolset(sqlite, context_lines=0), 'magpie')

        assert _excerpts(actual) == _excerpts(expected)
        assert actual.count('MAGPIE') == 1

    async def test_a_first_index_decodes_no_stored_message_after_reading_the_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=tmp_path / 'sessions.db')
        await _seed_part_copies(memory)
        await _seed_part_copies(sqlite)
        # Every run's messages are read front to back first, as for a first index of a large database.
        monkeypatch.setattr('pydantic_ai_harness.conversation_search._fts._PREPARE_FROM_RUNS', 1)
        decoded: list[tuple[str, bool]] = []
        # Patched by path, as the other internals here are, so the test doesn't import the private class.
        messages = importlib.import_module('pydantic_ai_harness.conversation_search._fts')._StoredRecords.messages

        def counted(
            self: object, conn: sqlite3.Connection, shas: Sequence[str], *, full: bool = False
        ) -> dict[str, ModelMessage]:
            decoded.extend((sha, full) for sha in shas)
            return messages(self, conn, shas, full=full)

        monkeypatch.setattr('pydantic_ai_harness.conversation_search._fts._StoredRecords.messages', counted)

        await _same_excerpts(memory, sqlite, (None,))

        # Showing a match decodes it, with its instructions (`full`); indexing must not.
        assert [sha for sha, full in decoded if not full] == []
        # Each part's words are kept once, though every version of the growing request holds the first event.
        first_event = "SELECT COUNT(*) FROM conversation_search_parts WHERE words LIKE '%event 0%'"
        assert _rows(tmp_path / 'sessions.db', first_event) == [(1,)]

    async def test_a_part_two_messages_hold_outlives_one_of_them(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        shared = UserPromptPart(content='the shared EGRET note')
        await _seed_run(store, 'r1', [ModelRequest(parts=[shared, UserPromptPart(content='only the first')])], minute=1)
        await _seed_run(store, 'r2', [ModelRequest(parts=[shared, UserPromptPart(content='only the other')])], minute=2)
        assert 'EGRET' in await _search(_toolset(store), 'egret')
        egret = "SELECT refs FROM conversation_search_parts WHERE words LIKE '%egret%'"
        assert _rows(database, egret) == [(2,)]

        await _write(database, "DELETE FROM snapshots WHERE run_id = 'r1'")

        assert _rows(database, egret) == [(1,)]
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_parts WHERE words LIKE '%first%'") == [(0,)]
        await _write(database, "DELETE FROM snapshots WHERE run_id = 'r2'")
        # Nothing of a deleted conversation's text stays behind.
        assert _rows(database, 'SELECT COUNT(*) FROM conversation_search_parts') == [(0,)]

    async def test_words_the_index_no_longer_holds_are_rendered_from_the_message(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        memory, sqlite = InMemoryStepStore(), SqliteStepStore(database=database)
        await _seed_part_copies(memory)
        await _seed_part_copies(sqlite)
        assert 'the LARK answer' in await _search(_toolset(sqlite), 'answer')
        # Every document is rendered again, and no part's words are left to put it together from.
        await _write(database, 'DELETE FROM conversation_search_parts')
        await _write(database, "UPDATE conversation_search_runs SET format_version = 'other'")

        await _same_excerpts(memory, sqlite, (None,))

    async def test_a_run_whose_words_need_a_message_that_no_longer_decodes_is_left_stale(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('the broken HERON note')], minute=1)
        assert 'the broken HERON note' in await _search(_toolset(store), 'heron')
        await _write(
            database,
            'UPDATE snapshot_messages SET message = \'{"kind": "request", "parts": [{"part_kind": "bogus"}]}\'',
        )
        # Rendered again, with no part's words left to put it together from, so the message must be decoded.
        await _write(database, 'DELETE FROM conversation_search_parts')
        await _write(database, "UPDATE conversation_search_runs SET format_version = 'other'")

        assert 'broken' not in await _search(_toolset(store), 'heron')
        assert 'Run r1 left stale' in caplog.text
        assert _rows(database, 'SELECT format_version FROM conversation_search_runs') == [('other',)]

    async def test_an_index_with_the_stored_columns_of_an_earlier_format_is_rebuilt(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_part_copies(store)
        expected = await _search(_toolset(store), 'lark')
        # What an earlier format left behind: its own columns, and no parts' words.
        await _write(database, 'DROP TABLE conversation_search_parts')
        await _write(database, 'DROP TABLE conversation_search_stored')
        await _write(
            database,
            'CREATE TABLE conversation_search_stored (sha256 TEXT PRIMARY KEY, hash TEXT NOT NULL, '
            'parts TEXT NOT NULL, deltas TEXT NOT NULL, consumed INTEGER NOT NULL, artifacts INTEGER NOT NULL) '
            'WITHOUT ROWID',
        )
        await _write(database, "INSERT INTO conversation_search_stored VALUES ('old', 'old', 'old', '', 1, 0)")
        await _write(database, "UPDATE conversation_search_meta SET value = 'old' WHERE key = 'format'")
        await _write(database, "UPDATE conversation_search_runs SET format_version = 'old.1'")

        assert await _search(_toolset(SqliteStepStore(database=database)), 'lark') == expected
        assert 'rest' in {row[1] for row in _rows(database, 'PRAGMA table_info(conversation_search_stored)')}
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_stored WHERE sha256 = 'old'") == [(0,)]
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_parts WHERE words LIKE '%lark%'") != [(0,)]

    async def test_the_index_is_rebuilt_when_a_release_keys_bookkeeping_words_differently(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_part_copies(store)
        assert 'ROBIN' in await _search(_toolset(store), 'robin')
        format_sql = "SELECT value FROM conversation_search_meta WHERE key = 'format'"
        previous = _rows(database, format_sql)

        def later_release(part: InstructionDeltaPart) -> str:
            return 'b' * 16

        monkeypatch.setattr('pydantic_ai_harness.conversation_search._fts._bookkeeping_key', later_release)

        assert 'ROBIN' in await _search(_toolset(SqliteStepStore(database=database)), 'robin')
        assert _rows(database, format_sql) != previous
        assert _rows(database, 'SELECT key FROM conversation_search_parts WHERE key = ?', ('b' * 16,)) == [('b' * 16,)]


def _delta(
    database: Path, run_id: str, step_index: int, base_step: int, prefix_len: int, *, whole: bool = False
) -> None:
    """Store a run's snapshot as `SqliteStepStore` keeps a delta of a newer one.

    Its first `prefix_len` messages are then its `base_step` snapshot's, and it keeps references only from there on.
    `whole` keeps every reference, as the store does for the newest `complete` snapshot it marked as a delta.
    """
    conn = sqlite3.connect(database)
    with conn:
        seqs = dict(conn.execute('SELECT step_index, seq FROM snapshots WHERE run_id = ?', (run_id,)).fetchall())
        conn.execute(
            'UPDATE snapshots SET base_seq = ?, prefix_len = ? WHERE seq = ?',
            (seqs[base_step], prefix_len, seqs[step_index]),
        )
        if not whole:
            conn.execute(
                'DELETE FROM snapshot_message_refs WHERE snapshot_seq = ? AND position < ?',
                (seqs[step_index], prefix_len),
            )
    conn.close()


async def _seed_deltas(store: InMemoryStepStore | SqliteStepStore) -> None:
    """Runs whose earlier snapshots `_layout_deltas` stores as deltas, each holding a message only they hold."""
    opening, summary, after = _user('the opening'), _user('the SUMMARY of it'), _user('after compaction')
    rewritten = _response('a rewritten answer')
    await _seed_run(
        store,
        'compacted',
        [opening, _response('an early MANGO')],
        [opening, rewritten, _user('next')],
        # A compaction replaced the history, so this snapshot shares nothing with the one before.
        [summary, after],
        [summary, after, _response('a later answer')],
        conversation_id='c1',
        minute=1,
    )
    start, settled, go_on = _user('the start'), _response('a settled reply'), _user('go on')
    await store.register_run(RunRecord(run_id='interrupted', conversation_id='c2', started_at=_started(2)))
    steps: list[tuple[list[ModelMessage], SnapshotState]] = [
        ([start, _response('a PELICAN draft')], 'complete'),
        ([start, settled, go_on], 'interrupted'),
        ([start, settled, go_on, _response('done')], 'complete'),
    ]
    for step_index, (messages, state) in enumerate(steps):
        await store.save_snapshot(
            ContinuableSnapshot(run_id='interrupted', step_index=step_index, messages=messages, state=state)
        )
    hello = _user('hello there')
    await _seed_run(
        store,
        'marked',
        [hello, _response('a HERON sighting')],
        [hello, _response('no birds'), _user('bye')],
        conversation_id='c3',
        minute=3,
    )


def _layout_deltas(database: Path) -> None:
    _delta(database, 'compacted', 0, 1, 1)
    _delta(database, 'compacted', 2, 3, 2)
    # The base is `interrupted`, and a delta itself.
    _delta(database, 'interrupted', 0, 1, 1)
    _delta(database, 'interrupted', 1, 2, 3)
    # Marked as a delta, but still referencing its first message: whole.
    _delta(database, 'marked', 0, 1, 1, whole=True)


_DELTA_QUERIES = (
    'mango',
    'rewritten',
    'summary',
    'compaction',
    'later',
    'opening',
    'pelican',
    'settled',
    'done',
    'start',
    'heron',
    'birds',
    'hello',
)


class TestDeltaSnapshots:
    """Snapshots `SqliteStepStore` keeps as deltas of newer ones are read whole, as the store's own reads put them together."""

    async def test_earlier_only_messages_match_the_scan(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        memory = InMemoryStepStore()
        sqlite = SqliteStepStore(database=database)
        await _seed_deltas(memory)
        await _seed_deltas(sqlite)
        _layout_deltas(database)
        assert _rows(database, "SELECT COUNT(*) FROM snapshots WHERE base_seq IS NOT NULL AND run_id != 'marked'") == [
            (4,)
        ]

        for run_id in (None, 'compacted', 'interrupted', 'marked'):
            for query in _DELTA_QUERIES:
                expected = await _search(_toolset(memory, context_lines=1), query, run_id=run_id)
                actual = await _search(_toolset(sqlite, context_lines=1), query, run_id=run_id)
                assert _excerpts(actual) == _excerpts(expected), (run_id, query)

        # Each is held only by a snapshot stored as a delta, or marked as one.
        rendered = await _search(_toolset(sqlite, context_lines=0), 'mango pelican heron')
        assert 'an early MANGO' in rendered
        assert 'a PELICAN draft' in rendered
        assert 'a HERON sighting' in rendered

    async def test_tiny_cache_limits_match_the_scan(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """With every cache limit crossed while loading, parts and keys let go are decoded or read again."""
        database = tmp_path / 'sessions.db'
        memory = InMemoryStepStore()
        sqlite = SqliteStepStore(database=database)
        # A request that collects a part per event, stored again with each new part.
        events = [UserPromptPart(content=f'the KOALA event {index}') for index in range(6)]
        for store in (memory, sqlite):
            await _seed(store)
            await _seed_deltas(store)
            snapshots: list[list[ModelMessage]] = [
                [ModelRequest(parts=events[:count])] for count in range(1, len(events) + 1)
            ]
            await _seed_run(store, 'events', *snapshots, conversation_id='c4', minute=8)
        _layout_deltas(database)
        for name, limit in (('_MAX_PARTS_BYTES', 400), ('_MAX_REMEMBERED_KEYS', 5)):
            monkeypatch.setattr(f'pydantic_ai_harness.conversation_search._fts.{name}', limit)

        for query in (*_QUERIES, *_DELTA_QUERIES, 'koala event'):
            expected = await _search(_toolset(memory, context_lines=1), query)
            actual = await _search(_toolset(sqlite, context_lines=1), query)
            assert _excerpts(actual) == _excerpts(expected), query
        assert 'the KOALA event 5' in await _search(_toolset(sqlite, context_lines=0), 'koala')

    async def test_a_delta_whose_base_is_gone_is_skipped(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_run(
            store, 'r1', [_user('the opening'), _response('an early MANGO')], [_user('the opening')], minute=1
        )
        _delta(database, 'r1', 0, 1, 1)
        await _write(database, "UPDATE snapshots SET base_seq = -1 WHERE run_id = 'r1' AND base_seq IS NOT NULL")

        assert 'No matches' in await _search(_toolset(store), 'mango')
        assert 'Skipping unparsable snapshot row for run r1' in caplog.text

    async def test_a_run_indexed_by_an_earlier_record_version_is_indexed_again(self, tmp_path: Path) -> None:
        database = tmp_path / 'sessions.db'
        store = SqliteStepStore(database=database)
        await _seed_deltas(store)
        _layout_deltas(database)
        assert 'an early MANGO' in await _search(_toolset(store), 'mango')
        stored = _rows(database, 'SELECT * FROM conversation_search_stored ORDER BY sha256')
        formats = _rows(database, 'SELECT DISTINCT format_version FROM conversation_search_runs')
        format_sql = "SELECT value FROM conversation_search_meta WHERE key = 'format'"
        [(format_version,)] = _rows(database, format_sql)

        # What an earlier record version that skipped delta snapshots indexed: the same state, without the message
        # only one holds.
        await _write(
            database,
            "DELETE FROM conversation_search_messages WHERE run_id = 'compacted' AND hash || ' ' || deltas IN "
            "(SELECT hash || ' ' || deltas FROM conversation_search_documents WHERE words LIKE '%mango%')",
        )
        await _write(
            database,
            'UPDATE conversation_search_runs SET format_version = ?',
            (f'{format_version}.0',),
        )
        assert _rows(database, "SELECT COUNT(*) FROM conversation_search_documents WHERE words LIKE '%mango%'") == [
            (0,)
        ]

        assert 'an early MANGO' in await _search(_toolset(SqliteStepStore(database=database)), 'mango')
        assert _rows(database, 'SELECT DISTINCT format_version FROM conversation_search_runs') == formats
        # Only the runs are indexed again: each stored message's keys are kept.
        assert _rows(database, 'SELECT * FROM conversation_search_stored ORDER BY sha256') == stored
        assert _rows(database, format_sql) == [(format_version,)]

    async def test_echo_exclusion_and_middle_window_timestamp(self, tmp_path: Path) -> None:
        database = tmp_path / 'echo.db'
        store = SqliteStepStore(database=database)
        t0 = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)
        t1 = datetime(2026, 11, 18, 14, 32, tzinfo=UTC)
        t2 = datetime(2026, 11, 20, 16, 45, tzinfo=UTC)
        t3 = datetime(2026, 11, 21, 10, 0, tzinfo=UTC)
        await _seed_run(
            store,
            'r1',
            [
                ModelRequest(parts=[UserPromptPart('opening context')], timestamp=t0),
                ModelRequest(parts=[UserPromptPart('real QUARTZ note')], timestamp=t1),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='search_conversation_history',
                            args={'query': 'ECHO_NEEDLE'},
                            tool_call_id='s1',
                            tool_kind='conversation_search.search_conversation_history',
                        )
                    ],
                    timestamp=t2,
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='search_conversation_history',
                            content='ECHO_NEEDLE recalled',
                            tool_call_id='s1',
                            tool_kind='conversation_search.search_conversation_history',
                        )
                    ],
                    timestamp=t3,
                ),
            ],
            conversation_id='c1',
            minute=1,
        )
        toolset = _toolset(store, context_lines=1)
        assert 'No matches' in await _search(toolset, 'ECHO_NEEDLE')
        rendered = await _search(toolset, 'QUARTZ')
        # Match is at message 1 (t1) inside messages 0-2, not message 0 (t0).
        assert '[matched 2026-11-18 14:32 UTC | run: r1 | conversation: c1 | messages 0-2]\n' in rendered
        assert 'ECHO_NEEDLE' not in rendered
        # Wider window (`messages 0-3`) spans both the tagged call (msg 2) and tagged return (msg 3): both are stripped.
        wide = await _search(_toolset(store, context_lines=2), 'QUARTZ')
        assert '[matched 2026-11-18 14:32 UTC | run: r1 | conversation: c1 | messages 0-3]\n' in wide
        assert 'search_conversation_history' not in wide
        assert 'ECHO_NEEDLE' not in wide

    async def test_format_fingerprint_invalidates_pre_echo_index(self, tmp_path: Path) -> None:
        database = tmp_path / 'fingerprint.db'
        store = SqliteStepStore(database=database)
        await _seed_run(store, 'r1', [_user('hello world')], conversation_id='c1', minute=1)
        assert 'hello world' in await _search(_toolset(store), 'hello')
        [(format_version,)] = _rows(database, "SELECT value FROM conversation_search_meta WHERE key = 'format'")
        assert not str(format_version).endswith('22a46a245e60c135')
