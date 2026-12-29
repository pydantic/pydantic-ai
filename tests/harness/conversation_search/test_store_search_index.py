"""Tests for opt-in database search indexes on `SqliteConversationStore` and `PostgresConversationStore`.

Not VCR tests: all behavior is store-local SQL, FTS5/tsvector candidate matching, and BM25 ranking.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import anyio.to_thread
import pytest
from pydantic import BaseModel, Field

from pydantic_ai import Agent
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import ConversationEntry, ConversationStore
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
from pydantic_ai_harness.conversation_search import (
    ConversationSearch,
    ConversationStoreHistorySource,
    HistoryMatches,
    SqliteIndexedHistorySource,
)
from pydantic_ai_harness.conversation_store import PostgresConversationStore, SqliteConversationStore
from pydantic_ai_harness.media import FileMediaStore, MediaContext
from pydantic_ai_harness.step_persistence import SqliteStepStore
from tests.harness._postgres_sqlite import SqlitePool

_MAX_INDEXED_CHARS = 32_768
_MAX_TOKEN_BYTES = 256


def _turn(
    prompt: str,
    reply: str,
    *,
    run_id: str | None = None,
    timestamp: datetime | None = None,
) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(prompt)], run_id=run_id, timestamp=timestamp),
        ModelResponse(parts=[TextPart(reply)], run_id=run_id, timestamp=timestamp or datetime(2026, 8, 4, tzinfo=UTC)),
    ]


async def _save(
    store: ConversationStore,
    conversation_id: str,
    messages: list[ModelMessage],
    *,
    scope: str | None = None,
) -> list[ConversationEntry]:
    return await store.save(Conversation(conversation_id=conversation_id, messages=messages), scope=scope)


def _search_model(query: str) -> FunctionModel:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if isinstance(messages[-1].parts[-1], UserPromptPart):
            return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': query})])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(model)


def _match_snapshot(hits: HistoryMatches) -> list[tuple[str | None, int | None, list[list[object]]]]:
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


def _tool_return(messages: list[ModelMessage]) -> str:
    [answer] = [
        part.model_response_str() for message in messages for part in message.parts if isinstance(part, ToolReturnPart)
    ]
    return answer


@dataclass
class _IndexedFixture:
    kind: Literal['sqlite_file', 'sqlite_conn', 'postgres']
    store: SqliteConversationStore | PostgresConversationStore
    unindexed_store: SqliteConversationStore | PostgresConversationStore
    count_search_rows: Callable[[], Awaitable[int]]
    mark_version_stale: Callable[[], Awaitable[None]]
    delete_entry_raw: Callable[[str], Awaitable[None]]
    corrupt_entry_message: Callable[[str], Awaitable[None]]
    read_indexed_tokens: Callable[[str], Awaitable[str]]
    media_store: FileMediaStore


def _make_sqlite_file_fixture(tmp_path: Path, media_store: FileMediaStore) -> _IndexedFixture:
    db_path = tmp_path / 'indexed.db'
    store = SqliteConversationStore(database=db_path, media_store=media_store, search_index=True)
    unindexed = SqliteConversationStore(database=db_path, media_store=media_store, search_index=False)

    async def count_rows() -> int:
        with closing(sqlite3.connect(db_path)) as conn:
            return int(conn.execute('SELECT count(*) FROM conversation_entry_search').fetchone()[0])

    async def mark_stale() -> None:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute('UPDATE conversation_entry_search SET version = 0')
            conn.commit()

    async def delete_entry_raw(entry_id: str) -> None:
        def _delete() -> None:
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute('DELETE FROM conversation_entries WHERE id = ?', (entry_id,))
                conn.commit()

        await anyio.to_thread.run_sync(_delete)

    async def corrupt_entry_message(entry_id: str) -> None:
        def _corrupt() -> None:
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute(
                    'UPDATE conversation_messages SET message = ? '
                    'WHERE sha256 = (SELECT sha256 FROM conversation_entries WHERE id = ?)',
                    ('{corrupt json', entry_id),
                )
                conn.commit()

        await anyio.to_thread.run_sync(_corrupt)

    async def read_indexed_tokens(entry_id: str) -> str:
        with closing(sqlite3.connect(db_path)) as conn:
            row = conn.execute(
                'SELECT tokens FROM conversation_entry_search WHERE entry_id = ?', (entry_id,)
            ).fetchone()
            assert row is not None
            return str(row[0])

    return _IndexedFixture(
        'sqlite_file',
        store,
        unindexed,
        count_rows,
        mark_stale,
        delete_entry_raw,
        corrupt_entry_message,
        read_indexed_tokens,
        media_store,
    )


def _make_sqlite_conn_fixture(conn: sqlite3.Connection, media_store: FileMediaStore) -> _IndexedFixture:
    store = SqliteConversationStore(connection=conn, media_store=media_store, search_index=True)
    unindexed = SqliteConversationStore(connection=conn, media_store=media_store, search_index=False)

    async def count_rows() -> int:
        return int(conn.execute('SELECT count(*) FROM conversation_entry_search').fetchone()[0])

    async def mark_stale() -> None:
        conn.execute('UPDATE conversation_entry_search SET version = 0')

    async def delete_entry_raw(entry_id: str) -> None:
        await anyio.to_thread.run_sync(conn.execute, 'DELETE FROM conversation_entries WHERE id = ?', (entry_id,))

    async def corrupt_entry_message(entry_id: str) -> None:
        await anyio.to_thread.run_sync(
            conn.execute,
            'UPDATE conversation_messages SET message = ? '
            'WHERE sha256 = (SELECT sha256 FROM conversation_entries WHERE id = ?)',
            ('{corrupt json', entry_id),
        )

    async def read_indexed_tokens(entry_id: str) -> str:
        row = conn.execute('SELECT tokens FROM conversation_entry_search WHERE entry_id = ?', (entry_id,)).fetchone()
        assert row is not None
        return str(row[0])

    return _IndexedFixture(
        'sqlite_conn',
        store,
        unindexed,
        count_rows,
        mark_stale,
        delete_entry_raw,
        corrupt_entry_message,
        read_indexed_tokens,
        media_store,
    )


def _make_postgres_fixture(pool: SqlitePool, media_store: FileMediaStore) -> _IndexedFixture:
    store = PostgresConversationStore(pool, table='app', media_store=media_store, search_index=True)
    unindexed = PostgresConversationStore(pool, table='app', media_store=media_store, search_index=False)

    async def count_rows() -> int:
        return await pool.count_rows('app_conv_entry_search')

    async def mark_stale() -> None:
        pool.db.execute('UPDATE app_conv_entry_search SET version = 0')

    async def delete_entry_raw(entry_id: str) -> None:
        async with pool.acquire() as connection:
            await connection.execute('DELETE FROM app_conv_entries WHERE id = $1', entry_id)

    async def corrupt_entry_message(entry_id: str) -> None:
        async with pool.acquire() as connection:
            await connection.execute(
                'UPDATE app_conv_messages SET message = $1 '
                'WHERE sha256 = (SELECT sha256 FROM app_conv_entries WHERE id = $2)',
                '{corrupt json',
                entry_id,
            )

    async def read_indexed_tokens(entry_id: str) -> str:
        async with pool.acquire() as connection:
            val = await connection.fetchval('SELECT tokens FROM app_conv_entry_search WHERE entry_id = $1', entry_id)
            assert val is not None
            return str(val)

    return _IndexedFixture(
        'postgres',
        store,
        unindexed,
        count_rows,
        mark_stale,
        delete_entry_raw,
        corrupt_entry_message,
        read_indexed_tokens,
        media_store,
    )


@pytest.fixture(params=['sqlite_file', 'sqlite_conn', 'postgres'])
def indexed_fixture(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[_IndexedFixture]:
    kind: Literal['sqlite_file', 'sqlite_conn', 'postgres'] = request.param
    media_store = FileMediaStore(tmp_path / 'media')
    if kind == 'sqlite_file':
        yield _make_sqlite_file_fixture(tmp_path, media_store)
        return
    if kind == 'sqlite_conn':
        conn = sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)
        try:
            yield _make_sqlite_conn_fixture(conn, media_store)
        finally:
            conn.close()
        return
    pool = SqlitePool()
    try:
        yield _make_postgres_fixture(pool, media_store)
    finally:
        pool.close()


async def test_opt_in_default_creates_no_search_tables_and_refuses_reindex(tmp_path: Path) -> None:
    sqlite_store = SqliteConversationStore(database=tmp_path / 'plain.db')
    await _save(sqlite_store, 'c1', _turn('hello', 'world'))
    with closing(sqlite3.connect(tmp_path / 'plain.db')) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert 'conversation_entry_search' not in tables
    assert 'conversation_entry_search_fts' not in tables
    with pytest.raises(UserError, match=r'reindex_search\(\)` requires'):
        await sqlite_store.reindex_search()

    pool = SqlitePool()
    pg_store = PostgresConversationStore(pool, table='plain')
    await _save(pg_store, 'c1', _turn('hello', 'world'))
    pg_tables = {row[0] for row in pool.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert 'plain_conv_entry_search' not in pg_tables
    with pytest.raises(UserError, match=r'reindex_search\(\)` requires'):
        await pg_store.reindex_search()
    pool.close()


async def test_indexed_save_search_scoping_and_forks(indexed_fixture: _IndexedFixture) -> None:
    store = indexed_fixture.store

    await _save(store, 'ada-1', _turn('deploy postgres_cluster with pelican', 'done', run_id='r1'), scope='ada')
    await _save(store, 'ada-2', _turn('unrelated topic', 'ok', run_id='r2'), scope='ada')
    await _save(store, 'bob-1', _turn('bob secret pelican', 'ok', run_id='r3'), scope='bob')

    # Fork ada-1 into ada-fork and add a unique turn; fork bob-1 across scopes into ada-cross.
    fork = await store.fork('ada-1', scope='ada')
    fork.messages.extend(_turn('follow up osprey', 'ack', run_id='r4'))
    await store.save(fork, scope='ada')

    cross = await store.fork('bob-1', scope='ada', source_scope='bob')
    cross.messages.extend(_turn('ada continuation', 'ack', run_id='r5'))
    await store.save(cross, scope='ada')

    # Abandoned branch stays unsearchable.
    branched = Conversation(conversation_id='ada-branch', messages=_turn('abandoned_albatross', 'old'))
    await store.save(branched, scope='ada')
    rewound = await store.branch('ada-branch', at=0, expected_revision=branched.revision, scope='ada')
    rewound.messages.extend(_turn('active_falcon', 'new'))
    await store.save(rewound, scope='ada')

    ada_source = ConversationStoreHistorySource(store, conversation_scope='ada')
    # Shared ancestor 'pelican' is returned once from the newest fork, never duplicated, and bob-1 never leaks.
    hits = await ada_source.search('pelican', conversation_id=None, run_id=None, limit=10, context_lines=1)
    assert isinstance(hits, HistoryMatches)
    assert hits.searched_messages == hits.total_messages
    assert [m.conversation_id for m in hits] == [cross.conversation_id, fork.conversation_id]
    assert all(m.conversation_id != 'bob-1' for m in hits)

    # Underscore tokens match cleanly in both SQLite FTS5 and Postgres tsvector.
    underscore_hits = await ada_source.search(
        'postgres_cluster', conversation_id=None, run_id=None, limit=10, context_lines=0
    )
    assert [m.conversation_id for m in underscore_hits] == [fork.conversation_id]

    # Abandoned branch is excluded; active branch is found.
    assert (
        await ada_source.search('abandoned_albatross', conversation_id=None, run_id=None, limit=10, context_lines=0)
        == []
    )
    active = await ada_source.search('active_falcon', conversation_id=None, run_id=None, limit=10, context_lines=0)
    assert [m.conversation_id for m in active] == ['ada-branch']

    # Sibling-fork isolation under conversation scope.
    conv_hits = await ada_source.search('osprey', conversation_id='ada-1', run_id=None, limit=10, context_lines=0)
    assert conv_hits == []
    fork_hits = await ada_source.search(
        'osprey', conversation_id=fork.conversation_id, run_id=None, limit=10, context_lines=0
    )
    assert [m.conversation_id for m in fork_hits] == [fork.conversation_id]

    # Wrong owner under conversation scope sees nothing.
    bob_source = ConversationStoreHistorySource(store, conversation_scope='bob')
    assert (
        await bob_source.search('osprey', conversation_id=fork.conversation_id, run_id=None, limit=10, context_lines=0)
        == []
    )

    # conversation_scope=None searches every owner's conversations.
    all_source = ConversationStoreHistorySource(store, conversation_scope=None)
    all_hits = await all_source.search('pelican', conversation_id=None, run_id=None, limit=10, context_lines=0)
    assert len(all_hits) == 2

    # run_id filter scopes candidates, context windows, and first_index.
    run_hits = await ada_source.search('pelican', conversation_id=None, run_id='r1', limit=10, context_lines=5)
    assert len(run_hits) == 1
    assert run_hits[0].run_id == 'r1'
    assert all(msg.run_id == 'r1' for msg in run_hits[0].messages)
    assert run_hits[0].first_index == 0
    assert run_hits.searched_messages == run_hits.total_messages == 2

    # Multi-term query with run_id exercises per-term DF run filtering.
    run_multi = await ada_source.search(
        'pelican postgres_cluster', conversation_id=None, run_id='r1', limit=10, context_lines=0
    )
    assert len(run_multi) == 1 and run_multi[0].run_id == 'r1'
    missing_run = await ada_source.search(
        'pelican', conversation_id=None, run_id='no-such-run', limit=10, context_lines=0
    )
    assert missing_run == []
    assert missing_run.searched_messages == 0
    assert missing_run.total_messages == 0

    # Non-empty conversation_id with scope=None searches that single conversation.
    conv_any = await all_source.search(
        'osprey', conversation_id=fork.conversation_id, run_id=None, limit=10, context_lines=0
    )
    assert [m.conversation_id for m in conv_any] == [fork.conversation_id]


async def test_indexed_search_only_loads_winning_conversations(
    indexed_fixture: _IndexedFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = indexed_fixture.store
    await _save(store, 'winner', _turn('rare_quokka_token', 'reply'), scope='ada')
    for i in range(5):
        await _save(store, f'other-{i}', _turn(f'ordinary chat {i}', 'ok'), scope='ada')

    loaded_ids: list[str] = []
    real_load = store.load_entries

    async def spy_load(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        loaded_ids.append(conversation_id)
        return await real_load(conversation_id, scope=scope)

    monkeypatch.setattr(store, 'load_entries', spy_load)
    source = ConversationStoreHistorySource(store, conversation_scope='ada')
    hits = await source.search('rare_quokka_token', conversation_id=None, run_id=None, limit=10, context_lines=1)
    assert [m.conversation_id for m in hits] == ['winner']
    assert loaded_ids == ['winner']


async def test_indexed_externalized_large_text_and_caps(indexed_fixture: _IndexedFixture) -> None:
    store = indexed_fixture.store
    # Large text > 64 KiB (triggers MediaStore externalization) with searchable terms before and after _MAX_INDEXED_CHARS,
    # a NUL byte between adjacent words, and an over-256-byte token.
    overlong_token = 'x' * (_MAX_TOKEN_BYTES + 10)
    early_text = f'prefix_narwhal\x00after_nul {overlong_token} ' + ('pad ' * 100)
    late_text = 'z' * (_MAX_INDEXED_CHARS + 50_000) + ' suffix_unreachable_walrus'
    [big_user_entry, _] = await _save(store, 'big', _turn(early_text + late_text, 'ok'), scope='ada')

    # Word-boundary truncation: a word spanning the 32,768-char rendered cut is dropped (not indexed as a fragment),
    # while a word ending right before the cut is kept.
    prefix_len = len('User: ')
    split_pad = 'a ' * ((_MAX_INDEXED_CHARS - prefix_len) // 2 - 2)
    split_msg = split_pad + 'splitboundaryword'
    [split_user_entry, _] = await _save(store, 'split-cut', _turn(split_msg, 'ok'), scope='ada')

    exact_pad = 'a' * (_MAX_INDEXED_CHARS - prefix_len - 5)
    exact_msg = exact_pad + ' tail after_cut_token'
    await _save(store, 'exact-cut', _turn(exact_msg, 'ok'), scope='ada')

    source = ConversationStoreHistorySource(store, conversation_scope='ada')
    # Indexed before externalization, NUL replaced with space (not concatenated), early terms found.
    found = await source.search('prefix_narwhal', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in found] == ['big']
    after_nul = await source.search('after_nul', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in after_nul] == ['big']
    assert (
        await source.search('prefix_narwhalafter_nul', conversation_id=None, run_id=None, limit=5, context_lines=0)
        == []
    )
    # Terms past _MAX_INDEXED_CHARS are not indexed; overlong tokens and split boundary fragments are dropped at index time.
    assert (
        await source.search('suffix_unreachable_walrus', conversation_id=None, run_id=None, limit=5, context_lines=0)
        == []
    )
    assert await source.search(overlong_token, conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert overlong_token not in (await indexed_fixture.read_indexed_tokens(big_user_entry.id)).split()
    # At 32,768 rendered chars, the first 4 chars of `splitboundaryword` (`spli`) cross the cut and must be dropped.
    assert await source.search('spli', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert 'spli' not in (await indexed_fixture.read_indexed_tokens(split_user_entry.id)).split()
    assert await source.search('splitboundaryword', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert [
        m.conversation_id
        for m in await source.search('tail', conversation_id=None, run_id=None, limit=5, context_lines=0)
    ] == ['exact-cut']
    assert await source.search('after_cut_token', conversation_id=None, run_id=None, limit=5, context_lines=0) == []


async def test_indexed_matches_scan_parity_on_compaction_tools_and_forks(indexed_fixture: _IndexedFixture) -> None:
    """Enabling `search_index=True` returns the same matches and fork context as the scan path."""
    store = indexed_fixture.store
    unindexed = indexed_fixture.unindexed_store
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
    await _save(store, 'src', messages, scope='ada')
    fork = await store.fork('src', scope='ada')
    fork.messages.extend(_turn('older_fork_tail_puffin', 'ack'))
    await store.save(fork, scope='ada')
    # Save `src` again so `src` is newer than `fork` — `fork` is now listed after `src`, so context in `fork`
    # must stay within what `fork` added (matching the scan path).
    src_latest = await store.load('src', scope='ada')
    assert src_latest is not None
    src_latest.messages.extend(_turn('newer_src_tail', 'ack'))
    await store.save(src_latest, scope='ada')

    indexed_source = ConversationStoreHistorySource(store, conversation_scope='ada')
    scan_source = ConversationStoreHistorySource(unindexed, conversation_scope='ada')

    for query in ('compacted_phantom', 'tool_echo_zebra', 'tool_return_zebra', 'older_fork_tail_puffin'):
        indexed_hits = await indexed_source.search(query, conversation_id=None, run_id=None, limit=5, context_lines=2)
        scan_hits = await scan_source.search(query, conversation_id=None, run_id=None, limit=5, context_lines=2)
        assert _match_snapshot(indexed_hits) == _match_snapshot(scan_hits)
        if query != 'compacted_phantom':
            assert len(indexed_hits) >= 1
    assert (
        await indexed_source.search('compacted_phantom', conversation_id=None, run_id=None, limit=5, context_lines=0)
        == []
    )
    fork_hits = await indexed_source.search(
        'older_fork_tail_puffin', conversation_id=None, run_id=None, limit=5, context_lines=2
    )
    assert len(fork_hits) == 1
    assert fork_hits[0].conversation_id == fork.conversation_id
    # Clipped to what `fork` added (2 messages: user + assistant), not reaching back into `src`'s shared prefix.
    assert len(fork_hits[0].messages) == 2


async def test_indexed_state_part_rewrite_and_fork_supersession(indexed_fixture: _IndexedFixture) -> None:
    store = indexed_fixture.store
    # 1. Single conversation rewrites StatePart: old value must never be returned.
    single_messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                StatePart(key='plan', content='stale_single_secret', source=UserSource(), on_change='rewrite'),
            ]
        ),
        ModelRequest(
            parts=[StatePart(key='plan', content='fresh_single_plan', source=UserSource(), on_change='rewrite')]
        ),
        ModelResponse(parts=[TextPart('ok')]),
    ]
    await _save(store, 'single', single_messages, scope='ada')

    # Also a request holding ONLY a rewritten StatePart + self tool return (tests empty kept branch in Stage 2).
    only_self: list[ModelMessage] = [
        ModelRequest(
            parts=[
                StatePart(key='k2', content='vanished_token', source=UserSource(), on_change='rewrite'),
            ]
        ),
        ModelRequest(parts=[StatePart(key='k2', content='replaced_token', source=UserSource(), on_change='rewrite')]),
        ModelResponse(parts=[TextPart('ok')]),
    ]
    await _save(store, 'only-self', only_self, scope='ada')

    # 2. Fork parity: older fork keeps 'original_fork_plan', newer fork rewrites it to 'updated_fork_plan'.
    # Under `scope='all'` (matching the scan path's Forks rule), the shared entry belongs to the newest fork
    # where it was rewritten, so it is excluded under `scope='all'` — and still found under `conversation_id='fork-old'`.
    base_messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart('starting'),
                StatePart(key='roadmap', content='original_fork_plan', source=UserSource(), on_change='rewrite'),
            ]
        ),
        ModelResponse(parts=[TextPart('noted')]),
    ]
    await _save(store, 'fork-old', base_messages, scope='ada')
    fork_new = await store.fork('fork-old', scope='ada')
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
    await store.save(fork_new, scope='ada')

    # 3. Superseded `StatePart` words must NOT distort BM25 rank order or leak via tie-breaking.
    ts = datetime(2026, 8, 4, tzinfo=UTC)
    await _save(store, 'rank-a', _turn('rank_alpha filler', 'ok', timestamp=ts), scope='ada')
    await _save(store, 'rank-b', _turn('rank_beta filler', 'ok', timestamp=ts), scope='ada')
    await _save(store, 'rank-b-extra', _turn('rank_beta extra', 'ok', timestamp=ts), scope='ada')
    indexed_source = ConversationStoreHistorySource(store, conversation_scope='ada')
    scan_source = ConversationStoreHistorySource(indexed_fixture.unindexed_store, conversation_scope='ada')

    # Save a superseded StatePart stuffed with `rank_alpha`: if its stale words counted toward DF,
    # `rank_alpha` would stop being rarer than `rank_beta` and `rank-a` would lose #1.
    await _save(
        store,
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
        idx_hits = await indexed_source.search(query, conversation_id=None, run_id=None, limit=5, context_lines=0)
        scn_hits = await scan_source.search(query, conversation_id=None, run_id=None, limit=5, context_lines=0)
        assert [m.conversation_id for m in idx_hits] == [m.conversation_id for m in scn_hits]

    # Strict rank-order check: `rank-a` (live df=1) MUST outrank `rank-b` / `rank-b-extra` (live df=2) in BOTH paths,
    # proving superseded `rank_alpha` in `rank-superseded` never inflated DF or leaked into ranking.
    idx_ranked = await indexed_source.search(
        'rank_alpha rank_beta', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    scn_ranked = await scan_source.search(
        'rank_alpha rank_beta', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert idx_ranked[0].conversation_id == 'rank-a'
    assert scn_ranked[0].conversation_id == 'rank-a'
    assert {m.conversation_id for m in idx_ranked} == {m.conversation_id for m in scn_ranked}

    assert (
        await indexed_source.search('stale_single_secret', conversation_id=None, run_id=None, limit=5, context_lines=0)
        == []
    )
    assert (
        await indexed_source.search('vanished_token', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    )
    assert (
        await indexed_source.search('original_fork_plan', conversation_id=None, run_id=None, limit=5, context_lines=0)
        == []
    )
    # Searching `fork-old` specifically still finds its live `original_fork_plan` (matching scan).
    in_old_fork = await indexed_source.search(
        'original_fork_plan', conversation_id='fork-old', run_id=None, limit=5, context_lines=0
    )
    assert [m.conversation_id for m in in_old_fork] == ['fork-old']
    # Withdrawn state part replaces an earlier rewrite statement.
    await _save(
        store,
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
    assert (
        await indexed_source.search('ephemeral_lemur', conversation_id=None, run_id='r-keep', limit=5, context_lines=0)
        == []
    )
    # State-only query and multi-term query hitting a surviving StatePart (plus scope=None with StatePart rows).
    only_state = await indexed_source.search('cleaned_out', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in only_state] == ['rank-superseded']
    multi_state = await indexed_source.search(
        'cleaned_out rank_beta', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert 'rank-superseded' in {m.conversation_id for m in multi_state}
    all_scope_state = ConversationStoreHistorySource(store, conversation_scope=None)
    assert [
        m.conversation_id
        for m in await all_scope_state.search(
            'cleaned_out', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
    ] == ['rank-superseded']


async def test_reindex_backfill_pagination_partial_coverage_and_racing_delete(
    indexed_fixture: _IndexedFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = indexed_fixture.store
    unindexed = indexed_fixture.unindexed_store

    # Write >200 entries with search_index=False (including a >64 KiB text part to exercise MediaStore restore)
    # to test both pagination and partial-index reporting.
    big_legacy = 'legacy_mammoth ' + ('m' * 70_000)
    await _save(unindexed, 'legacy-big', _turn(big_legacy, 'ok', run_id='r-legacy'), scope='ada')
    for i in range(105):
        await _save(unindexed, f'legacy-{i}', _turn(f'legacy item {i}', 'ok', run_id='r-legacy'), scope='ada')

    # Save one indexed conversation on top so the corpus is mixed (indexed + unindexed).
    await _save(store, 'fresh', _turn('fresh_lynx', 'ok', run_id='r-fresh'), scope='ada')
    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    # First search on a partially indexed store emits one UserWarning and falls back to the scan path so unindexed
    # history (like `legacy-big`) stays searchable until `reindex_search()` runs.
    with pytest.warns(UserWarning, match=r'reindex_search\(\)'):
        partial = await source.search('legacy_mammoth', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in partial] == ['legacy-big']
    assert partial.searched_messages == partial.total_messages == 214

    # Subsequent searches on the same source still warn and fall back cleanly for `run_id`.
    with pytest.warns(UserWarning, match=r'reindex_search\(\)'):
        partial_run = await source.search(
            'fresh_lynx', conversation_id=None, run_id='r-fresh', limit=5, context_lines=0
        )
    assert [m.conversation_id for m in partial_run] == ['fresh']
    assert partial_run.searched_messages == 2

    # Backfill everything via reindex_search(); verify pagination (>200 rows) and idempotency.
    backfilled = await store.reindex_search()
    assert backfilled == 212
    assert await store.reindex_search() == 0

    full = await source.search('legacy_mammoth', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in full] == ['legacy-big']
    assert full.searched_messages == full.total_messages == 214

    # Stale index version rows are refreshed by reindex_search() (including any StatePart rows).
    await _save(
        unindexed,
        'legacy-state',
        [
            ModelRequest(
                parts=[StatePart(key='k', content='backfilled_state_term', source=UserSource(), on_change='rewrite')]
            ),
            ModelResponse(parts=[TextPart('ok')]),
        ],
        scope='ada',
    )
    assert await store.reindex_search() == 2
    assert [
        m.conversation_id
        for m in await source.search(
            'backfilled_state_term', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
    ] == ['legacy-state']

    await indexed_fixture.mark_version_stale()
    refreshed = await store.reindex_search()
    assert refreshed == 216

    # Unreadable entry (corrupt stored JSON) is logged and indexed as an empty current-version tombstone so backfill
    # finishes cleanly and does not permanently force every search back to the scan path.
    [bad_entry] = await _save(unindexed, 'bad-chat', [ModelRequest(parts=[UserPromptPart('corrupt_me')])], scope='ada')
    await _save(unindexed, 'good-chat', [ModelRequest(parts=[UserPromptPart('still_valid_ibis')])], scope='ada')
    await indexed_fixture.corrupt_entry_message(bad_entry.id)
    assert await store.reindex_search() == 2
    assert await store.reindex_search() == 0
    # Searching stays on the indexed path (no UserWarning) and returns the healthy conversation.
    good_hits = await source.search('still_valid_ibis', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in good_hits] == ['good-chat']
    assert await source.search('corrupt_me', conversation_id=None, run_id=None, limit=5, context_lines=0) == []

    # Racing delete during reindex_search(): deleting an externalized entry while MediaStore restores it must not resurrect it or fail.
    [e1, _] = await _save(unindexed, 'race-chat', _turn('racing_otter ' + ('r' * 70_000), 'ok'), scope='ada')
    before_count = await indexed_fixture.count_search_rows()
    orig_get = indexed_fixture.media_store.get
    deleted_once = False

    async def delete_mid_media_load(uri: str, *, context: MediaContext = MediaContext()) -> bytes:
        nonlocal deleted_once
        if not deleted_once:
            deleted_once = True
            await indexed_fixture.delete_entry_raw(e1.id)
        return await orig_get(uri, context=context)

    monkeypatch.setattr(indexed_fixture.media_store, 'get', delete_mid_media_load)
    written = await store.reindex_search()
    assert written == 1
    assert await indexed_fixture.count_search_rows() == before_count + 1
    monkeypatch.setattr(indexed_fixture.media_store, 'get', orig_get)


async def test_reindex_only_unreadable_gap_keeps_index_active(indexed_fixture: _IndexedFixture) -> None:
    """A store whose only unindexed entry is corrupt stays on the indexed path after `reindex_search()`."""
    store = indexed_fixture.store
    unindexed = indexed_fixture.unindexed_store
    await _save(store, 'healthy', _turn('healthy_puffin_marker', 'ok'), scope='ada')
    [bad_entry] = await _save(unindexed, 'corrupt', [ModelRequest(parts=[UserPromptPart('broken')])], scope='ada')
    await indexed_fixture.corrupt_entry_message(bad_entry.id)

    assert await store.reindex_search() == 1
    assert await store.reindex_search() == 0

    # `filterwarnings = ["error"]` guarantees no fallback UserWarning is emitted.
    source = ConversationStoreHistorySource(store, conversation_scope='ada')
    hits = await source.search('healthy_puffin_marker', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in hits] == ['healthy']


async def test_unindexed_writer_delete_cleans_up_search_index(tmp_path: Path) -> None:
    # SQLite: AFTER DELETE trigger cleans up even when an unindexed store deletes.
    db_path = tmp_path / 'cleanup.db'
    indexed_sqlite = SqliteConversationStore(database=db_path, search_index=True)
    plain_sqlite = SqliteConversationStore(database=db_path, search_index=False)
    await _save(indexed_sqlite, 'gone', _turn('temporary_fox', 'bye'), scope='ada')
    await plain_sqlite.delete('gone', scope='ada')
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute('SELECT count(*) FROM conversation_entry_search').fetchone() == (0,)
    source = ConversationStoreHistorySource(indexed_sqlite, conversation_scope='ada')
    assert await source.search('temporary_fox', conversation_id=None, run_id=None, limit=5, context_lines=0) == []

    # Postgres (SqlitePool with FK enforcement): ON DELETE CASCADE cleans up when an unindexed store deletes.
    pool = SqlitePool()
    pool.db.execute('PRAGMA foreign_keys = ON')
    indexed_pg = PostgresConversationStore(pool, table='clean', search_index=True)
    plain_pg = PostgresConversationStore(pool, table='clean', search_index=False)
    await _save(indexed_pg, 'gone', [ModelRequest(parts=[UserPromptPart('temporary_fox')])], scope='ada')
    assert await pool.count_rows('clean_conv_entry_search') == 1
    await plain_pg.delete('gone', scope='ada')
    assert await pool.count_rows('clean_conv_entry_search') == 0
    pool.close()


async def test_indexed_edge_cases_operators_windows_batches_and_concurrent_delete(
    indexed_fixture: _IndexedFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = indexed_fixture.store
    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    # Empty store, punctuation-only query, and limit=0.
    empty = await source.search('zebra', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert empty == [] and empty.searched_messages == 0 and empty.total_messages == 0

    # FTS5/tsquery operator words, quotes, and timestamp=None / empty-part messages.
    await _save(
        store,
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
    assert await source.search('!!!', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert await source.search('"foo" \'bar\'', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
    assert await source.search('AND OR NOT NEAR', conversation_id=None, run_id=None, limit=0, context_lines=0) == []
    # Overlapping window around message 0 covers message 1, so only 1 match is emitted;
    # non-overlapping query with context_lines=0 hits the loaded_cache on the second message.
    op_hits = await source.search('operator_word', conversation_id=None, run_id=None, limit=5, context_lines=2)
    assert len(op_hits) == 1
    assert op_hits[0].conversation_id == 'ops'
    both_hits = await source.search('operator_word', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert len(both_hits) == 2
    assert await source.search('AND OR NOT NEAR', conversation_id=None, run_id=None, limit=5, context_lines=0) != []

    # Multi-batch materialization (>20 candidates) + concurrent conversation deletion between Stage 1 and Stage 2.
    for i in range(25):
        await _save(store, f'batch-{i}', _turn(f'shared_ibex item {i}', 'ok'), scope='ada')

    real_load = store.load_entries

    async def drop_first_loaded(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        if conversation_id == 'batch-24':
            return None
        return await real_load(conversation_id, scope=scope)

    monkeypatch.setattr(store, 'load_entries', drop_first_loaded)
    many = await source.search('shared_ibex', conversation_id=None, run_id=None, limit=22, context_lines=0)
    assert len(many) == 22
    assert all(m.conversation_id != 'batch-24' for m in many)

    # Cached conversation whose entries shifted so entry_id is absent in prepared positions.
    async def empty_entries(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        return []

    monkeypatch.setattr(store, 'load_entries', empty_entries)
    assert await source.search('shared_ibex', conversation_id=None, run_id=None, limit=5, context_lines=0) == []


async def test_sqlite_conversation_search_index_coexists_with_step_store_fts(tmp_path: Path) -> None:
    """`SqliteConversationStore(search_index=True)` and `SqliteIndexedHistorySource` share one DB without table collisions."""
    db_path = tmp_path / 'shared.db'
    conv_store = SqliteConversationStore(database=db_path, search_index=True)
    step_store = SqliteStepStore(database=db_path)
    step_source = SqliteIndexedHistorySource(step_store)

    await _save(conv_store, 'c1', _turn('coexist_badger', 'ok'), scope='ada')
    conv_source = ConversationStoreHistorySource(conv_store, conversation_scope='ada')
    assert [
        m.conversation_id
        for m in await conv_source.search('coexist_badger', conversation_id=None, run_id=None, limit=5, context_lines=0)
    ] == ['c1']
    assert await step_source.search('coexist_badger', conversation_id=None, run_id=None, limit=5, context_lines=0) == []


async def test_indexed_store_with_agent_and_per_run_scoping(tmp_path: Path) -> None:
    store = SqliteConversationStore(database=tmp_path / 'agent.db', search_index=True)
    await _save(store, 'ada-chat', _turn('agent_koala for ada', 'ok'), scope='ada')
    await _save(store, 'bob-chat', _turn('agent_koala for bob', 'ok'), scope='bob')

    # Sync callable resolver + concurrent tenants on one shared Agent.
    source = ConversationStoreHistorySource[str](store, conversation_scope=lambda ctx: ctx.deps)
    agent: Agent[str, str] = Agent(
        _search_model('agent_koala'),
        deps_type=str,
        capabilities=[ConversationSearch(source, scope='all')],
    )
    ada_res, bob_res = await asyncio.gather(agent.run('find', deps='ada'), agent.run('find', deps='bob'))
    ada_text, bob_text = _tool_return(ada_res.all_messages()), _tool_return(bob_res.all_messages())
    assert 'ada-chat' in ada_text and 'bob-chat' not in ada_text
    assert 'bob-chat' in bob_text and 'ada-chat' not in bob_text

    # Static conversation_scope=None searches all owners.
    all_agent = Agent(
        _search_model('agent_koala'),
        capabilities=[ConversationSearch(ConversationStoreHistorySource(store, conversation_scope=None), scope='all')],
    )
    all_text = _tool_return((await all_agent.run('find')).all_messages())
    assert 'ada-chat' in all_text and 'bob-chat' in all_text


async def test_indexed_candidate_and_stage2_caps(
    indexed_fixture: _IndexedFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = indexed_fixture.store
    # Old rare hit + 2,001 newer common-word hits crossing the real 2,000 Stage-1 cap: IDF-weighted Stage-1
    # ordering must keep the rare hit inside the cap and tool output must not falsely claim older messages were skipped.
    await _save(
        store,
        'old-rare',
        _turn('rare_beluga archived note', 'ok', timestamp=datetime(2025, 1, 1, tzinfo=UTC)),
        scope='ada',
    )
    bulk_common: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(f'the common_term item_{i}')], timestamp=datetime(2026, 8, 4, tzinfo=UTC))
        for i in range(2_001)
    ]
    await _save(store, 'bulk-common', bulk_common, scope='ada')

    source = ConversationStoreHistorySource(store, conversation_scope='ada')
    # Multi-term query where neither term exists hits the zero-df fast path cleanly.
    assert (
        await source.search('absent_alpha absent_beta', conversation_id=None, run_id=None, limit=5, context_lines=0)
        == []
    )
    # Multi-term query where only one term exists skips IDF sum cleanly.
    only_one = await source.search(
        'rare_beluga absent_beta', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert [m.conversation_id for m in only_one] == ['old-rare']

    # Stage-1 candidate cap (2,000) preserves the old rare hit over 2,001 newer 'the' rows and reports full search.
    rare_over_common = await source.search(
        'the rare_beluga', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert rare_over_common[0].conversation_id == 'old-rare'
    assert rare_over_common.searched_messages == rare_over_common.total_messages == 2_003

    # End-to-end tool output under Stage-1 truncation must NOT tell the model "older messages were not searched".
    agent = Agent(_search_model('the rare_beluga'), capabilities=[ConversationSearch(source, scope='all')])
    tool_output = _tool_return((await agent.run('find')).all_messages())
    assert 'old-rare' in tool_output
    assert 'older messages were not searched' not in tool_output

    # Stage-2 conversation load cap (50): seed 2 older live conversations then 50 newer vanished conversations.
    await _save(store, 'real-a', [ModelRequest(parts=[UserPromptPart('ghost_cap_term')])], scope='ada')
    await _save(store, 'real-b', [ModelRequest(parts=[UserPromptPart('ghost_cap_term')])], scope='ada')
    for i in range(50):
        await _save(store, f'vanished-{i:02d}', [ModelRequest(parts=[UserPromptPart('ghost_cap_term')])], scope='ada')

    loaded_ids: list[str] = []
    real_load = store.load_entries

    async def count_loads(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        loaded_ids.append(conversation_id)
        return await real_load(conversation_id, scope=scope)

    monkeypatch.setattr(store, 'load_entries', count_loads)
    stage2_small = await source.search('ghost_cap_term', conversation_id=None, run_id=None, limit=2, context_lines=0)
    assert len(loaded_ids) == 2
    assert len(stage2_small) == 2
    # When limit=55 exceeds the Stage-2 cap (50), max_stage2 scales up to limit so all 52 match.
    loaded_ids.clear()
    stage2_scaled = await source.search('ghost_cap_term', conversation_id=None, run_id=None, limit=55, context_lines=0)
    assert len(stage2_scaled) == 52
    assert stage2_scaled.total_messages == stage2_scaled.searched_messages

    # When limit=2 and the first 50 loaded conversations vanish between Stage 1 and Stage 2, Stage 2 stops at 50 loads.
    async def drop_vanished(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        loaded_ids.append(conversation_id)
        if conversation_id.startswith('vanished-'):
            return None
        return await real_load(conversation_id, scope=scope)

    monkeypatch.setattr(store, 'load_entries', drop_vanished)
    loaded_ids.clear()
    ghost_capped = await source.search('ghost_cap_term', conversation_id=None, run_id=None, limit=2, context_lines=0)
    assert len(loaded_ids) == 50
    assert ghost_capped.total_messages == ghost_capped.searched_messages


async def test_indexed_ranking_isolated_from_other_tenant_terms(indexed_fixture: _IndexedFixture) -> None:
    """Other tenants' messages must not shift a tenant's Stage-1 or Stage-2 tie-breaking order."""
    store = indexed_fixture.store
    ts = datetime(2026, 8, 4, tzinfo=UTC)
    await _save(store, 'ada-a', _turn('probe_alpha filler', 'ok', timestamp=ts), scope='ada')
    await _save(store, 'ada-b', _turn('probe_beta filler', 'ok', timestamp=ts), scope='ada')
    ada_source = ConversationStoreHistorySource(store, conversation_scope='ada')
    before = [
        m.conversation_id
        for m in await ada_source.search(
            'probe_alpha probe_beta', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
    ]
    assert before == ['ada-b', 'ada-a']

    # Add many matching messages in bob's scope for the term (`probe_beta`) belonging to `ada`'s currently first
    # conversation (`ada-b`): if global DF leaked across tenants, `probe_beta`'s IDF would drop and flip the order.
    for i in range(5):
        await _save(store, f'bob-{i}', _turn('probe_beta secret', 'ok', timestamp=ts), scope='bob')

    after = [
        m.conversation_id
        for m in await ada_source.search(
            'probe_alpha probe_beta', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
    ]
    assert after == ['ada-b', 'ada-a']


async def test_indexed_excludes_pydantic_excluded_fields_in_tool_return(indexed_fixture: _IndexedFixture) -> None:
    """ToolReturnPart Pydantic models with `Field(exclude=True)` must not leak into the search index."""

    class RedactedPayload(BaseModel):
        public_note: str
        hidden_secret: str = Field(exclude=True)

    store = indexed_fixture.store
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('run check')]),
        ModelResponse(parts=[ToolCallPart('inspect', {})]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    'inspect',
                    RedactedPayload(public_note='visible_otter_marker', hidden_secret='classified_unicorn_secret'),
                )
            ]
        ),
        ModelResponse(parts=[TextPart('done')]),
    ]
    await _save(store, 'redacted', messages, scope='ada')
    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    public_hits = await source.search(
        'visible_otter_marker', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert [m.conversation_id for m in public_hits] == ['redacted']
    secret_hits = await source.search(
        'classified_unicorn_secret', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert secret_hits == []


async def test_indexed_state_part_survives_after_long_prompt(
    indexed_fixture: _IndexedFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A surviving `StatePart` after a >32 KiB prompt is verified per-component in Stage 2 (not truncated away)."""
    store = indexed_fixture.store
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
    await _save(store, 'long-state', messages, scope='ada')
    source = ConversationStoreHistorySource(store, conversation_scope='ada')
    hits = await source.search('surviving_tail_narwhal', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in hits] == ['long-state']

    # Query matching both base text and surviving StatePart on the same entry merges without duplicating candidate.
    both_hits = await source.search(
        'padding surviving_tail_narwhal', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert [m.conversation_id for m in both_hits] == ['long-state']

    # Entry whose UserPromptPart matches while its StatePart does not still matches in Stage 2.
    user_hits = await source.search('user_match_fox', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert [m.conversation_id for m in user_hits] == ['long-state']

    # Punctuation-only query with run_id returns empty cleanly across both SQLite and Postgres.
    assert await source.search('!!!', conversation_id=None, run_id='r-none', limit=5, context_lines=0) == []

    # Concurrent rewrite between Stage 1 and Stage 2: Stage 2 drops stale hit whose loaded message no longer matches.
    real_load = store.load_entries

    async def stale_load(conversation_id: str, *, scope: str | None = None) -> list[ConversationEntry] | None:
        loaded = await real_load(conversation_id, scope=scope)
        if loaded is None:
            return None  # pragma: no cover
        return [
            ConversationEntry(
                id=entry.id,
                parent_id=entry.parent_id,
                message=ModelRequest(parts=[UserPromptPart('rewritten_away')]),
            )
            for entry in loaded
        ]

    monkeypatch.setattr(store, 'load_entries', stale_load)
    assert await source.search('user_match_fox', conversation_id=None, run_id=None, limit=5, context_lines=0) == []


async def test_indexed_state_candidate_cap_and_merged_cap(indexed_fixture: _IndexedFixture) -> None:
    """State-only hits and merged base+state hits enforce the 2,000 Stage-1 cap cleanly."""
    store = indexed_fixture.store
    # Seed 2,000 state-only entries (using 2 append keys for fast rewrite check) + 2 base entries -> merged 2,002 > 2,000.
    state_msgs: list[ModelMessage] = [
        ModelRequest(
            parts=[
                StatePart(
                    key='k0' if i % 2 == 0 else 'k1',
                    content='common_state_token rare_state_eagle' if i == 1_999 else 'common_state_token filler',
                    source=UserSource(),
                    on_change='append',
                )
            ]
        )
        for i in range(2_000)
    ]
    await _save(store, 'bulk-state', state_msgs, scope='ada')
    await _save(store, 'base-a', [ModelRequest(parts=[UserPromptPart('common_state_token base_a')])], scope='ada')
    await _save(store, 'base-b', [ModelRequest(parts=[UserPromptPart('common_state_token base_b')])], scope='ada')

    source = ConversationStoreHistorySource(store, conversation_scope='ada')

    # Single-term query: merged base (2) + state (2,000) = 2,002 > 2,000 -> capped cleanly.
    single = await source.search('common_state_token', conversation_id=None, run_id=None, limit=5, context_lines=0)
    assert len(single) == 5
    assert single.searched_messages == single.total_messages == 2_002

    # Multi-term query: merged > 2,000 -> sorted by combined IDF before capping so rare state hit wins.
    multi = await source.search(
        'common_state_token rare_state_eagle', conversation_id=None, run_id=None, limit=5, context_lines=0
    )
    assert len(multi) == 5
    assert multi[0].conversation_id == 'bulk-state'

    # State-only entry with ONLY a rewritten StatePart (searchable_live becomes 0 after rewrite resolution).
    await _save(
        store,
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
    vanished = await source.search(
        'vanished_solo_ibex', conversation_id='only-rewritten-conv', run_id=None, limit=5, context_lines=0
    )
    assert vanished == []


async def test_indexed_state_resolution_bounded_by_query_terms() -> None:
    """Non-matching `StatePart` rows are never fetched; matching queries only fetch metadata for matching keys."""
    # Seed a conversation with 40 unrelated StatePart turns + 1 target StatePart + 1 target base turn.
    messages: list[ModelMessage] = []
    for i in range(40):
        messages.append(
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
        )
    messages.append(
        ModelRequest(
            parts=[StatePart(key='target_key', content='state_needle_osprey', source=UserSource(), on_change='rewrite')]
        )
    )
    messages.extend(_turn('base_needle_falcon', 'ack'))

    # 1. SQLite: trace executed SQL to verify non-matching queries skip state metadata & chain walks completely.
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    sqlite_store = SqliteConversationStore(connection=conn, search_index=True)
    await _save(sqlite_store, 'big-state', messages, scope='ada')
    sqlite_source = ConversationStoreHistorySource(sqlite_store, conversation_scope='ada')

    traced_sql: list[str] = []
    conn.set_trace_callback(traced_sql.append)
    try:
        base_hits = await sqlite_source.search(
            'base_needle_falcon', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
        assert [m.conversation_id for m in base_hits] == ['big-state']
        assert not any('st.on_change' in sql for sql in traced_sql)
        assert not any('chain (conversation_id, updated_at' in sql for sql in traced_sql)

        traced_sql.clear()
        state_hits = await sqlite_source.search(
            'state_needle_osprey', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
        assert [m.conversation_id for m in state_hits] == ['big-state']
        meta_queries = [sql for sql in traced_sql if 'st.on_change' in sql]
        assert len(meta_queries) == 1
        assert 'target_key' in meta_queries[0]
        assert 'unrelated_0' not in meta_queries[0]
        assert len([sql for sql in traced_sql if 'chain (conversation_id, updated_at' in sql]) == 1
    finally:
        conn.set_trace_callback(None)
        conn.close()

    # 2. Postgres (via SqlitePool): verify the same query-bounded behavior on `pool.statements`.
    pool = SqlitePool()
    try:
        pg_store = PostgresConversationStore(pool, table='bounded', search_index=True)
        await _save(pg_store, 'big-state', messages, scope='ada')
        pg_source = ConversationStoreHistorySource(pg_store, conversation_scope='ada')

        pool.statements.clear()
        pg_base_hits = await pg_source.search(
            'base_needle_falcon', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
        assert [m.conversation_id for m in pg_base_hits] == ['big-state']
        assert not any('st.on_change' in sql for sql in pool.statements)
        assert not any('chain (conversation_id, updated_at' in sql for sql in pool.statements)

        pool.statements.clear()
        pg_state_hits = await pg_source.search(
            'state_needle_osprey', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
        assert [m.conversation_id for m in pg_state_hits] == ['big-state']
        assert len([sql for sql in pool.statements if 'st.on_change' in sql]) == 1
        assert len([sql for sql in pool.statements if 'chain (conversation_id, updated_at' in sql]) == 1
    finally:
        pool.close()


async def test_postgres_caller_connection_search_index(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = SqlitePool()
    async with pool.acquire() as connection:
        store = PostgresConversationStore(connection=connection, table='caller', search_index=True)
        await _save(store, 'c1', _turn('caller_conn_ferret', 'ok'), scope='ada')
        await _save(
            store,
            'c2',
            [ModelRequest(parts=[StatePart(key='k', content='caller_state_stoat', source=UserSource())])],
            scope='ada',
        )
        source = ConversationStoreHistorySource(store, conversation_scope='ada')
        hits = await source.search('caller_conn_ferret', conversation_id=None, run_id=None, limit=5, context_lines=0)
        assert [m.conversation_id for m in hits] == ['c1']

        # Simulate a concurrent delete committing under READ COMMITTED between the matching-state query and the
        # upward owner walk on a caller-owned connection: the vanished entry must be skipped instead of raising KeyError.
        orig_fetch = connection.fetch

        async def drop_chain_owners(query: str, *args: object) -> Sequence[Sequence[object]]:
            if 'chain (conversation_id, updated_at' in query:
                return []
            return await orig_fetch(query, *args)

        monkeypatch.setattr(connection, 'fetch', drop_chain_owners)
        assert (
            await source.search('caller_state_stoat', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
        )
    pool.close()
