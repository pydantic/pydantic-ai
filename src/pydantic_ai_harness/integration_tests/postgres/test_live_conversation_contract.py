"""`ConversationStoreContract` against a live PostgreSQL server.

The unit suite runs the contract against the SQLite stand-in for the pool, which has one
connection and doesn't enforce foreign keys. This runs the same contract against a real server,
with the store on a pool and on a caller-owned connection, through the helpers in `tests/harness/_postgres_live.py` that `test_live_postgres.py` uses: run it
with `make integration-postgres`.

The contract damages the store to check a load fails cleanly, which the foreign keys would
refuse, so the damage runs with their triggers off. That needs the connecting role to be a
superuser or, on PostgreSQL 15+, one granted `SET` on `session_replication_role`; the `postgres`
role of the documented `docker run` is a superuser.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest

from pydantic_ai import (
    Conversation,
    ModelRequest,
    ModelResponse,
    RunContext,
    StatePart,
    TextPart,
    UserPromptPart,
    UserSource,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.conversation_search import ConversationSearchToolset, ConversationStoreHistorySource
from pydantic_ai_harness.conversation_store import PostgresConversationStore
from pydantic_ai_harness.media import PostgresPool
from tests.harness._postgres_live import count_rows, live_tables
from tests.harness.conversation_store._contract import Backend, ConversationStoreContract


def _backend(store: PostgresConversationStore, pool: PostgresPool, prefix: str) -> Backend:
    async def damage(sql: str, *args: object) -> None:
        async with pool.acquire() as connection, connection.transaction():
            await connection.execute('SET LOCAL session_replication_role = replica')
            await connection.execute(sql, *args)

    async def count_entries() -> int:
        return await count_rows(pool, f'{prefix}_conv_entries')

    async def count_messages() -> int:
        return await count_rows(pool, f'{prefix}_conv_messages')

    async def delete_entry(entry_id: str) -> None:
        await damage(f'DELETE FROM {prefix}_conv_entries WHERE id = $1', entry_id)

    async def delete_messages() -> None:
        await damage(f'DELETE FROM {prefix}_conv_messages')

    async def stored_message_bytes() -> int:
        async with pool.acquire() as connection:
            value = await connection.fetchval(f'SELECT sum(length(message)) FROM {prefix}_conv_messages')
        return int(value) if isinstance(value, int) else 0

    return Backend(store, count_entries, count_messages, delete_entry, delete_messages, stored_message_bytes)


class TestLivePostgresConversationStore(ConversationStoreContract):
    """The contract every Harness `ConversationStore` meets, against a real server."""

    @pytest.fixture
    async def backend(self) -> AsyncIterator[Backend]:
        async with live_tables() as (pool, prefix):
            yield _backend(PostgresConversationStore(pool, table=prefix), pool, prefix)


class TestLivePostgresConversationStoreOnACallerConnection(ConversationStoreContract):
    """The same contract with the store on one caller-owned connection, outside a transaction."""

    @pytest.fixture
    async def backend(self) -> AsyncIterator[Backend]:
        async with live_tables() as (pool, prefix), pool.acquire() as connection:
            yield _backend(PostgresConversationStore(connection=connection, table=prefix), pool, prefix)


async def test_live_postgres_search_index() -> None:
    """Real PostgreSQL `array_to_tsvector`, `GIN (tsv)`, `::tsquery`, `ON DELETE CASCADE`, and `reindex_search`."""
    async with live_tables() as (pool, prefix):
        unindexed = PostgresConversationStore(pool, table=prefix, search_index=False)
        await unindexed.save(
            Conversation(
                conversation_id='legacy',
                messages=[
                    ModelRequest(parts=[UserPromptPart('legacy_pg_narwhal before index')]),
                    ModelResponse(parts=[TextPart('ok')]),
                ],
            ),
            scope='ada',
        )

        indexed = PostgresConversationStore(pool, table=prefix, search_index=True)
        await indexed.save(
            Conversation(
                conversation_id='ada-live',
                messages=[
                    ModelRequest(
                        parts=[
                            UserPromptPart('postgres_cluster AND alpha\x00beta ' + ('x' * 300) + ' clean_term'),
                            StatePart(
                                key='plan', content='superseded_pg_state', source=UserSource(), on_change='rewrite'
                            ),
                        ]
                    ),
                    ModelRequest(
                        parts=[StatePart(key='plan', content='live_pg_state', source=UserSource(), on_change='rewrite')]
                    ),
                    ModelResponse(parts=[TextPart('ok')]),
                ],
            ),
            scope='ada',
        )
        await indexed.save(
            Conversation(
                conversation_id='bob-live',
                messages=[
                    ModelRequest(parts=[UserPromptPart('postgres_cluster secret for bob')]),
                    ModelResponse(parts=[TextPart('ok')]),
                ],
            ),
            scope='bob',
        )

        assert await indexed.reindex_search() == 2
        assert await indexed.reindex_search() == 0

        ada_source = ConversationStoreHistorySource(indexed, conversation_scope='ada')
        hits = await ada_source.search(
            'postgres_cluster alpha beta', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
        assert [m.conversation_id for m in hits] == ['ada-live']
        assert hits.searched_messages == hits.total_messages == 5
        # NUL bytes separate adjacent tokens rather than concatenating them; rewritten StatePart is excluded.
        assert await ada_source.search('alphabeta', conversation_id=None, run_id=None, limit=5, context_lines=0) == []
        assert (
            await ada_source.search('superseded_pg_state', conversation_id=None, run_id=None, limit=5, context_lines=0)
            == []
        )
        assert [
            m.conversation_id
            for m in await ada_source.search(
                'live_pg_state', conversation_id=None, run_id=None, limit=5, context_lines=0
            )
        ] == ['ada-live']

        legacy_hits = await ada_source.search(
            'legacy_pg_narwhal', conversation_id=None, run_id=None, limit=5, context_lines=0
        )
        assert [m.conversation_id for m in legacy_hits] == ['legacy']

        # An unindexed writer deleting a conversation cascades and cleans up `{table}_conv_entry_search`.
        await unindexed.delete('ada-live', scope='ada')
        assert await count_rows(pool, f'{prefix}_conv_entry_search') == 4
        assert (
            await ada_source.search('postgres_cluster', conversation_id=None, run_id=None, limit=5, context_lines=0)
            == []
        )

        # Uncommitted delete on another connection must not block or abort `reindex_search()` (`FOR KEY SHARE SKIP LOCKED`).
        [doomed] = await unindexed.save(
            Conversation(
                conversation_id='race-deleting',
                messages=[ModelRequest(parts=[UserPromptPart('doomed_otter')])],
            ),
            scope='ada',
        )
        await unindexed.save(
            Conversation(
                conversation_id='race-surviving',
                messages=[ModelRequest(parts=[UserPromptPart('surviving_otter')])],
            ),
            scope='ada',
        )
        async with pool.acquire() as deleter, deleter.transaction():
            await deleter.execute(
                f'DELETE FROM {prefix}_conv_records WHERE conversation_id = $1',
                'race-deleting',
            )
            await deleter.execute(
                f'DELETE FROM {prefix}_conv_entries WHERE id = $1',
                doomed.id,
            )
            # While the delete transaction holds its row lock uncommitted, reindex skips the locked row and indexes the survivor.
            assert await indexed.reindex_search() == 1
        assert await count_rows(pool, f'{prefix}_conv_entry_search') == 5
        assert [
            m.conversation_id
            for m in await ada_source.search(
                'surviving_otter', conversation_id=None, run_id=None, limit=5, context_lines=0
            )
        ] == ['race-surviving']


async def test_live_postgres_search_index_temporal_and_browse() -> None:
    """Real PostgreSQL `TIMESTAMPTZ` `since`/`until` search filtering and tied-timestamp cursor browse."""
    cursor_re = re.compile(r'cursor="([A-Za-z0-9_-]+)"')
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), messages=[])

    async with live_tables() as (pool, prefix):
        indexed = PostgresConversationStore(pool, table=prefix, search_index=True)
        t_oct = datetime(2026, 10, 15, 10, 0, tzinfo=UTC)
        t_tie = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
        t_dec_base = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)

        await indexed.save(
            Conversation(
                conversation_id='ada-oct',
                messages=[
                    ModelRequest(
                        parts=[
                            UserPromptPart('PG_LIVE_OCT billing plan', timestamp=t_oct),
                            StatePart(
                                key='billing',
                                content='PG_LIVE_SUPERSEDED',
                                source=UserSource(),
                                on_change='rewrite',
                            ),
                        ],
                        timestamp=t_oct,
                    ),
                    ModelRequest(
                        parts=[
                            StatePart(
                                key='billing',
                                content='PG_LIVE_ACTIVE_STATE',
                                source=UserSource(),
                                on_change='rewrite',
                            )
                        ],
                        timestamp=t_oct,
                    ),
                    ModelResponse(parts=[TextPart('Moved billing to Fly.io.')], timestamp=t_oct),
                ],
            ),
            scope='ada',
        )
        # Other tenant with matching timestamp and term must stay invisible.
        await indexed.save(
            Conversation(
                conversation_id='bob-oct',
                messages=[
                    ModelRequest(parts=[UserPromptPart('PG_LIVE_OCT bob secret', timestamp=t_oct)], timestamp=t_oct),
                    ModelResponse(parts=[TextPart('Bob secret.')], timestamp=t_oct),
                ],
            ),
            scope='bob',
        )
        # Two conversations sharing the exact same timestamp to verify tied keyset cursor pagination.
        await indexed.save(
            Conversation(
                conversation_id='ada-tie-a',
                messages=[
                    ModelRequest(parts=[UserPromptPart('PG_LIVE_TIE_ALPHA', timestamp=t_tie)], timestamp=t_tie),
                    ModelResponse(parts=[TextPart('Tie alpha reply.')], timestamp=t_tie),
                ],
            ),
            scope='ada',
        )
        await indexed.save(
            Conversation(
                conversation_id='ada-tie-b',
                messages=[
                    ModelRequest(parts=[UserPromptPart('PG_LIVE_TIE_BETA', timestamp=t_tie)], timestamp=t_tie),
                    ModelResponse(parts=[TextPart('Tie beta reply.')], timestamp=t_tie),
                ],
            ),
            scope='ada',
        )
        # Seed 19 newer conversations so page 1 (20 turns) ends on `ada-tie-b` and pages cleanly into `ada-tie-a`.
        for idx in range(19):
            ts = t_dec_base + timedelta(hours=idx)
            await indexed.save(
                Conversation(
                    conversation_id=f'ada-dec-{idx:02d}',
                    messages=[
                        ModelRequest(parts=[UserPromptPart(f'PG_LIVE_DEC_{idx:02d}', timestamp=ts)], timestamp=ts),
                        ModelResponse(parts=[TextPart(f'Dec reply {idx:02d}.')], timestamp=ts),
                    ],
                ),
                scope='ada',
            )

        ts = ConversationSearchToolset[None](
            ConversationStoreHistorySource[None](indexed, conversation_scope='ada'),
            tool_id='live-pg-browse',
            max_matches=5,
            context_lines=0,
            scope='all',
            allow_read=True,
            allow_browse=True,
        )
        search_tool = ts.tools['search_conversation_history']

        # 1. Windowed `since`/`until` search binds aware TIMESTAMPTZ cleanly, filters out other dates/tenants/rewritten state.
        oct_hit = await search_tool.function(ctx, 'PG_LIVE_OCT', None, '2026-10-01', '2026-10-31')
        assert 'Found 1 match(es)' in oct_hit and 'ada-oct' in oct_hit and 'bob-oct' not in oct_hit
        state_hit = await search_tool.function(ctx, 'PG_LIVE_ACTIVE_STATE', None, '2026-10-01', '2026-10-31')
        assert 'Found 1 match(es)' in state_hit and 'ada-oct' in state_hit
        superseded_hit = await search_tool.function(ctx, 'PG_LIVE_SUPERSEDED', None, '2026-10-01', '2026-10-31')
        assert 'No matches' in superseded_hit
        nov_miss = await search_tool.function(ctx, 'PG_LIVE_OCT', None, '2026-11-01', '2026-11-30')
        assert 'No matches' in nov_miss and 'There is other activity in this window:' in nov_miss

        # 2. Browse with `since`/`until` returns both tied November conversations and nothing outside November.
        nov_browse = await ts.browse_conversation_history(ctx, since='2026-11-01', until='2026-11-30')
        assert 'PG_LIVE_TIE_BETA' in nov_browse and 'PG_LIVE_TIE_ALPHA' in nov_browse
        assert 'PG_LIVE_OCT' not in nov_browse and 'PG_LIVE_DEC_00' not in nov_browse

        # 3. Unbounded browse pages across the tied timestamp boundary without skipping or duplicating `ada-tie-a`/`ada-tie-b`.
        page1 = await ts.browse_conversation_history(ctx)
        assert 'PG_LIVE_DEC_18' in page1 and 'PG_LIVE_TIE_BETA' in page1
        assert 'PG_LIVE_TIE_ALPHA' not in page1 and 'PG_LIVE_OCT' not in page1
        match = cursor_re.search(page1)
        assert match is not None
        page2 = await ts.browse_conversation_history(ctx, cursor=match.group(1))
        assert 'PG_LIVE_TIE_ALPHA' in page2 and 'PG_LIVE_OCT' in page2
        assert 'PG_LIVE_TIE_BETA' not in page2 and 'bob-oct' not in page2
