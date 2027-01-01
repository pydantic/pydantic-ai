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

from collections.abc import AsyncIterator

import pytest

from pydantic_ai import Conversation, ModelRequest, ModelResponse, StatePart, TextPart, UserPromptPart, UserSource
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource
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
