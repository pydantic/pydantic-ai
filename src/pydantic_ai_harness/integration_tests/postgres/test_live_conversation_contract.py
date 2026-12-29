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

    async def edit_messages(old: str, new: str) -> None:
        await damage(f'UPDATE {prefix}_conv_messages SET message = replace(message, $1, $2)', old, new)

    async def stored_message_bytes() -> int:
        async with pool.acquire() as connection:
            value = await connection.fetchval(f'SELECT sum(length(message)) FROM {prefix}_conv_messages')
        return int(value) if isinstance(value, int) else 0

    return Backend(
        store, count_entries, count_messages, delete_entry, delete_messages, edit_messages, stored_message_bytes
    )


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
