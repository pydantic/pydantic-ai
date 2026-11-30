"""`ConversationStoreContract` against a live PostgreSQL server.

The unit suite runs the contract against the SQLite stand-in for the pool, which has one
connection and doesn't enforce foreign keys. This runs the same contract against a real server,
through the helpers in `tests/harness/_postgres_live.py` that `test_live_postgres.py` uses: run it
with `make integration-postgres`.

The contract damages the store to check a load fails cleanly, which the foreign keys would
refuse, so the damage runs with their triggers off. That needs the connecting role to be a
superuser or, on PostgreSQL 15+, one granted `SET` on `session_replication_role`; the `postgres`
role of the documented `docker run` is a superuser.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator

import anyio
import asyncpg
import pytest

from pydantic_ai import Conversation
from pydantic_ai.conversation_store import ConversationConflict
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai_harness.conversation_store import PostgresConversationStore
from tests.harness._postgres_live import as_store_pool, count_rows, live_tables, postgres_url
from tests.harness.conversation_store._contract import Backend, ConversationStoreContract


class TestLivePostgresConversationStore(ConversationStoreContract):
    """The contract every Harness `ConversationStore` meets, against a real server."""

    @pytest.fixture
    async def backend(self) -> AsyncIterator[Backend]:
        async with live_tables() as (pool, prefix):
            store = PostgresConversationStore(pool, table=prefix)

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

            yield Backend(store, count_entries, count_messages, delete_entry, delete_messages, stored_message_bytes)


async def test_save_racing_save_raises_conversation_conflict_on_a_pool_defaulting_to_serializable() -> None:
    """Two saves of one conversation race the revision check, so the loser raises `ConversationConflict`, not 40001."""
    async with live_tables() as (_, prefix):
        driver_pool = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
            postgres_url(), min_size=1, max_size=4, server_settings={'default_transaction_isolation': 'serializable'}
        )
        try:
            store = PostgresConversationStore(as_store_pool(driver_pool), table=prefix)
            conversation = Conversation(messages=[ModelRequest(parts=[UserPromptPart('one')])])
            await store.save(conversation)
            conflicts: list[ConversationConflict] = []

            async def save() -> None:
                try:
                    await store.save(dataclasses.replace(conversation))
                except ConversationConflict as error:
                    conflicts.append(error)

            async with anyio.create_task_group() as tg:
                for _ in range(2):
                    tg.start_soon(save)

            winner = await store.load(conversation.conversation_id)
            assert winner is not None and winner.messages == conversation.messages
            assert len(conflicts) == 1
        finally:
            await driver_pool.close()


async def test_delete_and_update_racing_a_save_succeed_on_a_pool_defaulting_to_serializable() -> None:
    """A delete or an unconditional update racing a save keeps the documented outcomes, not a serialization failure."""
    async with live_tables() as (_, prefix):
        driver_pool = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
            postgres_url(), min_size=1, max_size=4, server_settings={'default_transaction_isolation': 'serializable'}
        )
        try:
            store = PostgresConversationStore(as_store_pool(driver_pool), table=prefix)
            saved = Conversation(messages=[ModelRequest(parts=[UserPromptPart('one')])])
            await store.save(saved)
            record = await store.load(saved.conversation_id)
            assert record is not None

            async def racing_save() -> None:
                try:
                    await store.save(dataclasses.replace(record))
                except ConversationConflict:
                    pass  # The other writer won the race; the documented conflict outcome, not a serialization failure.

            async with anyio.create_task_group() as tg:
                tg.start_soon(store.delete, saved.conversation_id)
                tg.start_soon(racing_save)

            loaded = await store.load(saved.conversation_id)
            assert loaded is None or loaded == record

            if loaded is None:
                await store.save(dataclasses.replace(record))

            async def update() -> None:
                await store.update(record.conversation_id, metadata={'days': 3})

            async with anyio.create_task_group() as tg:
                tg.start_soon(racing_save)
                tg.start_soon(update)

            assert await store.load(saved.conversation_id) is not None
        finally:
            await driver_pool.close()
