"""Enter real Absurd task contexts, the way a worker does.

`running_task_context` spawns and claims a task and enters its `AsyncTaskContext`, so the agent
runs as it would inside a handler. `reenter_running_task` fails that run and re-claims the task,
as Absurd does on a retry: the new context is hydrated from the checkpoints in Postgres, so a
replay is Absurd's own. `wake_sleeping_task` moves Absurd's clock past a sleeping task's wake time
and claims it, as a worker does once the time has come. `absurd_clock` sets Absurd's clock for a block.
`checkpoints` reads the checkpoint table back.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime

import pytest

pytest.importorskip('absurd_sdk')

from absurd_sdk import (
    AsyncAbsurd,
    AsyncTaskContext,
    ClaimedTask,
    JsonValue,
    RetryStrategy,
    _create_async_task_context,  # pyright: ignore[reportPrivateUsage]
    _current_task_context,  # pyright: ignore[reportPrivateUsage]
)
from psycopg import AsyncConnection, sql
from psycopg.rows import TupleRow


def _conn(absurd: AsyncAbsurd) -> AsyncConnection[TupleRow]:
    conn: AsyncConnection[TupleRow] | None = absurd._conn  # pyright: ignore[reportPrivateUsage]
    assert conn is not None
    return conn


def _queue(absurd: AsyncAbsurd) -> str:
    return absurd._queue_name  # pyright: ignore[reportPrivateUsage]


async def _noop(params: JsonValue, ctx: AsyncTaskContext) -> JsonValue:  # pragma: no cover
    return None


@asynccontextmanager
async def _entered(absurd: AsyncAbsurd, task: ClaimedTask) -> AsyncGenerator[AsyncTaskContext]:
    ctx = await _create_async_task_context(task['task_id'], _conn(absurd), _queue(absurd), task, 120)
    token = _current_task_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_task_context.reset(token)


@asynccontextmanager
async def running_task_context(
    absurd: AsyncAbsurd,
    task_name: str = 'noop',
    *,
    max_attempts: int | None = 2,
    retry_strategy: RetryStrategy | None = None,
) -> AsyncGenerator[AsyncTaskContext]:
    """Spawn, claim and enter a task context for the duration of the block.

    The task stays `running` when the block exits, so `reenter_running_task` can retry it. A `max_attempts` of
    `None` enters a task with no attempt limit, which Absurd's schema allows but the Python SDK never spawns.
    """
    absurd.register_task(name=task_name)(_noop)
    spawned = await absurd.spawn(task_name, None, max_attempts=max_attempts or 1, retry_strategy=retry_strategy)
    [task] = await absurd.claim_tasks(batch_size=1)
    assert task['task_id'] == spawned['task_id']
    if max_attempts is None:
        task['max_attempts'] = None
    async with _entered(absurd, task) as ctx:
        yield ctx


@asynccontextmanager
async def reenter_running_task(absurd: AsyncAbsurd, task_id: str) -> AsyncGenerator[AsyncTaskContext]:
    """Fail the task's current run and enter the retry, whose checkpoints come from Postgres."""
    conn = _conn(absurd)
    queue = _queue(absurd)
    cursor = await conn.execute(
        sql.SQL('SELECT run_id FROM absurd.{} WHERE task_id = %s AND state = %s').format(sql.Identifier(f'r_{queue}')),
        (task_id, 'running'),
    )
    row = await cursor.fetchone()
    assert row is not None
    await conn.execute('SELECT absurd.fail_run(%s, %s, %s, %s)', (queue, row[0], '{"type": "test.Replay"}', None))
    [task] = await absurd.claim_tasks(batch_size=1)
    assert task['task_id'] == task_id
    async with _entered(absurd, task) as ctx:
        yield ctx


@asynccontextmanager
async def absurd_clock(absurd: AsyncAbsurd, now: datetime) -> AsyncGenerator[None]:
    """Set Absurd's clock to `now` for the block."""
    conn = _conn(absurd)
    await conn.execute("SELECT set_config('absurd.fake_now', %s, false)", (now.isoformat(),))
    try:
        yield
    finally:
        await conn.execute("SELECT set_config('absurd.fake_now', '', false)")


@asynccontextmanager
async def wake_sleeping_task(absurd: AsyncAbsurd, task_id: str, now: datetime) -> AsyncGenerator[AsyncTaskContext]:
    """Set Absurd's clock to `now`, past the sleeping task's wake time, and enter the run it claims."""
    conn = _conn(absurd)
    await conn.execute("SELECT set_config('absurd.fake_now', %s, false)", (now.isoformat(),))
    try:
        [task] = await absurd.claim_tasks(batch_size=1)
        assert task['task_id'] == task_id
        async with _entered(absurd, task) as ctx:
            yield ctx
    finally:
        await conn.execute("SELECT set_config('absurd.fake_now', '', false)")


async def checkpoints(absurd: AsyncAbsurd, task_id: str) -> dict[str, JsonValue]:
    """The task's stored checkpoints, by step name, in the order they were written."""
    cursor = await _conn(absurd).execute(
        sql.SQL('SELECT checkpoint_name, state FROM absurd.{} WHERE task_id = %s ORDER BY updated_at').format(
            sql.Identifier(f'c_{_queue(absurd)}')
        ),
        (task_id,),
    )
    return {name: state for name, state in await cursor.fetchall()}


def tool_result(stored: JsonValue) -> JsonValue:
    """The result in a stored tool checkpoint, which also holds the fingerprint of the call's arguments."""
    assert isinstance(stored, dict) and stored.keys() == {'__pydantic_ai_harness_tool_args__', 'checkpoint'}, stored
    return stored['checkpoint']
