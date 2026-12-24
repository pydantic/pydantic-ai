"""Replay-stable `record_id`s for the capability parts durable container code creates.

Unit tests: `test_replay_recreates_capability_parts_with_their_record_ids` in `test_hatchet.py` shows a replay needs
them. These pin what makes them replay-stable on any engine's clock, which a replay of unchanged code can't show: the
ids follow from the seed and the clock's readings alone, whatever order parallel contexts create their parts in.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from contextvars import copy_context
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai._utils import override_now_utc
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec._record_ids import replay_stable_record_ids
from pydantic_ai.messages import DataCapabilityPart, ModelRequest, ModelResponse, OperatorSource, StatePart, TextPart
from pydantic_ai.models.function import FunctionModel

START = datetime(2020, 1, 1, 12, 0, 0, 123456, tzinfo=UTC)


@dataclass(kw_only=True)
class _NotePart(DataCapabilityPart[str], namespace='test_record_ids', name='note', tag='note'):
    """A capability part, created by the tests in and out of durable code."""


class _NoteState(StatePart, namespace='test_record_ids', name='note_state'):
    """A keyed state statement, which the framework restates with a new `record_id`."""


def _create_at(reading: datetime, record_ids: list[str]) -> None:
    """Create a part at `reading` of the clock, and add its `record_id` to `record_ids`."""
    with override_now_utc(lambda: reading):
        record_ids.append(_NotePart(content='a note', source=OperatorSource()).record_id)


def _created_at(readings: list[datetime], *, seed: str = 'run') -> list[str]:
    """The `record_id`s of parts created one at each of `readings` of the clock, in a run seeded with `seed`.

    Each in a context of its own, as by parallel tool calls whose clocks advanced to readings of their own.
    """
    record_ids: list[str] = []
    with replay_stable_record_ids(seed):
        for reading in readings:
            copy_context().run(_create_at, reading, record_ids)
    return record_ids


def test_record_ids_outside_durable_code_are_uuid7s():
    outside: list[str] = []
    _create_at(START, outside)
    _create_at(START, outside)
    assert outside[0] != outside[1]
    assert uuid.UUID(outside[0]).version == uuid.UUID(outside[1]).version == 7
    # Leaving durable code brings back UUIDv7s, timed by the system clock rather than the reading.
    _created_at([START])
    _create_at(START, outside)
    assert abs((uuid.UUID(outside[2]).int >> 80) - time.time_ns() // 1_000_000) < 60_000


def test_same_seed_and_readings_give_the_same_record_ids():
    readings = [START, START, START + timedelta(microseconds=1), START + timedelta(seconds=1)]
    record_ids = _created_at(readings)

    assert _created_at(readings) == record_ids
    assert len(set(record_ids)) == len(record_ids)
    # In the order they were created, like UUIDv7s, which picks the latest of parts created at the same time.
    assert record_ids == sorted(record_ids)
    parsed = [uuid.UUID(record_id) for record_id in record_ids]
    assert {(record_id.version, record_id.variant) for record_id in parsed} == {(7, uuid.RFC_4122)}
    # The UUIDv7 timestamp is the clock's reading, in milliseconds.
    assert parsed[0].int >> 80 == int(START.timestamp() * 1000)


def test_other_seed_gives_other_record_ids():
    assert _created_at([START], seed='other run') != _created_at([START])


def test_naive_reading_counts_as_utc():
    assert _created_at([START.replace(tzinfo=None)]) == _created_at([START])


def test_parallel_contexts_get_their_ids_in_any_order():
    """Contexts whose clocks advanced to readings of their own get the same ids whichever creates its part first.

    Two contexts at the same reading draw from one sequence, so their ids still differ.
    """
    a, b = START + timedelta(milliseconds=5), START + timedelta(milliseconds=3)
    in_order = _created_at([a, b])
    assert _created_at([b, a]) == in_order[::-1]
    same_reading = _created_at([a, a])
    assert same_reading[0] != same_reading[1]


async def test_a_statement_the_framework_makes_draws_its_record_id_from_the_source():
    """A statement the framework records for a capability's `get_state()` gets its `record_id` as a new part does.

    So a replay records it alike, through a public `agent.run()`: the framework makes the statement it records from
    the template part `get_state()` returns, with a `record_id` of its own.
    """

    @dataclass
    class States(AbstractCapability[Any]):
        def get_state(self, ctx: RunContext[Any]) -> Mapping[str, Any] | None:
            return {'note': _NoteState(content='a note', source=OperatorSource())}

    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')])), capabilities=[States(id='states')]
    )

    async def recorded_record_id() -> str:
        with override_now_utc(lambda: START), replay_stable_record_ids('run'):
            result = await agent.run('Hi')
        [statement] = [
            part
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, _NoteState)
        ]
        return statement.record_id

    record_id = await recorded_record_id()
    assert await recorded_record_id() == record_id
    assert uuid.UUID(record_id).int >> 80 == int(START.timestamp() * 1000)


async def test_a_withdrawal_the_framework_makes_draws_its_record_id_from_the_source():
    """A key a capability stops stating is withdrawn with a `record_id` drawn as a new part's, so a replay withdraws it
    alike."""
    stating = {'note': True}

    @dataclass
    class States(AbstractCapability[Any]):
        def get_state(self, ctx: RunContext[Any]) -> Mapping[str, Any] | None:
            return {'note': 'a note'} if stating['note'] else {}

    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')])), capabilities=[States(id='states')]
    )
    history = (await agent.run('Hi')).all_messages()
    stating['note'] = False

    async def withdrawal_record_id() -> str:
        with override_now_utc(lambda: START), replay_stable_record_ids('run'):
            result = await agent.run('Again', message_history=history)
        [withdrawal] = [
            part
            for message in result.new_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, StatePart) and part.withdrawn
        ]
        return withdrawal.record_id

    record_id = await withdrawal_record_id()
    assert await withdrawal_record_id() == record_id
    assert uuid.UUID(record_id).int >> 80 == int(START.timestamp() * 1000)
