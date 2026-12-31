"""Tests for five-field cron validation through `Schedules` and `croniter` firing-time parity."""

from __future__ import annotations

from datetime import UTC, datetime
from importlib.util import find_spec
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import Schedules
from pydantic_ai_harness.schedules import InMemoryScheduleBackend

VALID_CRON_EXPRESSIONS: list[str] = [
    '* * * * *',
    '0 9 * * 1',
    '0 9 * * 0',
    '0 9 * * 7',
    '0 9 * * 0-7',
    '0 9 * * 1-7',
    '0 9 * * 0-6',
    '0 9 * * 1-5',
    '0 9 * * MON-FRI',
    '0 9 * * mon-fri',
    '0 9 * * SUN-SAT',
    '0 9 * * sun,wed,fri',
    '0 9 * * 1-5/2',
    '0 9 * * 0-6/2',
    '0 9 * * 1-7/2',
    '0 9 * * 0/2',
    '0 9 * * 1/2',
    '0 9 1 JAN-DEC *',
    '0 9 1 jan,mar,dec *',
    '0 9 1 JAN-DEC/2 *',
    '*/15 * * * *',
    '5/15 * * * *',
    '1-30/5 * * * *',
    '0,15,30,45 0-23/2 1-31/2 * *',
    '0 9 29 2 *',
    '0 9 31 1,4 *',
    '0 9 31 1,3,5,7,8,10,12 *',
    '0 9 30 4,6,9,11 *',
    '0 9 01 01 01',
    '  0   9\t* * 1  ',
]

INVALID_SYNTAX_EXPRESSIONS: list[str] = [
    '',
    '   ',
    '@daily',
    '@hourly',
    '@reboot',
    '* * * *',
    '* * * * * *',
    '0 9 * * L',
    '0 9 L * *',
    '0 9 * * 1#2',
    '0 9 ? * 1',
    '0 9 * * R',
    '60 * * * *',
    '0 24 * * *',
    '0 9 0 * *',
    '0 9 32 * *',
    '0 9 * 0 *',
    '0 9 * 13 *',
    '0 9 * * 8',
    '0 9 * * -1',
    '0 9 5-2 * *',
    '0 9 * * 1-1',
    '0 9 * * 7-7',
    '0 9 * * FRI-MON',
    '0 9 * * MON-SUN',
    '0 9 * DEC-JAN *',
    '*/0 * * * *',
    '*/ * * * *',
    '*/abc * * * *',
    '*/60 * * * *',
    '*/61 * * * *',
    '59/5 * * * *',
    '0 9 * * 5/2',
    '0 9 * * 6/2',
    '0 9 * * 7/1',
    '0 9 * * 7/2',
    '1-3/5 * * * *',
    '0/0 * * * *',
    '0 9 1-5/2/3 * *',
    '0 9 1--5 * *',
    '0 9 ,1 * *',
    '0 9 1, * *',
    '0 9 1,,2 * *',
    '0 9 * * FOO',
    '0 9 * FOO *',
    '0\n9 * * *',
    '0\r9 * * *',
    '٠ 9 * * *',
    '9' * 5_000 + ' * * * *',
    '* ' * 150 + '*',
]

IMPOSSIBLE_DATE_EXPRESSIONS: list[str] = [
    '0 9 30 2 *',
    '0 9 30 2 */2',
    '0 9 30 2 1',
    '0 9 31 2 *',
    '0 9 30 FEB *',
    '0 9 31 4 *',
    '0 9 31 4 1',
    '0 9 31 6 *',
    '0 9 31 9 *',
    '0 9 31 11 *',
    '0 9 31 2,4,6,9,11 *',
    '0 9 30-31 2 *',
    '0 9 31 APR,JUN,SEP,NOV *',
]

# Expected next three firing instants from 2026-01-01T00:00Z, verifying firing-time agreement with `croniter`.
CRONITER_FIRING_PARITY: list[tuple[str, list[str]]] = [
    ('0 9 * * MON-FRI', ['2026-01-01T09:00:00+00:00', '2026-01-02T09:00:00+00:00', '2026-01-05T09:00:00+00:00']),
    ('5/15 * * * *', ['2026-01-01T00:05:00+00:00', '2026-01-01T00:20:00+00:00', '2026-01-01T00:35:00+00:00']),
    ('0 9 * * 1-5/2', ['2026-01-02T09:00:00+00:00', '2026-01-05T09:00:00+00:00', '2026-01-07T09:00:00+00:00']),
    ('0 9 * * 0/2', ['2026-01-01T09:00:00+00:00', '2026-01-03T09:00:00+00:00', '2026-01-04T09:00:00+00:00']),
    ('0 9 * * 1/2', ['2026-01-02T09:00:00+00:00', '2026-01-05T09:00:00+00:00', '2026-01-07T09:00:00+00:00']),
    ('0 9 * * 1-7/2', ['2026-01-02T09:00:00+00:00', '2026-01-04T09:00:00+00:00', '2026-01-05T09:00:00+00:00']),
    ('0 9 29 2 *', ['2028-02-29T09:00:00+00:00', '2032-02-29T09:00:00+00:00', '2036-02-29T09:00:00+00:00']),
    ('0 9 31 1,4 *', ['2026-01-31T09:00:00+00:00', '2027-01-31T09:00:00+00:00', '2028-01-31T09:00:00+00:00']),
]


async def _try_create_cron(expression: str) -> ToolReturnPart:
    called = False

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal called
        del messages, info
        if not called:
            called = True
            args: dict[str, Any] = {'name': 'Cron test', 'prompt': 'Run job.', 'timezone': 'UTC', 'cron': expression}
            return ModelResponse(parts=[ToolCallPart('create_schedule', args, tool_call_id='call_cron')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(respond), capabilities=[Schedules(backend=InMemoryScheduleBackend(), scope='cron-test')]
    )
    result = await agent.run('Create cron.')
    returns = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert len(returns) == 1
    return returns[0]


class TestCronValidation:
    @pytest.mark.parametrize('expression', VALID_CRON_EXPRESSIONS)
    async def test_valid_cron_accepted(self, expression: str) -> None:
        ret = await _try_create_cron(expression)
        assert ret.outcome == 'success'

    @pytest.mark.parametrize('expression', INVALID_SYNTAX_EXPRESSIONS)
    async def test_invalid_cron_syntax_rejected(self, expression: str) -> None:
        ret = await _try_create_cron(expression)
        assert ret.outcome == 'retried'
        assert 'five-field cron expression' in str(ret.content)
        # Overlong inputs must not be echoed back in full.
        assert len(str(ret.content)) < 400

    @pytest.mark.parametrize('expression', ['*/60 * * * *', '59/5 * * * *', '0 9 * * 5/2'])
    async def test_single_value_cron_step_mentions_step(self, expression: str) -> None:
        ret = await _try_create_cron(expression)
        assert ret.outcome == 'retried'
        assert 'step' in str(ret.content)

    @pytest.mark.parametrize('expression', IMPOSSIBLE_DATE_EXPRESSIONS)
    async def test_impossible_cron_date_rejected(self, expression: str) -> None:
        ret = await _try_create_cron(expression)
        assert ret.outcome == 'retried'
        assert 'names a date that never occurs' in str(ret.content)

    @pytest.mark.skipif(find_spec('croniter') is None, reason='`croniter` not installed')
    @pytest.mark.parametrize('expression', VALID_CRON_EXPRESSIONS)
    async def test_croniter_accepts_every_accepted_expression(self, expression: str) -> None:
        from croniter import croniter

        ret = await _try_create_cron(expression)
        assert ret.outcome == 'success'
        assert croniter.is_valid(expression)
        assert croniter(expression).get_next() is not None

    @pytest.mark.skipif(find_spec('croniter') is None, reason='`croniter` not installed')
    @pytest.mark.parametrize(('expression', 'expected_times'), CRONITER_FIRING_PARITY)
    async def test_croniter_firing_times_match(self, expression: str, expected_times: list[str]) -> None:
        from croniter import croniter

        ret = await _try_create_cron(expression)
        assert ret.outcome == 'success'
        it = croniter(expression, datetime(2026, 1, 1, 0, 0, tzinfo=UTC))
        actual = [it.get_next(datetime).isoformat() for _ in range(len(expected_times))]
        assert actual == expected_times
