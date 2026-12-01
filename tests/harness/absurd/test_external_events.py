"""Waiting for a decision inside an Absurd task, with `HandleDeferredToolCalls`.

The run draws the wait's key in a step, and calls the handler with a token that names the task's queue in
another step that checkpoints its answer. When the handler answers, the run continues. Otherwise the task
awaits the event a test emits with `resolve_external_event` or `fail_external_event`, suspending until it
arrives or the timeout elapses, and the woken task replays its checkpoints without asking again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip('absurd_sdk')

from absurd_sdk import AsyncAbsurd, SuspendTask

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
from pydantic_ai_harness.absurd import AbsurdDurability, fail_external_event, resolve_external_event
from pydantic_ai_harness.absurd._external_events import _EVENT_PREFIX  # pyright: ignore[reportPrivateUsage]

from ._task import checkpoints, reenter_running_task, running_task_context, wake_sleeping_task


@dataclass
class _Records:
    """What the agent's functions did in one test."""

    tokens: list[str] = field(default_factory=list[str])
    asked_about: list[list[str]] = field(default_factory=list[list[str]])
    deleted: list[str] = field(default_factory=list[str])


def _delete_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('delete', {'path': 'a.txt'}, tool_call_id='call-1')])
    returned = next(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
    return ModelResponse(parts=[TextPart(f'{returned.outcome}: {returned.content}')])


def _agent(records: _Records, *, answer: bool = False, timeout: timedelta | None = None) -> Agent[None, str]:
    async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults | None:
        records.asked_about.append([call.tool_call_id for call in requests.approvals])
        records.tokens.append(token)
        if answer:
            return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})
        return None

    def delete(path: str) -> str:
        records.deleted.append(path)
        return f'deleted {path}'

    agent = Agent(
        FunctionModel(_delete_then_report),
        name='approvals',
        capabilities=[AbsurdDurability(), HandleDeferredToolCalls[None](ask, timeout=timeout)],
    )
    agent.tool_plain(name='delete', requires_approval=True)(delete)
    return agent


async def _suspend_on_the_wait(absurd: AsyncAbsurd, agent: Agent[None, str]) -> str:
    """Run until the task suspends on the wait, and return the task's ID."""
    async with running_task_context(absurd) as ctx:
        with pytest.raises(SuspendTask):
            await agent.run('delete a.txt')
    assert list(await checkpoints(absurd, ctx.task_id)) == [
        'approvals__model.request',
        'approvals__external_event.deferred_tool_calls',
        'approvals__external_event.deferred_tool_calls.ask',
    ]
    return ctx.task_id


async def test_an_approval_resumes_the_task_without_asking_again(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records)
    task_id = await _suspend_on_the_wait(absurd, agent)
    [token] = records.tokens
    assert token.startswith(f'{absurd._queue_name}:')  # pyright: ignore[reportPrivateUsage]

    await resolve_external_event(absurd, token, {'approvals': {'call-1': True}})
    async with wake_sleeping_task(absurd, task_id, datetime.now(UTC)):
        result = await agent.run('delete a.txt')

    assert result.output == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]
    assert records.deleted == ['a.txt']


async def test_a_failure_denies_the_call(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records)
    task_id = await _suspend_on_the_wait(absurd, agent)

    await fail_external_event(absurd, records.tokens[0], 'nobody is around')
    async with wake_sleeping_task(absurd, task_id, datetime.now(UTC)):
        result = await agent.run('delete a.txt')

    assert result.output == 'denied: No decision on this tool call arrived: nobody is around'
    assert records.deleted == []


async def test_the_first_resolution_wins(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records)
    task_id = await _suspend_on_the_wait(absurd, agent)

    await resolve_external_event(absurd, records.tokens[0], {'approvals': {'call-1': True}})
    await fail_external_event(absurd, records.tokens[0], 'too late')
    async with wake_sleeping_task(absurd, task_id, datetime.now(UTC)):
        result = await agent.run('delete a.txt')

    assert result.output == 'success: deleted a.txt'


async def test_a_timeout_denies_the_call(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records, timeout=timedelta(minutes=5))
    task_id = await _suspend_on_the_wait(absurd, agent)

    async with wake_sleeping_task(absurd, task_id, datetime.now(UTC) + timedelta(hours=1)):
        result = await agent.run('delete a.txt')

    assert result.output == 'denied: No decision on this tool call arrived: No resolution arrived within 0:05:00.'
    assert records.asked_about == [['call-1']]
    assert records.deleted == []


async def test_a_replay_after_the_timeout_does_not_wait_again_or_take_a_late_resolution(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records, timeout=timedelta(minutes=5))
    task_id = await _suspend_on_the_wait(absurd, agent)
    async with wake_sleeping_task(absurd, task_id, datetime.now(UTC) + timedelta(hours=1)):
        await agent.run('delete a.txt')

    # The token is resolved after the wait timed out, and then the task is retried, as after a crash.
    await resolve_external_event(absurd, records.tokens[0], {'approvals': {'call-1': True}})
    async with reenter_running_task(absurd, task_id):
        result = await agent.run('delete a.txt')

    assert result.output == 'denied: No decision on this tool call arrived: No resolution arrived within 0:05:00.'
    assert records.asked_about == [['call-1']]
    assert records.deleted == []


async def test_an_answer_from_ask_does_not_suspend(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records, answer=True)

    async with running_task_context(absurd) as ctx:
        result = await agent.run('delete a.txt')

    assert result.output == 'success: deleted a.txt'
    assert 'approvals__external_event.deferred_tool_calls.ask' in await checkpoints(absurd, ctx.task_id)


async def test_an_event_not_emitted_by_resolve_external_event_fails_the_wait(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records)
    task_id = await _suspend_on_the_wait(absurd, agent)
    event_key = records.tokens[0].rpartition(':')[2]

    # The `DeferredToolResults` JSON emitted directly, without the envelope `resolve_external_event` adds.
    await absurd.emit_event(f'{_EVENT_PREFIX}{event_key}', {'approvals': {'call-1': True}})
    async with wake_sleeping_task(absurd, task_id, datetime.now(UTC)):
        result = await agent.run('delete a.txt')

    assert result.output == (
        'denied: No decision on this tool call arrived: The event emitted to resolve the wait was not emitted by '
        '`resolve_external_event` or '
        '`fail_external_event`.'
    )
    assert records.deleted == []


@pytest.mark.parametrize('token', ['', 'queue', 'queue:not-a-key', ':' + 'a' * 32])
async def test_a_token_from_elsewhere_is_rejected(absurd: AsyncAbsurd, token: str) -> None:
    with pytest.raises(UserError, match='not handed out by a wait for an external event in an Absurd task'):
        await resolve_external_event(absurd, token, None)
    with pytest.raises(UserError, match='not handed out by a wait for an external event in an Absurd task'):
        await fail_external_event(absurd, token, 'no')
