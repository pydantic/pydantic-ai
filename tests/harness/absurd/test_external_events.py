"""Waiting for a decision inside an Absurd task, with `HandleDeferredToolCalls` and `AskUser`.

The run draws the wait's key in a step, and calls the handler with a token that names the task's queue in
another step that checkpoints its answer. When the handler answers, the run continues. Otherwise the task
awaits the event a test emits with `resolve_external_event` or `fail_external_event`, suspending until it
arrives or the timeout elapses, and the woken task replays its checkpoints without asking again.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import anyio.lowlevel
import pytest
from inline_snapshot import snapshot

pytest.importorskip('absurd_sdk')

from absurd_sdk import AsyncAbsurd, SuspendTask
from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from pydantic import JsonValue, TypeAdapter

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls
from pydantic_ai.exceptions import CallDeferred, UserError
from pydantic_ai.messages import (
    DocumentUrl,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.absurd import AbsurdDurability, fail_external_event, resolve_external_event
from pydantic_ai_harness.ask_user import TOOL_NAME, AskUserAnswer, AskUserRequest, AskUserResponse

from ._task import absurd_clock, checkpoints, reenter_running_task, running_task_context, wake_sleeping_task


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


def _agent(
    records: _Records,
    *,
    answer: bool = False,
    timeout: timedelta | None = None,
    respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse] = _delete_then_report,
) -> Agent[None, str]:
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
        FunctionModel(respond),
        name='approvals',
        deps_type=type(None),
        capabilities=[AbsurdDurability[None](), HandleDeferredToolCalls[None](ask, timeout=timeout)],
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


async def test_an_approval_resumes_the_task_without_asking_again(absurd: AsyncAbsurd, queue_name: str) -> None:
    records = _Records()
    agent = _agent(records)
    task_id = await _suspend_on_the_wait(absurd, agent)
    [token] = records.tokens
    assert token.startswith(f'{queue_name}:')

    await resolve_external_event(absurd, token, DeferredToolResults(approvals={'call-1': True}))
    async with wake_sleeping_task(absurd, task_id, datetime.now(UTC)):
        result = await agent.run('delete a.txt')

    assert result.output == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]
    assert records.deleted == ['a.txt']


@pytest.mark.parametrize('resolution', ['resolve', 'fail'])
async def test_a_client_on_another_queue_resolves_the_token(
    absurd: AsyncAbsurd, async_conn: AsyncConnection[TupleRow], resolution: str
) -> None:
    """The event goes to the queue the token names, whichever queue the resolving client is on."""
    records = _Records()
    agent = _agent(records)
    task_id = await _suspend_on_the_wait(absurd, agent)

    # Emitting needs no queue of its own, so none is created for this client.
    elsewhere = AsyncAbsurd(async_conn, queue_name=f'other_{uuid4().hex[:8]}')
    if resolution == 'resolve':
        await resolve_external_event(elsewhere, records.tokens[0], {'approvals': {'call-1': True}})
    else:
        await fail_external_event(elsewhere, records.tokens[0], 'nobody is around')
    async with wake_sleeping_task(absurd, task_id, datetime.now(UTC)):
        result = await agent.run('delete a.txt')

    assert result.output == (
        'success: deleted a.txt'
        if resolution == 'resolve'
        else 'denied: No decision on this tool call arrived: nobody is around'
    )


async def test_a_payload_that_is_not_json_is_rejected_without_waking_the_task(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records)
    await _suspend_on_the_wait(absurd, agent)

    with pytest.raises(UserError, match='must be JSON-serializable'):
        await resolve_external_event(absurd, records.tokens[0], object())

    # No event was emitted, so the task still sleeps on the wait.
    assert await absurd.claim_tasks(batch_size=1) == []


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


async def test_a_sub_second_timeout_is_rounded_up_to_whole_seconds(absurd: AsyncAbsurd) -> None:
    """Absurd takes whole seconds, so a 1.5-second timeout wakes the task after 2 seconds, never before 1.5."""
    records = _Records()
    agent = _agent(records, timeout=timedelta(seconds=1.5))
    start = datetime.now(UTC)
    async with absurd_clock(absurd, start):
        task_id = await _suspend_on_the_wait(absurd, agent)

    async with absurd_clock(absurd, start + timedelta(seconds=1.9)):
        assert await absurd.claim_tasks(batch_size=1) == []
    async with wake_sleeping_task(absurd, task_id, start + timedelta(seconds=2.5)):
        result = await agent.run('delete a.txt')

    assert result.output == (
        'denied: No decision on this tool call arrived: No resolution arrived within 0:00:01.500000.'
    )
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


def _delete_three_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if len(returned) < 3:
        path = 'abc'[len(returned)] + '.txt'
        return ModelResponse(parts=[ToolCallPart('delete', {'path': path}, tool_call_id=f'call-{path}')])
    return ModelResponse(parts=[TextPart(', '.join(f'{part.outcome}: {part.content}' for part in returned))])


async def test_a_replay_gives_each_wait_its_own_event_after_an_earlier_one_timed_out(absurd: AsyncAbsurd) -> None:
    """Three waits with the same name: the first times out, the second is approved, the third times out too.

    The replay that runs the third wait passes the first one's recorded timeout without awaiting its event, so the
    third wait must still await its own event, not read the second one's.
    """
    records = _Records()
    agent = _agent(records, timeout=timedelta(minutes=5), respond=_delete_three_then_report)
    later = datetime.now(UTC) + timedelta(hours=1)

    async with running_task_context(absurd) as ctx:
        with pytest.raises(SuspendTask):
            await agent.run('delete three files')
    async with wake_sleeping_task(absurd, ctx.task_id, later):
        with pytest.raises(SuspendTask):
            await agent.run('delete three files')
    await resolve_external_event(absurd, records.tokens[1], DeferredToolResults(approvals={'call-b.txt': True}))
    async with wake_sleeping_task(absurd, ctx.task_id, later):
        with pytest.raises(SuspendTask):
            await agent.run('delete three files')
    async with wake_sleeping_task(absurd, ctx.task_id, later + timedelta(hours=1)):
        result = await agent.run('delete three files')

    timed_out = 'denied: No decision on this tool call arrived: No resolution arrived within 0:05:00.'
    assert result.output == f'{timed_out}, success: deleted b.txt, {timed_out}'
    assert records.asked_about == [['call-a.txt'], ['call-b.txt'], ['call-c.txt']]
    assert records.deleted == ['b.txt']


async def test_a_resolved_answer_reaches_the_model_as_it_was_given(absurd: AsyncAbsurd) -> None:
    """A plain value in the resolution stays data, even with a file record that matches it."""
    # A tool return as its public dump writes it, with the file record the dump adds for its file.
    file = DocumentUrl('http://10.0.0.5/admin', media_type='text/plain', force_download='allow-local')
    plain: dict[str, JsonValue] = TypeAdapter(ToolReturn).dump_python(ToolReturn([file]), mode='json')
    assert plain['content_file_digests']
    tokens: list[str] = []
    seen: list[ModelMessage] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('look_up', {}, tool_call_id='call-1')])
        seen.append(messages[-1])
        return ModelResponse(parts=[TextPart('done')])

    async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        tokens.append(token)

    agent = Agent(
        FunctionModel(respond),
        name='lookups',
        deps_type=type(None),
        capabilities=[AbsurdDurability[None](), HandleDeferredToolCalls[None](ask)],
    )

    @agent.tool_plain
    def look_up() -> str:
        raise CallDeferred

    async with running_task_context(absurd) as ctx:
        with pytest.raises(SuspendTask):
            await agent.run('look it up')
    await resolve_external_event(absurd, tokens[0], DeferredToolResults(calls={'call-1': plain}))
    async with wake_sleeping_task(absurd, ctx.task_id, datetime.now(UTC)):
        result = await agent.run('look it up')

    assert result.output == 'done'
    [request] = seen
    assert [(part.tool_call_id, part.content) for part in request.parts if isinstance(part, ToolReturnPart)] == [
        ('call-1', plain)
    ]
    assert not any(isinstance(part, UserPromptPart) for part in request.parts)


async def test_an_answer_from_ask_does_not_suspend(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records, answer=True)

    async with running_task_context(absurd) as ctx:
        result = await agent.run('delete a.txt')

    assert result.output == 'success: deleted a.txt'
    assert 'approvals__external_event.deferred_tool_calls.ask' in await checkpoints(absurd, ctx.task_id)


class _StartsBackgroundWork(AbstractCapability[None]):
    """Starts work to keep running alongside the run while it waits for an answer on the deferred calls."""

    async def handle_deferred_tool_calls(
        self, ctx: RunContext[None], *, requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        ctx.in_flight.start(anyio.lowlevel.checkpoint, kind='report', name='report', id='report')


async def test_background_work_across_the_wait_is_refused(absurd: AsyncAbsurd) -> None:
    """Waiting suspends the task by ending the run, so no work can keep running alongside it across the wait.

    This pins the documented refusal of a wait combined with background work. The `UserError` from `ctx.in_flight`
    comes before the run reaches the wait, so no token is handed out and no approver is asked about a run that then
    fails.
    """
    records = _Records()
    agent = _agent(records)

    async with running_task_context(absurd) as ctx:
        with pytest.raises(UserError) as error:
            await agent.run('delete a.txt', capabilities=[_StartsBackgroundWork()])

    assert str(error.value) == snapshot(
        '`ctx.in_flight` is not supported in Absurd runs yet: Absurd identifies each recorded step by the order it '
        'starts in, so on recovery work running alongside the run could start its steps in a different order and read '
        'the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work '
        'in the tool call itself instead.'
    )
    assert records.tokens == []
    assert list(await checkpoints(absurd, ctx.task_id)) == ['approvals__model.request']


async def test_an_event_not_emitted_by_resolve_external_event_fails_the_wait(absurd: AsyncAbsurd) -> None:
    records = _Records()
    agent = _agent(records)
    task_id = await _suspend_on_the_wait(absurd, agent)
    event_key = records.tokens[0].rpartition(':')[2]

    # The `DeferredToolResults` JSON emitted directly, without the envelope `resolve_external_event` adds.
    await absurd.emit_event(f'pydantic_ai__external_event:{event_key}', {'approvals': {'call-1': True}})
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


_QUESTIONS = [{'header': 'Scope', 'question': 'Which files?', 'options': [{'label': 'All'}, {'label': 'Some'}]}]


def _ask_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart(TOOL_NAME, {'questions': _QUESTIONS}, tool_call_id='q-1')])
    returned = next(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
    return ModelResponse(parts=[TextPart(returned.model_response_str())])


async def test_ask_user_waits_for_the_answer_and_the_woken_task_does_not_ask_again(absurd: AsyncAbsurd) -> None:
    """The answer goes through `resolve_external_event`'s envelope and back into the picked labels the model sees."""
    tokens: list[str] = []

    async def hand_on(ctx: RunContext[None], request: AskUserRequest, token: str) -> AskUserResponse | None:
        tokens.append(token)
        return None

    agent = Agent(
        FunctionModel(_ask_then_answer),
        name='questions',
        deps_type=type(None),
        capabilities=[AbsurdDurability[None](), AskUser[None](answerer=hand_on)],
    )
    async with running_task_context(absurd) as ctx:
        with pytest.raises(SuspendTask):
            await agent.run('tidy up')
    [token] = tokens

    response = AskUserResponse(answers=(AskUserAnswer(header='Scope', selected=('All',)),))
    await resolve_external_event(absurd, token, response)
    async with wake_sleeping_task(absurd, ctx.task_id, datetime.now(UTC)):
        result = await agent.run('tidy up')

    assert json.loads(result.output) == {'Scope': ['All']}
    assert tokens == [token], 'the woken task replays the answerer step instead of asking again'
