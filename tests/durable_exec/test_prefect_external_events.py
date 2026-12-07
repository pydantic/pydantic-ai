"""Waiting for a decision inside a Prefect flow, with `HandleDeferredToolCalls`.

The run draws the wait's key in a task, and calls the handler with a token that names the flow run in another task
that caches its answer. When the handler answers, the run continues. Otherwise the flow looks for the flow run
input a test creates with `resolve_external_event` or `fail_external_event`, until the timeout elapses, and a
retried flow replays the cached tasks without asking again.

Not VCR tests: what's under test is which Prefect tasks run, what they cache and what a retried flow replays,
which no recorded provider exchange shows, so they run a `FunctionModel` against the Prefect test server.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults

from ..conftest import try_import

with try_import() as imports_successful:
    from prefect import flow
    from prefect.exceptions import PrefectHTTPStatusError
    from prefect.input.actions import acreate_flow_run_input

    from pydantic_ai.durable_exec.prefect import (
        PrefectDurability,
        _external_events as external_events,  # pyright: ignore[reportPrivateUsage]
        fail_external_event,
        resolve_external_event,
    )

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
    pytest.mark.usefixtures('prefect_test_server'),
    pytest.mark.xdist_group(name='prefect'),
]


@pytest.fixture(autouse=True)
def blockbuster_excluded_modules() -> tuple[str, ...]:
    """Prefect inspects flow source synchronously while constructing its tasks."""
    return ('pydantic_ai.durable_exec.prefect',)


@dataclass
class _Records:
    """What the agent's functions did in one test."""

    respond: Callable[[str], Awaitable[object]] | None = None
    """Called with each token `ask` receives, as the approver would be, and its answer in place when it returns one."""
    tokens: list[str] = field(default_factory=list[str])
    asked_about: list[list[str]] = field(default_factory=list[list[str]])
    deleted: list[str] = field(default_factory=list[str])
    model_calls: int = 0


def _delete_then_report(records: _Records) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        records.model_calls += 1
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('delete', {'path': 'a.txt'}, tool_call_id='call-1')])
        returned = next(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
        return ModelResponse(parts=[TextPart(f'{returned.outcome}: {returned.content}')])

    return model_fn


def _agent(
    records: _Records,
    *,
    answer: bool = False,
    timeout: timedelta | None = None,
    model_fn: Callable[[list[ModelMessage], AgentInfo], ModelResponse] | None = None,
) -> Agent[None, str]:
    async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults | None:
        records.asked_about.append([call.tool_call_id for call in requests.approvals])
        records.tokens.append(token)
        if answer:
            return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})
        if records.respond is not None:
            await records.respond(token)
        return None

    def delete(path: str) -> str:
        records.deleted.append(path)
        return f'deleted {path}'

    agent = Agent(
        FunctionModel(model_fn or _delete_then_report(records)),
        name=f'approvals_{uuid.uuid4().hex[:8]}',
        deps_type=type(None),
        capabilities=[PrefectDurability[None](), HandleDeferredToolCalls[None](ask, timeout=timeout)],
    )
    agent.tool_plain(name='delete', requires_approval=True)(delete)
    return agent


async def _approve(token: str) -> None:
    await resolve_external_event(token, {'approvals': {'call-1': True}})


async def _run(agent: Agent[None, str]) -> str:
    @flow(name=f'approval_flow_{uuid.uuid4().hex[:8]}')
    async def approval_flow() -> str:
        return (await agent.run('delete a.txt')).output

    return await approval_flow()


async def test_an_approval_continues_the_run() -> None:
    records = _Records(respond=_approve)

    assert await _run(_agent(records)) == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]
    assert records.deleted == ['a.txt']
    [token] = records.tokens
    flow_run_id, _, event_key = token.rpartition(':')
    assert uuid.UUID(flow_run_id)
    assert len(event_key) == 32


async def test_a_failure_denies_the_call() -> None:
    async def fail(token: str) -> None:
        await fail_external_event(token, 'nobody is around')

    records = _Records(respond=fail)

    assert await _run(_agent(records)) == 'denied: No decision on this tool call arrived: nobody is around'
    assert records.deleted == []


async def test_the_first_resolution_wins() -> None:
    async def approve_then_fail(token: str) -> None:
        await _approve(token)
        await fail_external_event(token, 'too late')
        await _approve(token)

    records = _Records(respond=approve_then_fail)

    assert await _run(_agent(records)) == 'success: deleted a.txt'


async def test_a_timeout_denies_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    start = datetime(2026, 12, 1, tzinfo=UTC)
    readings: list[datetime] = []

    def clock() -> datetime:
        # The first reading draws the deadline; every later one is an hour on, past it.
        readings.append(start if not readings else start + timedelta(hours=1))
        return readings[-1]

    monkeypatch.setattr(external_events, 'now_utc', clock)
    records = _Records()

    assert await _run(_agent(records, timeout=timedelta(minutes=5))) == (
        'denied: No decision on this tool call arrived: No resolution arrived within 0:05:00.'
    )
    assert records.asked_about == [['call-1']]
    assert records.deleted == []


async def test_an_answer_created_after_the_deadline_is_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A poll that first runs after the deadline, as in a flow retried after its process died mid-wait, finds an
    answer stored after the deadline: it came too late, so the wait times out instead of taking it."""
    an_hour_ago = datetime.now(UTC) - timedelta(hours=1)
    monkeypatch.setattr(external_events, 'now_utc', lambda: an_hour_ago)
    # The answer is stored now, by the server's clock, 55 minutes after the deadline the wait drew.
    records = _Records(respond=_approve)

    assert await _run(_agent(records, timeout=timedelta(minutes=5))) == (
        'denied: No decision on this tool call arrived: No resolution arrived within 0:05:00.'
    )
    assert records.deleted == []


@pytest.mark.parametrize('timeout', [None, timedelta(minutes=5)])
async def test_the_flow_polls_until_the_answer_arrives(
    monkeypatch: pytest.MonkeyPatch, timeout: timedelta | None
) -> None:
    records = _Records()
    slept: list[float] = []

    async def approve_instead_of_sleeping(seconds: float) -> None:
        slept.append(seconds)
        await _approve(records.tokens[0])

    monkeypatch.setattr(external_events, 'sleep', approve_instead_of_sleeping)

    assert await _run(_agent(records, timeout=timeout)) == 'success: deleted a.txt'
    assert slept == [2.0]


async def test_an_answer_from_ask_does_not_wait() -> None:
    records = _Records()

    assert await _run(_agent(records, answer=True)) == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]


async def test_a_value_not_stored_by_resolve_external_event_fails_the_wait() -> None:
    async def store_the_results_directly(token: str) -> None:
        flow_run_id, _, event_key = token.rpartition(':')
        # The `DeferredToolResults` JSON stored without the envelope `resolve_external_event` adds.
        await acreate_flow_run_input(
            key=f'pydantic-ai-external-event-{event_key}',
            value={'approvals': {'call-1': True}},
            flow_run_id=uuid.UUID(flow_run_id),
        )

    records = _Records(respond=store_the_results_directly)

    assert await _run(_agent(records)) == (
        'denied: No decision on this tool call arrived: The flow run input stored to resolve the wait was not stored '
        'by `resolve_external_event` or `fail_external_event`.'
    )
    assert records.deleted == []


async def test_an_input_whose_key_only_starts_with_the_wait_key_is_ignored() -> None:
    async def store_a_lookalike_then_approve(token: str) -> None:
        flow_run_id, _, event_key = token.rpartition(':')
        # Stored first, so Prefect's oldest-first prefix filter returns it ahead of the wait's own input.
        await acreate_flow_run_input(
            key=f'pydantic-ai-external-event-{event_key}-audit',
            value={'error': 'not the decision'},
            flow_run_id=uuid.UUID(flow_run_id),
        )
        await _approve(token)

    records = _Records(respond=store_a_lookalike_then_approve)

    assert await _run(_agent(records)) == 'success: deleted a.txt'
    assert records.deleted == ['a.txt']


async def test_a_retried_flow_replays_the_wait_without_asking_again() -> None:
    records = _Records(respond=_approve)
    agent = _agent(records)
    outputs: list[str] = []

    @flow(retries=1, name=f'approval_retry_flow_{uuid.uuid4().hex[:8]}')
    async def approval_flow() -> str:
        outputs.append((await agent.run('delete a.txt')).output)
        if len(outputs) == 1:
            raise RuntimeError('the process died after the answer arrived')
        return outputs[-1]

    assert await approval_flow() == 'success: deleted a.txt'
    assert outputs == ['success: deleted a.txt'] * 2
    # The key, the handler's answer, the stored input and the tool call are replayed, not made again.
    assert len(records.tokens) == 1
    assert records.deleted == ['a.txt']
    assert records.model_calls == 2


def _delete_twice_then_report(records: _Records) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    """Ask to delete `a.txt`, then, once that call returns, `b.txt`: two waits under the same name."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        records.model_calls += 1
        returned = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if len(returned) < 2:
            path = ['a.txt', 'b.txt'][len(returned)]
            return ModelResponse(
                parts=[ToolCallPart('delete', {'path': path}, tool_call_id=f'call-{len(returned) + 1}')]
            )
        return ModelResponse(parts=[TextPart(', '.join(f'{part.outcome}: {part.content}' for part in returned))])

    return model_fn


async def test_two_waits_under_one_name_each_replay_their_own_answer() -> None:
    """The second wait under a name gets the next ordinal, so it draws its own key and a retry replays each answer."""
    records = _Records()

    async def approve_the_call_asked_about(token: str) -> None:
        [call_id] = records.asked_about[-1]
        await resolve_external_event(token, {'approvals': {call_id: True}})

    records.respond = approve_the_call_asked_about
    agent = _agent(records, model_fn=_delete_twice_then_report(records))
    outputs: list[str] = []

    @flow(retries=1, name=f'two_waits_flow_{uuid.uuid4().hex[:8]}')
    async def approval_flow() -> str:
        outputs.append((await agent.run('delete a.txt and b.txt')).output)
        if len(outputs) == 1:
            raise RuntimeError('the process died after both answers arrived')
        return outputs[-1]

    both_deleted = 'success: deleted a.txt, success: deleted b.txt'
    assert await approval_flow() == both_deleted
    assert outputs == [both_deleted] * 2
    assert records.asked_about == [['call-1'], ['call-2']]
    first, second = records.tokens
    assert first != second
    # The retry replays both waits' keys and answers, and both tool calls, instead of asking or deleting again.
    assert records.deleted == ['a.txt', 'b.txt']
    assert records.model_calls == 3


async def test_a_retried_flow_keeps_the_denial_after_a_late_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    start = datetime(2026, 12, 1, tzinfo=UTC)
    readings: list[datetime] = []

    def clock() -> datetime:
        # The first reading draws the deadline; every later one is an hour on, past it.
        readings.append(start if not readings else start + timedelta(hours=1))
        return readings[-1]

    monkeypatch.setattr(external_events, 'now_utc', clock)
    records = _Records()
    agent = _agent(records, timeout=timedelta(minutes=5))
    outputs: list[str] = []

    @flow(retries=1, name=f'approval_late_flow_{uuid.uuid4().hex[:8]}')
    async def approval_flow() -> str:
        outputs.append((await agent.run('delete a.txt')).output)
        if len(outputs) == 1:
            # The answer arrives after the wait timed out and the first attempt denied the call.
            await _approve(records.tokens[0])
            raise RuntimeError('the process died after the late answer arrived')
        return outputs[-1]

    denied = 'denied: No decision on this tool call arrived: No resolution arrived within 0:05:00.'
    assert await approval_flow() == denied
    assert outputs == [denied] * 2
    assert records.deleted == []
    assert len(records.tokens) == 1, 'the retry reuses the cached ask instead of asking again'


async def test_a_retried_flow_keeps_the_approval_that_arrived_in_time() -> None:
    records = _Records(respond=_approve)
    agent = _agent(records, timeout=timedelta(minutes=5))
    outputs: list[str] = []

    @flow(retries=1, name=f'approval_in_time_flow_{uuid.uuid4().hex[:8]}')
    async def approval_flow() -> str:
        outputs.append((await agent.run('delete a.txt')).output)
        if len(outputs) == 1:
            # A later failure must not turn the recorded approval into a denial either.
            await fail_external_event(records.tokens[0], 'changed my mind')
            raise RuntimeError('the process died')
        return outputs[-1]

    assert await approval_flow() == 'success: deleted a.txt'
    assert outputs == ['success: deleted a.txt'] * 2
    assert records.deleted == ['a.txt']


@pytest.mark.parametrize(
    'token', ['', 'nothing', 'not-a-uuid:' + 'a' * 32, '00000000-0000-0000-0000-000000000000:not-a-key']
)
async def test_a_token_from_elsewhere_is_rejected(token: str) -> None:
    with pytest.raises(UserError, match='not handed out by a wait for an external event in a Prefect flow'):
        await resolve_external_event(token, None)
    with pytest.raises(UserError, match='not handed out by a wait for an external event in a Prefect flow'):
        await fail_external_event(token, 'no')


async def test_an_error_other_than_a_duplicate_key_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    async def server_error(**kwargs: object) -> None:
        request = httpx.Request('POST', 'http://prefect.test/flow_runs/input')
        raise PrefectHTTPStatusError('boom', request=request, response=httpx.Response(500, request=request))

    monkeypatch.setattr(external_events, 'acreate_flow_run_input', server_error)

    with pytest.raises(PrefectHTTPStatusError, match='boom'):
        await resolve_external_event(f'{uuid.uuid4()}:{uuid.uuid4().hex}', None)
