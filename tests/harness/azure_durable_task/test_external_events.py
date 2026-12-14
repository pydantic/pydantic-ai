"""Waiting for a decision inside an Azure Durable Task orchestration, with `HandleDeferredToolCalls` and `AskUser`.

The run calls the handler with a token that names the orchestration instance, as the capability's own activity.
When the handler answers, the run continues. Otherwise the orchestration waits for the external event a test raises
with `resolve_external_event` or `fail_external_event`, and the replayed orchestration reads the handler's answer from
its history instead of asking again.

These use the in-memory worker, which replays real SDK histories without a scheduler.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    DeferredToolCallsWaitEndEvent,
    DeferredToolCallsWaitStartEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults

from ...conftest import try_import

with try_import() as imports_successful:
    from durabletask.client import AsyncTaskHubGrpcClient

    from pydantic_ai_harness import AskUser
    from pydantic_ai_harness.ask_user import TOOL_NAME, AskUserAnswer, AskUserRequest, AskUserResponse
    from pydantic_ai_harness.azure_durable_task import (
        AzureDurableTaskDurability,
        fail_external_event,
        resolve_external_event,
    )

    from .worker import InMemoryWorker, completed, registered_agent, schedule_agent

pytestmark = pytest.mark.skipif(not imports_successful(), reason='durabletask not installed')


def _worker_client(worker: InMemoryWorker) -> AsyncTaskHubGrpcClient:
    """A client that raises its events on the in-memory worker instead of over gRPC.

    Defined on call, as the SDK it subclasses may not be installed when the module is collected.
    """

    class WorkerClient(AsyncTaskHubGrpcClient):
        def __init__(self) -> None:
            pass

        async def raise_orchestration_event(
            self, instance_id: str, event_name: str, *, data: object | None = None
        ) -> None:
            worker.raise_event(instance_id, event_name, data=data)

    return WorkerClient()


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


def _delete_twice_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if len(returns) < 2:
        n = len(returns) + 1
        return ModelResponse(parts=[ToolCallPart('delete', {'path': f'{n}.txt'}, tool_call_id=f'call-{n}')])
    return ModelResponse(parts=[TextPart(', '.join(f'{part.outcome}: {part.content}' for part in returns))])


def _streamed(
    model: Callable[[list[ModelMessage], AgentInfo], ModelResponse],
) -> Callable[[list[ModelMessage], AgentInfo], AsyncIterator[str | DeltaToolCalls]]:
    """`model`'s responses streamed, as an `event_stream_handler` has the model stream them."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for index, part in enumerate(model(messages, info).parts):
            if isinstance(part, ToolCallPart):
                yield {index: DeltaToolCall(part.tool_name, part.args_as_json_str(), tool_call_id=part.tool_call_id)}
            else:
                assert isinstance(part, TextPart)
                yield part.content

    return stream


def _observer(
    observed: list[AgentStreamEvent],
) -> Callable[[RunContext[None], AsyncIterable[AgentStreamEvent]], Awaitable[None]]:
    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            observed.append(event)

    return handler


def _agent(
    records: _Records,
    *,
    id: str | None = 'approvals',
    timeout: timedelta | None = None,
    on_ask: Callable[[str], None] | None = None,
    answer: bool = False,
    model: Callable[[list[ModelMessage], AgentInfo], ModelResponse] = _delete_then_report,
    observed: list[AgentStreamEvent] | None = None,
) -> Agent[None, str]:
    def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults | None:
        records.asked_about.append([call.tool_call_id for call in requests.approvals])
        records.tokens.append(token)
        if on_ask is not None:
            on_ask(token)
        if answer:
            return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})
        return None

    def delete(path: str) -> str:
        records.deleted.append(path)
        return f'deleted {path}'

    agent = Agent(
        FunctionModel(model, stream_function=_streamed(model)),
        name='approvals',
        deps_type=type(None),
        capabilities=[
            AzureDurableTaskDurability(event_stream_handler=None if observed is None else _observer(observed)),
            HandleDeferredToolCalls[None](ask, timeout=timeout, id=id),
        ],
    )
    agent.tool_plain(name='delete', requires_approval=True)(delete)
    return agent


_APPROVED = {'approvals': {'call-1': True}}


def _start(worker: InMemoryWorker, agent: Agent[None, str]) -> str:
    instance_id = schedule_agent(worker, agent, 'delete a.txt', deps=None, instance_id='approvals-run')
    worker.run_until_idle()
    return instance_id


@pytest.mark.parametrize('replays', [0, 2])
def test_an_approval_resumes_the_orchestration_without_asking_again(
    durable_worker: InMemoryWorker, replays: int
) -> None:
    records = _Records()
    agent = _agent(records)
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        [token] = records.tokens
        assert token.startswith(f'{instance_id}:')
        assert records.deleted == []
        # Events for other names replay the orchestration while it waits, and none of them asks again.
        for _ in range(replays):
            durable_worker.raise_event(instance_id, 'unrelated')
            durable_worker.run_until_idle()
        assert durable_worker.state(instance_id).runtime_status.name == 'RUNNING'

        asyncio.run(
            resolve_external_event(
                _worker_client(durable_worker), token, DeferredToolResults(approvals={'call-1': True})
            )
        )
        assert completed(durable_worker, instance_id) == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]
    assert records.deleted == ['a.txt']
    assert durable_worker.activity_calls.count('approvals__capability__approvals.ask') == 1


@pytest.mark.parametrize('replays', [0, 2])
def test_a_stream_consumer_sees_the_wait_start_and_end(durable_worker: InMemoryWorker, replays: int) -> None:
    records = _Records()
    observed: list[AgentStreamEvent] = []
    agent = _agent(records, observed=observed)
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        assert sum(isinstance(event, DeferredToolCallsWaitStartEvent) for event in observed) == 1
        assert not any(isinstance(event, DeferredToolCallsWaitEndEvent) for event in observed)
        # A replay while the orchestration waits doesn't announce the wait again.
        for _ in range(replays):
            durable_worker.raise_event(instance_id, 'unrelated')
            durable_worker.run_until_idle()
        asyncio.run(resolve_external_event(_worker_client(durable_worker), records.tokens[0], _APPROVED))
        assert completed(durable_worker, instance_id) == 'success: deleted a.txt'
    assert sum(isinstance(event, DeferredToolCallsWaitStartEvent) for event in observed) == 1
    assert sum(isinstance(event, DeferredToolCallsWaitEndEvent) for event in observed) == 1


def test_a_wait_resolved_while_asking_is_not_announced(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    observed: list[AgentStreamEvent] = []
    client = _worker_client(durable_worker)
    agent = _agent(
        records,
        observed=observed,
        on_ask=lambda token: asyncio.run(resolve_external_event(client, token, _APPROVED)),
    )
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        assert completed(durable_worker, instance_id) == 'success: deleted a.txt'
    assert not any(isinstance(event, DeferredToolCallsWaitStartEvent) for event in observed)


def test_a_handler_that_answers_ends_the_wait_without_an_event(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    agent = _agent(records, answer=True)
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        assert completed(durable_worker, instance_id) == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]


def test_a_failure_denies_the_calls(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    agent = _agent(records)
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        asyncio.run(fail_external_event(_worker_client(durable_worker), records.tokens[0], 'nobody is around'))
        assert (
            completed(durable_worker, instance_id) == 'denied: No decision on this tool call arrived: nobody is around'
        )
    assert records.deleted == []


def test_an_event_raised_before_the_orchestration_waits_is_still_received(durable_worker: InMemoryWorker) -> None:
    """The handler resolves its own token before returning, so the event is buffered before the wait starts."""
    records = _Records()
    client = _worker_client(durable_worker)

    def resolve_from_ask(token: str) -> None:
        asyncio.run(resolve_external_event(client, token, {'approvals': {'call-1': True}}))

    agent = _agent(records, on_ask=resolve_from_ask)
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        assert completed(durable_worker, instance_id) == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]


def test_the_timeout_ends_the_wait_with_a_durable_timer(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    agent = _agent(records, timeout=timedelta(minutes=5))
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        assert len(durable_worker.timers) == 1
        durable_worker.fire_timers()
        output = completed(durable_worker, instance_id)
        assert isinstance(output, str)
        assert output.startswith('denied: No decision on this tool call arrived: No resolution arrived within 0:05:00')
    assert records.asked_about == [['call-1']]
    assert records.deleted == []


def test_a_resolution_after_the_timeout_changes_nothing(durable_worker: InMemoryWorker) -> None:
    """The timer fires first, so the wait has ended by the time the orchestration sees the approval behind it."""
    records = _Records()
    agent = _agent(records, timeout=timedelta(minutes=5))
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        durable_worker.fire_timers()
        asyncio.run(resolve_external_event(_worker_client(durable_worker), records.tokens[0], _APPROVED))
        output = completed(durable_worker, instance_id)
        assert isinstance(output, str)
        assert output.startswith('denied: No decision on this tool call arrived: No resolution arrived within 0:05:00')
    assert records.deleted == []


def test_each_wait_has_its_own_token(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    agent = _agent(records, model=_delete_twice_then_report)
    client = _worker_client(durable_worker)
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        asyncio.run(resolve_external_event(client, records.tokens[0], {'approvals': {'call-1': True}}))
        durable_worker.run_until_idle()
        first, second = records.tokens
        assert first != second
        # The first wait's token names an event the second wait doesn't take.
        asyncio.run(resolve_external_event(client, first, {'approvals': {'call-2': True}}))
        durable_worker.run_until_idle()
        assert durable_worker.state(instance_id).runtime_status.name == 'RUNNING'
        asyncio.run(resolve_external_event(client, second, {'approvals': {'call-2': True}}))
        assert completed(durable_worker, instance_id) == 'success: deleted 1.txt, success: deleted 2.txt'
    assert records.asked_about == [['call-1'], ['call-2']]


def test_an_answer_before_the_timeout_wins(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    agent = _agent(records, timeout=timedelta(minutes=5))
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        asyncio.run(resolve_external_event(_worker_client(durable_worker), records.tokens[0], _APPROVED))
        durable_worker.run_until_idle()
        # The timer is still pending in the service: firing it later changes nothing.
        durable_worker.fire_timers()
        assert completed(durable_worker, instance_id) == 'success: deleted a.txt'


def test_an_event_that_is_not_an_outcome_does_not_resolve_the_wait(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    agent = _agent(records)
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        event_key = records.tokens[0].rpartition(':')[2]
        durable_worker.raise_event(instance_id, f'pydantic_ai__external_event:{event_key}', data=_APPROVED)
        output = completed(durable_worker, instance_id)
        assert isinstance(output, str)
        assert 'not raised by `resolve_external_event` or `fail_external_event`' in output
    assert records.deleted == []


def test_a_handler_that_is_not_a_durable_operation_is_refused(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    agent = _agent(records, id=None)
    with registered_agent(durable_worker, agent):
        instance_id = schedule_agent(durable_worker, agent, 'delete a.txt', deps=None)
        durable_worker.run_until_idle()
        failure = durable_worker.state(instance_id).failure_details
    assert failure is not None
    assert 'needs `ask` to be a durable operation' in failure.message
    assert records.tokens == []


def test_ask_user_waits_for_the_answer(durable_worker: InMemoryWorker) -> None:
    """The answer goes through `resolve_external_event`'s envelope and back into the picked labels the model sees."""
    tokens: list[str] = []

    async def hand_on(ctx: RunContext[None], request: AskUserRequest, token: str) -> AskUserResponse | None:
        tokens.append(token)
        return None

    agent = Agent(
        FunctionModel(_ask_then_answer),
        name='questions',
        deps_type=type(None),
        capabilities=[AzureDurableTaskDurability(), AskUser[None](answerer=hand_on)],
    )
    with registered_agent(durable_worker, agent):
        instance_id = schedule_agent(durable_worker, agent, 'tidy up', deps=None)
        durable_worker.run_until_idle()
        [token] = tokens
        response = AskUserResponse(answers=(AskUserAnswer(header='Scope', selected=('All',)),))
        asyncio.run(resolve_external_event(_worker_client(durable_worker), token, response))
        output = completed(durable_worker, instance_id)
    assert isinstance(output, str)
    assert json.loads(output) == {'Scope': ['All']}
    assert tokens == [token], 'the replayed orchestration reads the answerer activity from its history'


_QUESTIONS = [{'header': 'Scope', 'question': 'Which files?', 'options': [{'label': 'All'}, {'label': 'Some'}]}]


def _ask_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart(TOOL_NAME, {'questions': _QUESTIONS}, tool_call_id='q-1')])
    returned = next(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
    return ModelResponse(parts=[TextPart(returned.model_response_str())])


@pytest.mark.parametrize('token', ['', 'no-key', 'run:not-a-key', ':' + 'a' * 32, 'run:' + 'A' * 32])
def test_a_token_from_elsewhere_is_rejected(token: str) -> None:
    client = _worker_client(InMemoryWorker())
    with pytest.raises(UserError, match='not handed out by a wait for an external event in an Azure Durable Task'):
        asyncio.run(resolve_external_event(client, token, None))
    with pytest.raises(UserError, match='not handed out by a wait for an external event in an Azure Durable Task'):
        asyncio.run(fail_external_event(client, token, 'no'))


def test_a_payload_that_is_not_json_is_rejected_without_raising_an_event(durable_worker: InMemoryWorker) -> None:
    records = _Records()
    agent = _agent(records)
    with registered_agent(durable_worker, agent):
        instance_id = _start(durable_worker, agent)
        with pytest.raises(UserError, match='must be JSON-serializable'):
            asyncio.run(resolve_external_event(_worker_client(durable_worker), records.tokens[0], object()))
        durable_worker.run_until_idle()
        assert durable_worker.state(instance_id).runtime_status.name == 'RUNNING'
        assert durable_worker.instances[instance_id].new_events == []
    assert records.deleted == []
