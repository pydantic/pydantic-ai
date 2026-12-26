"""Waiting for a decision inside a Hatchet durable task, with `HandleDeferredToolCalls` and `AskUser`.

The durable task calls the handler with a token that names it in a child task, which its event log records. When the
handler answers, the run continues. Otherwise the durable task waits for the event a test pushes with
`resolve_external_event` or `fail_external_event`, or for the timeout.

Not VCR tests: the behavior under test is what a durable task records for a wait and what its replay does, which only
a Hatchet engine can show.
"""

from __future__ import annotations

import json
import queue
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, NoReturn

import anyio
import pytest
from pydantic import JsonValue
from pydantic_core import to_jsonable_python

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    DeferredToolCallsWaitEndEvent,
    DeferredToolCallsWaitStartEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDenied

from .._timeouts import READINESS_WAIT_TIMEOUT
from ..conftest import try_import

with try_import() as imports_successful:
    from hatchet_sdk import DurableContext, Hatchet, Standalone
    from hatchet_sdk.runnables.eviction import DEFAULT_DURABLE_TASK_EVICTION_POLICY, EvictionPolicy

    from pydantic_ai._run_durability import RunDurability
    from pydantic_ai.durable_exec.hatchet import HatchetDurability, fail_external_event, resolve_external_event
    from pydantic_ai.durable_exec.hatchet._external_events import (
        _EVENT_KEY,  # pyright: ignore[reportPrivateUsage]
        HatchetExternalEventWaiter,
    )
    from pydantic_ai_harness import AskUser
    from pydantic_ai_harness.ask_user import TOOL_NAME, AskUserAnswer, AskUserRequest, AskUserResponse

    from .hatchet_worker import (
        Prompt,
        durable_event_log,
        embedded_hatchet_worker,
        finished_in_olap,
        one_run_per_prompt,
        reset_durable_task,
        start,
    )

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='hatchet-sdk or psycopg not installed'),
    pytest.mark.xdist_group(name='hatchet'),
]


@dataclass
class Records:
    """What the agents' functions did in the current test, in the worker thread that ran them."""

    tokens: queue.Queue[str] = field(default_factory=queue.Queue[str])
    """Each token `ask` hands on, for the test to read as the approver would."""
    asked_about: list[list[str]] = field(default_factory=list[list[str]])
    deleted: list[str] = field(default_factory=list[str])
    model_calls: int = 0
    invocations: list[int] = field(default_factory=list[int])
    """Each time a durable task's code started: Hatchet counts a run again after an eviction."""
    outputs: queue.Queue[dict[str, str]] = field(default_factory=queue.Queue[dict[str, str]])
    """What each run of a durable task's code returned, so a test can wait for a replay to finish."""


_records: list[Records] = []


def _current() -> Records:
    return _records[-1]


def _delete_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _current().model_calls += 1
    if len(messages) == 1:
        # The keys are not in the order Hatchet stores them in: shorter keys first, then alphabetical.
        args = {'path': 'a.txt', 'bb': 2, 'a': 1}
        return ModelResponse(parts=[ToolCallPart('delete', args, tool_call_id='call-1')])
    returned = next(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
    return ModelResponse(parts=[TextPart(f'{returned.outcome}: {returned.content}')])


async def _stream_delete_then_report(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    for part in _delete_then_report(messages, info).parts:
        if isinstance(part, ToolCallPart):
            yield {
                0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id)
            }
        else:
            assert isinstance(part, TextPart)
            yield part.content


def _delete_twice_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returned = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if len(returned) < 2:
        path = ['a.txt', 'b.txt'][len(returned)]
        return ModelResponse(parts=[ToolCallPart('delete', {'path': path}, tool_call_id=f'call-{len(returned) + 1}')])
    return ModelResponse(parts=[TextPart(' / '.join(f'{part.outcome}: {part.content}' for part in returned))])


_QUESTIONS = [{'header': 'Scope', 'question': 'Which files?', 'options': [{'label': 'All'}, {'label': 'Some'}]}]


def _ask_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _current().model_calls += 1
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart(TOOL_NAME, {'questions': _QUESTIONS}, tool_call_id='q-1')])
    returned = next(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
    return ModelResponse(parts=[TextPart(returned.model_response_str())])


def _delete(path: str, a: int = 0, bb: int = 0) -> str:
    _current().deleted.append(path)
    return f'deleted {path}'


def _approve(requests: DeferredToolRequests) -> DeferredToolResults:
    return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})


async def _hand_on(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
    records = _current()
    records.asked_about.append([call.tool_call_id for call in requests.approvals])
    records.tokens.put(token)


async def _hand_on_question(ctx: RunContext[None], request: AskUserRequest, token: str) -> AskUserResponse | None:
    records = _current()
    records.asked_about.append([question.header for question in request.questions])
    records.tokens.put(token)
    return None


@dataclass
class App:
    hatchet: Hatchet
    tasks: dict[str, Standalone[Prompt, dict[str, str]]]
    durabilities: dict[str, HatchetDurability[None]]
    properties: Standalone[Prompt, dict[str, bool]]


def _build(hatchet: Hatchet) -> tuple[App, list[Any]]:
    tasks: dict[str, Standalone[Prompt, dict[str, str]]] = {}
    durabilities: dict[str, HatchetDurability[None]] = {}
    workflows: list[Any] = []

    def add(
        name: str,
        handler: HandleDeferredToolCalls[None] | AskUser[None],
        *,
        model: FunctionModel | None = None,
        eviction_ttl: timedelta | None = None,
        event_stream: bool = False,
    ) -> None:
        agent_durability = durabilities[name] = HatchetDurability[None](hatchet, event_stream=event_stream)
        agent = Agent(
            model or FunctionModel(_delete_then_report),
            name=f'hatchet_{name}',
            deps_type=type(None),
            capabilities=[agent_durability, handler],
        )
        agent.tool_plain(name='delete', requires_approval=True)(_delete)

        @hatchet.durable_task(
            name=f'pydantic_ai_test_external_{name}',
            input_validator=Prompt,
            idempotency=one_run_per_prompt(),
            eviction_policy=DEFAULT_DURABLE_TASK_EVICTION_POLICY
            if eviction_ttl is None
            else EvictionPolicy(ttl=eviction_ttl),
        )
        async def run(input: Prompt, ctx: DurableContext) -> dict[str, str]:
            records = _current()
            records.invocations.append(ctx.invocation_count)
            output = {'output': (await agent.run(input.prompt)).output}
            records.outputs.put(output)
            return output

        tasks[name] = run
        workflows.extend([run, *agent_durability.workflows])

    async def push(token: str, event: dict[str, JsonValue]) -> None:
        # Synchronously, from a thread: the client's async channel belongs to the tests' event loop, not the worker's.
        await anyio.to_thread.run_sync(lambda: hatchet.events.push(_EVENT_KEY, event, scope=token))

    async def push_before_waiting(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        _current().asked_about.append([call.tool_call_id for call in requests.approvals])
        await push(token, {'payload': to_jsonable_python(_approve(requests))})

    async def push_something_else(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        await push(token, {'approvals': {'call-1': True}})

    def answer_at_once(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
        _current().asked_about.append([call.tool_call_id for call in requests.approvals])
        return _approve(requests)

    add('approvals', HandleDeferredToolCalls[None](_hand_on, id='approval', name='approve_delete'))
    add(
        'evicted',
        HandleDeferredToolCalls[None](_hand_on, id='approval', name='approve_delete'),
        eviction_ttl=timedelta(seconds=1),
    )
    add('timeout', HandleDeferredToolCalls[None](_hand_on, id='approval', timeout=timedelta(seconds=1)))
    add('timed', HandleDeferredToolCalls[None](_hand_on, id='approval', timeout=timedelta(minutes=10)))
    add('twice', HandleDeferredToolCalls[None](_hand_on, id='approval'), model=FunctionModel(_delete_twice_then_report))
    add('ask_user', AskUser[None](answerer=_hand_on_question), model=FunctionModel(_ask_then_answer))
    add('early', HandleDeferredToolCalls[None](push_before_waiting, id='approval'))
    add('other_event', HandleDeferredToolCalls[None](push_something_else, id='approval'))
    add('policy', HandleDeferredToolCalls[None](answer_at_once, id='approval'))
    add(
        'streamed',
        HandleDeferredToolCalls[None](_hand_on, id='approval'),
        model=FunctionModel(_delete_then_report, stream_function=_stream_delete_then_report),
        event_stream=True,
    )

    durability = HatchetDurability[None](hatchet)

    @hatchet.durable_task(name='pydantic_ai_test_external_properties', input_validator=Prompt)
    async def properties(input: Prompt, ctx: DurableContext) -> dict[str, bool]:
        run_durability = RunDurability(durability)
        return {
            'waits': run_durability.waits_for_external_events,
            'keeps': run_durability.keeps_tasks_across_waits,
        }

    workflows.append(properties)
    return App(hatchet, tasks, durabilities, properties), workflows


@pytest.fixture(scope='module')
def app(tmp_path_factory: pytest.TempPathFactory) -> Iterator[App]:
    """An embedded Hatchet engine and a worker serving every durable task in this module."""
    with embedded_hatchet_worker(tmp_path_factory, _build) as app:
        yield app


@pytest.fixture(autouse=True, scope='module')
async def shared_event_loop(anyio_backend: str) -> AsyncIterator[None]:
    """Run every test in this module on one event loop, which the Hatchet client's result listener needs."""
    yield


@pytest.fixture(autouse=True)
def records() -> Iterator[Records]:
    _records.append(Records())
    yield _current()


async def _next_token(records: Records) -> str:
    # A thread blocked on `Queue.get` can't be cancelled, so the queue itself times out.
    return await anyio.to_thread.run_sync(lambda: records.tokens.get(timeout=READINESS_WAIT_TIMEOUT))


async def _task_run_id(app: App, workflow_run_id: str) -> str:
    details = await app.hatchet.runs.aio_get_details(workflow_run_id)
    (task_run,) = details.task_runs.values()
    return task_run.external_id


async def _replay(app: App, records: Records, workflow_run_id: str) -> dict[str, str]:
    """Reset the finished durable task to after its last recorded event, so it runs again and replays every one.

    Returns what the replay returned. It waits for the replay itself to finish: the run's result reference can still
    hold the first run's result, so a test waiting on it could end before the replay started, and the replay would then
    record into the next test.
    """
    await finished_in_olap(app.hatchet, workflow_run_id)
    # The first run put its output before it returned, so it is already here.
    records.outputs.get_nowait()
    assert records.outputs.empty()
    task_run_id = await _task_run_id(app, workflow_run_id)
    log = await durable_event_log(app.hatchet, task_run_id)
    after_last = max(entry.node_id for entry in log) + 1
    await reset_durable_task(app.hatchet, task_run_id, node_id=after_last, branch_id=1)
    # A thread blocked on `Queue.get` can't be cancelled, so the queue itself times out.
    return await anyio.to_thread.run_sync(lambda: records.outputs.get(timeout=READINESS_WAIT_TIMEOUT))


async def test_wait_properties_inside_a_durable_task(app: App) -> None:
    """Hatchet records a wait, and evicts a durable task that waits, so tasks the run has running don't survive it."""
    ref = await start(app.properties)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'waits': True, 'keeps': False}


async def test_the_run_waits_for_the_decision(app: App, records: Records) -> None:
    ref = await start(app.tasks['approvals'])
    token = await _next_token(records)
    task_run_id = await _task_run_id(app, ref.workflow_run_id)
    assert re.fullmatch(rf'{task_run_id}:[0-9a-f]{{32}}', token), 'the token names the run and a random key'
    assert records.deleted == []
    await resolve_external_event(app.hatchet, token, DeferredToolResults(approvals={'call-1': True}))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'success: deleted a.txt'}
    assert records.asked_about == [['call-1']]


async def test_a_replayed_durable_task_does_not_ask_again(app: App, records: Records) -> None:
    """Reset to after the wait, the durable task replays its recorded model request, answer and wait."""
    ref = await start(app.tasks['approvals'])
    token = await _next_token(records)
    await resolve_external_event(app.hatchet, token, DeferredToolResults(approvals={'call-1': True}))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'success: deleted a.txt'}
    model_calls = records.model_calls

    replayed = await _replay(app, records, ref.workflow_run_id)
    assert replayed == {'output': 'success: deleted a.txt'}
    assert records.asked_about == [['call-1']], 'the replay does not ask again'
    assert records.model_calls == model_calls, 'the replay takes the recorded model responses'
    assert records.tokens.empty()


async def test_an_evicted_durable_task_resumes_when_the_decision_arrives(app: App, records: Records) -> None:
    """Hatchet evicts a task that waits past its policy's `ttl`, and runs it again from its event log on the event.

    The `ttl` covers every wait, including the durable task's wait for a child task's result. A child task that takes
    over a second to be scheduled, as on a loaded runner, evicts the task once more, and the child's result runs it again
    (#18827). The run doesn't depend on how often that happens, so the test doesn't either. What it pins is that the
    event ran the task again, and that every run took the recorded steps rather than asking or calling the model again.
    """
    ref = await start(app.tasks['evicted'])
    token = await _next_token(records)
    # real-wait: the engine evicts the durable task once it has waited for the policy's 1 second `ttl`
    await anyio.sleep(3)
    started_before_the_event = len(records.invocations)
    await resolve_external_event(app.hatchet, token, DeferredToolResults(approvals={'call-1': True}))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'success: deleted a.txt'}
    runs = len(records.invocations)
    assert records.invocations == list(range(1, runs + 1)), 'each run of the durable task is one more invocation'
    assert runs > started_before_the_event, 'Hatchet evicted the durable task and the event ran it again'
    assert records.asked_about == [['call-1']], 'the resumed durable task does not ask again'
    assert records.model_calls == 2, 'the first model response came from the event log'


async def test_a_stream_consumer_sees_the_wait_start_and_end(app: App, records: Records) -> None:
    ref = await start(app.tasks['streamed'])
    token = await _next_token(records)
    await resolve_external_event(app.hatchet, token, DeferredToolResults(approvals={'call-1': True}))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'success: deleted a.txt'}
        events = [event async for event in app.durabilities['streamed'].stream_agent_events(ref.workflow_run_id)]
    assert sum(isinstance(event, DeferredToolCallsWaitStartEvent) for event in events) == 1
    assert sum(isinstance(event, DeferredToolCallsWaitEndEvent) for event in events) == 1


async def test_a_denial_reaches_the_model_without_running_the_tool(app: App, records: Records) -> None:
    ref = await start(app.tasks['approvals'])
    token = await _next_token(records)
    await resolve_external_event(
        app.hatchet, token, DeferredToolResults(approvals={'call-1': ToolDenied('Not today.')})
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'denied: Not today.'}
    assert records.deleted == []


async def test_a_failed_wait_denies_the_call(app: App, records: Records) -> None:
    ref = await start(app.tasks['approvals'])
    token = await _next_token(records)
    await fail_external_event(app.hatchet, token, 'The approver is away.')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {
            'output': 'denied: No decision on this tool call arrived: The approver is away.'
        }
    assert records.deleted == []


async def test_a_wait_that_times_out_denies_the_call(app: App, records: Records) -> None:
    ref = await start(app.tasks['timeout'])
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        output = await ref.aio_result()
    assert output == {
        'output': f'denied: No decision on this tool call arrived: No resolution arrived within {timedelta(seconds=1)}.'
    }
    assert records.deleted == []


async def test_a_decision_within_the_timeout_ends_the_wait(app: App, records: Records) -> None:
    ref = await start(app.tasks['timed'])
    token = await _next_token(records)
    await resolve_external_event(app.hatchet, token, DeferredToolResults(approvals={'call-1': True}))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'success: deleted a.txt'}


async def test_each_wait_has_its_own_token(app: App, records: Records) -> None:
    """An earlier wait's token doesn't resolve a later one."""
    ref = await start(app.tasks['twice'])
    first = await _next_token(records)
    await resolve_external_event(app.hatchet, first, DeferredToolResults(approvals={'call-1': True}))
    second = await _next_token(records)
    assert second != first
    await resolve_external_event(app.hatchet, first, DeferredToolResults(approvals={'call-2': True}))
    await resolve_external_event(
        app.hatchet, second, DeferredToolResults(approvals={'call-2': ToolDenied('Not today.')})
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'success: deleted a.txt / denied: Not today.'}
    assert records.deleted == ['a.txt']


async def test_ask_user_waits_for_the_answer_and_a_replay_does_not_ask_again(app: App, records: Records) -> None:
    ref = await start(app.tasks['ask_user'])
    token = await _next_token(records)
    assert token.startswith(f'{await _task_run_id(app, ref.workflow_run_id)}:')
    response = AskUserResponse(answers=(AskUserAnswer(header='Scope', selected=('All',)),))
    await resolve_external_event(app.hatchet, token, response)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        output = await ref.aio_result()
    assert json.loads(output['output']) == {'Scope': ['All']}
    model_calls = records.model_calls

    assert await _replay(app, records, ref.workflow_run_id) == output
    assert records.asked_about == [['Scope']], 'the replay does not ask again'
    assert records.model_calls == model_calls


async def test_a_decision_pushed_before_the_wait_started_is_still_received(app: App, records: Records) -> None:
    """`ask` pushes the resolution itself, so the event is pushed before the durable task starts waiting."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await (await start(app.tasks['early'])).aio_result() == {'output': 'success: deleted a.txt'}
    assert records.asked_about == [['call-1']]


async def test_an_event_that_is_not_a_resolution_denies_the_call(app: App, records: Records) -> None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        output = await (await start(app.tasks['other_event'])).aio_result()
    assert output == {
        'output': 'denied: No decision on this tool call arrived: The event pushed to resolve the wait was not '
        'pushed by `resolve_external_event` or `fail_external_event`.'
    }
    assert records.deleted == []


async def test_an_answer_from_ask_continues_the_run_without_waiting(app: App, records: Records) -> None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await (await start(app.tasks['policy'])).aio_result() == {'output': 'success: deleted a.txt'}
    assert records.asked_about == [['call-1']]


async def test_an_ask_that_is_not_a_durable_operation_is_refused() -> None:
    """Not on the engine: the waiter refuses the `ask` before it reads the durable task or spawns a child task."""

    async def plain(token: str) -> None:
        raise NotImplementedError

    def unused() -> NoReturn:  # pragma: no cover
        pytest.fail('the wait is refused before it reads the durable task')

    waiter = HatchetExternalEventWaiter(unused, unused)
    with pytest.raises(UserError, match='only takes an `ask` that is a capability'):
        await waiter.wait('plain', ask=plain, timeout=None)


async def _fail(hatchet: Hatchet, token: str, payload: object) -> None:
    await fail_external_event(hatchet, token, 'no')


@pytest.mark.parametrize('resolve', [resolve_external_event, _fail])
async def test_a_token_from_elsewhere_is_refused(
    app: App, resolve: Callable[[Hatchet, str, object], Awaitable[None]]
) -> None:
    with pytest.raises(UserError, match='not handed out by a wait for an external event in a Hatchet durable task'):
        await resolve(app.hatchet, 'not-a-token', {})
