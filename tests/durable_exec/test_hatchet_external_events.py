"""Waiting for a decision inside a Hatchet durable task, with `HandleDeferredToolCalls`.

The durable task calls the handler with a token that names it in a child task, which its event log records. When the
handler answers, the run continues. Otherwise the durable task waits for the event a test pushes with
`resolve_external_event` or `fail_external_event`, or for the timeout.

Not VCR tests: the behavior under test is what a durable task records for a wait and what its replay does, which only
a Hatchet engine can show.
"""

from __future__ import annotations

import queue
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import anyio
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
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
    from pydantic_ai.durable_exec.hatchet._spec import HATCHET_ENGINE_SPEC

    from .hatchet_worker import (
        Prompt,
        durable_event_log,
        embedded_hatchet_worker,
        finished_in_olap,
        one_run_per_prompt,
        start,
    )

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='hatchet-sdk not installed'),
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


def _delete(path: str, a: int = 0, bb: int = 0) -> str:
    _current().deleted.append(path)
    return f'deleted {path}'


def _approve(requests: DeferredToolRequests) -> DeferredToolResults:
    return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})


async def _hand_on(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
    records = _current()
    records.asked_about.append([call.tool_call_id for call in requests.approvals])
    records.tokens.put(token)


@dataclass
class App:
    hatchet: Hatchet
    durability: HatchetDurability[None]
    tasks: dict[str, Standalone[Prompt, dict[str, Any]]]
    workflows: list[Any]


def _build(hatchet: Hatchet) -> tuple[App, list[Any]]:
    durability = HatchetDurability[None](hatchet)
    tasks: dict[str, Standalone[Prompt, dict[str, Any]]] = {}
    workflows: list[Any] = []

    def add(name: str, handler: HandleDeferredToolCalls[None], *, eviction_ttl: timedelta | None = None) -> None:
        agent_durability = HatchetDurability[None](hatchet)
        agent = Agent(
            FunctionModel(_delete_then_report),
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
        async def run(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
            return {'output': (await agent.run(input.prompt)).output}

        tasks[name] = run
        workflows.extend([run, *agent_durability.workflows])

    async def push_before_waiting(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        _current().asked_about.append([call.tool_call_id for call in requests.approvals])
        await resolve_external_event(hatchet, token, _approve(requests))

    async def push_something_else(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
        await hatchet.events.aio_push(_EVENT_KEY, {'approvals': {'call-1': True}}, scope=token)

    def answer_at_once(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
        _current().asked_about.append([call.tool_call_id for call in requests.approvals])
        return _approve(requests)

    add('approvals', HandleDeferredToolCalls[None](_hand_on, name='approve_delete'))
    add('evicted', HandleDeferredToolCalls[None](_hand_on, name='approve_delete'), eviction_ttl=timedelta(seconds=1))
    add('timeout', HandleDeferredToolCalls[None](_hand_on, timeout=timedelta(seconds=1)))
    add('early', HandleDeferredToolCalls[None](push_before_waiting))
    add('other_event', HandleDeferredToolCalls[None](push_something_else))
    add('policy', HandleDeferredToolCalls[None](answer_at_once))

    @hatchet.durable_task(name='pydantic_ai_test_external_properties', input_validator=Prompt)
    async def properties(input: Prompt, ctx: DurableContext) -> dict[str, Any]:
        run_durability = RunDurability(durability)
        return {
            'waits': run_durability.waits_for_external_events,
            'keeps': run_durability.keeps_tasks_across_waits,
        }

    tasks['properties'] = properties
    workflows.append(properties)
    return App(hatchet, durability, tasks, workflows), workflows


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


def test_hatchet_declares_that_it_waits_and_that_waiting_ends_the_run() -> None:
    """Hatchet evicts a durable task that waits, so tasks the run has running don't survive it."""
    assert HATCHET_ENGINE_SPEC._suspends_by_ending_run  # pyright: ignore[reportPrivateUsage]


async def test_wait_properties_inside_a_durable_task(app: App) -> None:
    ref = await start(app.tasks['properties'])
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'waits': True, 'keeps': False}


async def test_the_run_waits_for_the_decision(app: App, records: Records) -> None:
    ref = await start(app.tasks['approvals'])
    token = await _next_token(records)
    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    assert token == f'{task_run.external_id}:0', 'the token names the durable task run'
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
    await finished_in_olap(app.hatchet, ref.workflow_run_id)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'success: deleted a.txt'}
    model_calls = records.model_calls

    details = await app.hatchet.runs.aio_get_details(ref.workflow_run_id)
    (task_run,) = details.task_runs.values()
    log = await durable_event_log(app.hatchet, task_run.external_id)
    after_last = max(entry.node_id for entry in log) + 1
    await app.hatchet.runs.aio_reset_durable_task(task_run.external_id, node_id=after_last, branch_id=1)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        outputs = await app.hatchet.runs.get_run_ref(ref.workflow_run_id).aio_result()
    assert outputs['pydantic_ai_test_external_approvals'] == {'output': 'success: deleted a.txt'}
    assert records.asked_about == [['call-1']], 'the replay does not ask again'
    assert records.model_calls == model_calls, 'the replay takes the recorded model responses'
    assert records.tokens.empty()


async def test_an_evicted_durable_task_resumes_when_the_decision_arrives(app: App, records: Records) -> None:
    """Hatchet evicts a task that waits past its policy's `ttl`, and runs it again from its event log on the event."""
    ref = await start(app.tasks['evicted'])
    token = await _next_token(records)
    # real-wait: the engine evicts the durable task once it has waited for the policy's 1 second `ttl`
    await anyio.sleep(3)
    await resolve_external_event(app.hatchet, token, DeferredToolResults(approvals={'call-1': True}))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert await ref.aio_result() == {'output': 'success: deleted a.txt'}
    assert records.asked_about == [['call-1']], 'the resumed durable task does not ask again'
    assert records.model_calls == 2, 'the first model response came from the event log'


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


async def test_a_decision_pushed_before_the_wait_started_is_still_received(app: App, records: Records) -> None:
    """`ask` resolves the token itself, so the event is pushed before the durable task starts waiting."""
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
    async def plain(token: str) -> None:
        raise NotImplementedError

    waiter = HatchetExternalEventWaiter(lambda: pytest.fail('the wait is refused before it reads the durable task'))
    with pytest.raises(UserError, match='only takes an `ask` that is a capability'):
        await waiter.wait('plain', ask=plain, timeout=None)


async def _fail(hatchet: Hatchet, token: str, payload: object) -> None:
    await fail_external_event(hatchet, token, 'no')


@pytest.mark.parametrize('resolve', [resolve_external_event, _fail])
async def test_a_token_from_elsewhere_is_refused(app: App, resolve: Any) -> None:
    with pytest.raises(UserError, match='not handed out by a wait for an external event in a Hatchet durable task'):
        await resolve(app.hatchet, 'not-a-token', {})
