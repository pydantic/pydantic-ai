"""Waiting for a decision inside a pgtask task, with `HandleDeferredToolCalls`.

The run draws the wait's key in a step, and calls the handler with a token that names the task in another step
that checkpoints its answer. When the handler answers, the run continues. Otherwise the task waits for the signal
a test emits with `resolve_external_event` or `fail_external_event`, suspending until it arrives or the timeout
elapses, and the woken task replays its checkpoints without asking again.

A test's `resolve` callback runs beside the task, once `ask` has handed out the token. One test emits the signal
only once the task has suspended on the wait, so the signal wakes it, and another emits it from `ask`, before the
task reaches the wait, which pgtask delivers too. Elsewhere the signal may land before or after the task suspends.

These run a real pgtask worker against PostgreSQL rather than recorded requests: what is under test is pgtask's own
signal delivery, suspension and replay, and its database-clock timeouts, which no recorded HTTP exchange can stand in for.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta

import anyio
import anyio.lowlevel
import pytest
from inline_snapshot import snapshot

pytest.importorskip('pgtask')

from pgtask import Client

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
from pydantic_ai_harness.pgtask import PGTaskDurability, fail_external_event, resolve_external_event
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ._task import PGTaskDatabase, checkpoints, run_in_task


@dataclass
class _Records:
    """What the agent's functions did in one test."""

    tokens: list[str] = field(default_factory=list[str])
    asked_about: list[list[str]] = field(default_factory=list[list[str]])
    deleted: list[str] = field(default_factory=list[str])
    outputs: list[str] = field(default_factory=list[str])
    asked: anyio.Event = field(default_factory=anyio.Event)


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
    resolve_before_suspending: Client | None = None,
) -> Agent[None, str]:
    async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults | None:
        records.asked_about.append([call.tool_call_id for call in requests.approvals])
        records.tokens.append(token)
        records.asked.set()
        if resolve_before_suspending is not None:
            # The signal is emitted before `ask` returns, so before the task reaches the wait.
            await resolve_external_event(resolve_before_suspending, token, {'approvals': {'call-1': True}})
        if answer:
            return requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals})
        return None

    def delete(path: str) -> str:
        records.deleted.append(path)
        return f'deleted {path}'

    agent = Agent(
        FunctionModel(_delete_then_report),
        name='approvals',
        deps_type=type(None),
        capabilities=[PGTaskDurability[None](), HandleDeferredToolCalls[None](ask, timeout=timeout)],
    )
    agent.tool_plain(name='delete', requires_approval=True)(delete)
    return agent


async def _run(
    db: PGTaskDatabase,
    records: _Records,
    agent: Agent[None, str],
    resolve: Callable[[Client, str], Awaitable[None]] | None = None,
) -> str:
    """Run the agent in a task until it finishes, and return the task's ID.

    The first attempt asks, `resolve` is called with the token, and the second attempt gets the outcome from its
    checkpoints.
    """

    async def body(attempt: int) -> None:
        records.outputs.append((await agent.run('delete a.txt')).output)

    async def resolve_when_asked() -> None:
        await records.asked.wait()
        assert resolve is not None
        await resolve(db.client, records.tokens[0])

    task_id: str | None = None
    async with anyio.create_task_group() as tg:
        if resolve is not None:
            tg.start_soon(resolve_when_asked)
        task_id = await run_in_task(db, body, attempts=2)
    assert task_id is not None
    return task_id


async def _until_suspended(client: Client, token: str) -> None:
    """Wait until the task that handed out `token` has suspended on the wait."""
    task_id = token.rpartition(':')[0]
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: the task suspends in the worker, on the database's schedule, and pgtask has no hook to await it
        while (result := await client.task_result(task_id)) is None or result.state != 'waiting':
            await anyio.sleep(0.01)


async def test_an_approval_resumes_the_task_without_asking_again(pgtask_db: PGTaskDatabase) -> None:
    """The approval is emitted only once the task has suspended, so the signal wakes it."""
    records = _Records()

    async def approve(client: Client, token: str) -> None:
        await _until_suspended(client, token)
        await resolve_external_event(client, token, {'approvals': {'call-1': True}})

    task_id = await _run(pgtask_db, records, _agent(records), approve)

    assert records.tokens[0].startswith(f'{task_id}:')
    assert records.outputs[-1] == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]
    assert records.deleted == ['a.txt']
    assert list(await checkpoints(pgtask_db, task_id)) == [
        ('approvals__model.request', 0),
        ('approvals__external_event.deferred_tool_calls', 0),
        ('approvals__external_event.deferred_tool_calls.ask', 0),
        ('approvals__external_event.deferred_tool_calls.signal', 0),
        ('approvals__function_toolset___agent_.call_tool:delete', 0),
        ('approvals__model.request', 1),
    ]


async def test_an_approval_emitted_before_the_task_suspends_is_delivered(pgtask_db: PGTaskDatabase) -> None:
    records = _Records()

    task_id = await _run(pgtask_db, records, _agent(records, resolve_before_suspending=pgtask_db.client))

    assert records.outputs[-1] == 'success: deleted a.txt'
    assert records.asked_about == [['call-1']]
    assert records.deleted == ['a.txt']
    stored = await checkpoints(pgtask_db, task_id)
    assert ('approvals__external_event.deferred_tool_calls.signal', 0) in stored


async def test_a_failure_denies_the_call(pgtask_db: PGTaskDatabase) -> None:
    records = _Records()

    async def fail(client: Client, token: str) -> None:
        await fail_external_event(client, token, 'nobody is around')

    await _run(pgtask_db, records, _agent(records), fail)

    assert records.outputs[-1] == 'denied: No decision on this tool call arrived: nobody is around'
    assert records.deleted == []


async def test_the_first_resolution_wins(pgtask_db: PGTaskDatabase) -> None:
    records = _Records()

    async def resolve_twice(client: Client, token: str) -> None:
        await resolve_external_event(client, token, {'approvals': {'call-1': True}})
        await fail_external_event(client, token, 'too late')

    await _run(pgtask_db, records, _agent(records), resolve_twice)

    assert records.outputs[-1] == 'success: deleted a.txt'


async def test_a_timeout_denies_the_call(pgtask_db: PGTaskDatabase) -> None:
    records = _Records()
    agent = _agent(records, timeout=timedelta(milliseconds=1))  # real-wait: pgtask times out on the database clock

    await _run(pgtask_db, records, agent)

    assert (
        records.outputs[-1]
        == 'denied: No decision on this tool call arrived: No resolution arrived within 0:00:00.001000.'
    )
    assert records.asked_about == [['call-1']]
    assert records.deleted == []


@pytest.mark.parametrize('late_resolution', [False, True])
async def test_a_replay_after_a_timeout_denies_again_without_waiting(
    pgtask_db: PGTaskDatabase, late_resolution: bool
) -> None:
    """pgtask checkpoints the timeout (as `{'outcome': 'timeout'}`, returned to the waiter as `None`), so a later attempt replays the timeout:
    it doesn't wait again, and a resolution that arrived after the timeout doesn't change the outcome."""
    records = _Records()
    agent = _agent(records, timeout=timedelta(milliseconds=1))  # real-wait: pgtask times out on the database clock

    async def body(attempt: int) -> None:
        records.outputs.append((await agent.run('delete a.txt')).output)
        # Attempt 1 suspends on the wait and attempt 2 times out; a resolution now arrives after the timeout,
        # before attempt 3 replays.
        if attempt == 2 and late_resolution:
            await resolve_external_event(pgtask_db.client, records.tokens[0], {'approvals': {'call-1': True}})

    task_id = await run_in_task(pgtask_db, body, attempts=3)

    denied = 'denied: No decision on this tool call arrived: No resolution arrived within 0:00:00.001000.'
    assert records.outputs == [denied, denied]
    assert records.asked_about == [['call-1']]
    assert records.deleted == []
    stored = await checkpoints(pgtask_db, task_id)
    assert stored[('approvals__external_event.deferred_tool_calls.signal', 0)] == {'outcome': 'timeout'}


async def test_an_answer_from_ask_does_not_suspend(pgtask_db: PGTaskDatabase) -> None:
    records = _Records()

    task_id = await _run(pgtask_db, records, _agent(records, answer=True))

    assert records.outputs[-1] == 'success: deleted a.txt'
    stored = await checkpoints(pgtask_db, task_id)
    assert ('approvals__external_event.deferred_tool_calls.ask', 0) in stored
    assert ('approvals__external_event.deferred_tool_calls.signal', 0) not in stored


class _StartsBackgroundWork(AbstractCapability[None]):
    """Starts work to keep running alongside the run while it waits for an answer on the deferred calls."""

    async def handle_deferred_tool_calls(
        self, ctx: RunContext[None], *, requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        ctx.in_flight.start(anyio.lowlevel.checkpoint, kind='report', name='report', id='report')


async def test_background_work_across_the_wait_is_refused(pgtask_db: PGTaskDatabase) -> None:
    """Waiting suspends the task by ending the run, so no work can keep running alongside it across the wait.

    This pins the documented refusal of a wait combined with background work. The `UserError` from `ctx.in_flight`
    comes before the run reaches the wait, so no token is handed out and no approver is asked about a run that then
    fails.
    """
    records = _Records()
    agent = _agent(records)
    errors: list[str] = []

    async def body(attempt: int) -> None:
        with pytest.raises(UserError) as error:
            await agent.run('delete a.txt', capabilities=[_StartsBackgroundWork()])
        errors.append(str(error.value))

    task_id = await run_in_task(pgtask_db, body)

    assert errors == snapshot(
        [
            '`ctx.in_flight` is not supported in pgtask runs yet: pgtask identifies each recorded step by the order it '
            'starts in, so on recovery work running alongside the run could start its steps in a different order and '
            'read the recorded result of another step (see https://github.com/pydantic/pydantic-ai/issues/16537). Run '
            'the work in the tool call itself instead.'
        ]
    )
    assert records.tokens == []
    assert list(await checkpoints(pgtask_db, task_id)) == [('approvals__model.request', 0)]


async def test_a_signal_not_emitted_by_resolve_external_event_fails_the_wait(pgtask_db: PGTaskDatabase) -> None:
    records = _Records()

    async def signal_directly(client: Client, token: str) -> None:
        task_id, _, event_key = token.rpartition(':')
        # The `DeferredToolResults` JSON signaled directly, without the envelope `resolve_external_event` adds.
        await client.emit_signal(task_id, f'pydantic_ai__external_event:{event_key}', {'approvals': {'call-1': True}})

    await _run(pgtask_db, records, _agent(records), signal_directly)

    assert records.outputs[-1] == (
        'denied: No decision on this tool call arrived: The signal emitted to resolve the wait was not emitted by '
        '`resolve_external_event` or `fail_external_event`.'
    )
    assert records.deleted == []


@pytest.mark.parametrize('token', ['', 'task', 'task:not-a-key', ':' + 'a' * 32])
async def test_a_token_from_elsewhere_is_rejected(pgtask_db: PGTaskDatabase, token: str) -> None:
    with pytest.raises(UserError, match='not handed out by a wait for an external event in a pgtask task'):
        await resolve_external_event(pgtask_db.client, token, None)
    with pytest.raises(UserError, match='not handed out by a wait for an external event in a pgtask task'):
        await fail_external_event(pgtask_db.client, token, 'no')
