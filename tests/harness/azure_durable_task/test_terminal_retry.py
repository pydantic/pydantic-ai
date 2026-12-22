from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator
from dataclasses import replace
from typing import TYPE_CHECKING

import anyio
import pytest

from pydantic_ai import Agent, ModelResponse, TextPart
from pydantic_ai.capabilities import RetryOnModelErrors
from pydantic_ai.exceptions import ModelOverloadedError, UserError
from pydantic_ai.messages import ModelMessage, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ...conftest import try_import

with try_import() as imports_successful:
    from durabletask import task
    from durabletask.client import OrchestrationStatus

    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, run_durable

    from .worker import InMemoryWorker, registered_agent

pytestmark = pytest.mark.skipif(not imports_successful(), reason='durabletask not installed')


@pytest.fixture(autouse=True)
def terminal_attempt_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai._agent_graph.MAX_MODEL_REQUEST_ATTEMPTS', 2)


if TYPE_CHECKING:
    Orchestrator = Callable[[task.OrchestrationContext, object], Generator[task.Task[object], object, str]]


def _is_refusal(response: ModelResponse) -> bool:
    return response.finish_reason == 'content_filter'


def _refusing_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('nope')], finish_reason='content_filter')


def _agent() -> Agent[None, str]:
    return Agent(
        FunctionModel(_refusing_model),
        name='terminal-retry-azure',
        capabilities=[
            RetryOnModelErrors(retry_on=_is_refusal, max_attempts=10),
            AzureDurableTaskDurability(),
        ],
    )


def _finish(ctx: task.ActivityContext, message: str) -> str:
    return f'handled: {message}'


def _return_orchestrator(agent: Agent[None, str]) -> Orchestrator:
    def orchestrator(context: task.OrchestrationContext, payload: object) -> Generator[task.Task[object], object, str]:
        try:
            return (yield from run_durable(context, lambda: agent.run('Hi'))).output
        except UserError as exc:
            return str(exc)

    orchestrator.__name__ = 'terminal_retry_return'
    return orchestrator


def _step_orchestrator(agent: Agent[None, str]) -> Orchestrator:
    def orchestrator(context: task.OrchestrationContext, payload: object) -> Generator[task.Task[object], object, str]:
        try:
            return (yield from run_durable(context, lambda: agent.run('Hi'))).output
        except UserError as exc:
            handled = yield context.call_activity(_finish, input=str(exc))
            assert isinstance(handled, str)
            return handled

    orchestrator.__name__ = 'terminal_retry_then_step'
    return orchestrator


def _timer_created_count(worker: InMemoryWorker, instance_id: str) -> int:
    return sum(1 for event in worker.instances[instance_id].history if event.HasField('timerCreated'))


def _drive(worker: InMemoryWorker, instance_id: str, *, stop_at_timer: int | None = None) -> None:
    """Run the orchestration and fire its timers as they come due, until it waits on nothing.

    The terminal retry settles in at most three rounds. The bound is checked at the top of every round rather than
    after the loop, so no line depends on it being reached: an orchestration that keeps creating timers fails the
    assertion instead.
    """
    rounds = 0
    while True:
        rounds += 1
        assert rounds <= 20, 'orchestration did not settle'
        worker.run_until_idle()
        if stop_at_timer is not None and _timer_created_count(worker, instance_id) == stop_at_timer:
            return
        if not worker.timers:
            return
        worker.fire_timers()


def _record_main(
    worker: InMemoryWorker,
    agent: Agent[None, str],
    orchestrator: Orchestrator,
    *,
    stop_at_abort: bool,
) -> str:
    # Record under the sleep main's code used: a plain `anyio.sleep` sleeper, as if no wait were ever skipped.
    worker.add_orchestrator(orchestrator)
    worker.add_activity(_finish)
    with registered_agent(worker, agent), Agent.using_sleep(anyio.sleep):
        instance_id = worker.schedule(orchestrator)
        _drive(worker, instance_id, stop_at_timer=2 if stop_at_abort else None)
    return instance_id


def _replay_worker(source: InMemoryWorker, orchestrator: Orchestrator) -> InMemoryWorker:
    # Clone the recorded instances with their histories, reset to running, so assertions on the replayed
    # turn cannot pass on the recorded status or output.
    replacement = InMemoryWorker()
    replacement.instances = {
        instance_id: replace(
            record,
            history=list(record.history),
            new_events=list(record.new_events),
            status=OrchestrationStatus.RUNNING,
            output=None,
            custom_status=None,
            failure=None,
        )
        for instance_id, record in source.instances.items()
    }
    replacement.timers = list(source.timers)
    replacement.activity_queue = deque(source.activity_queue)
    replacement.add_orchestrator(orchestrator)
    replacement.add_activity(_finish)
    return replacement


def test_terminal_retry_replays_when_upgraded_after_completion(durable_worker: InMemoryWorker) -> None:
    """A completed two-timer history replays when the orchestrator calls an activity after catching the error."""
    agent = _agent()
    orchestrator = _step_orchestrator(agent)
    instance_id = _record_main(durable_worker, agent, orchestrator, stop_at_abort=False)
    assert _timer_created_count(durable_worker, instance_id) == 2
    assert 'handled:' in (durable_worker.instances[instance_id].output or '')

    replacement = _replay_worker(durable_worker, orchestrator)
    with registered_agent(replacement, agent):
        replacement.orchestration_turn(instance_id)
    state = replacement.state(instance_id)
    assert state.runtime_status == OrchestrationStatus.COMPLETED
    assert replacement.activity_calls == []
    assert replacement.timers == []
    assert not replacement.activity_queue
    state.raise_if_failed()
    output = replacement.instances[instance_id].output
    assert output is not None and 'handled:' in output and 'maximum of 2 times' in output


def test_terminal_retry_replays_when_upgraded_during_terminal_wait(durable_worker: InMemoryWorker) -> None:
    """A run still in its terminal wait at upgrade replays when an activity follows the caught error."""
    agent = _agent()
    orchestrator = _step_orchestrator(agent)
    instance_id = _record_main(durable_worker, agent, orchestrator, stop_at_abort=True)
    assert _timer_created_count(durable_worker, instance_id) == 2

    replacement = _replay_worker(durable_worker, orchestrator)
    with registered_agent(replacement, agent):
        replacement.fire_timers()
        _drive(replacement, instance_id)
    state = replacement.state(instance_id)
    state.raise_if_failed()
    output = replacement.instances[instance_id].output
    assert output is not None and 'handled:' in output and 'maximum of 2 times' in output


def test_terminal_retry_returns_when_upgraded_during_terminal_wait(durable_worker: InMemoryWorker) -> None:
    """A run still in its terminal wait at upgrade completes on replay when the orchestrator only returns."""
    agent = _agent()
    orchestrator = _return_orchestrator(agent)
    instance_id = _record_main(durable_worker, agent, orchestrator, stop_at_abort=True)
    assert _timer_created_count(durable_worker, instance_id) == 2

    replacement = _replay_worker(durable_worker, orchestrator)
    with registered_agent(replacement, agent):
        replacement.fire_timers()
        _drive(replacement, instance_id)
    state = replacement.state(instance_id)
    state.raise_if_failed()
    output = replacement.instances[instance_id].output
    assert output is not None and 'maximum of 2 times' in output


def test_terminal_retry_keeps_both_waits_on_new_runs(durable_worker: InMemoryWorker) -> None:
    agent = _agent()
    orchestrator = _return_orchestrator(agent)
    durable_worker.add_orchestrator(orchestrator)
    durable_worker.add_activity(_finish)
    with registered_agent(durable_worker, agent):
        instance_id = durable_worker.schedule(orchestrator)
        _drive(durable_worker, instance_id)
    state = durable_worker.state(instance_id)
    state.raise_if_failed()
    assert _timer_created_count(durable_worker, instance_id) == 2
    output = durable_worker.instances[instance_id].output
    assert output is not None and 'maximum of 2 times' in output


def _recorded_plain_sleeps(agent: Agent[None, str], monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(anyio, 'sleep', record_sleep)
    with pytest.raises(UserError, match='maximum of 2 times'):
        agent.run_sync('Hi')
    return sleeps


def test_plain_run_still_skips_terminal_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = Agent(
        FunctionModel(_refusing_model),
        name='terminal-retry-plain',
        capabilities=[RetryOnModelErrors(retry_on=_is_refusal, max_attempts=10)],
    )
    assert len(_recorded_plain_sleeps(agent, monkeypatch)) == 1


def test_plain_run_after_durable_run_still_skips_terminal_wait(
    durable_worker: InMemoryWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent()
    orchestrator = _return_orchestrator(agent)
    durable_worker.add_orchestrator(orchestrator)
    durable_worker.add_activity(_finish)
    with registered_agent(durable_worker, agent):
        instance_id = durable_worker.schedule(orchestrator)
        _drive(durable_worker, instance_id)
    assert _timer_created_count(durable_worker, instance_id) == 2

    plain = Agent(
        FunctionModel(_refusing_model),
        name='terminal-retry-plain-after-durable',
        capabilities=[RetryOnModelErrors(retry_on=_is_refusal, max_attempts=10)],
    )
    assert len(_recorded_plain_sleeps(plain, monkeypatch)) == 1


def test_capability_outside_its_engine_still_skips_terminal_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(_recorded_plain_sleeps(_agent(), monkeypatch)) == 1


def test_nested_plain_agent_in_inline_tool_replays_main_history(durable_worker: InMemoryWorker) -> None:
    """A nested agent with no durability capability keeps its terminal timer on replay.

    The nested run executes inline in the orchestrator, inheriting the outer run's registered sleeper, so its
    recorded terminal wait must survive the upgrade exactly as the outer run's does.
    """

    def overloaded(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # A fixed `retry_after`: the inline nested run re-executes on every replay turn, so a jittered
        # backoff (seeded by the fresh run ID each execution) would never match the recorded timers.
        raise ModelOverloadedError('unavailable', 'overloaded', retry_after=0.01)

    nested = Agent(
        FunctionModel(overloaded),
        name='terminal-retry-nested',
        capabilities=[RetryOnModelErrors(max_attempts=10)],
    )

    def outer_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            return ModelResponse(parts=[TextPart(str(part.content))])
        return ModelResponse(parts=[ToolCallPart('delegate', {})])

    outer = Agent(
        FunctionModel(outer_model),
        name='terminal-retry-outer',
        capabilities=[AzureDurableTaskDurability()],
    )

    @outer.tool_plain(metadata={'azure_durable_task': False})
    async def delegate() -> str:
        try:
            return (await nested.run('Hi')).output
        except UserError as exc:
            return str(exc)

    def orchestrator(context: task.OrchestrationContext, payload: object) -> Generator[task.Task[object], object, str]:
        result = yield from run_durable(context, lambda: outer.run('Hi'))
        return result.output

    orchestrator.__name__ = 'terminal_retry_nested_orchestrator'
    durable_worker.add_orchestrator(orchestrator)
    durable_worker.add_activity(_finish)
    with registered_agent(durable_worker, outer), Agent.using_sleep(anyio.sleep):
        instance_id = durable_worker.schedule(orchestrator)
        _drive(durable_worker, instance_id)
    assert _timer_created_count(durable_worker, instance_id) == 2
    recorded_output = durable_worker.instances[instance_id].output
    assert recorded_output is not None and 'maximum of 2 times' in recorded_output

    replacement = _replay_worker(durable_worker, orchestrator)
    with registered_agent(replacement, outer):
        replacement.orchestration_turn(instance_id)
    state = replacement.state(instance_id)
    assert state.runtime_status == OrchestrationStatus.COMPLETED
    assert replacement.activity_calls == []
    assert replacement.timers == []
    assert not replacement.activity_queue
    state.raise_if_failed()
    output = replacement.instances[instance_id].output
    assert output is not None and 'maximum of 2 times' in output


def test_using_sleep_gets_both_waits_on_engine_without_override(durable_worker: InMemoryWorker) -> None:
    agent = _agent()
    sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    def orchestrator(context: task.OrchestrationContext, payload: object) -> Generator[task.Task[object], object, str]:
        async def body() -> str:
            try:
                with Agent.using_sleep(record_sleep):
                    return (await agent.run('Hi')).output
            except UserError as exc:
                return str(exc)

        return (yield from run_durable(context, body))

    orchestrator.__name__ = 'terminal_retry_using_sleep'
    durable_worker.add_orchestrator(orchestrator)
    durable_worker.add_activity(_finish)
    with registered_agent(durable_worker, agent):
        instance_id = durable_worker.schedule(orchestrator)
        _drive(durable_worker, instance_id)
    state = durable_worker.state(instance_id)
    state.raise_if_failed()
    # The body re-executes on replay, so the first wait records twice; both waits reach the registered sleeper.
    assert len(set(sleeps)) == 2
    assert _timer_created_count(durable_worker, instance_id) == 0
    output = durable_worker.instances[instance_id].output
    assert output is not None and 'maximum of 2 times' in output
