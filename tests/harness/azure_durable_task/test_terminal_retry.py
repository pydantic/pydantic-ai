from __future__ import annotations

from collections.abc import Callable, Generator

import pytest

from pydantic_ai import Agent, ModelResponse, TextPart, _agent_graph
from pydantic_ai.capabilities import RetryOnModelErrors
from pydantic_ai.exceptions import RetryModelRequest, UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ...conftest import try_import

with try_import() as imports_successful:
    from durabletask import task

    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, run_durable

    from .worker import InMemoryWorker, registered_agent

pytestmark = pytest.mark.skipif(not imports_successful(), reason='durabletask not installed')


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


def _make_orchestrator(
    agent: Agent[None, str],
) -> Callable[[task.OrchestrationContext, object], Generator[task.Task[object], object, str]]:
    def orchestrator(context: task.OrchestrationContext, payload: object) -> Generator[task.Task[object], object, str]:
        try:
            result = yield from run_durable(context, lambda: agent.run('Hi'))
            return result.output
        except UserError as exc:
            return str(exc)

    orchestrator.__name__ = 'terminal_retry_orchestrator'
    return orchestrator


def _drive(worker: InMemoryWorker, instance_id: str) -> None:
    for _ in range(20):
        worker.run_until_idle()
        if worker.timers:
            worker.fire_timers()
            continue
        return
    pytest.fail('orchestration did not settle')  # pragma: no cover


def _timer_created_count(worker: InMemoryWorker, instance_id: str) -> int:
    return sum(1 for event in worker.instances[instance_id].history if event.HasField('timerCreated'))


def _record(worker: InMemoryWorker, agent: Agent[None, str]) -> str:
    orchestrator = _make_orchestrator(agent)
    worker.add_orchestrator(orchestrator)
    with registered_agent(worker, agent):
        instance_id = worker.schedule(orchestrator)
        _drive(worker, instance_id)
        state = worker.state(instance_id)
        state.raise_if_failed()
        return instance_id


def test_terminal_retry_replays_main_history_under_branch_code(
    durable_worker: InMemoryWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A history recorded with the terminal wait replays clean when the terminal wait is skipped.

    Recording monkeypatches the pre-change always-wait behavior, the same trick the Temporal replay
    test uses, so the history holds both timers. Replaying it with current code skips the terminal
    timer as the last durable call before the attempt-limit error, and still replays.
    """
    monkeypatch.setattr(_agent_graph, 'MAX_MODEL_REQUEST_ATTEMPTS', 2)
    agent = _agent()

    async def always_wait(self: RetryOnModelErrors, *, attempt: int, delay: float) -> None:
        await _agent_graph._agent_graph_sleep(delay)  # pyright: ignore[reportPrivateUsage]
        raise RetryModelRequest()

    with monkeypatch.context() as mp:
        mp.setattr(RetryOnModelErrors, '_retry_later', always_wait)
        instance_id = _record(durable_worker, agent)
    assert _timer_created_count(durable_worker, instance_id) == 2

    replacement = InMemoryWorker()
    replacement.instances = durable_worker.instances
    replacement.add_orchestrator(_make_orchestrator(agent))
    with registered_agent(replacement, agent):
        replacement.orchestration_turn(instance_id)
    assert replacement.activity_calls == []
    state = replacement.state(instance_id)
    state.raise_if_failed()
    output = durable_worker.instances[instance_id].output
    assert output is not None and 'maximum of 2 times' in output


def test_terminal_retry_skips_only_the_terminal_wait_on_new_runs(
    durable_worker: InMemoryWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_agent_graph, 'MAX_MODEL_REQUEST_ATTEMPTS', 2)
    instance_id = _record(durable_worker, _agent())
    assert _timer_created_count(durable_worker, instance_id) == 1
    output = durable_worker.instances[instance_id].output
    assert output is not None and 'maximum of 2 times' in output
