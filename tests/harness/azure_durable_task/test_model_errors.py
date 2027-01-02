"""A model activity's error reaches the orchestration with its own class, whether the activity completes with it or
fails with it; and a request a retry can't fix isn't retried (#13318)."""

from __future__ import annotations

import json
from collections.abc import Generator
from datetime import timedelta

import pytest
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ModelHTTPError, ModelRequestRejectedError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from ...conftest import try_import

with try_import() as imports_successful:
    from durabletask import task
    from durabletask.client import OrchestrationFailedError

    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, run_durable

    from .worker import InMemoryWorker, completed, registered_agent, run_agent, schedule_agent

pytestmark = pytest.mark.skipif(not imports_successful(), reason='durabletask not installed')


class _Out(BaseModel):
    x: int


def _answer_out(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'x': 1})])


def _falling_back_agent(primary: FunctionModel, *, model_options: task.RetryPolicy | None = None) -> Agent[None, _Out]:
    """An agent whose model request falls back to `backup` on the error `primary` fails with."""
    return Agent(
        primary,
        name='a',
        output_type=_Out,
        capabilities=[
            ModelFallback('backup'),
            AzureDurableTaskDurability(models={'backup': FunctionModel(_answer_out)}, model_options=model_options),
        ],
    )


class TestModelErrorsAcrossActivities:
    """A model activity's error reaches the orchestration with its own class, whether the activity completes with it
    or fails with it; and a request a retry can't fix isn't retried (#13318)."""

    def test_unsupported_feature_falls_back(self, durable_worker: InMemoryWorker) -> None:
        """A model whose profile can't serve Tool Output raises `ModelFeatureUnsupportedError` in its activity, which
        reaches `ModelFallback` as itself rather than as a plain `UserError`."""
        agent = _falling_back_agent(
            FunctionModel(_answer_out, model_name='primary', profile=ModelProfile(supports_tools=False))
        )

        with registered_agent(durable_worker, agent):
            assert run_agent(durable_worker, agent, 'Hi', deps=None).output == _Out(x=1)
        assert durable_worker.activity_calls == ['a__model.request', 'a__model.request']

    def test_failed_server_error_falls_back(self, durable_worker: InMemoryWorker) -> None:
        """A server error the activity fails with reaches `ModelFallback` as itself, not as `TaskFailedError`."""

        def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(500, 'primary')

        agent = _falling_back_agent(FunctionModel(unavailable))

        with registered_agent(durable_worker, agent):
            assert run_agent(durable_worker, agent, 'Hi', deps=None).output == _Out(x=1)
        history = durable_worker.instances[next(iter(durable_worker.instances))].history
        failures = [event.taskFailed.failureDetails for event in history if event.HasField('taskFailed')]
        assert failures
        # A model activity's error crosses as itself, with no failed-unit side effects beside it.
        assert all(not details.properties for details in failures)

    def test_rejected_request_is_not_retried(self, durable_worker: InMemoryWorker) -> None:
        calls: list[str] = []

        def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append('request')
            raise ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')

        agent = Agent(
            FunctionModel(reject),
            name='a',
            capabilities=[
                AzureDurableTaskDurability(
                    model_options=task.RetryPolicy(first_retry_interval=timedelta(seconds=1), max_number_of_attempts=3)
                )
            ],
        )

        def orchestrator(
            context: task.OrchestrationContext, payload: object
        ) -> Generator[task.Task[object], object, int]:
            async def body() -> int:
                try:
                    await agent.run('Hi')
                except ModelRequestRejectedError as error:
                    assert isinstance(error, ModelHTTPError)
                    return error.status_code
                raise AssertionError('unreachable')  # pragma: no cover

            return (yield from run_durable(context, body))

        with registered_agent(durable_worker, agent):
            durable_worker.add_orchestrator(orchestrator)
            assert completed(durable_worker, durable_worker.schedule(orchestrator)) == 400
        assert calls == ['request']
        assert durable_worker.timers == []

    def test_error_that_cant_cross_fails_the_activity(self, durable_worker: InMemoryWorker) -> None:
        """A model error whose fields can't be encoded, like a body that isn't UTF-8, fails as `TaskFailedError`."""

        def unencodable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(500, 'primary', body=b'\xff')

        agent = Agent(FunctionModel(unencodable), name='a', capabilities=[AzureDurableTaskDurability()])

        with registered_agent(durable_worker, agent):
            run = schedule_agent(durable_worker, agent, 'Hi', deps=None)
            with pytest.raises(OrchestrationFailedError, match='Activity task #1 failed: status_code: 500'):
                completed(durable_worker, run)

    def test_model_error_this_worker_cant_rebuild(self, durable_worker: InMemoryWorker) -> None:
        def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')

        def tamper(name: str, result: str | None) -> str | None:
            assert result is not None
            recorded = json.loads(result)
            recorded['model_error'] = {'error': {'module': 'pydantic_ai.exceptions', 'qualname': 'NoSuchError'}}
            return json.dumps(recorded)

        agent = Agent(FunctionModel(reject), name='a', capabilities=[AzureDurableTaskDurability()])
        durable_worker.tamper_result = tamper

        with registered_agent(durable_worker, agent):
            run = schedule_agent(durable_worker, agent, 'Hi', deps=None)
            with pytest.raises(OrchestrationFailedError, match='model error this worker cannot rebuild'):
                completed(durable_worker, run)
