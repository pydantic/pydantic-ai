"""A model task's error reaches the parent task with its own class, and a request a retry can't fix isn't retried (#13318)."""

from __future__ import annotations

import inspect
from typing import ParamSpec, TypeVar

import pytest
from pydantic import BaseModel
from render.client.errors import TaskRunError
from render.workflows import TaskContext, TaskDefinition, Workflows

from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ModelFeatureUnsupportedError, ModelHTTPError, ModelRequestRejectedError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, UsageLimits
from pydantic_ai_harness import RenderWorkflows

from .conftest import RecordingTaskContext, TaskBoundary

P = ParamSpec('P')
R = TypeVar('R')


class FailingTaskContext(RecordingTaskContext):
    """Runs child tasks as Render does when they raise: each is retried, and then fails the parent's `run`.

    Render reports the failure as a `TaskRunError` that keeps only the child's message.
    """

    def __init__(self, *, max_retries: int = 2, message_limit: int | None = None) -> None:
        super().__init__()
        self.max_retries = max_retries
        self.message_limit = message_limit
        self.failures: list[str] = []

    async def run(self, task: TaskDefinition[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        for _ in range(self.max_retries):
            try:
                return await super().run(task, *args, **kwargs)
            except Exception:
                self.failures.append(task.name)
        try:
            return await super().run(task, *args, **kwargs)
        except Exception as error:
            self.failures.append(task.name)
            raise TaskRunError(f'Subtask failed: {str(error)[: self.message_limit]}') from None


class _Out(BaseModel):
    x: int


def _answer_out(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'x': 1})])


async def _run_in_task(agent: Agent[None, _Out], runtime: RenderWorkflows[None], context: TaskContext) -> _Out:
    @runtime.task
    async def root(ctx: TaskContext) -> _Out:
        del ctx
        return (await agent.run('go')).output

    pending = root.func(context)
    assert inspect.isawaitable(pending)
    return await pending


def _falling_back_agent(primary: FunctionModel) -> tuple[Agent[None, _Out], RenderWorkflows[None]]:
    """An agent whose model request falls back to `backup` on the error `primary` fails with."""
    runtime = RenderWorkflows[None](Workflows(), models={'backup': FunctionModel(_answer_out)})
    agent = Agent(
        primary, name='a', deps_type=type(None), output_type=_Out, capabilities=[ModelFallback('backup'), runtime]
    )
    return agent, runtime


async def test_unsupported_feature_falls_back_without_a_retry() -> None:
    """A model whose profile can't serve Tool Output raises `ModelFeatureUnsupportedError` in its task, which
    completes with it, and the parent raises it for `ModelFallback` as itself."""
    agent, runtime = _falling_back_agent(
        FunctionModel(_answer_out, model_name='primary', profile=ModelProfile(supports_tools=False))
    )
    context = FailingTaskContext()

    assert await _run_in_task(agent, runtime, context) == _Out(x=1)
    assert context.failures == []
    assert context.task_names == ['a__model.request', 'a__model.request']


async def test_failed_server_error_falls_back_once_retries_run_out() -> None:
    def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(500, 'primary')

    agent, runtime = _falling_back_agent(FunctionModel(unavailable))
    context = FailingTaskContext(max_retries=2)

    assert await _run_in_task(agent, runtime, context) == _Out(x=1)
    assert context.failures == ['a__model.request'] * 3


async def test_rejected_request_is_not_retried() -> None:
    calls: list[str] = []

    def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('request')
        raise ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')

    runtime = RenderWorkflows[None](Workflows())
    agent = Agent(FunctionModel(reject), name='a', deps_type=type(None), output_type=_Out, capabilities=[runtime])
    context = FailingTaskContext()

    with pytest.raises(ModelRequestRejectedError) as raised:
        await _run_in_task(agent, runtime, context)
    assert isinstance(raised.value, ModelHTTPError) and raised.value.status_code == 400
    assert calls == ['request']
    assert context.failures == []


async def test_cut_off_model_error_fails_as_renders_error() -> None:
    """A failure message cut short before the end of the encoded error fails the parent with Render's error."""

    def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(500, 'primary')

    runtime = RenderWorkflows[None](Workflows())
    agent = Agent(FunctionModel(unavailable), name='a', deps_type=type(None), output_type=_Out, capabilities=[runtime])

    with pytest.raises(TaskRunError, match=r'^Subtask failed: pydantic_ai_model_error:'):
        await _run_in_task(agent, runtime, FailingTaskContext(max_retries=0, message_limit=60))


@pytest.mark.parametrize(
    'record',
    [
        pytest.param({}, id='no-error'),
        pytest.param(
            {'error': {'module': 'pydantic_ai.exceptions', 'qualname': 'NoSuchError', 'args': []}}, id='unknown-class'
        ),
    ],
)
async def test_model_error_this_worker_cant_rebuild_is_a_protocol_error(record: dict[str, object]) -> None:
    def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary')

    def tamper(result: dict[str, object]) -> None:
        error = result['error']
        assert isinstance(error, dict)
        error['record'] = record

    runtime = RenderWorkflows[None](Workflows())
    agent = Agent(FunctionModel(reject), name='a', deps_type=type(None), output_type=_Out, capabilities=[runtime])

    with pytest.raises(ValueError, match='model error this worker cannot rebuild'):
        await _run_in_task(agent, runtime, TaskBoundary(tamper_result=tamper))


class _FailingCountModel(FunctionModel):
    """A model whose token count refuses the request, or fails with `error`."""

    def __init__(self, error: ModelHTTPError | None) -> None:
        super().__init__(_answer_out, model_name='primary', profile=ModelProfile(supports_tools=error is not None))
        self.error = error
        self.counts = 0

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        self.counts += 1
        # A real model refuses what its profile can't serve here, before it sends anything.
        self.prepare_request(model_settings, model_request_parameters)
        assert self.error is not None
        raise self.error


_COUNT_ERRORS = [
    pytest.param(None, ModelFeatureUnsupportedError, 1, id='refusal'),
    pytest.param(
        ModelHTTPError.for_category(ModelRequestRejectedError, status_code=400, model_name='primary'),
        ModelRequestRejectedError,
        1,
        id='400',
    ),
    pytest.param(ModelHTTPError(500, 'primary'), ModelHTTPError, 3, id='500'),
]


@pytest.mark.parametrize(('error', 'raised_as', 'attempts'), _COUNT_ERRORS)
async def test_token_count_error_crosses_as_itself(
    error: ModelHTTPError | None, raised_as: type[Exception], attempts: int
) -> None:
    model = _FailingCountModel(error)
    runtime = RenderWorkflows[None](Workflows())
    agent = Agent(model, name='a', deps_type=type(None), output_type=_Out, capabilities=[runtime])

    @runtime.task
    async def root(ctx: TaskContext) -> None:
        del ctx
        await agent.run('go', usage_limits=UsageLimits(count_tokens_before_request=True))

    pending = root.func(FailingTaskContext())
    assert inspect.isawaitable(pending)
    with pytest.raises(Exception) as raised:
        await pending

    assert (type(raised.value), model.counts) == (raised_as, attempts)
