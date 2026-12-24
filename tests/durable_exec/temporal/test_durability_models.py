from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
import uuid
import warnings
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Literal, cast

import pytest

from pydantic_ai import (
    Agent,
    FunctionToolset,
    ImageGenerationTool,
    ModelMessage,
    ModelRequest,
    ModelRequestTimeout,
    ModelResponse,
    NativeOutput,
    RunContext,
    RunTimedOut,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    XSearchTool,
    _agent_graph,
)
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    BatchModelRequests,
    ImageGeneration,
    ModelFallback,
    RetryOnModelErrors,
    SelectModel,
    XSearch,
)
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
)
from pydantic_ai.exceptions import (
    ContentFilterError,
    IncompleteToolCall,
    ModelAPIError,
    ModelAuthenticationError,
    ModelContextWindowExceededError,
    ModelEmptyResponseError,
    ModelHTTPError,
    ModelInvalidResponseError,
    ModelNotFoundError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelTimeoutError,
    ModelUnavailableError,
    RetryModelRequest,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.images import (
    TestImageGenerationModel,
)
from pydantic_ai.models import (
    Model,
    ModelRequestParameters,
    ModelResolutionContext,
    ModelSelectionContext,
)
from pydantic_ai.models._batch_model import BatchPool
from pydantic_ai.models.batch import Batch
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.output import OutputSpec
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.run import AgentRunResult
from pydantic_ai.toolsets.abstract import AbstractToolset
from pydantic_ai.usage import UsageLimits
from tests.function_model_prefix import FALLBACK_REWINDS

from ...batch_utils import FAST_BATCH_SETTINGS, FAST_POLLING, SlowBatchTestModel
from ...continuation_utils import ScriptedContinuationModel, scripted_response

try:
    from temporalio import workflow
    from temporalio.client import (
        Client,
        WorkflowFailureError,
    )
    from temporalio.common import RetryPolicy
    from temporalio.exceptions import ActivityError, ApplicationError, RetryState
    from temporalio.worker import (
        Replayer,
        UnsandboxedWorkflowRunner,
        Worker,
    )
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
    from temporalio.workflow import ActivityConfig

    import pydantic_ai.durable_exec.temporal._toolset as temporal_toolset
    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        TemporalAgent,  # pyright: ignore[reportDeprecated]
        TemporalDurability,
        TemporalWrapperToolset,
    )
    from pydantic_ai.durable_exec.temporal._function_toolset import TemporalFunctionToolset
    from pydantic_ai.durable_exec.temporal._run_context import TemporalRunContext

    from .terminal_retry_workflow import TerminalRetryWorkflow, finish_terminal_retry

except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)


# The 3.14 durable-exec CI leg takes this skip; every other leg falls through. `lax` rather than
# plain because which of the two arms a run measures depends on its Python version.
if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )


with workflow.unsafe.imports_passed_through():
    # Workaround for a race condition when running `logfire.info` inside an activity with attributes to serialize and pandas importable:
    # AttributeError: partially initialized module 'pandas' has no attribute '_pandas_parser_CAPI' (most likely due to a circular import)
    try:
        import pandas  # pyright: ignore[reportUnusedImport] # noqa: F401
    except ImportError:  # pragma: lax no cover
        pass

    # https://github.com/temporalio/sdk-python/blob/3244f8bffebee05e0e7efefb1240a75039903dda/tests/test_client.py#L112C1-L113C1

    from ..._inline_snapshot import snapshot

    # Loads `vcr`, which Temporal doesn't like without passing through the import
    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        Answer,
        _durability_fn_model,  # pyright: ignore[reportPrivateUsage]
        _durability_model_fn,  # pyright: ignore[reportPrivateUsage]
        _scheduled_activity_count,  # pyright: ignore[reportPrivateUsage]
        _workflow_failure_cause,  # pyright: ignore[reportPrivateUsage]
    )


# `TemporalAgent` is deprecated in favor of `capabilities=[TemporalDurability(...)]`.
# These tests exercise the wrapper-agent path on purpose; suppress the warning here
# rather than globally in `pyproject.toml`. The `pytestmark` entry below covers warnings
# emitted *inside* test functions; the `filterwarnings` call below covers warnings emitted
# at module import time (e.g. module-level construction of `TemporalAgent`).
warnings.filterwarnings('ignore', message='`TemporalAgent` is deprecated', category=PydanticAIDeprecationWarning)

# No `xdist_group`: see `temporal_env` in `conftest.py`.
pytestmark = [
    pytest.mark.filterwarnings(
        'ignore:`TemporalAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]


# --- Durability when a model's profile can't serve the request ---


_feature_unsupported_calls: list[str] = []


def _feature_unsupported_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    _feature_unsupported_calls.append('incapable')
    return ModelResponse(parts=[TextPart('unreachable')])


def _feature_capable_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    params = info.model_request_parameters
    if params.output_tools:
        return ModelResponse(parts=[ToolCallPart(params.output_tools[0].name, {'label': 'city', 'answer': 'Paris'})])
    return ModelResponse(parts=[TextPart('{"label": "city", "answer": "Paris"}')])


def _feature_fallback_agent(
    name: str, output_type: OutputSpec[Answer], incapable_profile: ModelProfile
) -> Agent[None, Answer]:
    return Agent(
        FunctionModel(_feature_unsupported_fn, model_name='incapable', profile=incapable_profile),
        name=name,
        output_type=output_type,
        capabilities=[
            ModelFallback('capable'),
            TemporalDurability(
                # A retry policy that would retry, and no model errors listed as non-retryable: the error is still
                # never retried, as it's also a `UserError`, which every retry policy lists.
                activity_config=ActivityConfig(
                    start_to_close_timeout=timedelta(seconds=60),
                    retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
                ),
                non_retryable_model_errors=(),
                models={
                    'capable': FunctionModel(
                        _feature_capable_fn,
                        model_name='capable',
                        profile=ModelProfile(supports_json_schema_output=True),
                    )
                },
            ),
        ],
    )


_feature_fallback_agents = {
    # Refused only in the model request activity, by the concrete model's `prepare_request`.
    'native_output': _feature_fallback_agent(
        'durability_native_output_unsupported',
        NativeOutput(Answer),
        ModelProfile(supports_json_schema_output=False),
    ),
    # Refused first in the workflow, where the run resolves the inferred output mode with `TemporalModel.prepare_request`,
    # and then in the activity, when the request is attempted.
    'inferred_tool_output': _feature_fallback_agent(
        'durability_inferred_tool_output_unsupported', Answer, ModelProfile(supports_tools=False)
    ),
}


@workflow.defn
class FeatureUnsupportedFallbackWorkflow:
    @workflow.run
    async def run(self, case: str) -> tuple[str, str | None, list[str | None]]:
        result = await _feature_fallback_agents[case].run('Which city?')
        return (
            result.output.answer,
            result.response.model_name,
            [attempt.error for attempt in result.response.failed_attempts or []],
        )


@pytest.mark.parametrize('case', list(_feature_fallback_agents))
async def test_durability_fallback_moves_past_a_model_that_cant_serve_the_request(client: Client, case: str):
    """The `ModelFeatureUnsupportedError` the incapable model raises in its activity reaches the workflow as itself,
    so `ModelFallback` moves on to the next model without the activity being retried or the model being called."""
    _feature_unsupported_calls.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FeatureUnsupportedFallbackWorkflow],
        plugins=[AgentPlugin(_feature_fallback_agents[case])],
    ):
        wf = await client.start_workflow(
            FeatureUnsupportedFallbackWorkflow.run,
            args=[case],
            id=f'{FeatureUnsupportedFallbackWorkflow.__name__}-{case}',
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()

    message = (
        'Native structured output is not supported by this model.'
        if case == 'native_output'
        else 'Tool output is not supported by this model.'
    )
    assert output == ('Paris', 'capable', [f'ModelFeatureUnsupportedError: {message}'])
    # One attempt on the incapable model, which isn't retried, then the capable one.
    assert _scheduled_activity_count(history) == 2
    assert [
        event.activity_task_started_event_attributes.attempt
        for event in history.events
        if event.HasField('activity_task_started_event_attributes')
    ] == [1, 1]
    assert _feature_unsupported_calls == []


@pytest.mark.parametrize('custom_sleep', [False, True], ids=['default sleep', 'custom sleep'])
async def test_terminal_retry_timer_replays(client: Client, monkeypatch: pytest.MonkeyPatch, custom_sleep: bool):
    monkeypatch.setattr(_agent_graph, 'MAX_MODEL_REQUEST_ATTEMPTS', 2)

    async def always_wait(self: RetryOnModelErrors, *, attempt: int, delay: float) -> None:
        await _agent_graph._agent_graph_sleep(delay)  # pyright: ignore[reportPrivateUsage]
        raise RetryModelRequest()

    # Record the history as it was before terminal waits were skipped, then replay with the current code.
    with monkeypatch.context() as mp:
        mp.setattr(RetryOnModelErrors, '_retry_later', always_wait)
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[TerminalRetryWorkflow],
            activities=[finish_terminal_retry],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await client.start_workflow(
                TerminalRetryWorkflow.run, custom_sleep, id=f'terminal-retry-{uuid.uuid4()}', task_queue=TASK_QUEUE
            )
            assert 'maximum of 2 times' in await handle.result()
            history = await handle.fetch_history()

    assert sum(event.HasField('timer_started_event_attributes') for event in history.events) == 2
    restrictions = replace(SandboxRestrictions.default, disable_lazy_sys_module_passthrough=True)
    replay = await Replayer(
        workflows=[TerminalRetryWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=restrictions),
    ).replay_workflow(history)
    assert replay.replay_failure is None

    # A new run under current code keeps both timers: the wait before the last attempt and the terminal wait.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TerminalRetryWorkflow],
        activities=[finish_terminal_retry],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            TerminalRetryWorkflow.run, custom_sleep, id=f'terminal-retry-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        assert 'maximum of 2 times' in await handle.result()
        new_history = await handle.fetch_history()
    assert sum(event.HasField('timer_started_event_attributes') for event in new_history.events) == 2


_pass_calls: list[str] = []


def _fails_first_pass_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _pass_calls.append('pass_primary')
    if len(_pass_calls) == 1:
        raise ModelUnavailableError(model_name='pass_primary', message='down')
    return ModelResponse(parts=[TextPart('second pass')])


def _always_failing_pass_target_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _pass_calls.append('pass_target')
    raise ModelUnavailableError(model_name='pass_target', message='down')


passes_durable_agent = Agent(
    FunctionModel(_fails_first_pass_model_fn, model_name='pass_primary'),
    name='durability_passes_agent',
    capabilities=[
        ModelFallback('pass_target', passes=2, initial_delay=0.01),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            models={'pass_target': FunctionModel(_always_failing_pass_target_fn, model_name='pass_target')},
        ),
    ],
)


@workflow.defn
class PassesDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> tuple[str, list[tuple[str, str]]]:
        result = await passes_durable_agent.run(prompt)
        attempts = result.response.failed_attempts or []
        return result.output, [(attempt.model_name, attempt.kind) for attempt in attempts]


async def test_durability_fallback_passes_wait_on_a_durable_timer(client: Client):
    """The wait before another pass through a `ModelFallback` chain is a workflow timer, which replays deterministically.

    Each attempt in each pass is a model activity of its own.
    """
    _pass_calls.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PassesDurableAgentWorkflow],
        plugins=[AgentPlugin(passes_durable_agent)],
    ):
        wf = await client.start_workflow(
            PassesDurableAgentWorkflow.run,
            args=['hello'],
            id=PassesDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    assert output == ('second pass', [('pass_primary', 'fallback'), ('pass_target', 'fallback')])
    assert _pass_calls == ['pass_primary', 'pass_target', 'pass_primary']
    assert _scheduled_activity_count(history) == 3
    assert len([e for e in history.events if e.HasField('timer_started_event_attributes')]) == 1

    # Replaying the history makes the same activities and timer in the same order, without calling the models again.
    await Replayer(
        workflows=[PassesDurableAgentWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        plugins=[PydanticAIPlugin(), AgentPlugin(passes_durable_agent)],
    ).replay_workflow(history)
    assert _pass_calls == ['pass_primary', 'pass_target', 'pass_primary']


def _timeout_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelTimeoutError('timeout-model', 'Request timed out.', phase='read')


timeout_agent = Agent(
    FunctionModel(_timeout_model_fn),
    name='durability_timeout_error',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class ModelTimeoutWorkflow:
    @workflow.run
    async def run(self) -> str:
        try:
            return (await timeout_agent.run('hello')).output
        except ModelTimeoutError as error:
            # What a retry policy's `non_retryable_error_types` matched, on the activity failure the error rebuilt from.
            activity_error = error.__cause__
            assert isinstance(activity_error, ActivityError)
            application_error = activity_error.cause
            assert isinstance(application_error, ApplicationError)
            return f'{type(error).__name__} {error.phase} {application_error.type}'


async def test_durability_categorized_model_error_reaches_workflow_as_its_category(client: Client):
    """Workflow code catches a model activity's `ModelTimeoutError` as itself, while the retry policy sees the
    `ModelAPIError` type it saw before error categories existed."""
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[ModelTimeoutWorkflow], plugins=[AgentPlugin(timeout_agent)]
    ):
        output = await client.execute_workflow(
            ModelTimeoutWorkflow.run, id=ModelTimeoutWorkflow.__name__, task_queue=TASK_QUEUE
        )
    assert output == 'ModelTimeoutError read ModelAPIError'


# --- Model errors that `non_retryable_model_errors` stops Temporal from retrying ---

_non_retryable_attempts: list[str] = []


def _non_retryable_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    prompt = messages[0].parts[0]
    assert isinstance(prompt, UserPromptPart) and isinstance(prompt.content, str)
    _non_retryable_attempts.append(prompt.content)
    if prompt.content == 'context_window':
        raise ModelHTTPError.for_category(ModelContextWindowExceededError, status_code=400, model_name='test-model')
    if prompt.content == 'overloaded':
        raise ModelOverloadedError('test-model', 'Model is overloaded.')
    if prompt.content == 'authentication':
        raise ModelHTTPError.for_category(ModelAuthenticationError, status_code=401, model_name='test-model')
    if prompt.content == 'not_found':
        raise ModelHTTPError.for_category(ModelNotFoundError, status_code=404, model_name='test-model')
    if prompt.content == 'empty_response':
        raise ModelEmptyResponseError('test-model', 'Streamed response ended without content or tool calls')
    if prompt.content == 'invalid_response':
        raise ModelInvalidResponseError('test-model', 'Invalid response', body='<html>Bad gateway</html>')
    if prompt.content == 'quota':
        raise ModelHTTPError.for_category(ModelQuotaExceededError, status_code=402, model_name='test-model')
    if prompt.content == 'request_timeout':
        raise ModelRequestTimeout('test-model', 1.0, setting='first_event_timeout')
    raise ModelHTTPError.for_category(ModelRateLimitError, status_code=429, model_name='test-model')


non_retryable_agent = Agent(
    FunctionModel(_non_retryable_model_fn),
    name='durability_non_retryable_model_errors',
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
            non_retryable_model_errors=[
                ModelContextWindowExceededError,
                ModelUnavailableError,
                ModelAuthenticationError,
            ],
        )
    ],
)


default_non_retryable_agent = Agent(
    FunctionModel(_non_retryable_model_fn),
    name='durability_default_non_retryable_model_errors',
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        )
    ],
)


@workflow.defn
class NonRetryableModelErrorWorkflow:
    @workflow.run
    async def run(self, error_kind: str, default: bool = False) -> str:
        agent = default_non_retryable_agent if default else non_retryable_agent
        try:
            return (await agent.run(error_kind)).output
        except ModelAPIError as error:
            activity_error = error.__cause__
            assert isinstance(activity_error, ActivityError)
            application_error = activity_error.cause
            assert isinstance(application_error, ApplicationError)
            return f'{type(error).__name__} {application_error.type} non_retryable={application_error.non_retryable}'


@pytest.mark.parametrize(
    ('error_kind', 'attempts', 'expected'),
    [
        pytest.param(
            'context_window',
            1,
            'ModelContextWindowExceededError ModelHTTPError non_retryable=True',
            id='listed-category',
        ),
        pytest.param(
            'overloaded', 1, 'ModelOverloadedError ModelAPIError non_retryable=True', id='subclass-of-listed-category'
        ),
        pytest.param('rate_limit', 3, 'ModelRateLimitError ModelHTTPError non_retryable=False', id='unlisted-category'),
        pytest.param(
            'authentication',
            1,
            'ModelAuthenticationError ModelHTTPError non_retryable=True',
            id='listed-rejection-category',
        ),
        pytest.param(
            # A sibling of a listed category isn't covered by it.
            'not_found',
            3,
            'ModelNotFoundError ModelHTTPError non_retryable=False',
            id='unlisted-rejection-category',
        ),
        pytest.param(
            # An unusable response used to be a plain `UnexpectedModelBehavior`, which the framework adds to every
            # retry policy. It still reports that name, so Temporal doesn't retry it, and the workflow gets the model
            # error for a `ModelFallback` or retry capability to handle.
            'empty_response',
            1,
            'ModelEmptyResponseError UnexpectedModelBehavior non_retryable=False',
            id='empty-response',
        ),
        pytest.param(
            'invalid_response',
            1,
            'ModelInvalidResponseError UnexpectedModelBehavior non_retryable=False',
            id='invalid-response',
        ),
    ],
)
async def test_durability_non_retryable_model_errors(client: Client, error_kind: str, attempts: int, expected: str):
    """A model error that's an instance of a class in `non_retryable_model_errors` fails the activity on its first
    attempt and still reaches workflow code as its own class, with the `ApplicationError` type a retry policy saw
    before; any other model error is retried as the retry policy says."""
    _non_retryable_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[NonRetryableModelErrorWorkflow],
        plugins=[AgentPlugin(non_retryable_agent)],
    ):
        output = await client.execute_workflow(
            NonRetryableModelErrorWorkflow.run,
            args=[error_kind],
            id=f'{NonRetryableModelErrorWorkflow.__name__}_{error_kind}',
            task_queue=TASK_QUEUE,
        )
    assert output == expected
    assert _non_retryable_attempts == [error_kind] * attempts


@pytest.mark.parametrize(
    ('error_kind', 'attempts', 'expected'),
    [
        pytest.param(
            'context_window',
            1,
            'ModelContextWindowExceededError ModelHTTPError non_retryable=True',
            id='context-window',
        ),
        pytest.param(
            'authentication', 1, 'ModelAuthenticationError ModelHTTPError non_retryable=True', id='authentication'
        ),
        pytest.param('not_found', 1, 'ModelNotFoundError ModelHTTPError non_retryable=True', id='not-found'),
        pytest.param('quota', 1, 'ModelQuotaExceededError ModelHTTPError non_retryable=True', id='quota'),
        pytest.param('request_timeout', 1, 'ModelRequestTimeout ModelRequestTimeout non_retryable=True', id='timeout'),
        pytest.param('rate_limit', 3, 'ModelRateLimitError ModelHTTPError non_retryable=False', id='rate-limit'),
        pytest.param('overloaded', 3, 'ModelOverloadedError ModelAPIError non_retryable=False', id='overloaded'),
    ],
)
async def test_durability_default_non_retryable_model_errors(
    client: Client, error_kind: str, attempts: int, expected: str
):
    """By default, a model error another attempt can't fix (a rejected request, an exhausted quota, or a request that
    ran out of its deadline) fails the activity on its first attempt, while a transient one is retried as the retry
    policy says."""
    _non_retryable_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[NonRetryableModelErrorWorkflow],
        plugins=[AgentPlugin(default_non_retryable_agent)],
    ):
        output = await client.execute_workflow(
            NonRetryableModelErrorWorkflow.run,
            args=[error_kind, True],
            id=f'{NonRetryableModelErrorWorkflow.__name__}_default_{error_kind}',
            task_queue=TASK_QUEUE,
        )
    assert output == expected
    assert _non_retryable_attempts == [error_kind] * attempts


# --- A model error's `retry_after` is the delay before Temporal's next attempt ---

_retry_after_attempts: list[float] = []


def _retry_after_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    prompt = messages[0].parts[0]
    assert isinstance(prompt, UserPromptPart) and isinstance(prompt.content, str)
    _retry_after_attempts.append(time.monotonic())
    raise ModelHTTPError.for_category(
        ModelRateLimitError, status_code=429, model_name='test-model', retry_after=float(prompt.content)
    )


def _retry_after_agent(name: str, retry_policy: RetryPolicy) -> Agent[None, str]:
    return Agent(
        FunctionModel(_retry_after_model_fn),
        name=name,
        capabilities=[
            TemporalDurability(
                activity_config=ActivityConfig(start_to_close_timeout=timedelta(seconds=60), retry_policy=retry_policy)
            )
        ],
    )


# The retry policy's own backoff would wait 30 seconds before the second attempt.
retry_after_agent = _retry_after_agent(
    'durability_retry_after', RetryPolicy(maximum_attempts=2, initial_interval=timedelta(seconds=30))
)


# `maximum_interval` caps the delay a provider asks for.
capped_retry_after_agent = _retry_after_agent(
    'durability_capped_retry_after',
    RetryPolicy(
        maximum_attempts=2, initial_interval=timedelta(milliseconds=10), maximum_interval=timedelta(milliseconds=100)
    ),
)


@workflow.defn
class RetryAfterWorkflow:
    @workflow.run
    async def run(self, capped: bool, retry_after: str) -> str:
        agent = capped_retry_after_agent if capped else retry_after_agent
        try:
            return (await agent.run(retry_after)).output
        except ModelRateLimitError as error:
            activity_error = error.__cause__
            assert isinstance(activity_error, ActivityError)
            application_error = activity_error.cause
            assert isinstance(application_error, ApplicationError)
            return f'{error.retry_after} {application_error.next_retry_delay}'


@pytest.mark.parametrize(
    ('capped', 'retry_after', 'expected'),
    [
        pytest.param(False, '0.05', '0.05 0:00:00.050000', id='retry-after'),
        # Too large for a `timedelta`, which the cap keeps from failing the conversion.
        pytest.param(True, '1e15', '1000000000000000.0 0:00:00.100000', id='capped-at-maximum-interval'),
    ],
)
async def test_durability_model_error_retry_after_delays_next_attempt(
    client: Client, capped: bool, retry_after: str, expected: str
):
    """Temporal waits a model error's `retry_after`, up to the retry policy's `maximum_interval`, before attempting
    the model request again, rather than the retry policy's backoff, and the workflow still receives the error as its
    own class."""
    _retry_after_attempts.clear()
    agent = capped_retry_after_agent if capped else retry_after_agent
    async with Worker(client, task_queue=TASK_QUEUE, workflows=[RetryAfterWorkflow], plugins=[AgentPlugin(agent)]):
        output = await client.execute_workflow(
            RetryAfterWorkflow.run,
            args=[capped, retry_after],
            id=f'{RetryAfterWorkflow.__name__}_{capped}',
            task_queue=TASK_QUEUE,
        )
    assert output == expected
    assert len(_retry_after_attempts) == 2
    # Well before the 30-second backoff of the uncapped policy, and well before the requested delay of the capped one.
    assert _retry_after_attempts[1] - _retry_after_attempts[0] < 10


_fallback_retry_after_attempts: list[float] = []


def _fallback_rate_limited_fn(retry_after: float) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if retry_after == 0.05:
            _fallback_retry_after_attempts.append(time.monotonic())
        raise ModelHTTPError.for_category(
            ModelRateLimitError, status_code=429, model_name='test-model', retry_after=retry_after
        )

    return model_fn


# Both models are rate-limited; the retry policy's own backoff would wait 30 seconds before the second attempt.
fallback_retry_after_agent = Agent(
    FallbackModel(FunctionModel(_fallback_rate_limited_fn(0.2)), FunctionModel(_fallback_rate_limited_fn(0.05))),
    name='durability_fallback_retry_after',
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=2, initial_interval=timedelta(seconds=30)),
            )
        )
    ],
)


@workflow.defn
class FallbackRetryAfterWorkflow:
    @workflow.run
    async def run(self) -> str:
        try:
            return (await fallback_retry_after_agent.run('hi')).output
        except Exception as error:
            cause: BaseException | None = error
            while cause is not None and not isinstance(cause, ApplicationError):
                cause = cause.__cause__
            assert isinstance(cause, ApplicationError)
            return f'{cause.type} {cause.next_retry_delay}'


async def test_durability_fallback_group_waits_the_shortest_retry_after(client: Client):
    """When every model in a `FallbackModel` chain asked for a wait, Temporal waits the shortest of them before
    attempting the model request again, rather than the retry policy's backoff."""
    _fallback_retry_after_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FallbackRetryAfterWorkflow],
        plugins=[AgentPlugin(fallback_retry_after_agent)],
    ):
        output = await client.execute_workflow(
            FallbackRetryAfterWorkflow.run, id=FallbackRetryAfterWorkflow.__name__, task_queue=TASK_QUEUE
        )
    assert output == 'FallbackExceptionGroup 0:00:00.050000'
    assert len(_fallback_retry_after_attempts) == 2
    # Well before the policy's 30-second backoff.
    assert _fallback_retry_after_attempts[1] - _fallback_retry_after_attempts[0] < 10


# --- Subclasses of the framework's non-retryable errors aren't retried either ---


class _AppConfigError(UserError):
    """An application's own `UserError`, which a retry policy can't name in advance."""


_subclass_attempts: list[str] = []


def _raise_framework_error(kind: str) -> None:
    _subclass_attempts.append(kind)
    if kind == 'unexpected_model_behavior':
        raise UnexpectedModelBehavior('Unexpected response.')
    if kind == 'content_filter':
        raise ContentFilterError('Content filter triggered.')
    if kind == 'incomplete_tool_call':
        raise IncompleteToolCall('Token limit exceeded while generating a tool call.')
    raise _AppConfigError('The app is misconfigured.')


def _subclass_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    prompt = messages[0].parts[0]
    assert isinstance(prompt, UserPromptPart) and isinstance(prompt.content, str)
    kind, _, where = prompt.content.partition(':')
    if where == 'model':
        _raise_framework_error(kind)
    return ModelResponse(parts=[ToolCallPart('raise_framework_error', {'kind': kind})])


def raise_framework_error(kind: str) -> str:
    _raise_framework_error(kind)
    return 'unreachable'  # pragma: no cover


subclass_error_agent = Agent(
    FunctionModel(_subclass_model_fn),
    name='durability_non_retryable_subclasses',
    toolsets=[FunctionToolset(tools=[raise_framework_error], id='subclass_toolset')],
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        )
    ],
)


@workflow.defn
class NonRetryableSubclassWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        try:
            return (await subclass_error_agent.run(prompt)).output
        except ActivityError as error:
            application_error = error.cause
            assert isinstance(application_error, ApplicationError)
            return f'{application_error.type}: {application_error.message}'


@pytest.mark.parametrize('where', ['model', 'tool'])
@pytest.mark.parametrize(
    ('kind', 'error_type', 'message'),
    [
        pytest.param('unexpected_model_behavior', 'UnexpectedModelBehavior', 'Unexpected response.', id='listed-class'),
        pytest.param(
            'content_filter', 'ContentFilterError', 'Content filter triggered.', id='unexpected-model-behavior-subclass'
        ),
        pytest.param(
            'incomplete_tool_call',
            'IncompleteToolCall',
            'Token limit exceeded while generating a tool call.',
            id='incomplete-tool-call',
        ),
        pytest.param('app_config', '_AppConfigError', 'The app is misconfigured.', id='user-error-subclass'),
    ],
)
async def test_durability_non_retryable_error_subclasses(
    client: Client, where: str, kind: str, error_type: str, message: str
):
    """An activity that raises a subclass of an error the retry policy lists as non-retryable, like a
    `ContentFilterError` or an application's own `UserError`, fails on its first attempt, as the listed class does.

    Temporal's `non_retryable_error_types` matches the error's exact type name, which a subclass doesn't have. The
    error keeps its own type name and message.
    """
    _subclass_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[NonRetryableSubclassWorkflow],
        plugins=[AgentPlugin(subclass_error_agent)],
    ):
        output = await client.execute_workflow(
            NonRetryableSubclassWorkflow.run,
            args=[f'{kind}:{where}'],
            id=f'{NonRetryableSubclassWorkflow.__name__}_{kind}_{where}',
            task_queue=TASK_QUEUE,
        )
    assert output == f'{error_type}: {message}'
    assert _subclass_attempts == [kind]


# --- A usage limit a tool's delegate trips inside its activity isn't retried ---


_delegation_attempts: list[str] = []


_delegate_agent = Agent(TestModel(), name='durability_usage_limit_delegate')


async def delegate(ctx: RunContext[None], query: str) -> str:
    _delegation_attempts.append(query)
    return (await _delegate_agent.run(query, usage=ctx.usage, usage_limits=ctx.usage_limits)).output


def _delegating_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('delegate', {'query': 'pydantic'})])


delegating_agent = Agent(
    FunctionModel(_delegating_model_fn),
    name='durability_delegated_usage_limit',
    deps_type=type(None),
    toolsets=[FunctionToolset(tools=[delegate], id='delegate_toolset')],
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        )
    ],
)


@workflow.defn
class DelegatedUsageLimitWorkflow:
    @workflow.run
    async def run(self) -> str:
        try:
            return (await delegating_agent.run('search', usage_limits=UsageLimits(request_limit=1))).output
        except ActivityError as error:
            application_error = error.cause
            assert isinstance(application_error, ApplicationError)
            return f'{application_error.type}: {application_error.message}'


async def test_durability_delegated_usage_limit_is_not_retried(client: Client):
    """A tool that delegates with the run's `usage` and `usage_limits` trips the limit inside its activity, which
    fails on its first attempt: every retry would check the limit against the same usage.
    """
    _delegation_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DelegatedUsageLimitWorkflow],
        plugins=[AgentPlugin(delegating_agent)],
    ):
        output = await client.execute_workflow(
            DelegatedUsageLimitWorkflow.run, id=DelegatedUsageLimitWorkflow.__name__, task_queue=TASK_QUEUE
        )
    assert output == snapshot(
        'UsageLimitExceeded: The next request would exceed the request_limit of 1. Consider raising the limit, '
        'or see the docs on usage limits for budget-aware patterns: '
        'https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits'
    )
    assert _delegation_attempts == ['pydantic']


# --- A usage limit the `XSearch` fallback subagent trips inside its activity isn't retried ---


_x_search_fallback_attempts: list[str | None] = []


def _x_search_fallback_model(ctx: RunContext[None]) -> Model:
    _x_search_fallback_attempts.append(ctx.tool_name)
    return TestModel(profile=ModelProfile(supported_native_tools=frozenset({XSearchTool})))


def _x_search_calling_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('x_search', {'query': 'pydantic'})])


x_search_fallback_agent = Agent(
    FunctionModel(_x_search_calling_model_fn, profile=ModelProfile(supported_native_tools=frozenset())),
    name='durability_x_search_fallback_usage_limit',
    deps_type=type(None),
    capabilities=[
        XSearch(fallback_subagent_model=_x_search_fallback_model),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        ),
    ],
)


@workflow.defn
class XSearchFallbackUsageLimitWorkflow:
    @workflow.run
    async def run(self) -> str:
        try:
            return (await x_search_fallback_agent.run('search', usage_limits=UsageLimits(request_limit=1))).output
        except ActivityError as error:
            application_error = error.cause
            assert isinstance(application_error, ApplicationError)
            non_retryable = error.retry_state is RetryState.NON_RETRYABLE_FAILURE
            return f'{application_error.type} (non-retryable: {non_retryable}): {application_error.message}'


async def test_durability_x_search_fallback_usage_limit_is_not_retried(client: Client):
    """The `XSearch` fallback subagent runs under the run's usage limits, so a limit the run has used up stops the
    subagent before its first request, inside the tool's activity. The activity fails on its first attempt.
    """
    _x_search_fallback_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[XSearchFallbackUsageLimitWorkflow],
        plugins=[AgentPlugin(x_search_fallback_agent)],
    ):
        output = await client.execute_workflow(
            XSearchFallbackUsageLimitWorkflow.run, id=XSearchFallbackUsageLimitWorkflow.__name__, task_queue=TASK_QUEUE
        )
    assert output == snapshot(
        'UsageLimitExceeded (non-retryable: True): The next request would exceed the request_limit of 1. '
        'Consider raising the limit, or see the docs on usage limits for budget-aware patterns: '
        'https://pydantic.dev/docs/ai/core-concepts/agent/#usage-limits'
    )
    assert _x_search_fallback_attempts == ['x_search']


_expired_batch_status_checks: list[str] = []


class _ExpiredBatchTestModel(SlowBatchTestModel):
    async def batch_status(self, batch: Batch) -> Batch:
        _expired_batch_status_checks.append(batch.id)
        raise ModelHTTPError(404, self.model_name, body={'error': 'not found'})


expired_batch_agent = Agent(
    _ExpiredBatchTestModel(),
    name='durability_expired_batch',
    capabilities=[
        BatchModelRequests(**FAST_BATCH_SETTINGS),
        TemporalDurability(
            model_activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        ),
    ],
)


@workflow.defn
class ExpiredBatchWorkflow:
    @workflow.run
    async def run(self, messages: list[ModelMessage]) -> str:
        return (await expired_batch_agent.run(message_history=messages)).output


async def test_durability_expired_batch_is_not_retried(client: Client):
    """Resuming a run whose pending batch the provider no longer has fails the model activity on its first attempt:
    every retry would check the same batch.

    The batch API is the in-memory `SlowBatchTestModel` rather than a recording, since recording an expired batch
    needs one that has outlived the provider's retention period.
    """
    _expired_batch_status_checks.clear()
    request = ModelRequest(parts=[UserPromptPart(content='go')])
    # Batched before the run, for example by another process.
    pending = (
        await BatchPool(**FAST_BATCH_SETTINGS)
        .wrap(SlowBatchTestModel())
        .request([request], None, ModelRequestParameters())
    )
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ExpiredBatchWorkflow],
        plugins=[AgentPlugin(expired_batch_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                ExpiredBatchWorkflow.run,
                args=[[request, pending]],
                id=ExpiredBatchWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
    activity_error = exc_info.value.cause
    assert isinstance(activity_error, ActivityError)
    assert activity_error.retry_state == RetryState.NON_RETRYABLE_FAILURE
    application_error = activity_error.cause
    assert isinstance(application_error, ApplicationError)
    (batch_id,) = _expired_batch_status_checks
    assert application_error.type == 'SuspendedResponseExpired'
    assert application_error.message == (
        f"Batch {batch_id!r} could not be checked because 'test' no longer has it or its results: "
        'providers keep them for a limited time, and only for the project or workspace that created them.'
    )


_pausing_model_fresh_starts = 0


async def _pauses_forever_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Keeps pausing its response, each segment taking more than half of the `request_timeout` below.

    Only its first fresh request is served: after that it is unavailable, so the fallback moves on.
    """
    global _pausing_model_fresh_starts
    last = messages[-1]
    segment = len(last.parts) if isinstance(last, ModelResponse) and last.state == 'suspended' else 0
    if segment == 0:
        _pausing_model_fresh_starts += 1
        if _pausing_model_fresh_starts > 1:
            raise ModelAPIError('pauses', 'unavailable')
    await asyncio.sleep(0.15)
    return ModelResponse(
        parts=[TextPart(f'segment {segment}. ')], provider_response_id=f'segment-{segment}', state='suspended'
    )


def _fallback_answer_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('fallback answer')])


fallback_continuation_agent = Agent(
    FallbackModel(
        FunctionModel(_pauses_forever_fn, model_name='pauses'),
        FunctionModel(_fallback_answer_fn, model_name='fallback'),
    ),
    name='durability_fallback_continuation',
    deps_type=type(None),
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    model_settings={'request_timeout': 0.25},
)


@workflow.defn
class FallbackContinuationWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        result = await fallback_continuation_agent.run('hello')
        response = result.all_messages()[-1]
        assert isinstance(response, ModelResponse)
        return [
            result.output,
            *(
                f'{attempt.model_name}: {(attempt.error or "").split(":")[0]}'
                for attempt in response.failed_attempts or []
            ),
        ]


@pytest.mark.moves_cache_prefix(reason=FALLBACK_REWINDS)
async def test_durability_fallback_continuation_keeps_its_deadline_across_activities(client: Client):
    """A `FallbackModel` runs inside each continuation segment's activity, and the deadline of the model it picked
    carries over from one activity to the next: the second segment times out, and the fallback answers."""
    global _pausing_model_fresh_starts
    _pausing_model_fresh_starts = 0
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FallbackContinuationWorkflow],
        plugins=[AgentPlugin(fallback_continuation_agent)],
    ):
        output = await client.execute_workflow(
            FallbackContinuationWorkflow.run,
            id=FallbackContinuationWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert output == snapshot(['fallback answer', 'pauses: ModelRequestTimeout', 'pauses: ModelAPIError'])


# --- Run deadline (`timeout=`) ---


_deadline_seen: list[tuple[datetime | None, datetime | None]] = []


_deadline_sub_agent = Agent(TestModel(), name='durability_deadline_sub_agent')


@_deadline_sub_agent.tool
def _record_sub_agent_deadline(ctx: RunContext[object]) -> str:
    _deadline_seen.append((None, ctx.deadline))
    return 'ok'


async def record_deadline(ctx: RunContext[object]) -> str:
    # An agent run from a tool inherits the run's deadline, even inside an activity.
    await _deadline_sub_agent.run('sub')
    _deadline_seen.append((ctx.deadline, None))
    return 'ok'


def _deadline_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    if returns < 2:
        return ModelResponse(
            parts=[ToolCallPart(tool_name='record_deadline', args='{}', tool_call_id=f'call-{returns}')]
        )
    return ModelResponse(parts=[TextPart(content='done')])


_deadline_agent = Agent(
    FunctionModel(_deadline_model_fn),
    name='durability_deadline',
    toolsets=[FunctionToolset(tools=[record_deadline], id='deadline')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DeadlineWorkflow:
    @workflow.run
    async def run(self, timeout: float) -> list[str]:
        start = workflow.now()
        result = await _deadline_agent.run('Hello', timeout=timeout)
        return [result.output, start.isoformat()]


async def test_durability_deadline_survives_replay(client: Client):
    """The deadline comes from `workflow.now()`, so every replay of the workflow computes the same one.

    With workflow caching off, the worker replays the workflow from history for each activity result.
    """
    _deadline_seen.clear()
    timeout = 3600
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DeadlineWorkflow],
        plugins=[AgentPlugin(_deadline_agent)],
        max_cached_workflows=0,
    ):
        handle = await client.start_workflow(
            DeadlineWorkflow.run, args=[timeout], id=f'deadline-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        output, start = await handle.result()
    assert output == 'done'
    deadline = datetime.fromisoformat(start) + timedelta(seconds=timeout)
    # Each tool activity sees the deadline, and so does the agent it runs.
    assert sorted(_deadline_seen, key=lambda seen: seen[0] is None) == [
        (deadline, None),
        (deadline, None),
        (None, deadline),
        (None, deadline),
    ]


_selection_seen: list[tuple[int, str | None, str | None, str | None]] = []


def _record_selection(ctx: ModelSelectionContext[object]) -> Model:
    deadline = ctx.deadline.isoformat() if ctx.deadline is not None else None
    _selection_seen.append((ctx.run_step, ctx.run_id, ctx.conversation_id, deadline))
    assert ctx.model is not None
    return ctx.model


_selection_agent = Agent(
    FunctionModel(_deadline_model_fn),
    name='durability_selection_run_fields',
    toolsets=[FunctionToolset(tools=[record_deadline], id='deadline')],
    capabilities=[SelectModel(_record_selection), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class SelectionRunFieldsWorkflow:
    @workflow.run
    async def run(self, timeout: float) -> tuple[list[tuple[int, str | None, str | None, str | None]], list[str]]:
        # The selector runs in the workflow, so each replay records its selections afresh.
        _selection_seen.clear()
        start = workflow.now()
        result = await _selection_agent.run('Hello', timeout=timeout)
        return list(_selection_seen), [result.run_id, result.conversation_id, start.isoformat()]


async def test_durability_selector_sees_run_ids_and_deadline(client: Client):
    """A model selector in the workflow sees the run's replay-stable IDs and deadline on every step.

    Step one is selected during run setup and later steps in the graph; with workflow caching off, every
    activity result replays the workflow, and each replay selects with the same values.
    """
    timeout = 3600
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SelectionRunFieldsWorkflow],
        plugins=[AgentPlugin(_selection_agent)],
        max_cached_workflows=0,
    ):
        workflow_id = f'selection-run-fields-{uuid.uuid4()}'
        handle = await client.start_workflow(
            SelectionRunFieldsWorkflow.run, args=[timeout], id=workflow_id, task_queue=TASK_QUEUE
        )
        selections, (run_id, conversation_id, start) = await handle.result()
    deadline = (datetime.fromisoformat(start) + timedelta(seconds=timeout)).isoformat()
    assert run_id.startswith(f'{handle.result_run_id}:')
    assert [tuple(selection) for selection in selections] == [
        (step, run_id, conversation_id, deadline) for step in (1, 2, 3)
    ]


async def slow_deadline_tool() -> str:
    await asyncio.sleep(30)
    return 'never reached'  # pragma: no cover


def _call_slow_deadline_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name='slow_deadline_tool', args='{}', tool_call_id='call-slow')])


_timed_out_agent = Agent(
    FunctionModel(_call_slow_deadline_tool),
    name='durability_timed_out',
    toolsets=[FunctionToolset(tools=[slow_deadline_tool], id='slow_deadline')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class TimedOutWorkflow:
    @workflow.run
    async def run(self, timeout: float) -> list[str]:
        try:
            await _timed_out_agent.run('Hello', timeout=timeout)
        except RunTimedOut as exc:
            return [type(message).__name__ for message in exc.all_messages()]
        return []  # pragma: no cover


async def test_durability_timeout_fires_as_workflow_timer_and_replays(client: Client):
    """Expiry inside a workflow uses a workflow timer and replays deterministically.

    How far the run gets before the timer fires depends on activity scheduling, so this asserts only that the
    run timed out; the partial state a timed-out run keeps is covered by `test_run_timeout.py`.
    """
    workflow_id = f'timed-out-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TimedOutWorkflow],
        plugins=[AgentPlugin(_timed_out_agent)],
    ):
        handle = await client.start_workflow(TimedOutWorkflow.run, args=[0.2], id=workflow_id, task_queue=TASK_QUEUE)
        messages = await handle.result()
    # The run timed out, with at least its prompt recorded, wherever it was when the timer fired.
    assert messages[0] == 'ModelRequest'

    history = await handle.fetch_history()
    assert any(event.HasField('timer_fired_event_attributes') for event in history.events)
    replay = await Replayer(workflows=[TimedOutWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    assert replay.replay_failure is None


def test_durability_requires_model():
    """TemporalDurability raises UserError when the agent has no model at all."""
    durability = TemporalDurability()
    with pytest.raises(UserError, match='needs to have a `model`'):
        Agent(name='test', capabilities=[durability])


def test_durability_rejects_default_model_key():
    """TemporalDurability raises UserError when 'default' is used in the models dict."""
    with pytest.raises(UserError, match="'default' is reserved"):
        Agent(
            _durability_fn_model,
            name='test',
            capabilities=[TemporalDurability(models={'default': _durability_fn_model})],
        )


# --- Model registry ---


def test_durability_find_model_id_by_identity():
    """_find_model_id matches models by identity."""
    m1 = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content='hi')]))
    m2 = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content='hi')]))
    agent = Agent(m1, name='test', capabilities=[TemporalDurability(models={'alt': m2})])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    assert bound._find_model_id(m1) is None  # default → None  # pyright: ignore[reportPrivateUsage]
    assert bound._find_model_id(m2) == 'alt'  # pyright: ignore[reportPrivateUsage]


def test_durability_find_model_id_prefers_registered_wrapper_identity():
    """Temporal preserves a registered wrapper's alias before considering its inner model."""
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content='bare')]))
    wrapped = WrapperModel(model)
    agent = Agent(model, name='test', capabilities=[TemporalDurability(models={'wrapped': wrapped})])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    assert bound._find_model_id(wrapped) == 'wrapped'  # pyright: ignore[reportPrivateUsage]
    # An unregistered wrapper (e.g. a user-built `InstrumentedModel`) around a registered
    # wrapper peels off to the shallowest registered match instead of collapsing to the default.
    assert bound._find_model_id(WrapperModel(wrapped)) == 'wrapped'  # pyright: ignore[reportPrivateUsage]
    # An unregistered wrapper around the bare default still takes the default's fast path.
    assert bound._find_model_id(WrapperModel(model)) is None  # pyright: ignore[reportPrivateUsage]


def test_durability_find_model_id_does_not_unwrap_registered_wrappers():
    """A registered wrapper's identity holds at its registered depth.

    Its bare inner model must not inherit the wrapper's alias — the activity would rebuild the
    wrapper and add behavior the request never had — so the bare model counts as unregistered.
    """
    default = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content='default')]))
    inner = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content='inner')]))
    agent = Agent(default, name='test', capabilities=[TemporalDurability(models={'wrapped_alt': WrapperModel(inner)})])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    with pytest.raises(UserError, match='was not registered with `TemporalDurability`'):
        bound._find_model_id(inner)  # pyright: ignore[reportPrivateUsage]


def test_durability_custom_retry_policy_keeps_non_retryable_errors():
    """A caller-supplied `retry_policy` must not drop the framework's non-retryable errors.

    A `retry_policy` in `model_activity_config` or a per-toolset config would otherwise
    replace the normalized base policy wholesale, letting a `UserError` or a
    continuation-ceiling `UnexpectedModelBehavior` retry the whole (paid) segment.
    """
    toolset = FunctionToolset[None](id='my_toolset')

    async def my_tool() -> str:
        return 'ok'  # pragma: no cover

    toolset.add_function(my_tool)

    durability = TemporalDurability(
        model_activity_config=ActivityConfig(retry_policy=RetryPolicy(non_retryable_error_types=['ModelError'])),
        toolset_activity_config={
            'my_toolset': ActivityConfig(retry_policy=RetryPolicy(non_retryable_error_types=['ToolError'])),
        },
    )
    agent = Agent(
        _durability_fn_model,
        name='custom_retry_agent',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[durability],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None

    model_retry = bound._model_activity_config.get('retry_policy')  # pyright: ignore[reportPrivateUsage]
    assert model_retry is not None
    assert model_retry.non_retryable_error_types == [
        'ModelError',
        'UserError',
        'PydanticUserError',
        'UnexpectedModelBehavior',
        'UsageLimitExceeded',
        'SuspendedResponseExpired',
        'WorkspaceTimeoutError',
        'WorkspaceOutputLimitError',
        'WorkspaceReadOnlyError',
        'WorkspaceUnavailableError',
        'PayloadsTooLarge',
        'PayloadSizeError',
    ]

    toolset_wrapper = bound._toolsets_by_id['my_toolset']  # pyright: ignore[reportPrivateUsage]
    assert isinstance(toolset_wrapper, TemporalFunctionToolset)
    assert toolset_wrapper.durable_config is not None
    toolset_retry = toolset_wrapper.durable_config.get('retry_policy')
    assert toolset_retry is not None
    assert toolset_retry.non_retryable_error_types == [
        'ToolError',
        'UserError',
        'PydanticUserError',
        'UnexpectedModelBehavior',
        'UsageLimitExceeded',
        'SuspendedResponseExpired',
        'WorkspaceTimeoutError',
        'WorkspaceOutputLimitError',
        'WorkspaceReadOnlyError',
        'WorkspaceUnavailableError',
        'PayloadsTooLarge',
        'PayloadSizeError',
    ]


def test_durability_activity_config_tolerates_unschemable_annotations(monkeypatch: pytest.MonkeyPatch):
    """A new `ActivityConfig` key Pydantic can't schema must not break module import.

    temporalio 1.34 added `event_groups: Sequence[EventGroup] | None` to `ActivityConfig`
    (#9572), which made the module-level `TypeAdapter(_ValidatedActivityConfig)` build raise
    `PydanticSchemaGenerationError` at import. The locked temporalio predates that key, so this
    test imports the production module under an isolated name so the test does not replace
    class identities held by already-imported Temporal integration modules.
    """

    class _EventGroup:
        """Stands in for a temporalio type Pydantic has no schema for."""

    source_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
        Agent(_durability_fn_model, name='activity_registration_source', deps_type=type(None))
    )
    sentinel_activity: Callable[..., object] = source_agent.temporal_activities[0]

    class _CustomTemporalToolset(TemporalWrapperToolset[None]):
        @property
        def temporal_activities(self) -> list[Callable[..., object]]:
            return [sentinel_activity]

    def temporalize_toolset(
        toolset: AbstractToolset[None],
        activity_name_prefix: str,
        activity_config: ActivityConfig,
        tool_activity_config: dict[str, ActivityConfig | Literal[False]],
        deps_type: type[None],
        run_context_type: type[TemporalRunContext[None]],
        agent: object | None,
    ) -> AbstractToolset[None]:
        return _CustomTemporalToolset(toolset)

    existing_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
        Agent(
            _durability_fn_model,
            name='unschemable_before_import',
            deps_type=type(None),
            toolsets=[FunctionToolset[None](id='custom')],
        ),
        temporalize_toolset_func=temporalize_toolset,
    )
    assert sentinel_activity in existing_agent.temporal_activities

    annotations = dict(ActivityConfig.__annotations__)
    annotations['event_groups'] = Sequence[_EventGroup] | None
    with monkeypatch.context() as import_patch:
        import_patch.setattr(ActivityConfig, '__annotations__', annotations)
        module_name = f'{temporal_toolset.__name__}__unschemable_test'
        module_spec = importlib.util.spec_from_file_location(module_name, temporal_toolset.__file__)
        assert module_spec is not None
        assert module_spec.loader is not None
        imported_module = importlib.util.module_from_spec(module_spec)
        import_patch.setitem(sys.modules, module_name, imported_module)
        module_spec.loader.exec_module(imported_module)
        validate_activity_config: Callable[[ActivityConfig, str], ActivityConfig] = (
            imported_module.validate_activity_config
        )

        # The import must complete with the plain-class annotation while validation stays strict.
        with pytest.raises(UserError, match='unknown_key'):
            validate_activity_config(cast(ActivityConfig, {'unknown_key': 1}), 'activity_config')

        with pytest.raises(UserError, match='event_groups'):
            validate_activity_config(cast(ActivityConfig, {'event_groups': [object()]}), 'activity_config')

        # The unschemable type passes through while an ISO duration keeps its coercion.
        event_group = _EventGroup()
        config = validate_activity_config(
            cast(ActivityConfig, {'start_to_close_timeout': 'PT5M', 'event_groups': [event_group]}),
            'activity_config',
        )
        expected_config: dict[str, object] = {
            'start_to_close_timeout': timedelta(minutes=5),
            'event_groups': [event_group],
        }
        assert config == expected_config

    # A new agent still registers custom wrapper activities after the import check restores SDK state.
    custom_agent = TemporalAgent(  # pyright: ignore[reportDeprecated]
        Agent(
            _durability_fn_model,
            name='unschemable_after_import',
            deps_type=type(None),
            toolsets=[FunctionToolset[None](id='custom')],
        ),
        temporalize_toolset_func=temporalize_toolset,
    )
    assert sentinel_activity in custom_agent.temporal_activities
    # Both of each agent's toolsets return the same sentinel, which the plugin registers once.
    assert AgentPlugin(custom_agent).configure_worker({}) == {
        'activities': list(dict.fromkeys(custom_agent.temporal_activities)),
        'workflows': [],
    }
    assert AgentPlugin(existing_agent).configure_worker({}) == {
        'activities': list(dict.fromkeys(existing_agent.temporal_activities)),
        'workflows': [],
    }


async def test_durability_resolve_model_id_uses_models_registry():
    """resolve_model_id maps a registered model-id string to its registered Model instance."""
    primary = FunctionModel(_durability_model_fn, model_name='primary')
    alt = FunctionModel(_durability_model_fn, model_name='alt')

    durability = TemporalDurability(models={'alt': alt}, activity_config=BASE_ACTIVITY_CONFIG)
    agent = Agent(primary, name='resolve_registry_test', capabilities=[durability])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    resolution_ctx = ModelResolutionContext[Any](agent=agent, deps=None)

    # String matches a registered model → returns that exact instance.
    assert await bound.resolve_model_id(resolution_ctx, model_id='alt') is alt

    # String not in registry → defer (None) so the default `infer_model` flow — or a
    # user's `ResolveModelId` capability — handles it, and so an exception raised by a
    # user resolver is never masked by this capability's backstop.
    assert await bound.resolve_model_id(resolution_ctx, model_id='test') is None


async def test_durability_default_string_registered_in_models_becomes_default():
    """A `models=` key equal to the agent's raw default model string supplies the default instance.

    The user explicitly mapped that string to an instance, so binding uses it as `'default'`
    (rather than building an orphaned one via `infer_model`), and run-time resolution of the
    default string returns the same instance — keeping the identity match that gives the
    default the `model_id=None` fast path across the activity boundary.
    """
    custom = FunctionModel(_durability_model_fn, model_name='custom-default')
    durability = TemporalDurability(models={'test': custom}, activity_config=BASE_ACTIVITY_CONFIG)
    agent = Agent('test', name='default_collision_test', capabilities=[durability])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None

    assert await bound.resolve_model_id(ModelResolutionContext(agent=agent, deps=None), model_id='test') is custom
    assert bound._find_model_id(custom) is None  # identity-matches 'default'  # pyright: ignore[reportPrivateUsage]


async def test_durability_default_string_not_in_models_defers_to_resolution_chain():
    """A plain string default isn't resolved at bind time — it defers to run-time resolution.

    Building the default eagerly here could construct the wrong provider — with its
    authentication/configuration side effects — before a sibling `ResolveModelId` gets to
    reinterpret the string, so no `'default'` is registered and the raw string re-resolves
    through the capability chain (or `infer_model`) on the worker.
    """
    durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)
    agent = Agent('test', name='default_defers_test', capabilities=[durability])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None

    # No concrete default was built at bind time, so the registry is empty and resolving the
    # default string defers (`None`) to the chain / `infer_model` rather than a pre-built instance.
    assert bound._models_by_id == {}  # pyright: ignore[reportPrivateUsage]
    assert await bound.resolve_model_id(ModelResolutionContext(agent=agent, deps=None), model_id='test') is None


# --- Per-run capabilities in a real workflow ---


@dataclass
class _PerRunInstructions(AbstractCapability[object]):
    def get_instructions(self) -> str:
        return 'Answer in French.'


_per_run_instructions_agent = Agent(
    FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(info.instructions or '')])),
    name='per_run_instructions',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class PerRunInstructionsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _per_run_instructions_agent.run(prompt, capabilities=[_PerRunInstructions()])
        return result.output


async def test_per_run_instructions_reach_the_model_activity(client: Client):
    """A per-run capability that adds only instructions runs in a real workflow, and the model activity sees them."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PerRunInstructionsWorkflow],
        plugins=[AgentPlugin(_per_run_instructions_agent)],
    ):
        output = await client.execute_workflow(
            PerRunInstructionsWorkflow.run,
            args=['hello'],
            id='PerRunInstructionsWorkflow',
            task_queue=TASK_QUEUE,
        )
    assert output == 'Answer in French.'


# --- Multi-model selection by ID ---

_durability_model_1 = TestModel(custom_output_text='Response from model 1')


_durability_model_2 = TestModel(custom_output_text='Response from model 2')


_durability_model_3 = TestModel(custom_output_text='Response from model 3')


_durability_multi_model_agent = Agent(
    _durability_model_1,
    name='durability_multi_model_agent',
    capabilities=[
        TemporalDurability(
            models={
                'model_2': _durability_model_2,
                'model_3': _durability_model_3,
            },
            activity_config=BASE_ACTIVITY_CONFIG,
        )
    ],
)


@workflow.defn
class DurabilityMultiModelWorkflow:
    @workflow.run
    async def run(self, prompt: str, model_id: str | None = None) -> str:
        result = await _durability_multi_model_agent.run(prompt, model=model_id)
        return result.output


async def test_durability_multi_model_selection_in_workflow(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_temporal_agent_multi_model_selection_in_workflow`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityMultiModelWorkflow],
        plugins=[AgentPlugin(_durability_multi_model_agent)],
    ):
        # Default model (no model arg)
        output = await client.execute_workflow(
            DurabilityMultiModelWorkflow.run,
            args=['Hello', None],
            id='DurabilityMultiModelWorkflow_default',
            task_queue=TASK_QUEUE,
        )
        assert output == 'Response from model 1'

        # Selecting registered second model by ID
        output = await client.execute_workflow(
            DurabilityMultiModelWorkflow.run,
            args=['Hello', 'model_2'],
            id='DurabilityMultiModelWorkflow_model2',
            task_queue=TASK_QUEUE,
        )
        assert output == 'Response from model 2'

        # Selecting registered third model by ID
        output = await client.execute_workflow(
            DurabilityMultiModelWorkflow.run,
            args=['Hello', 'model_3'],
            id='DurabilityMultiModelWorkflow_model3',
            task_queue=TASK_QUEUE,
        )
        assert output == 'Response from model 3'


# --- Model selection by instance ---

_durability_model_instance_map = {
    'default_instance': _durability_model_1,
    'model_2_instance': _durability_model_2,
}


@workflow.defn
class DurabilityMultiModelInstanceWorkflow:
    @workflow.run
    async def run(self, prompt: str, instance_key: str) -> str:
        model_instance = _durability_model_instance_map[instance_key]
        result = await _durability_multi_model_agent.run(prompt, model=model_instance)
        return result.output


@pytest.mark.parametrize(
    ('instance_key', 'expected_output'),
    [
        pytest.param('default_instance', 'Response from model 1', id='default_instance'),
        pytest.param('model_2_instance', 'Response from model 2', id='registered_instance'),
    ],
)
async def test_durability_model_selection_by_instance(
    allow_model_requests: None, client: Client, instance_key: str, expected_output: str
):
    """Capability-path equivalent of `test_temporal_agent_model_selection_by_instance`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityMultiModelInstanceWorkflow],
        plugins=[AgentPlugin(_durability_multi_model_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityMultiModelInstanceWorkflow.run,
            args=['Hello', instance_key],
            id=f'DurabilityMultiModelInstanceWorkflow_{instance_key}',
            task_queue=TASK_QUEUE,
        )
        assert output == expected_output


def _durability_native_image_generation_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    native = [tool.kind for tool in info.model_request_parameters.native_tools]
    function = [tool.name for tool in info.function_tools]
    return ModelResponse(parts=[TextPart(f'native={native} function={function}')])


_durability_native_image_generation_profile = ModelProfile(supported_native_tools=frozenset({ImageGenerationTool}))


_durability_fallback_image_generation_agent = Agent(
    FallbackModel(
        FunctionModel(
            _durability_native_image_generation_fn,
            model_name='primary',
            profile=_durability_native_image_generation_profile,
        ),
        FunctionModel(
            _durability_native_image_generation_fn,
            model_name='secondary',
            profile=_durability_native_image_generation_profile,
        ),
    ),
    name='durability_fallback_image_generation_agent',
    capabilities=[
        ImageGeneration(fallback_image_model=TestImageGenerationModel(), quality='high', id='fallback_images'),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class TemporalFallbackImageGenerationWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _durability_fallback_image_generation_agent.run('Generate an image')).output


async def test_durability_image_generation_notice_meets_the_fallback_model_in_workflow_code(client: Client):
    """In workflow code the dropped-settings notice meets the `FallbackModel` itself without crashing or warning.

    `TemporalDurability` leaves the agent's own model on the run context, so the notice's prepare
    function meets the `FallbackModel` itself, which has no profile of its own. Every member here
    runs the native tool, which carries `quality`, so none of them drops it and no warning fires:
    under `filterwarnings = ['error']` a warning, or a crash reading the `FallbackModel`'s profile,
    fails the workflow task, which Temporal retries until the `execution_timeout` fails the test.
    The output pins that the request carried the native tool and withheld the direct generator.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalFallbackImageGenerationWorkflow],
        plugins=[AgentPlugin(_durability_fallback_image_generation_agent)],
    ):
        output = await client.execute_workflow(
            TemporalFallbackImageGenerationWorkflow.run,
            id='test_temporal_fallback_image_generation',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == snapshot("native=['image_generation'] function=[]")


_durability_fallback_drops_quality_agent = Agent(
    FallbackModel(
        FunctionModel(
            _durability_native_image_generation_fn,
            model_name='no_native',
            profile=ModelProfile(supported_native_tools=frozenset()),
        ),
        FunctionModel(
            _durability_native_image_generation_fn,
            model_name='native',
            profile=_durability_native_image_generation_profile,
        ),
    ),
    name='durability_fallback_drops_quality_agent',
    capabilities=[
        ImageGeneration(fallback_image_model=TestImageGenerationModel(), quality='high', id='fallback_drops_quality'),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class TemporalFallbackDropsQualityWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _durability_fallback_drops_quality_agent.run('Generate an image')).output


async def test_durability_image_generation_notice_names_the_fallback_member_that_drops_a_setting_in_workflow_code(
    client: Client,
):
    """In workflow code the dropped-settings notice names the `FallbackModel` member that drops a setting.

    `TemporalDurability` leaves the agent's own model on the run context, so the notice's prepare
    function reads each member's profile, as it does outside a workflow. `no_native` has no native
    tool and takes the direct generator, which can't apply `quality`, so one warning names it;
    `native` carries `quality` on the native tool and goes unnamed. The warning is raised in
    workflow code and reaches `pytest.warns` in the test. The output pins that `no_native`
    answered with the direct generator.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalFallbackDropsQualityWorkflow],
        plugins=[AgentPlugin(_durability_fallback_drops_quality_agent)],
    ):
        # `pytest.warns` records every warning in the process with the project's ignore filters lifted,
        # so it wraps only the run, and only `UserWarning`s are compared: a `ResourceWarning` from
        # another test's garbage would otherwise land here.
        with pytest.warns(UserWarning) as recorded:
            output = await client.execute_workflow(
                TemporalFallbackDropsQualityWorkflow.run,
                id='test_temporal_fallback_drops_quality',
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )
    assert [str(warning.message) for warning in recorded if issubclass(warning.category, UserWarning)] == [
        "The direct `ImageGeneration` fallback ignored native-tool setting(s) on 'no_native': `quality`. "
        'Configure provider-specific direct settings on the `ImageGenerator` or `ImageGenerationModel` instead.'
    ]
    assert output == snapshot("native=[] function=['generate_image']")


_continuation_model = ScriptedContinuationModel()


_continuation_agent = Agent(
    _continuation_model,
    name='durability_continuation_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityContinuationWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await _continuation_agent.run(prompt)


@workflow.defn
class DurabilityContinuationResumeWorkflow:
    @workflow.run
    async def run(self, messages: list[ModelMessage]) -> AgentRunResult[str]:
        return await _continuation_agent.run(message_history=messages)


@workflow.defn
class DurabilityContinuationUsageLimitWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await _continuation_agent.run(prompt, usage_limits=UsageLimits(total_tokens_limit=20))


async def test_durability_continuation_chain_in_workflow(client: Client):
    """A suspended → complete chain resolves across per-segment activities as one merged response.

    Usage is counted once (a continuation isn't a separate request step), and the workflow
    history shows one scheduled activity for each segment.
    """
    _continuation_model.reset(
        responses=[
            scripted_response(
                texts=['The answer '],
                state='suspended',
                provider_response_id='cont1',
                input_tokens=5,
                output_tokens=2,
            ),
            scripted_response(texts=['is 42.'], provider_response_id='cont2', input_tokens=3, output_tokens=4),
        ]
    )
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityContinuationWorkflow],
        plugins=[AgentPlugin(_continuation_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityContinuationWorkflow.run,
            args=['go'],
            id='DurabilityContinuationWorkflow_chain',
            task_queue=TASK_QUEUE,
        )
        result = await wf.result()
        history = await wf.fetch_history()

    assert result.output == 'The answer is 42.'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    assert [part.content for part in response.parts if isinstance(part, TextPart)] == ['The answer ', 'is 42.']
    usage = result.usage
    assert usage.requests == 1
    assert usage.input_tokens == 8
    assert usage.output_tokens == 6
    # Both segments ran in their own durable boundary.
    assert _continuation_model.request_calls == 2
    assert _scheduled_activity_count(history) == 2


class _DelayedContinuationModel(ScriptedContinuationModel):
    def continuation_delay(self, response: ModelResponse) -> float | None:
        return 0.2


_continuation_delay_model = _DelayedContinuationModel()


_continuation_delay_agent = Agent(
    _continuation_delay_model,
    name='durability_continuation_delay_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityContinuationDelayWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await _continuation_delay_agent.run(prompt)


async def test_durability_continuation_delay_uses_durable_timer(client: Client):
    """The wait before re-polling a suspended segment burns a durable Temporal timer.

    `TemporalDurability` registers `workflow.sleep` as the agent-graph sleep, so a model's
    `continuation_delay` (forwarded through the per-segment wrapper to the real workflow-side
    model) shows up in workflow history as a timer that survives replays, rather than
    consuming activity wall-clock time.
    """
    _continuation_delay_model.reset(
        responses=[
            scripted_response(
                texts=['The answer '],
                state='suspended',
                provider_response_id='cont1',
                input_tokens=5,
                output_tokens=2,
            ),
            scripted_response(texts=['is 42.'], provider_response_id='cont2', input_tokens=3, output_tokens=4),
        ]
    )
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityContinuationDelayWorkflow],
        plugins=[AgentPlugin(_continuation_delay_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityContinuationDelayWorkflow.run,
            args=['go'],
            id='DurabilityContinuationDelayWorkflow_timer',
            task_queue=TASK_QUEUE,
        )
        result = await wf.result()
        history = await wf.fetch_history()

    assert result.output == 'The answer is 42.'
    assert _continuation_delay_model.request_calls == 2
    assert _scheduled_activity_count(history) == 2
    assert any(event.HasField('timer_started_event_attributes') for event in history.events)


async def test_durability_continuation_resume_from_history(client: Client):
    """A `message_history` ending in a suspended response resumes inside the activity.

    The suspended tail crosses the activity boundary as the last request message and seeds
    the continuation loop there, so the run completes the paused turn instead of starting a
    fresh generation.
    """
    _continuation_model.reset(
        responses=[scripted_response(texts=['is 42.'], provider_response_id='cont2', input_tokens=3, output_tokens=4)]
    )
    history_messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='go')]),
        scripted_response(
            texts=['The answer '], state='suspended', provider_response_id='cont1', input_tokens=5, output_tokens=2
        ),
    ]
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityContinuationResumeWorkflow],
        plugins=[AgentPlugin(_continuation_agent)],
    ):
        wf = await client.start_workflow(
            DurabilityContinuationResumeWorkflow.run,
            args=[history_messages],
            id='DurabilityContinuationWorkflow_resume',
            task_queue=TASK_QUEUE,
        )
        result = await wf.result()
        history = await wf.fetch_history()

    assert result.output == 'The answer is 42.'
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert response.state == 'complete'
    assert [part.content for part in response.parts if isinstance(part, TextPart)] == ['The answer ', 'is 42.']
    # The suspended response's 5 + 2 tokens were counted by the run that produced it, so this run counts only
    # the continuation it requested; the completed response in history still reports the whole turn.
    usage = result.usage
    assert usage.requests == 1
    assert (usage.input_tokens, usage.output_tokens) == (3, 4)
    assert (response.usage.input_tokens, response.usage.output_tokens) == (8, 6)
    # The continuation request ran inside the boundary — the seed wasn't re-generated.
    assert _continuation_model.request_calls == 1
    assert _scheduled_activity_count(history) == 1


async def test_durability_continuation_error_cancels_job_inside_activity(client: Client):
    """A request failure mid-chain cancels the suspended server-side job inside the activity.

    The cancel-on-error policy runs on the real model inside the durable boundary — the
    workflow side never sees the live suspended response.
    """
    _continuation_model.reset(
        responses=[
            scripted_response(
                texts=['The answer '],
                state='suspended',
                provider_response_id='cont1',
                input_tokens=5,
                output_tokens=2,
            ),
            RuntimeError('provider blew up'),
        ]
    )
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityContinuationWorkflow],
        plugins=[AgentPlugin(_continuation_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                DurabilityContinuationWorkflow.run,
                args=['go'],
                id='DurabilityContinuationWorkflow_cancel_on_error',
                task_queue=TASK_QUEUE,
            )

    cause = _workflow_failure_cause(exc_info.value)
    assert cause.type == 'RuntimeError'
    assert cause.message == 'provider blew up'
    assert _continuation_model.request_calls == 2
    assert len(_continuation_model.cancelled) == 1
    assert _continuation_model.cancelled[0].provider_response_id == 'cont1'


async def test_durability_continuation_usage_limit_checked_inside_activity(client: Client):
    """Token limits are enforced mid-chain inside the activity, cancelling the live job.

    `usage`/`usage_limits` cross the activity boundary on the serialized run context (a
    custom `TemporalRunContext` subclass must keep including them), so a runaway
    continuation fails fast without waiting for the workflow-side commit.
    """
    _continuation_model.reset(
        responses=[
            scripted_response(
                texts=['The answer '],
                state='suspended',
                provider_response_id='cont1',
                input_tokens=5,
                output_tokens=2,
            ),
            scripted_response(
                texts=['keeps going '],
                state='suspended',
                provider_response_id='cont2',
                input_tokens=100,
                output_tokens=50,
            ),
        ]
    )
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityContinuationUsageLimitWorkflow],
        plugins=[AgentPlugin(_continuation_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                DurabilityContinuationUsageLimitWorkflow.run,
                args=['go'],
                id='DurabilityContinuationWorkflow_usage_limit',
                task_queue=TASK_QUEUE,
            )

    cause = _workflow_failure_cause(exc_info.value)
    assert cause.type == UsageLimitExceeded.__name__
    assert 'total_tokens_limit' in cause.message
    assert _continuation_model.request_calls == 2
    # The over-budget merge was still suspended, so the live job was cancelled before raising.
    assert len(_continuation_model.cancelled) == 1
    assert _continuation_model.cancelled[0].provider_response_id == 'cont2'


_shared_batch_wrapped_model = SlowBatchTestModel()


_shared_batch_agent = Agent(
    _shared_batch_wrapped_model,
    name='durability_shared_batch_agent',
    capabilities=[
        # Only a full batch is submitted before the long `max_wait`, so the test waits on no timer.
        BatchModelRequests(**FAST_POLLING, max_requests=3, max_wait=timedelta(minutes=1)),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DurabilitySharedBatchWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await _shared_batch_agent.run(prompt)


async def test_durability_batch_model_requests_share_a_batch_across_workflows(client: Client):
    """Requests from concurrent workflow runs are batched together in the worker.

    The workflow side only wraps the model to answer `continuation_delay`; the model-request activities wrap the
    model they rebuild with the agent's own `BatchModelRequests` instance, so their requests share its pool.
    """
    _shared_batch_wrapped_model.reset(pending_checks=0)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilitySharedBatchWorkflow],
        plugins=[AgentPlugin(_shared_batch_agent)],
    ):
        results = await asyncio.gather(
            *(
                client.execute_workflow(
                    DurabilitySharedBatchWorkflow.run,
                    args=[f'go {i}'],
                    id=f'DurabilitySharedBatchWorkflow_{i}',
                    task_queue=TASK_QUEUE,
                )
                for i in range(3)
            )
        )

    assert [result.output for result in results] == ['success (no tool calls)'] * 3
    assert [batch.request_count for batch in _shared_batch_wrapped_model.created] == [3]
    assert _shared_batch_wrapped_model.status_checks == 1


_continuation_ceiling_model = ScriptedContinuationModel()


_continuation_ceiling_agent = Agent(
    _continuation_ceiling_model,
    name='durability_continuation_ceiling_agent',
    capabilities=[
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                # More than one attempt allowed, to prove `UnexpectedModelBehavior` is
                # non-retryable rather than merely running out of attempts.
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            )
        )
    ],
)


@workflow.defn
class DurabilityContinuationCeilingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> AgentRunResult[str]:
        return await _continuation_ceiling_agent.run(prompt)


async def test_durability_continuation_ceiling_surfaces_unexpected_model_behavior(client: Client):
    """Exceeding the continuation ceiling fails the workflow without activity retries.

    `UnexpectedModelBehavior` is in the activity retry policy's non-retryable error types:
    re-running the whole chain wouldn't fix a model that never leaves `'suspended'`, it
    would only re-incur its cost. The single-attempt call count proves no retry happened.
    """
    _continuation_ceiling_model.reset(
        responses=[
            scripted_response(
                texts=[f'segment {i} '],
                state='suspended',
                provider_response_id=f'cont{i}',
                input_tokens=1,
                output_tokens=1,
            )
            for i in range(1, 12)
        ]
    )
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityContinuationCeilingWorkflow],
        plugins=[AgentPlugin(_continuation_ceiling_agent)],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                DurabilityContinuationCeilingWorkflow.run,
                args=['go'],
                id=DurabilityContinuationCeilingWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )

    cause = _workflow_failure_cause(exc_info.value)
    assert cause.type == UnexpectedModelBehavior.__name__
    assert cause.message == snapshot("Model response 'cont11' was suspended more than the maximum of 10 times")
    # 1 initial + 10 continuation requests, from a single activity attempt (no retries).
    assert _continuation_ceiling_model.request_calls == 11
    # Giving up on a still-suspended job cancels it inside the activity so it doesn't leak.
    assert len(_continuation_ceiling_model.cancelled) == 1
