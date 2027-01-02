"""The token count `UsageLimits(count_tokens_before_request=True)` asks for, under Temporal.

The count is provider I/O, so it runs in an activity of its own ahead of the request, and the workflow sees what the
activity returned: the usage, the framework metadata the count wrote on the request, or the error it raised. Not VCR
tests: the behavior under test is which activities a workflow schedules and what its history replays, which only a
Temporal server shows.
"""

from __future__ import annotations

from datetime import timedelta

import httpx2
import pytest

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, UsageLimits

try:
    from openai import AsyncOpenAI
    from temporalio import activity, workflow
    from temporalio.client import Client
    from temporalio.common import RetryPolicy
    from temporalio.exceptions import ActivityError, ApplicationError
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
    from pydantic_ai.models.openai_codex import OpenAICodexModel
    from pydantic_ai.providers.openai_codex import OpenAICodexProvider

    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE, scheduled_activity_types
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

pytestmark = [pytest.mark.xdist_group(name='temporal-count-tokens')]

_counted_in_activity: list[bool] = []
"""Whether each count ran in an activity. Activities run outside the workflow sandbox, so they append to this module."""


def _reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('ok')])


class _CountingModel(FunctionModel):
    """Counts without I/O and records a framework key on the counted request, as `AnthropicModel` does after a retry."""

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        _counted_in_activity.append(activity.in_activity())
        request = next(message for message in reversed(messages) if isinstance(message, ModelRequest))
        request.metadata = {'__pydantic_ai__': {'counted': True}}
        return RequestUsage(input_tokens=5)


_counting_agent = Agent(
    _CountingModel(_reply),
    name='count_tokens',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class CountTokensWorkflow:
    @workflow.run
    async def run(self, input_tokens_limit: int) -> tuple[str, list[dict[str, object] | None]]:
        limits = UsageLimits(input_tokens_limit=input_tokens_limit, count_tokens_before_request=True)
        result = await _counting_agent.run('hi', usage_limits=limits)
        return result.output, [
            message.metadata for message in result.all_messages() if isinstance(message, ModelRequest)
        ]


async def test_count_tokens_runs_in_its_own_activity(client: Client):
    """The count is an activity ahead of the request, and the key it wrote on its deserialized request reaches the run."""
    _counted_in_activity.clear()
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[CountTokensWorkflow], plugins=[AgentPlugin(_counting_agent)]
    ):
        handle = await client.start_workflow(
            CountTokensWorkflow.run,
            args=[100],
            id=CountTokensWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        output = await handle.result()

    assert output == ('ok', [{'__pydantic_ai__': {'counted': True}}])
    assert _counted_in_activity == [True]
    assert scheduled_activity_types(await handle.fetch_history()) == [
        'agent__count_tokens__model_count_tokens',
        'agent__count_tokens__model_request',
    ]


async def test_count_tokens_replays_history_recorded_with_a_workflow_side_count(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    """A history recorded when the count ran in workflow code replays without scheduling a count activity.

    Unsandboxed, so the module-level list sees where the count ran in both the original run and the replay.
    """
    _counted_in_activity.clear()

    # Without the patch marker, the workflow runs the way it did before: the count runs in workflow code.
    def unpatched(patch_id: str) -> bool:
        return False

    monkeypatch.setattr(workflow, 'patched', unpatched)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CountTokensWorkflow],
        plugins=[AgentPlugin(_counting_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            CountTokensWorkflow.run,
            args=[100],
            id=f'{CountTokensWorkflow.__name__}-legacy',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        assert await handle.result() == ('ok', [{'__pydantic_ai__': {'counted': True}}])
    monkeypatch.undo()

    history = await handle.fetch_history()
    assert scheduled_activity_types(history) == ['agent__count_tokens__model_request']
    replay = await Replayer(
        workflows=[CountTokensWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert _counted_in_activity == [False, False]


_count_attempts: list[str] = []


class _CannotCountModel(FunctionModel):
    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        _count_attempts.append('not_implemented')
        return await super().count_tokens(messages, model_settings, model_request_parameters)


class _CountConfigError(UserError):
    """An application's own `UserError`, which fails the count's activity as it would fail a model request's."""


class _RejectedCountModel(FunctionModel):
    kind = 'user_error'
    error: UserError = UserError('This request cannot be counted.')

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        _count_attempts.append(self.kind)
        raise self.error


class _MisconfiguredCountModel(_RejectedCountModel):
    kind = 'user_error_subclass'
    error = _CountConfigError('The app is misconfigured.')


class _OwnCannotCountError(UserError, NotImplementedError):
    """A third-party model's own error with both bases, which is recorded as the `NotImplementedError` it also is."""


class _OwnCannotCountModel(_RejectedCountModel):
    kind = 'own_cannot_count_error'
    error = _OwnCannotCountError('This model cannot count.')


_sent_requests: list[str] = []
"""Each request the no-count-endpoint model's client was asked to send. Its transport sends none of them."""


def _refuse_request(request: httpx2.Request) -> httpx2.Response:  # pragma: no cover - no request is sent
    _sent_requests.append(str(request.url))
    return httpx2.Response(400)


class _NoCountEndpointModel(OpenAICodexModel):
    """A model whose provider serves no token counting, so its `count_tokens` raises before any request."""

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        _count_attempts.append('no_count_endpoint')
        return await super().count_tokens(messages, model_settings, model_request_parameters)


# Retries allowed, so a count error that Temporal retried would show up as a second attempt.
_RETRYING_ACTIVITY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=1)),
)
_cannot_count_agent = Agent(
    _CannotCountModel(_reply),
    name='count_tokens_not_implemented',
    capabilities=[TemporalDurability(activity_config=_RETRYING_ACTIVITY_CONFIG)],
)
_rejected_count_agent = Agent(
    _RejectedCountModel(_reply),
    name='count_tokens_user_error',
    capabilities=[TemporalDurability(activity_config=_RETRYING_ACTIVITY_CONFIG)],
)
_misconfigured_count_agent = Agent(
    _MisconfiguredCountModel(_reply),
    name='count_tokens_user_error_subclass',
    capabilities=[TemporalDurability(activity_config=_RETRYING_ACTIVITY_CONFIG)],
)
_own_cannot_count_agent = Agent(
    _OwnCannotCountModel(_reply),
    name='count_tokens_own_cannot_count_error',
    capabilities=[TemporalDurability(activity_config=_RETRYING_ACTIVITY_CONFIG)],
)
_no_count_endpoint_agent = Agent(
    _NoCountEndpointModel(
        'gpt-5.5',
        provider=OpenAICodexProvider(
            openai_client=AsyncOpenAI(
                api_key='mock-api-key', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_refuse_request))
            )
        ),
    ),
    name='count_tokens_no_count_endpoint',
    capabilities=[TemporalDurability(activity_config=_RETRYING_ACTIVITY_CONFIG)],
)
_count_error_agents = {
    'not_implemented': _cannot_count_agent,
    'user_error': _rejected_count_agent,
    'user_error_subclass': _misconfigured_count_agent,
    'own_cannot_count_error': _own_cannot_count_agent,
    'no_count_endpoint': _no_count_endpoint_agent,
}


@workflow.defn
class CountTokensErrorWorkflow:
    @workflow.run
    async def run(self, error: str) -> str:
        try:
            await _count_error_agents[error].run('hi', usage_limits=UsageLimits(count_tokens_before_request=True))
        except NotImplementedError as e:
            return f'NotImplementedError: {e}'
        except UserError as e:
            return f'UserError: {e}'
        except ActivityError as e:
            assert isinstance(e.cause, ApplicationError)
            return f'ActivityError: {e.cause.type}: {e.cause.message}'
        return 'counted'  # pragma: no cover


@pytest.mark.parametrize(
    ('error', 'expected'),
    [
        (
            'not_implemented',
            'NotImplementedError: Token counting ahead of the request is not supported by _CannotCountModel',
        ),
        ('user_error', 'UserError: This request cannot be counted.'),
        ('user_error_subclass', 'ActivityError: _CountConfigError: The app is misconfigured.'),
        ('own_cannot_count_error', 'NotImplementedError: This model cannot count.'),
        (
            'no_count_endpoint',
            "UserError: Server-side token counting is not available for openai-codex models ('gpt-5.5'); "
            'the provider does not expose the input-tokens endpoint.',
        ),
    ],
)
async def test_count_tokens_errors_fail_the_count_once(
    allow_model_requests: None, client: Client, error: str, expected: str
):
    """A model that can't count, or a request it rejects, fails the count once, with the error the model raised.

    `NotImplementedError` is what Pydantic AI Harness falls back on when a nested agent's model can't count. A
    `UserError` subclass carries more than its message, so it fails the activity as it would fail a model request's.
    A model whose provider serves no token counting raises a `UserError` that is also a `NotImplementedError`, and
    the workflow sees it as a `UserError`, which fails the workflow instead of its task. Any other error with both
    bases reaches the workflow as a `NotImplementedError`.
    """
    _count_attempts.clear()
    _sent_requests.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CountTokensErrorWorkflow],
        plugins=[AgentPlugin(agent) for agent in _count_error_agents.values()],
    ):
        output = await client.execute_workflow(
            CountTokensErrorWorkflow.run,
            args=[error],
            id=f'{CountTokensErrorWorkflow.__name__}-{error}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == expected
    assert _count_attempts == [error]
    assert _sent_requests == []


class _FailingCountModel(FunctionModel):
    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        raise ModelHTTPError(529, self.model_name)


_failing_count_agent = Agent(
    _FailingCountModel(_reply, model_name='primary'),
    name='failed_count',
    capabilities=[
        ModelFallback('backup'),
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG, models={'backup': _CountingModel(_reply, model_name='backup')}
        ),
    ],
)


@workflow.defn
class FailedCountWorkflow:
    @workflow.run
    async def run(self) -> str:
        limits = UsageLimits(count_tokens_before_request=True)
        try:
            return (await _failing_count_agent.run('hi', usage_limits=limits)).response.model_name or ''
        except ModelHTTPError as error:
            return f'failed {error.status_code}'


@pytest.mark.parametrize('patched', [True, False], ids=['patched', 'recorded before the patch'])
async def test_a_failed_count_moves_on_only_with_the_patch(
    client: Client, monkeypatch: pytest.MonkeyPatch, patched: bool
):
    """Not a VCR test: the count has to fail, and the subject is what Temporal records and replays.

    Faking `workflow.patched` off for this patch stands in for the code before it. The history recorded that way then
    replays under the current code. Unsandboxed, so the fake reaches the workflow.
    """
    real_patched = workflow.patched

    def before_the_patch(patch_id: str) -> bool:
        return patch_id != 'pydantic_ai:failed_token_count_is_failed_attempt' and real_patched(patch_id)

    if not patched:
        monkeypatch.setattr(workflow, 'patched', before_the_patch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FailedCountWorkflow],
        plugins=[AgentPlugin(_failing_count_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            FailedCountWorkflow.run,
            id=f'{FailedCountWorkflow.__name__}-{patched}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        assert await handle.result() == ('backup' if patched else 'failed 529')
    monkeypatch.undo()

    history = await handle.fetch_history()
    scheduled = scheduled_activity_types(history)
    assert scheduled[0] == 'agent__failed_count__model_count_tokens'
    assert len(scheduled) == (3 if patched else 1)
    replay = await Replayer(
        workflows=[FailedCountWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)
    assert replay.replay_failure is None
