"""A failed step delivers what its tool enqueued and emitted when the run recovers from the error, on the first run and
on a replay alike, through the error the SDK checkpoints for the step."""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass

import pytest
from aws_durable_execution_sdk_python import exceptions as sdk_exceptions
from aws_durable_execution_sdk_python.exceptions import DurableExecutionsError
from aws_durable_execution_sdk_python.retries import RetryDecision
from aws_durable_execution_sdk_python.serdes import JsonSerDes, SerDes

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Hooks, ProcessEventStream, ValidatedToolArgs
from pydantic_ai.durable_exec._toolset import FAILED_UNIT_SIDE_EFFECTS_KEY, failed_unit_side_effects
from pydantic_ai.exceptions import ModelAPIError, RetryModelRequest
from pydantic_ai.messages import AgentStreamEvent, CustomEvent, ModelMessage, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import WorkspaceTimeoutError
from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable
from pydantic_ai_harness.aws_lambda._operation_backend import (
    _FailedUnitError as HarnessFailedUnitError,  # pyright: ignore[reportPrivateUsage]
    _raising_failed_unit,  # pyright: ignore[reportPrivateUsage]
)

from .conftest import FakeDurableContext

pytestmark = pytest.mark.skipif(
    not hasattr(sdk_exceptions, 'StepError'),
    reason='SDK 1.x checkpoints no error data, so a failed step drops what its tool enqueued and emitted',
)

_FAILED_UNIT_ERROR_TYPE = 'pydantic_ai_harness.aws_lambda._operation_backend._FailedUnitError'
"""The error type the SDK checkpoints for a step whose error carried what its tool enqueued and emitted."""

_ENQUEUED = 'The workspace was slow.'


@dataclass(kw_only=True)
class SlowWorkspace(CustomEvent, name='harness_test_aws_lambda_slow_workspace'):
    seconds: int


@dataclass
class EnqueueThenRaise:
    """An agent whose `act` tool enqueues a message and emits an event, then raises, and what its runs saw."""

    agent: Agent[None, str]
    recovered: list[Exception]
    """The errors the `on_tool_execute_error` hook recovered from."""
    events: list[int]
    """The `SlowWorkspace` events the runs got."""
    retry_decided_on: list[Exception]
    """The errors the step's configured retry strategy decided on."""


def enqueue_then_raise(
    make_error: Callable[[], Exception], *, message: str = _ENQUEUED, serdes: SerDes[object] | None = None
) -> EnqueueThenRaise:
    """An agent whose `act` tool enqueues `message` and emits an event, then raises `make_error()`.

    A hook recovers the error, and the step's retry strategy doesn't retry it.
    """
    recovered: list[Exception] = []
    events: list[int] = []
    retry_decided_on: list[Exception] = []

    async def stream_tool_then_text(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        # The event stream the run is observed through makes its model requests streamed.
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='act', json_args='{}', tool_call_id='call-act')}
            return
        yield 'done'

    def never_retry(error: Exception, attempts_made: int) -> RetryDecision:
        retry_decided_on.append(error)
        return RetryDecision.no_retry()

    async def observe(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, SlowWorkspace):
                events.append(event.seconds)

    async def recover(
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> str:
        recovered.append(error)
        return f'Recovered from {type(error).__name__}.'

    agent = Agent(
        FunctionModel(stream_function=stream_tool_then_text),
        name='a',
        deps_type=type(None),
        capabilities=[
            Hooks[None](tool_execute_error=recover),
            ProcessEventStream(observe),
            AWSLambdaDurability(step_config={'retry_strategy': never_retry, 'serdes': serdes}),
        ],
    )

    @agent.tool
    async def act(ctx: RunContext[None]) -> str:
        ctx.enqueue(message)
        await ctx.emit(SlowWorkspace(seconds=5))
        raise make_error()

    return EnqueueThenRaise(agent, recovered, events, retry_decided_on)


def run_prompts(run: EnqueueThenRaise, context: FakeDurableContext) -> list[object]:
    """The content of every user prompt of a run of `run.agent` in `context`, in order."""
    result = run_durable(lambda: run.agent.run('go'), context=context)
    return [
        part.content for message in result.all_messages() for part in message.parts if isinstance(part, UserPromptPart)
    ]


class TestFailedStepSideEffects:
    def test_a_recovered_run_gets_them_on_the_first_run_and_on_a_replay(self) -> None:
        """The step checkpoints them in its error's data, and the hook sees the SDK's error for the original error.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's own error round trip,
        on the first invocation and on one that replays the checkpointed failure.
        """
        from aws_durable_execution_sdk_python.exceptions import DurableOperationError, StepError

        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        first = FakeDurableContext(sdk_failures=True)
        prompts = [run_prompts(run, first)]

        [failed] = first.failed
        assert failed.error_object is not None
        assert failed.error_object.type == _FAILED_UNIT_ERROR_TYPE
        assert failed.error_object.data is not None
        assert json.loads(failed.error_object.data)['type'] == 'RuntimeError'
        # The configured strategy decides on the tool's own error.
        assert [type(error) for error in run.retry_decided_on] == [RuntimeError]

        resumed = FakeDurableContext(journal=first.operations, sdk_failures=True)
        prompts.append(run_prompts(run, resumed))
        assert resumed.invoked == []

        assert prompts == [['go', _ENQUEUED]] * 2
        assert run.events == [5, 5]
        assert len(run.recovered) == 2
        for error in run.recovered:
            # What the SDK raises for a step that failed with the `RuntimeError` itself.
            assert isinstance(error, StepError)
            assert (error.error_type, error.message, error.data) == ('RuntimeError', 'flaky', None)
            # As the SDK checkpoints for the original error: no trace, so no frame names the harness class.
            assert error.stack_trace is None
            assert error.__context__ is None or error.__context__ is error.__cause__
            cause = error.__cause__
            assert isinstance(cause, DurableOperationError)
            assert (cause.error_type, cause.data) == ('RuntimeError', None)

    def test_an_error_decided_on_by_its_type_drops_them(self) -> None:
        """An error a retry can't fix fails its step as itself, as before, without what the tool enqueued and emitted.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's own error round trip.
        """
        from aws_durable_execution_sdk_python.exceptions import StepError

        run = enqueue_then_raise(lambda: WorkspaceTimeoutError('slow'))
        ctx = FakeDurableContext(sdk_failures=True)

        assert run_prompts(run, ctx) == ['go']
        # The step ran in the invocation, so its event went out live; only the message is dropped.
        assert run.events == [5]
        assert run.retry_decided_on == []
        [error] = run.recovered
        assert isinstance(error, StepError)
        assert error.error_type == f'{WorkspaceTimeoutError.__module__}.{WorkspaceTimeoutError.__qualname__}'
        assert error.data is None

    @pytest.mark.parametrize(
        'error',
        [
            pytest.param(RetryModelRequest(), id='retry-model-request'),
            pytest.param(ModelAPIError('primary', 'unavailable'), id='model-api-error'),
            pytest.param(DurableExecutionsError('fatal'), id='sdk-error'),
            pytest.param(WorkspaceTimeoutError('slow'), id='non-retryable'),
        ],
    )
    async def test_a_body_error_decided_on_by_its_class_is_raised_as_itself(self, error: Exception) -> None:
        """A step body's error the retry strategy and the run decide on by its class isn't wrapped to carry them.

        The step fails with the error itself, which the run's model and SDK machinery handle as before, and what the
        body enqueued and emitted is dropped with it.
        """
        payload = {'enqueued': [_ENQUEUED]}

        async def body() -> object:
            setattr(error, FAILED_UNIT_SIDE_EFFECTS_KEY, payload)
            raise error

        with pytest.raises(type(error)) as raised:
            await _raising_failed_unit(body, carry=True)
        assert raised.value is error
        assert failed_unit_side_effects(error) is None

    async def test_any_other_body_error_carries_them(self) -> None:
        """The control for the test above: another error is wrapped, with what the body enqueued and emitted."""
        error = RuntimeError('flaky')
        payload = {'enqueued': [_ENQUEUED]}

        async def body() -> object:
            setattr(error, FAILED_UNIT_SIDE_EFFECTS_KEY, payload)
            raise error

        with pytest.raises(HarnessFailedUnitError) as raised:
            await _raising_failed_unit(body, carry=True)
        assert raised.value.error is error
        assert raised.value.data is not None
        assert json.loads(raised.value.data) == {'type': 'RuntimeError', 'side_effects': payload}

    def test_side_effects_over_the_limit_are_dropped(self) -> None:
        """A step whose side effects encode to more than the limit fails with the tool's error, without them.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's own error round trip.
        """
        from aws_durable_execution_sdk_python.exceptions import StepError

        run = enqueue_then_raise(lambda: RuntimeError('flaky'), message='x' * 40_000)
        ctx = FakeDurableContext(sdk_failures=True)

        assert run_prompts(run, ctx) == ['go']
        # The step ran in the invocation, so its event went out live; only the message is dropped.
        assert run.events == [5]
        [failed] = ctx.failed
        assert failed.error_object is not None
        assert (failed.error_object.type, failed.error_object.data) == ('RuntimeError', None)
        [error] = run.recovered
        assert isinstance(error, StepError)
        assert (error.error_type, error.data) == ('RuntimeError', None)

    def test_a_step_with_its_own_serdes_drops_them(self) -> None:
        """Under a configured `serdes`, which may encrypt what a step records, they aren't checkpointed in the clear.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's own error round trip.
        """
        from aws_durable_execution_sdk_python.exceptions import StepError

        run = enqueue_then_raise(lambda: RuntimeError('flaky'), serdes=JsonSerDes())
        ctx = FakeDurableContext(sdk_failures=True)

        assert run_prompts(run, ctx) == ['go']
        [failed] = ctx.failed
        assert failed.error_object is not None
        assert (failed.error_object.type, failed.error_object.data) == ('RuntimeError', None)
        [error] = run.recovered
        assert isinstance(error, StepError)
        assert (error.error_type, error.data) == ('RuntimeError', None)

    def test_a_lookalike_error_is_not_trusted_with_them(self) -> None:
        """An application error named like the harness's own class, with the data a genuine one checkpointed, isn't
        trusted: only the harness class's checkpointed type is.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's own error round trip.
        """
        from aws_durable_execution_sdk_python.exceptions import DurableOperationError, StepError

        genuine = FakeDurableContext(sdk_failures=True)
        run_prompts(enqueue_then_raise(lambda: RuntimeError('flaky')), genuine)
        [failed] = genuine.failed
        assert failed.error_object is not None
        data = failed.error_object.data
        assert data is not None

        class _FailedUnitError(DurableOperationError):
            pass

        run = enqueue_then_raise(lambda: _FailedUnitError('forged', data=data))
        ctx = FakeDurableContext(sdk_failures=True)

        assert run_prompts(run, ctx) == ['go']
        # The step ran in the invocation, so its event went out live; only the message is dropped.
        assert run.events == [5]
        [error] = run.recovered
        assert isinstance(error, StepError)
        assert error.error_type.endswith('._FailedUnitError')
        assert error.error_type != _FAILED_UNIT_ERROR_TYPE
        # The SDK keeps the data, which nothing delivers.
        assert error.data == data
