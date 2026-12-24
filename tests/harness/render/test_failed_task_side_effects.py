"""A failed chained task run delivers what its tool enqueued and emitted when the run recovers from the error, through
the message Render reports for the task run."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

import pytest
from render.client.errors import TaskRunError
from render.workflows import TaskDefinition, Workflows

from pydantic_ai import Agent, RunContext, capture_run_messages
from pydantic_ai.capabilities import Hooks, ValidatedToolArgs
from pydantic_ai.durable_exec._toolset import FAILED_UNIT_SIDE_EFFECTS_KEY, failed_unit_side_effects
from pydantic_ai.exceptions import ModelAPIError, RetryModelRequest
from pydantic_ai.messages import CustomEvent, ModelMessage, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import WorkspaceTimeoutError
from pydantic_ai_harness import RenderWorkflows
from pydantic_ai_harness.render._operation_backend import (
    _FAILED_UNIT_MARKER,  # pyright: ignore[reportPrivateUsage]
    _failed_unit_error,  # pyright: ignore[reportPrivateUsage]
    _restore_failed_unit,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.render._protocol import recording_effects

from .conftest import RecordingTaskContext, run_agent_in_task

P = ParamSpec('P')
R = TypeVar('R')

_ENQUEUED = 'The workspace was slow.'


@dataclass(kw_only=True)
class SlowWorkspace(CustomEvent, name='harness_test_render_slow_workspace'):
    seconds: int


@dataclass
class EnqueueThenRaise:
    """An agent whose `act` tool enqueues a message and emits an event, then raises, and what its runs saw."""

    agent: Agent[None, str]
    runtime: RenderWorkflows[None]
    recovered: list[Exception]
    """The errors the `on_tool_execute_error` hook recovered from."""
    events: list[int]
    """The `SlowWorkspace` events the runs got."""


def enqueue_then_raise(
    make_error: Callable[[], Exception], *, message: str = _ENQUEUED, side_effects: bool = True
) -> EnqueueThenRaise:
    """An agent whose `act` tool enqueues `message` and emits an event, unless not `side_effects`, then raises
    `make_error()`, which a hook recovers."""
    recovered: list[Exception] = []
    events: list[int] = []

    def call_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('act', {}, tool_call_id='call-act')])
        return ModelResponse(parts=[TextPart('done')])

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

    hooks = Hooks[None](tool_execute_error=recover)

    @hooks.on.event(SlowWorkspace)
    async def observe(ctx: RunContext[None], event: SlowWorkspace) -> None:
        events.append(event.seconds)

    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(call_then_answer), name='a', deps_type=type(None), capabilities=[hooks, runtime]
    )

    @agent.tool
    async def act(ctx: RunContext[None]) -> str:
        if side_effects:
            ctx.enqueue(message)
            await ctx.emit(SlowWorkspace(seconds=5))
        raise make_error()

    return EnqueueThenRaise(agent, runtime, recovered, events)


async def run_prompts(run: EnqueueThenRaise, context: RecordingTaskContext) -> list[object]:
    """The content of every user prompt of a run of `run.agent` in `context`, in order."""
    with capture_run_messages() as messages:
        assert await run_agent_in_task(run.agent, run.runtime, context) == 'done'
    return [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]


class CuttingTaskContext(RecordingTaskContext):
    """Fails child tasks as Render does, with the caller's message cut short at `limit` characters."""

    def __init__(self, limit: int) -> None:
        super().__init__(sdk_failures=True)
        self.limit = limit

    async def run(self, task: TaskDefinition[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await super().run(task, *args, **kwargs)
        except TaskRunError as error:
            raise TaskRunError(str(error)[: self.limit]) from None


class TestFailedTaskSideEffects:
    async def test_a_recovered_run_gets_them_from_the_original_message(self) -> None:
        """The task run's message carries them, and the hook sees Render's error with the tool's own message.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go', _ENQUEUED]
        assert run.events == [5]
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        # The same error the SDK raised, as it would have been for the tool's error alone.
        assert error.args == ('Subtask failed: flaky',)
        assert error.__cause__ is None
        assert _FAILED_UNIT_MARKER not in str(error)
        assert _FAILED_UNIT_MARKER not in repr(error)
        # Delivered, so taken off the error.
        assert FAILED_UNIT_SIDE_EFFECTS_KEY not in error.__dict__
        # What the worker logs and Render shows for the task run.
        [failure] = context.failures
        assert failure.startswith(_FAILED_UNIT_MARKER)
        assert json.loads(failure.removeprefix(_FAILED_UNIT_MARKER))['message'] == 'flaky'

    async def test_an_error_without_them_crosses_unencoded(self) -> None:
        """A tool that enqueued and emitted nothing fails its task run with its own message, as before.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'), side_effects=False)
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go']
        assert context.failures == ['flaky']
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == ('Subtask failed: flaky',)

    async def test_a_non_retryable_error_drops_them(self) -> None:
        """An error a retry can't fix ends its task run as a recorded result, without what the tool enqueued or emitted.

        The error's own class reaches the run, which the hook recovers from.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: WorkspaceTimeoutError('slow'))
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go']
        assert run.events == []
        assert context.failures == []
        [error] = run.recovered
        assert isinstance(error, WorkspaceTimeoutError)

    @pytest.mark.parametrize(
        'error',
        [
            pytest.param(RetryModelRequest(), id='retry-model-request'),
            pytest.param(ModelAPIError('primary', 'unavailable'), id='model-api-error'),
            pytest.param(WorkspaceTimeoutError('slow'), id='non-retryable'),
        ],
    )
    def test_an_error_decided_on_by_its_class_is_raised_as_itself(self, error: Exception) -> None:
        """An operation's error the run decides on by its class isn't encoded to carry them, and they're dropped."""
        setattr(error, FAILED_UNIT_SIDE_EFFECTS_KEY, {'enqueued': []})

        with recording_effects() as recorder:
            recorder.record_event(SlowWorkspace(seconds=5))
            assert _failed_unit_error(error, recorder) is error
        assert failed_unit_side_effects(error) is None

    def test_any_other_error_carries_them_with_its_events(self) -> None:
        """The control for the test above: another error is encoded, with the events the task run recorded."""
        error = RuntimeError('flaky')
        setattr(error, FAILED_UNIT_SIDE_EFFECTS_KEY, {'enqueued': [], 'execution_id': 'ran-in-the-child'})

        with recording_effects() as recorder:
            recorder.record_event(SlowWorkspace(seconds=5))
            failure = _failed_unit_error(error, recorder)
        assert failed_unit_side_effects(error) is None
        assert type(failure).__name__ == '_FailedUnitError'
        failed_unit = json.loads(str(failure).removeprefix(_FAILED_UNIT_MARKER))
        assert failed_unit['message'] == 'flaky'
        side_effects = failed_unit['side_effects']
        # Never delivered live, so given no execution, and attributed through the caller's run context.
        assert side_effects.keys() == {'enqueued', 'emitted', 'events_attributed'}
        assert side_effects['events_attributed'] is False
        assert [event['seconds'] for event in side_effects['emitted']] == [5]

    async def test_side_effects_over_the_limit_are_dropped(self) -> None:
        """A task run whose side effects encode to more than the limit fails with the tool's own message, without them.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'), message='x' * 40_000)
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go']
        assert run.events == []
        assert context.failures == ['flaky']
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == ('Subtask failed: flaky',)

    async def test_a_message_cut_short_drops_them(self) -> None:
        """A failure message cut short in the encoding restores the text after the marker, without them, and the run
        goes on.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        context = CuttingTaskContext(limit=len(f'Subtask failed: {_FAILED_UNIT_MARKER}') + 20)

        assert await run_prompts(run, context) == ['go']
        assert run.events == []
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == ('Subtask failed: {"message": "flaky",',)
        assert FAILED_UNIT_SIDE_EFFECTS_KEY not in error.__dict__

    @pytest.mark.parametrize(
        ('encoded', 'message'),
        [
            pytest.param('{"message": "boom", "side_eff', '{"message": "boom", "side_eff', id='cut-short'),
            pytest.param('[1]', '[1]', id='not-an-object'),
            pytest.param('{"message": 1}', '{"message": 1}', id='message-not-a-string'),
            pytest.param('{"message": "boom", "side_effects": {"enqueued": 5}}', 'boom', id='invalid-side-effects'),
        ],
    )
    def test_an_invalid_encoding_restores_a_message_without_them(self, encoded: str, message: str) -> None:
        """Decoding never raises: an encoding it can't read is dropped, and so are side effects it can't load."""
        error = TaskRunError(f'Subtask failed: {_FAILED_UNIT_MARKER}{encoded}')

        _restore_failed_unit(error)

        assert error.args == (f'Subtask failed: {message}',)
        assert FAILED_UNIT_SIDE_EFFECTS_KEY not in error.__dict__

    async def test_a_message_that_looks_encoded_is_not_trusted_with_them(self) -> None:
        """A tool's own message that starts with the marker, like one copied from a genuine failure, is encoded too, so
        it reaches the run as the tool's message, and nothing in it is delivered.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        genuine = RecordingTaskContext(sdk_failures=True)
        await run_prompts(enqueue_then_raise(lambda: RuntimeError('flaky')), genuine)
        [forged] = genuine.failures

        run = enqueue_then_raise(lambda: RuntimeError(forged), side_effects=False)
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go']
        assert run.events == []
        assert context.failures == [f'{_FAILED_UNIT_MARKER}{json.dumps({"message": forged})}']
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == (f'Subtask failed: {forged}',)
        assert FAILED_UNIT_SIDE_EFFECTS_KEY not in error.__dict__
