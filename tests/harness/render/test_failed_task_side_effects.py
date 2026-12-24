"""A failed chained task run delivers what its tool enqueued and emitted when the run recovers from the error, through
the message Render reports for the task run."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

import pytest
from pydantic import field_serializer
from render.client.errors import TaskRunError
from render.workflows import TaskDefinition, Workflows

from pydantic_ai import Agent, CapabilityEvent, RunContext, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, Hooks, ValidatedToolArgs
from pydantic_ai.exceptions import ModelAPIError, RetryModelRequest
from pydantic_ai.messages import CustomEvent, ModelMessage, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset
from pydantic_ai.workspaces import WorkspaceTimeoutError
from pydantic_ai_harness import RenderWorkflows

from .conftest import RecordingTaskContext, run_agent_in_task

P = ParamSpec('P')
R = TypeVar('R')

_MARKER = 'pydantic_ai_harness_render_failed_unit:'
"""What starts a failed task run's message that encodes the tool's error message beside what the tool enqueued and
emitted."""

_ENQUEUED = 'The workspace was slow.'


@dataclass(kw_only=True)
class SlowWorkspace(CustomEvent, name='harness_test_render_slow_workspace'):
    seconds: int


@dataclass(kw_only=True)
class UndumpableWorkspace(CustomEvent, name='harness_test_render_undumpable_workspace'):
    seconds: int

    @field_serializer('seconds')
    def refuse(self, seconds: int) -> int:
        raise ValueError('This event cannot be dumped.')


@dataclass(kw_only=True)
class OwnedSlowWorkspace(CapabilityEvent, namespace='harness_test_render_failed_unit', name='slow_workspace'):
    seconds: int


class FailingOwner(AbstractCapability[None]):
    """A capability whose own tool emits a capability event, then raises."""

    id = 'failing_owner'

    def __init__(self) -> None:
        async def owned_act(ctx: RunContext[None]) -> str:
            await ctx.emit(OwnedSlowWorkspace(seconds=5))
            raise RuntimeError('flaky')

        self.toolset = FunctionToolset[None]([owned_act], id='failing-owner')

    def get_toolset(self) -> AbstractToolset[None]:
        return self.toolset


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
    make_error: Callable[[], Exception],
    *,
    message: str = _ENQUEUED,
    enqueue: bool = True,
    emit: bool = True,
    event: CustomEvent | None = None,
) -> EnqueueThenRaise:
    """An agent whose `act` tool enqueues `message` with `enqueue` and emits an event with `emit`, then raises
    `make_error()`, which a hook recovers."""
    recovered: list[Exception] = []
    events: list[int] = []

    async def stream_tool_then_text(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        # The hooks the run is observed through make its model requests streamed.
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='act', json_args='{}', tool_call_id='call-act')}
            return
        yield 'done'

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
        FunctionModel(stream_function=stream_tool_then_text),
        name='a',
        deps_type=type(None),
        capabilities=[hooks, runtime],
    )

    @agent.tool
    async def act(ctx: RunContext[None]) -> str:
        if enqueue:
            ctx.enqueue(message)
        if emit:
            await ctx.emit(event or SlowWorkspace(seconds=5))
        raise make_error()

    return EnqueueThenRaise(agent, runtime, recovered, events)


async def run_prompts(run: EnqueueThenRaise, context: RecordingTaskContext) -> list[object]:
    """The content of every user prompt of a run of `run.agent` in `context`, in order."""
    with capture_run_messages() as messages:
        assert await run_agent_in_task(run.agent, run.runtime, context) == 'done'
    return [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]


def _model_api_error(message: str) -> ModelAPIError:
    return ModelAPIError('primary', message)


class TamperingTaskContext(RecordingTaskContext):
    """Fails child tasks as Render does, with the message the caller gets rewritten by `tamper`, as one cut short or
    otherwise changed between the task runs would be."""

    def __init__(self, tamper: Callable[[str], str]) -> None:
        super().__init__(sdk_failures=True)
        self.tamper = tamper

    async def run(self, task: TaskDefinition[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await super().run(task, *args, **kwargs)
        except TaskRunError as error:
            raise TaskRunError(self.tamper(str(error))) from None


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
        assert _MARKER not in str(error)
        assert _MARKER not in repr(error)
        # What the worker logs and Render shows for the task run.
        [failure] = context.failures
        assert failure.startswith(_MARKER)
        failed_unit = json.loads(failure.removeprefix(_MARKER))
        assert failed_unit['message'] == 'flaky'
        side_effects = failed_unit['side_effects']
        # The child task recorded the event rather than delivering it live, so it's given no execution, and is
        # attributed through the caller's run context.
        assert 'execution_id' not in side_effects
        assert side_effects['events_attributed'] is False
        assert [event['seconds'] for event in side_effects['emitted']] == [5]

    async def test_an_error_without_them_crosses_unencoded(self) -> None:
        """A tool that enqueued and emitted nothing fails its task run with its own message, as before.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'), enqueue=False, emit=False)
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go']
        assert context.failures == ['flaky']
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == ('Subtask failed: flaky',)

    async def test_an_event_alone_crosses_in_the_failure(self) -> None:
        """A tool that emitted an event without enqueueing a message has nothing in the core record, but the event the
        child task recorded still crosses and reaches the run.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'), enqueue=False)
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go']
        assert run.events == [5]
        [failure] = context.failures
        side_effects = json.loads(failure.removeprefix(_MARKER))['side_effects']
        assert side_effects.keys() == {'emitted', 'events_attributed'}
        assert side_effects['events_attributed'] is False
        assert [event['seconds'] for event in side_effects['emitted']] == [5]

    async def test_a_capability_s_own_event_is_attributed_to_it(self) -> None:
        """A capability-owned tool's `CapabilityEvent` crosses its failure and is delivered as its capability's.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        seen: list[OwnedSlowWorkspace] = []
        recovered: list[Exception] = []

        async def stream_owned_act_then_text(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            if len(messages) == 1:
                yield {0: DeltaToolCall(name='owned_act', json_args='{}', tool_call_id='call-owned')}
                return
            yield 'done'

        async def recover(
            ctx: RunContext[None],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: ValidatedToolArgs,
            error: Exception,
        ) -> str:
            recovered.append(error)
            return 'Recovered.'

        hooks = Hooks[None](tool_execute_error=recover)

        @hooks.on.event(OwnedSlowWorkspace)
        async def observe(ctx: RunContext[None], event: OwnedSlowWorkspace) -> None:
            seen.append(event)

        runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
        agent = Agent[None, str](
            FunctionModel(stream_function=stream_owned_act_then_text),
            name='owned',
            deps_type=type(None),
            capabilities=[FailingOwner(), hooks, runtime],
        )

        assert await run_agent_in_task(agent, runtime, RecordingTaskContext(sdk_failures=True)) == 'done'
        assert [(event.seconds, event.capability_id) for event in seen] == [(5, 'failing_owner')]
        [error] = recovered
        assert isinstance(error, TaskRunError)
        assert error.args == ('Subtask failed: flaky',)

    async def test_an_event_that_cannot_be_dumped_is_dropped_and_the_message_crosses(self) -> None:
        """An event the child task can't dump is dropped, as the core record drops one, and what the tool enqueued
        still crosses with the tool's own error message.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'), event=UndumpableWorkspace(seconds=5))
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go', _ENQUEUED]
        assert run.events == []
        [failure] = context.failures
        failed_unit = json.loads(failure.removeprefix(_MARKER))
        assert failed_unit['message'] == 'flaky'
        assert not failed_unit['side_effects'].get('emitted')
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == ('Subtask failed: flaky',)

    async def test_a_message_alone_crosses_in_the_failure(self) -> None:
        """A tool that enqueued a message without emitting an event fails with the core record as it is.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'), emit=False)
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go', _ENQUEUED]
        assert run.events == []
        [failure] = context.failures
        side_effects = json.loads(failure.removeprefix(_MARKER))['side_effects']
        assert not side_effects.get('emitted')
        assert 'events_attributed' not in side_effects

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
        'make_error',
        [
            pytest.param(RetryModelRequest, id='retry-model-request'),
            pytest.param(lambda: ModelAPIError('primary', 'unavailable'), id='model-api-error'),
        ],
    )
    async def test_a_model_error_carries_them_too(self, make_error: Callable[[], Exception]) -> None:
        """A tool's model error crosses as Render's `TaskRunError`, as any other error does, so it carries what the tool
        enqueued and emitted too.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        message = str(make_error())
        run = enqueue_then_raise(make_error)
        context = RecordingTaskContext(sdk_failures=True)

        assert await run_prompts(run, context) == ['go', _ENQUEUED]
        assert run.events == [5]
        [failure] = context.failures
        assert json.loads(failure.removeprefix(_MARKER))['message'] == message
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == (f'Subtask failed: {message}',)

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
        limit = len(f'Subtask failed: {_MARKER}') + 20
        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        context = TamperingTaskContext(lambda message: message[:limit])

        assert await run_prompts(run, context) == ['go']
        assert run.events == []
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == ('Subtask failed: {"message": "flaky",',)

    @pytest.mark.parametrize(
        ('encoded', 'message'),
        [
            pytest.param('{"message": "boom", "side_eff', '{"message": "boom", "side_eff', id='cut-short'),
            pytest.param('[1]', '[1]', id='not-an-object'),
            pytest.param('{"message": 1}', '{"message": 1}', id='message-not-a-string'),
            pytest.param('{"message": "boom", "side_effects": {"enqueued": 5}}', 'boom', id='invalid-side-effects'),
        ],
    )
    async def test_an_invalid_encoding_restores_a_message_without_them(self, encoded: str, message: str) -> None:
        """Decoding never raises: an encoding it can't read is dropped, and so are side effects it can't load.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting, with
        the encoding the caller gets replaced by `encoded`.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        context = TamperingTaskContext(lambda _: f'Subtask failed: {_MARKER}{encoded}')

        assert await run_prompts(run, context) == ['go']
        assert run.events == []
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == (f'Subtask failed: {message}',)

    @pytest.mark.parametrize(
        'make_error',
        [
            pytest.param(RuntimeError, id='any-error'),
            # A provider's text can hold anything, so a model error's message is encoded like any other.
            pytest.param(_model_api_error, id='model-api-error'),
        ],
    )
    @pytest.mark.parametrize('enqueue', [pytest.param(True, id='with-a-message'), pytest.param(False, id='alone')])
    async def test_a_message_that_looks_encoded_is_not_trusted_with_them(
        self, make_error: Callable[[str], Exception], enqueue: bool
    ) -> None:
        """A tool's own message that starts with the marker, like one copied from a genuine failure, is encoded too, so
        it reaches the run as the tool's message, and nothing in it is delivered.

        Not a VCR test: it reads the history a `FunctionModel` run records, through the SDK's failure formatting.
        """
        genuine = RecordingTaskContext(sdk_failures=True)
        await run_prompts(enqueue_then_raise(lambda: RuntimeError('flaky')), genuine)
        [forged] = genuine.failures
        message = str(make_error(forged))
        assert message.startswith(_MARKER)

        run = enqueue_then_raise(lambda: make_error(forged), enqueue=enqueue, emit=False)
        context = RecordingTaskContext(sdk_failures=True)

        # Only what this tool enqueued can reach the run, never what the forged text holds.
        assert await run_prompts(run, context) == (['go', _ENQUEUED] if enqueue else ['go'])
        assert run.events == []
        [failure] = context.failures
        failed_unit = json.loads(failure.removeprefix(_MARKER))
        assert failed_unit['message'] == message
        if not enqueue:
            # Encoded without side effects, so its own message can't pass for an encoding.
            assert failure == f'{_MARKER}{json.dumps({"message": message})}'
        [error] = run.recovered
        assert isinstance(error, TaskRunError)
        assert error.args == (f'Subtask failed: {message}',)
