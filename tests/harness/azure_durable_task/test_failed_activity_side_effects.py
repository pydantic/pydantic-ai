"""A failed activity delivers what its tool enqueued and emitted when the run recovers from the error, through an
exception property of the activity's failure details, on the first run and on every replay."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import JsonValue

from pydantic_ai import Agent, CustomEvent, RunContext
from pydantic_ai.capabilities import Hooks, ValidatedToolArgs
from pydantic_ai.durable_exec._toolset import FAILED_UNIT_SIDE_EFFECTS_KEY
from pydantic_ai.exceptions import ModelAPIError, RetryModelRequest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import WorkspaceTimeoutError

from ...conftest import try_import

with try_import() as imports_successful:
    from durabletask import task
    from google.protobuf import struct_pb2

    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability
    from pydantic_ai_harness.azure_durable_task._operation_backend import (
        _carry_failed_unit_side_effects,  # pyright: ignore[reportPrivateUsage]
        _FailedUnitPropertiesProvider,  # pyright: ignore[reportPrivateUsage]
    )

    from .sdk import pb, ph
    from .worker import InMemoryWorker, agent_orchestrator, completed, registered_agent, run_agent

pytestmark = pytest.mark.skipif(not imports_successful(), reason='durabletask not installed')

_ENQUEUED = 'The workspace was slow.'


@dataclass(kw_only=True)
class SlowWorkspace(CustomEvent, name='harness_test_azure_durable_task_slow_workspace'):
    detail: dict[str, Any]


_DETAIL: dict[str, Any] = {'seconds': 5, 'nested': {'ids': [1, 2]}}
"""An event field whose ints would come back as floats if the side effects crossed as protobuf `Struct` numbers."""


@dataclass
class EnqueueThenRaise:
    """An agent whose `act` tool enqueues a message and emits an event, then raises, and what its runs saw."""

    agent: Agent[None, str]
    recovered: list[Exception]
    """The errors the `on_tool_execute_error` hook recovered from, once per replay."""
    events: list[dict[str, Any]]
    """The `detail` of each `SlowWorkspace` event the run got, once per replay."""


def enqueue_then_raise(
    make_error: Callable[[], Exception], *, name: str = 'side_effects', message: str = _ENQUEUED, recover: bool = True
) -> EnqueueThenRaise:
    """An agent whose `act` tool enqueues `message` and emits an event, then raises `make_error()`.

    With `recover`, a hook recovers the error.
    """
    recovered: list[Exception] = []
    events: list[dict[str, Any]] = []

    def call_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('act', {}, tool_call_id='call-act')])
        return ModelResponse(parts=[TextPart('done')])

    async def on_error(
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
        FunctionModel(call_then_answer),
        name=name,
        deps_type=type(None),
        capabilities=[
            *([Hooks[None](tool_execute_error=on_error)] if recover else []),
            AzureDurableTaskDurability[None](),
        ],
    )

    @agent.tool
    async def act(ctx: RunContext[None]) -> str:
        ctx.enqueue(message)
        await ctx.emit(SlowWorkspace(detail=_DETAIL))
        raise make_error()

    @agent.on_event(SlowWorkspace)
    async def observe(ctx: RunContext[None], event: SlowWorkspace) -> None:
        events.append(event.detail)

    return EnqueueThenRaise(agent, recovered, events)


def user_prompts(worker: InMemoryWorker, run: EnqueueThenRaise) -> list[object]:
    """The content of every user prompt of a run of `run.agent` on `worker`, in order."""
    result = run_agent(worker, run.agent, 'go', deps=None)
    return [
        part.content
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def failed_activities(worker: InMemoryWorker, instance_id: str | None = None) -> list[task.FailureDetails]:
    """The failure details of each activity that failed in `instance_id`, or the only instance, from its history."""
    [record] = [worker.instances[instance_id]] if instance_id is not None else worker.instances.values()
    return [
        ph.failure_details_from_protobuf(event.taskFailed.failureDetails)
        for event in record.history
        if event.HasField('taskFailed')
    ]


def property_paths(details: task.FailureDetails | None) -> list[list[str]]:
    """The property names of `details` and each of its inner failures, outermost first."""
    paths: list[list[str]] = []
    while details is not None:
        paths.append(sorted(details.properties or {}))
        details = details.inner_failure
    return paths


def without_the_property(details: task.FailureDetails | None) -> bool:
    """Whether neither `details` nor any of its inner failures has the side effects property."""
    return all(FAILED_UNIT_SIDE_EFFECTS_KEY not in names for names in property_paths(details))


def recovered_task_failure(run: EnqueueThenRaise) -> task.TaskFailedError:
    """The `TaskFailedError` the hook recovered from, the same on every replay, without the side effects property."""
    assert run.recovered
    for error in run.recovered:
        assert isinstance(error, task.TaskFailedError)
        assert error.details.is_caused_by(RuntimeError)
        assert without_the_property(error.details)
    error = run.recovered[-1]
    assert isinstance(error, task.TaskFailedError)
    return error


class TestFailedActivitySideEffects:
    def test_a_recovered_run_gets_them_on_every_replay(self, durable_worker: InMemoryWorker) -> None:
        """The activity's failure details keep them as one JSON string, so numbers keep their type.

        Not a VCR test: it reads the history a `FunctionModel` run records through the SDK's own failure details.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        with registered_agent(durable_worker, run.agent):
            assert user_prompts(durable_worker, run) == ['go', _ENQUEUED]

        [failed] = failed_activities(durable_worker)
        assert failed.properties is not None
        encoded = failed.properties[FAILED_UNIT_SIDE_EFFECTS_KEY]
        assert isinstance(encoded, str)
        side_effects = json.loads(encoded)
        assert [message['content'] for message in side_effects['enqueued']] == [_ENQUEUED]

        # Every replay rebuilds the error from history and gets them again, as the first run did.
        assert len(run.recovered) > 1
        recovered_task_failure(run)
        assert run.events
        for detail in run.events:
            assert detail == _DETAIL
            assert type(detail['seconds']) is int
            assert [type(item) for item in detail['nested']['ids']] == [int, int]

    @pytest.mark.parametrize(
        'error',
        [
            pytest.param(RetryModelRequest(), id='retry-model-request'),
            pytest.param(ModelAPIError('primary', 'unavailable'), id='model-api-error'),
            pytest.param(WorkspaceTimeoutError('slow'), id='non-retryable'),
        ],
    )
    def test_an_error_decided_on_by_its_class_carries_nothing(self, error: Exception) -> None:
        """An activity error the retry policy and the run decide on by its class fails without what it carried."""
        provider = _FailedUnitPropertiesProvider(None, logging.getLogger(__name__))
        _carry_failed_unit_side_effects(error, {'enqueued': [], 'emitted': []})
        assert provider.get_exception_properties(error) is None

    def test_any_other_error_carries_them(self) -> None:
        """The control for the test above: another error's failure details get the property."""

        class NoProperties:
            def get_exception_properties(self, exception: Exception) -> Mapping[str, Any] | None:
                return None

        provider = _FailedUnitPropertiesProvider(NoProperties(), logging.getLogger(__name__))
        error = RuntimeError('flaky')
        assert provider.get_exception_properties(error) is None
        _carry_failed_unit_side_effects(error, {'enqueued': [], 'emitted': []})
        assert provider.get_exception_properties(error) == {
            FAILED_UNIT_SIDE_EFFECTS_KEY: '{"enqueued": [], "emitted": []}'
        }
        # A later failure of the same error object without side effects carries nothing.
        _carry_failed_unit_side_effects(error, None)
        assert provider.get_exception_properties(error) is None

    def test_a_non_retryable_tool_error_drops_them(self, durable_worker: InMemoryWorker) -> None:
        """An error a retry can't fix completes its activity with the error, as before, without them.

        Not a VCR test: it reads the history a `FunctionModel` run records through the SDK's own failure details.
        """
        run = enqueue_then_raise(lambda: WorkspaceTimeoutError('slow'))
        with registered_agent(durable_worker, run.agent):
            assert user_prompts(durable_worker, run) == ['go']
        assert failed_activities(durable_worker) == []
        assert run.recovered

    def test_side_effects_over_the_limit_are_dropped(self, durable_worker: InMemoryWorker) -> None:
        """An activity whose side effects encode to more than 32 KiB fails with the tool's error, without them.

        Not a VCR test: it reads the history a `FunctionModel` run records through the SDK's own failure details.
        """
        run = enqueue_then_raise(lambda: RuntimeError('flaky'), message='x' * 40_000)
        with registered_agent(durable_worker, run.agent):
            assert user_prompts(durable_worker, run) == ['go']
        [failed] = failed_activities(durable_worker)
        assert failed.properties is None
        recovered_task_failure(run)

    @pytest.mark.parametrize(
        'tamper',
        [
            pytest.param(lambda value: struct_pb2.Value(string_value='not json'), id='not-json'),
            pytest.param(lambda value: struct_pb2.Value(string_value='{"enqueued": "nope"}'), id='wrong-shape'),
            pytest.param(lambda value: struct_pb2.Value(number_value=1.0), id='not-a-string'),
            pytest.param(
                lambda value: struct_pb2.Value(string_value=value.string_value + ' ' * 40_000), id='over-the-limit'
            ),
        ],
    )
    def test_a_malformed_property_carries_nothing(
        self, durable_worker: InMemoryWorker, tamper: Callable[[struct_pb2.Value], struct_pb2.Value]
    ) -> None:
        """A property this worker wouldn't have recorded, such as another worker's, is dropped without an error.

        Not a VCR test: it reads the history a `FunctionModel` run records through the SDK's own failure details.
        """

        def tamper_failure(name: str, details: pb.TaskFailureDetails) -> None:
            value = details.properties[FAILED_UNIT_SIDE_EFFECTS_KEY]
            details.properties[FAILED_UNIT_SIDE_EFFECTS_KEY].CopyFrom(tamper(value))

        durable_worker.tamper_failure = tamper_failure
        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        with registered_agent(durable_worker, run.agent):
            assert user_prompts(durable_worker, run) == ['go']
        [failed] = failed_activities(durable_worker)
        assert failed.properties is not None and FAILED_UNIT_SIDE_EFFECTS_KEY in failed.properties
        # Taken off the error all the same.
        recovered_task_failure(run)

    def test_a_configured_provider_is_kept_without_the_property(self) -> None:
        """The worker's own provider's properties are merged in, without the side effects property at any depth.

        Not a VCR test: it reads the history a `FunctionModel` run records through the SDK's own failure details.
        """

        class TenantProperties:
            def get_exception_properties(self, exception: Exception) -> Mapping[str, Any] | None:
                return {
                    'tenant': 'acme',
                    FAILED_UNIT_SIDE_EFFECTS_KEY: 'forged',
                    'inner': {FAILED_UNIT_SIDE_EFFECTS_KEY: 'forged', 'kept': 'yes'},
                    'items': [{FAILED_UNIT_SIDE_EFFECTS_KEY: 'forged'}],
                }

        configured = TenantProperties()
        worker = InMemoryWorker(exception_properties_provider=configured)
        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        other = enqueue_then_raise(lambda: RuntimeError('flaky'), name='other')
        with registered_agent(worker, run.agent):
            installed = worker._exception_properties_provider  # pyright: ignore[reportPrivateUsage]
            assert isinstance(installed, _FailedUnitPropertiesProvider)
            # Agents registered on one worker share the provider, which stays until the last of them exits.
            with registered_agent(worker, other.agent):
                assert worker._exception_properties_provider is installed  # pyright: ignore[reportPrivateUsage]
            assert worker._exception_properties_provider is installed  # pyright: ignore[reportPrivateUsage]
            assert user_prompts(worker, run) == ['go', _ENQUEUED]
        assert worker._exception_properties_provider is configured  # pyright: ignore[reportPrivateUsage]

        [failed] = failed_activities(worker)
        assert failed.properties is not None
        assert {key: value for key, value in failed.properties.items() if key != FAILED_UNIT_SIDE_EFFECTS_KEY} == {
            'tenant': 'acme',
            'inner': {'kept': 'yes'},
            'items': [{}],
        }
        assert json.loads(failed.properties[FAILED_UNIT_SIDE_EFFECTS_KEY])['enqueued'][0]['content'] == _ENQUEUED
        # The recovered error keeps the configured provider's properties, without the side effects property.
        assert recovered_task_failure(run).details.properties == {
            'tenant': 'acme',
            'inner': {'kept': 'yes'},
            'items': [{}],
        }

    @pytest.mark.parametrize(
        'provided',
        [
            pytest.param(None, id='raises'),
            pytest.param(['not', 'a', 'mapping'], id='not-a-mapping'),
        ],
    )
    def test_a_failing_configured_provider_does_not_drop_them(
        self, provided: object, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A configured provider that raises, or returns something else than a mapping, is logged as the SDK does.

        Not a VCR test: it reads the history a `FunctionModel` run records through the SDK's own failure details.
        """

        class BrokenProperties:
            def get_exception_properties(self, exception: Exception) -> Any:
                if provided is None:
                    raise RuntimeError('broken provider')
                return provided

        worker = InMemoryWorker(exception_properties_provider=BrokenProperties())
        run = enqueue_then_raise(lambda: RuntimeError('flaky'))
        with registered_agent(worker, run.agent), caplog.at_level(logging.WARNING):
            assert user_prompts(worker, run) == ['go', _ENQUEUED]
        [failed] = failed_activities(worker)
        assert failed.properties is not None
        assert list(failed.properties) == [FAILED_UNIT_SIDE_EFFECTS_KEY]
        assert 'ExceptionPropertiesProvider failed while processing' in caplog.text

    def test_a_failed_sub_orchestration_does_not_pass_them_on(self, durable_worker: InMemoryWorker) -> None:
        """An orchestration that fails with the activity's error doesn't pass the property on to its parent.

        The SDK nests the error's failure details in the orchestration's own, which the parent gets.

        Not a VCR test: it reads the histories `FunctionModel` runs record through the SDK's own failure details.
        """
        recovering = enqueue_then_raise(lambda: RuntimeError('flaky'), name='recovering')
        failing = enqueue_then_raise(lambda: RuntimeError('flaky'), name='failing', recover=False)
        recovering_orchestrator = agent_orchestrator(recovering.agent, 'go', deps=None)
        failing_orchestrator = agent_orchestrator(failing.agent, 'go', deps=None)
        caught: list[task.TaskFailedError] = []

        def parent(context: task.OrchestrationContext, payload: object) -> Generator[task.Task[object], object, object]:
            output = yield context.call_sub_orchestrator(recovering_orchestrator)
            try:
                yield context.call_sub_orchestrator(failing_orchestrator)
            except task.TaskFailedError as error:
                caught.append(error)
            return output

        for orchestrator in (parent, recovering_orchestrator, failing_orchestrator):
            durable_worker.add_orchestrator(orchestrator)
        with registered_agent(durable_worker, recovering.agent), registered_agent(durable_worker, failing.agent):
            parent_id = durable_worker.schedule(parent)
            output: JsonValue = completed(durable_worker, parent_id)
        assert output == 'done'

        [failing_id] = [key for key, record in durable_worker.instances.items() if record.name == 'failing_workflow']
        # The activity's own failure details have the property, so a leak would show.
        [activity_failure] = failed_activities(durable_worker, failing_id)
        assert property_paths(activity_failure) == [[FAILED_UNIT_SIDE_EFFECTS_KEY]]
        child_failure = durable_worker.instances[failing_id].failure
        assert child_failure is not None
        assert without_the_property(child_failure)
        [error] = caught
        assert without_the_property(error.details)
