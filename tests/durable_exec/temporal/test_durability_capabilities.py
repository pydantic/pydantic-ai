from __future__ import annotations

import json
import sys
import uuid
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Callable,
    Sequence,
)
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, ClassVar, Literal
from unittest.mock import patch

import pytest

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    BinaryImage,
    ExternalToolset,
    FunctionToolset,
    ImageGenerator,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSettingsDeltaEvent,
    RunContext,
    TextPart,
    Tool,
    ToolAvailabilityDeltaEvent,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import (
    Capability,
    CapabilityState,
    DynamicCapability,
    Hooks,
    ImageGeneration,
    PrepareTools,
    ResolveModelId,
    RetryOnModelErrors,
    SetToolMetadata,
    Thinking,
    Toolset,
    WrapperCapability,
    durable_operation,
)
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
)
from pydantic_ai.capabilities.combined import CombinedCapability
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.exceptions import (
    ModelHTTPError,
    ModelUnavailableError,
    SkipModelRequest,
    UserError,
)
from pydantic_ai.images import (
    ImageGenerationInput,
    ImageGenerationResult,
    ImageGenerationSettings,
    TestImageGenerationModel,
)
from pydantic_ai.messages import CapabilityLoadDeltaPart
from pydantic_ai.models import (
    Model,
    ModelRequestContext,
    ModelResolutionContext,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.abstract import AbstractToolset
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef

from ..durable_unsupported_cases import DurableUnsupportedCapability, durable_unsupported_message
from ..override_rebind_cases import REBIND_CASES, RebindCase

try:
    from temporalio import activity, workflow
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]
    from temporalio.api.enums.v1 import EventType
    from temporalio.client import (
        Client,
        WorkflowHistory,
    )
    from temporalio.common import RetryPolicy
    from temporalio.worker import (
        Replayer,
        UnsandboxedWorkflowRunner,
        Worker,
    )
    from temporalio.workflow import (
        ActivityConfig,
        ChildWorkflowConfig,
        NondeterminismError,
    )

    from pydantic_ai.durable_exec._base import (
        MODEL_RESPONSE_STREAM_EVENT_TYPES,
        RESUMED_CALLS_SEE_CAPABILITY_CHANGES_PATCH,
    )
    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPlugin,
        TemporalDurability,
    )
    from pydantic_ai.durable_exec.temporal._spec import TEMPORAL_ENGINE_SPEC

    from .main_recorded_wrapped_hook import (
        MAIN_RECORDED_WRAPPED_HOOK_HISTORY,
        MAIN_RECORDED_WRAPPED_HOOK_WORKFLOW_ID,
        HouseStyleReminder,
        MainRecordedWrappedHookWorkflow,
        main_recorded_wrapped_hook_agent,
    )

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

try:
    from logfire.testing import CaptureLogfire
except ImportError:  # pragma: lax no cover
    pytest.skip('logfire not installed', allow_module_level=True)


try:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
except ImportError:  # pragma: lax no cover
    pytest.skip('openai not installed', allow_module_level=True)


with workflow.unsafe.imports_passed_through():
    # Workaround for a race condition when running `logfire.info` inside an activity with attributes to serialize and pandas importable:
    # AttributeError: partially initialized module 'pandas' has no attribute '_pandas_parser_CAPI' (most likely due to a circular import)
    try:
        import pandas  # pyright: ignore[reportUnusedImport] # noqa: F401
    except ImportError:  # pragma: lax no cover
        pass

    # https://github.com/temporalio/sdk-python/blob/3244f8bffebee05e0e7efefb1240a75039903dda/tests/test_client.py#L112C1-L113C1

    from ..._inline_snapshot import snapshot

    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        DurableCheckpointEvent,
        DurableUnserializableEvent,
        _durability_fn_model,  # pyright: ignore[reportPrivateUsage]
        _durability_model_fn,  # pyright: ignore[reportPrivateUsage]
        _scheduled_activity_count,  # pyright: ignore[reportPrivateUsage]
        http_client,
        scheduled_activity_types,
        workflow_activity_raises,
        workflow_raises,
    )


# No `xdist_group`: see `temporal_env` in `conftest.py`.


class _OverrideExtra(AbstractCapability[object]):
    def get_instructions(self) -> str:
        return 'extra'


# --- Capabilities that can't run durably ---


def test_durability_refuses_a_durable_unsupported_capability_when_it_binds():
    with pytest.raises(UserError) as exc_info:
        Agent(
            TestModel(),
            name='durable_unsupported',
            capabilities=[DurableUnsupportedCapability(id='live', defer_loading=True), TemporalDurability()],
        )
    assert str(exc_info.value) == durable_unsupported_message(TEMPORAL_ENGINE_SPEC)


_flaky_calls: list[str] = []


def _flaky_once_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _flaky_calls.append('flaky')
    if len(_flaky_calls) == 1:
        raise ModelHTTPError.for_category(
            ModelUnavailableError, status_code=503, model_name='flaky', headers={'retry-after-ms': '10'}
        )
    return ModelResponse(parts=[TextPart('recovered')])


retry_owner_durable_agent = Agent(
    FunctionModel(_flaky_once_model_fn, model_name='flaky'),
    name='durability_retry_owner_agent',
    capabilities=[
        RetryOnModelErrors(),
        TemporalDurability(
            # A retry policy that would retry the model error itself, were it retryable.
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        ),
    ],
)


@workflow.defn
class RetryOwnerDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await retry_owner_durable_agent.run(prompt)).output


async def test_durability_retry_owns_model_errors_over_the_activity_retry_policy(client: Client):
    """With `RetryOnModelErrors`, a model error isn't retried by the activity's retry policy, but by the capability.

    The failed attempt and the retry are activities of their own, with a workflow timer between them, rather than one
    activity that Temporal attempts twice. The retry policy is left to crashes and timeouts.
    """
    _flaky_calls.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RetryOwnerDurableAgentWorkflow],
        plugins=[AgentPlugin(retry_owner_durable_agent)],
    ):
        wf = await client.start_workflow(
            RetryOwnerDurableAgentWorkflow.run,
            args=['hello'],
            id=RetryOwnerDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    assert output == 'recovered'
    assert _flaky_calls == ['flaky', 'flaky']
    assert _scheduled_activity_count(history) == 2
    assert len([e for e in history.events if e.HasField('timer_started_event_attributes')]) == 1


wrapped_retry_durable_agent = Agent(
    FunctionModel(_flaky_once_model_fn, model_name='flaky'),
    name='durability_wrapped_retry_agent',
    capabilities=[
        WrapperCapability(wrapped=RetryOnModelErrors()),
        TemporalDurability(
            # A retry policy that would retry the model error itself, were it retryable.
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=timedelta(milliseconds=10)),
            ),
        ),
    ],
)


@workflow.defn
class WrappedRetryDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await wrapped_retry_durable_agent.run(prompt)).output


async def test_durability_detects_a_retry_on_model_errors_a_wrapper_capability_wraps(client: Client):
    """A `RetryOnModelErrors` inside a `WrapperCapability` on the agent is seen when the agent is bound.

    So the capability owns retrying model errors, as when it's on the agent directly: the failed attempt and the retry
    are activities of their own with a workflow timer between them, not one activity that Temporal attempts twice.
    """
    _flaky_calls.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WrappedRetryDurableAgentWorkflow],
        plugins=[AgentPlugin(wrapped_retry_durable_agent)],
    ):
        wf = await client.start_workflow(
            WrappedRetryDurableAgentWorkflow.run,
            args=['hello'],
            id=WrappedRetryDurableAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        output = await wf.result()
        history = await wf.fetch_history()
    assert output == 'recovered'
    assert _flaky_calls == ['flaky', 'flaky']
    assert _scheduled_activity_count(history) == 2
    assert len([e for e in history.events if e.HasField('timer_started_event_attributes')]) == 1


# --- Activation hooks decided from history, in workflow code ---


class _ActivationOperations(AbstractCapability[None]):
    """A capability whose activation hooks each run a durable operation, so a replay shows where they fire."""

    def __init__(self, capability_id: str, *, defer_loading: bool = False) -> None:
        self.id = capability_id
        self.label = capability_id
        self.defer_loading = defer_loading
        if defer_loading:
            self.description = 'Loaded by the model.'

    @durable_operation('set_up')
    async def set_up(self, ctx: RunContext[None]) -> str:
        return self.label

    @durable_operation('tear_down')
    async def tear_down(self, ctx: RunContext[None]) -> str:
        return self.label

    async def on_activate(self, ctx: RunContext[None]) -> None:
        await self.set_up(ctx)

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        await self.tear_down(ctx)


def _activation_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'ledger'})])
    return ModelResponse(parts=[TextPart('done')])


_activation_agent = Agent(
    FunctionModel(_activation_model_fn),
    name='activation_agent',
    capabilities=[
        _ActivationOperations('audit'),
        _ActivationOperations('ledger', defer_loading=True),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
    deps_type=type(None),
)


@workflow.defn
class ActivationWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _activation_agent.run(prompt)).output


async def test_durability_activation_hooks_fire_at_the_same_points_when_the_workflow_replays(client: Client):
    """`on_activate` runs at the run's first request and at the model's load, `on_deactivate` at the end, in workflow code decided from history.

    Not a VCR test: it pins the activities Temporal schedules and replays; the model is a `FunctionModel`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ActivationWorkflow],
        plugins=[AgentPlugin(_activation_agent)],
    ):
        handle = await client.start_workflow(
            ActivationWorkflow.run, args=['hi'], id='activation-hooks', task_queue=TASK_QUEUE
        )
        assert await handle.result() == 'done'
        history = await handle.fetch_history()

    activities = [name.rsplit('__', 2)[-2:] for name in scheduled_activity_types(history)]
    assert activities == [
        ['audit', 'set_up'],
        ['activation_agent', 'model_request'],
        ['ledger', 'set_up'],
        ['activation_agent', 'model_request'],
        ['ledger', 'tear_down'],
        ['audit', 'tear_down'],
    ]
    replay = await Replayer(workflows=[ActivationWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    assert replay.replay_failure is None


class _LoadsGuardBeforeRun(AbstractCapability[None]):
    async def before_run(self, ctx: RunContext[None]) -> None:
        ctx.load_capability('guard')


def _resumed_load_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


_resumed_load_agent = Agent(
    FunctionModel(_resumed_load_model_fn),
    name='resumed_load_agent',
    capabilities=[
        _ActivationOperations('guard', defer_loading=True),
        _LoadsGuardBeforeRun(),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
    deps_type=type(None),
)


@_resumed_load_agent.tool_plain
def ping() -> str:
    return 'pong'


@workflow.defn
class ResumedLoadWorkflow:
    @workflow.run
    async def run(self, messages: list[ModelMessage]) -> str:
        return (await _resumed_load_agent.run(message_history=messages)).output


@pytest.mark.parametrize('record_patched', [False, True])
async def test_durability_resumed_calls_see_before_run_loads_only_in_patched_histories(
    client: Client, monkeypatch: pytest.MonkeyPatch, record_patched: bool
):
    """A history recorded before a resumed run loaded `before_run`'s capabilities ahead of its calls replays without it.

    That history ran the resumed call first and activated the capability at the first model request, so its `set_up`
    activity comes after the call's. A new run activates it before the call, and its history replays too. Not a VCR
    test: a `FunctionModel` isolates the Temporal markers and activities.
    """
    if not record_patched:
        patched = workflow.patched

        def unpatched(patch_id: str) -> bool:
            return False if patch_id == RESUMED_CALLS_SEE_CAPABILITY_CHANGES_PATCH else patched(patch_id)

        monkeypatch.setattr(workflow, 'patched', unpatched)
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Ping.')]),
        ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping-1')]),
    ]
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ResumedLoadWorkflow],
        plugins=[AgentPlugin(_resumed_load_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            ResumedLoadWorkflow.run,
            args=[messages],
            id=f'{ResumedLoadWorkflow.__name__}-{record_patched}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'done'
        history = await handle.fetch_history()
    monkeypatch.undo()

    activities = [name.rsplit('__', 1)[-1] for name in scheduled_activity_types(history)]
    if record_patched:
        assert activities == ['set_up', 'call_tool', 'model_request', 'tear_down']
    else:
        assert activities == ['call_tool', 'set_up', 'model_request', 'tear_down']

    replay = await Replayer(
        workflows=[ResumedLoadWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None


# --- Capability state stays in workflow code ---


class _CountedRequests(AbstractCapability[None]):
    """Counts model requests in a workflow-side hook, and exposes a tool that (wrongly) reads the count in its activity."""

    id = 'counted_requests'

    @dataclass
    class Counts:
        requests: int = 0

    counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts)

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.counts(ctx).requests += 1
        return request_context

    def get_toolset(self) -> FunctionToolset[None]:
        toolset = FunctionToolset[None](id=self.id)

        @toolset.tool
        def requests_so_far(ctx: RunContext[None]) -> int:
            return self.counts(ctx).requests

        return toolset


def _counted_requests_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name='requests_so_far', args='{}')])


_counted_requests_agent = Agent(
    FunctionModel(_counted_requests_model_fn),
    name='counted_requests',
    capabilities=[_CountedRequests(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    deps_type=type(None),
)


@workflow.defn
class CountedRequestsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _counted_requests_agent.run(prompt)).output


async def test_durability_capability_state_is_refused_inside_an_activity(client: Client):
    """The hook reads the state in the workflow; the tool's activity can't reach it, so reading it there raises.

    Not a VCR test: it checks what a Temporal activity can read; the model is a `FunctionModel`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CountedRequestsWorkflow],
        plugins=[AgentPlugin(_counted_requests_agent)],
    ):
        with workflow_activity_raises(
            UserError,
            '`_CountedRequests.counts` is not available inside a durable activity: capability state lives in the '
            'workflow, and a change made here would be lost when the activity is replayed. Declare it with '
            "`CapabilityState(..., tool_access='copy')` to give tools a copy whose changes are recorded with the "
            'activity, or read it in a capability hook, which runs in workflow-level code, and pass what the '
            'operation needs as an argument.',
        ):
            await client.execute_workflow(
                CountedRequestsWorkflow.run, args=['hi'], id=CountedRequestsWorkflow.__name__, task_queue=TASK_QUEUE
            )


class _CopyCalls(AbstractCapability[None]):
    """A tool counts its calls in `tool_access='copy'` state, from inside its activity."""

    id = 'copy_calls'

    @dataclass
    class Counts:
        calls: int = 0

    counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts, tool_access='copy')

    def get_toolset(self) -> FunctionToolset[None]:
        toolset = FunctionToolset[None](id=self.id)

        @toolset.tool
        def count_call(ctx: RunContext[None]) -> int:
            counts = self.counts(ctx)
            counts.calls += 1
            return counts.calls

        return toolset


def _copy_calls_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if len(returns) < 2:
        return ModelResponse(parts=[ToolCallPart(tool_name='count_call', args='{}')])
    return ModelResponse(parts=[TextPart(f'counted {returns[-1].content}')])


_copy_calls_agent = Agent(
    FunctionModel(_copy_calls_model_fn),
    name='copy_calls',
    capabilities=[_CopyCalls(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
    deps_type=type(None),
)


@workflow.defn
class CopyCallsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _copy_calls_agent.run(prompt)).output


async def test_durability_copy_capability_state_crosses_into_activities(client: Client):
    """Each tool activity gets the value the workflow holds, and its change comes back in the activity's result.

    A replay takes the change from the recorded result, so it reproduces the run without a conflict.

    Not a VCR test: it pins what Temporal records and replays for copied state; the model is a `FunctionModel`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CopyCallsWorkflow],
        plugins=[AgentPlugin(_copy_calls_agent)],
    ):
        handle = await client.start_workflow(
            CopyCallsWorkflow.run, args=['hi'], id=CopyCallsWorkflow.__name__, task_queue=TASK_QUEUE
        )
        # The second activity started from the change the first one recorded.
        assert await handle.result() == 'counted 2'
        history = await handle.fetch_history()

    activities = [name.rsplit('__', 2)[-2:] for name in scheduled_activity_types(history)]
    assert activities == snapshot(
        [
            ['copy_calls', 'model_request'],
            ['copy_calls', 'call_tool'],
            ['copy_calls', 'model_request'],
            ['copy_calls', 'call_tool'],
            ['copy_calls', 'model_request'],
        ]
    )
    replay = await Replayer(workflows=[CopyCallsWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    assert replay.replay_failure is None


# --- A per-step drop, deactivated at the step that drops it ---

_per_step_hook_calls: list[str] = []


class _DroppedPerStep(AbstractCapability[None]):
    """A deferred capability whose hooks log the step they fire at."""

    def __init__(self) -> None:
        self.id = 'ledger'
        self.description = 'Loaded by the model.'
        self.defer_loading = True

    async def on_activate(self, ctx: RunContext[None]) -> None:
        _per_step_hook_calls.append(f'activate at step {ctx.run_step}')

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        _per_step_hook_calls.append(f'deactivate at step {ctx.run_step}')


_dropped_per_step = _DroppedPerStep()


def _per_step_drop_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'ledger'})])
    if len(messages) == 3:
        return ModelResponse(parts=[ToolCallPart('checkpoint', {})])
    return ModelResponse(parts=[TextPart('done')])


_per_step_drop_agent = Agent(
    FunctionModel(_per_step_drop_model_fn),
    name='per_step_drop_agent',
    capabilities=[
        DynamicCapability(
            lambda ctx: _dropped_per_step if ctx.run_step <= 1 else None, per_run_step=True, id='per_step'
        ),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
    deps_type=type(None),
)


@_per_step_drop_agent.tool_plain
def checkpoint() -> str:
    return 'saved'


@workflow.defn
class PerStepDropWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _per_step_drop_agent.run(prompt)).output


@pytest.mark.moves_cache_prefix(reason='a loaded capability that leaves mid-run takes its tools out of the request')
async def test_durability_per_step_drop_deactivates_at_the_same_step_when_the_workflow_replays(client: Client):
    """A capability a per-step factory drops is deactivated once per execution, at the step that drops it.

    A worker that recovers the workflow replays its history, past the drop and the tool call after it, and runs the
    hooks again in workflow code at the same steps. Unsandboxed, so the module-level list sees both executions.
    Not a VCR test: it pins the activities Temporal schedules and replays; the model is a `FunctionModel`.
    """
    _per_step_hook_calls.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PerStepDropWorkflow],
        plugins=[AgentPlugin(_per_step_drop_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            PerStepDropWorkflow.run, args=['hi'], id=f'per-step-drop-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        assert await handle.result() == 'done'
    first = list(_per_step_hook_calls)
    _per_step_hook_calls.clear()

    history = await handle.fetch_history()
    replay = await Replayer(
        workflows=[PerStepDropWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)

    assert replay.replay_failure is None
    assert first == ['activate at step 1', 'deactivate at step 2']
    assert _per_step_hook_calls == first


_group_hooks: list[tuple[int, str, str]] = []


class _GroupChild(AbstractCapability[None]):
    def __init__(self, label: str) -> None:
        self.id = self.label = label

    async def on_activate(self, ctx: RunContext[None]) -> None:
        _group_hooks.append((ctx.run_step, 'activate', self.label))

    async def on_deactivate(self, ctx: RunContext[None]) -> None:
        _group_hooks.append((ctx.run_step, 'deactivate', self.label))


_wrapped_group = WrapperCapability[None](
    wrapped=CombinedCapability[None](
        [_GroupChild('one'), _GroupChild('two')], id='group', description='A group.', defer_loading=True
    )
)


def _reload_group_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) in (1, 5):
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'group'})])
    if len(messages) == 3:
        return ModelResponse(parts=[ToolCallPart('checkpoint', {})])
    return ModelResponse(parts=[TextPart('done')])


_reload_group_agent = Agent(
    FunctionModel(_reload_group_model),
    name='reload_group_agent',
    capabilities=[
        DynamicCapability[None](
            lambda ctx: None if ctx.run_step == 2 else _wrapped_group, per_run_step=True, id='per_step'
        ),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
    tools=[checkpoint],
    deps_type=type(None),
)


@workflow.defn
class ReloadGroupWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _reload_group_agent.run(prompt)).output


@pytest.mark.moves_cache_prefix(reason='the loaded group leaves at step two and returns at step three')
async def test_wrapped_group_drop_and_reload_replay_each_child_once_per_activation(client: Client):
    """Not a VCR test: it pins which activation hooks a Temporal replay runs for a wrapped group, which no provider
    exchange shows, so the model is a `FunctionModel`."""
    _group_hooks.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ReloadGroupWorkflow],
        plugins=[AgentPlugin(_reload_group_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            ReloadGroupWorkflow.run, args=['hi'], id=f'reload-group-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        assert await handle.result() == 'done'
    first = list(_group_hooks)
    assert first == [
        (1, 'activate', 'one'),
        (1, 'activate', 'two'),
        (2, 'deactivate', 'two'),
        (2, 'deactivate', 'one'),
        (3, 'activate', 'one'),
        (3, 'activate', 'two'),
        (4, 'deactivate', 'two'),
        (4, 'deactivate', 'one'),
    ]
    _group_hooks.clear()
    history = await handle.fetch_history()
    replay = await Replayer(
        workflows=[ReloadGroupWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert _group_hooks == first


# --- A durable hook behind a `WrapperCapability` ---

_WRAPPED_HOOKS_PATCH = 'pydantic_ai:dispatch_wrapped_capability_operations'


def _patch_ids(history: WorkflowHistory) -> list[str]:
    return [
        json.loads(event.marker_recorded_event_attributes.details['patch-data'].payloads[0].data)['id']
        for event in history.events
        if event.HasField('marker_recorded_event_attributes')
        and event.marker_recorded_event_attributes.marker_name == 'core_patch'
    ]


def _wrapped_hook_replayer(*workflows: type) -> Replayer:
    return Replayer(workflows=workflows, plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner())


async def test_a_wrapped_hook_recorded_inline_replays(monkeypatch: pytest.MonkeyPatch):
    """A history in which a wrapped capability's durable hook ran inline, before it was dispatched, replays.

    The history was recorded on `main` at c1a36a7e0b with `main_recorded_wrapped_hook.py`, not with this code, which
    a history recorded in the test itself would be. Without the patch gate, the replay would schedule the hook's
    activity where the history has the model request's.
    """
    history = WorkflowHistory.from_json(
        MAIN_RECORDED_WRAPPED_HOOK_WORKFLOW_ID, MAIN_RECORDED_WRAPPED_HOOK_HISTORY.read_text()
    )
    assert scheduled_activity_types(history) == ['agent__temporal_main_recorded_wrapped_hook__model_request']
    assert _WRAPPED_HOOKS_PATCH not in _patch_ids(history)

    replay = await _wrapped_hook_replayer(MainRecordedWrappedHookWorkflow).replay_workflow(history)
    assert replay.replay_failure is None

    def ungated(self: TemporalDurability[None], ctx: RunContext[None]) -> bool:
        return True

    monkeypatch.setattr(TemporalDurability, '_dispatches_wrapped_capability_operations_in_run', ungated)
    replay = await _wrapped_hook_replayer(MainRecordedWrappedHookWorkflow).replay_workflow(
        history, raise_on_replay_failure=False
    )
    assert isinstance(replay.replay_failure, NondeterminismError)


async def test_a_wrapped_hook_dispatches_to_its_activity_and_replays(client: Client):
    """A workflow started with this code runs the wrapped hook in its activity, behind the patch marker."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MainRecordedWrappedHookWorkflow],
        plugins=[AgentPlugin(main_recorded_wrapped_hook_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            MainRecordedWrappedHookWorkflow.run,
            args=['Write the release notes'],
            id=f'wrapped-hook-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'read 2 prompts'
    history = await handle.fetch_history()

    assert scheduled_activity_types(history) == snapshot(
        [
            'agent__temporal_main_recorded_wrapped_hook__capability__house_style_reminder__before_model_request',
            'agent__temporal_main_recorded_wrapped_hook__model_request',
        ]
    )
    assert _WRAPPED_HOOKS_PATCH in _patch_ids(history)
    replay = await _wrapped_hook_replayer(MainRecordedWrappedHookWorkflow).replay_workflow(history)
    assert replay.replay_failure is None


_unwrapped_hook_agent = Agent(
    FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')])),
    name='unwrapped_hook',
    deps_type=type(None),
    capabilities=[HouseStyleReminder(), TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class UnwrappedHookWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _unwrapped_hook_agent.run(prompt)).output


async def test_an_unwrapped_hook_records_no_wrapped_hooks_patch_marker(client: Client):
    """A run with no wrapper standing in for a capability with durable operations isn't asked the patch."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnwrappedHookWorkflow],
        plugins=[AgentPlugin(_unwrapped_hook_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            UnwrappedHookWorkflow.run, args=['Hello'], id=f'unwrapped-hook-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        assert await handle.result() == 'done'
    history = await handle.fetch_history()

    assert scheduled_activity_types(history) == snapshot(
        [
            'agent__unwrapped_hook__capability__house_style_reminder__before_model_request',
            'agent__unwrapped_hook__model_request',
        ]
    )
    assert _WRAPPED_HOOKS_PATCH not in _patch_ids(history)


def test_durability_explicit_name_overrides_agent_name_and_supports_unnamed_agent():
    named_agent = Agent(_durability_fn_model, name='agent-name', capabilities=[TemporalDurability(name='custom')])
    bound = TemporalDurability.from_agent(named_agent)
    assert bound is not None
    assert bound.name == 'custom'
    activity_names = [
        ActivityDefinition.must_from_callable(activity).name  # pyright: ignore[reportUnknownMemberType]
        for activity in bound.temporal_activities
    ]
    assert all(name is not None and name.startswith('agent__custom__') for name in activity_names)

    unnamed_agent = Agent(_durability_fn_model, capabilities=[TemporalDurability(name='unnamed-custom')])
    unnamed_bound = TemporalDurability.from_agent(unnamed_agent)
    assert unnamed_bound is not None
    assert unnamed_bound.name == 'unnamed-custom'


def test_durability_override_capabilities_must_keep_the_bound_durability():
    """`override(capabilities=...)` refuses a list without the bound `TemporalDurability`, even outside a workflow.

    The constructed `TemporalDurability` is not the bound copy the agent registered its activities with, so passing
    it is refused too.
    """
    durability = TemporalDurability()
    agent = Agent(_durability_fn_model, name='durability_override_keep', capabilities=[durability])
    message = snapshot(
        "`override(capabilities=...)` replaces the agent's capabilities, so the list must keep, unchanged, the "
        'item of `agent.effective_root_capability.capabilities` that holds the bound `TemporalDurability` the '
        'agent registered its durable activities with. A `TemporalDurability` you construct, or the bound one '
        'inside another capability, would be bound again. Build the list from '
        '`agent.effective_root_capability.capabilities`, for example '
        '`agent.override(capabilities=[*agent.effective_root_capability.capabilities, extra])`.'
    )

    with pytest.raises(UserError) as dropped:
        with agent.override(capabilities=[_OverrideExtra()]):
            pass
    assert str(dropped.value) == message

    with pytest.raises(UserError) as unbound:
        with agent.override(capabilities=[durability, _OverrideExtra()]):
            pass
    assert str(unbound.value) == message

    with agent.override(capabilities=[*agent.root_capability.capabilities, _OverrideExtra()]):
        result = agent.run_sync('Hello')
    request = result.all_messages()[0]
    assert isinstance(request, ModelRequest)
    assert request.instructions == 'extra'


def test_durability_override_capabilities_keeps_a_wrapped_durability():
    """A durability capability behind a wrapper is kept when the wrapper is passed through."""
    agent = Agent(
        _durability_fn_model,
        name='durability_override_wrapped',
        capabilities=[WrapperCapability(wrapped=TemporalDurability())],
    )

    with agent.override(capabilities=[*agent.root_capability.capabilities, _OverrideExtra()]):
        pass

    with pytest.raises(UserError, match='holds the bound `TemporalDurability`'):
        with agent.override(capabilities=[_OverrideExtra()]):
            pass


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in REBIND_CASES])
def test_durability_override_capabilities_refuses_a_list_that_would_bind_it_again(case: RebindCase):
    """The bound `TemporalDurability` held other than by an item of `root_capability.capabilities` is refused unbound.

    Nested in a new container, wrapped again, or taken from `from_agent()` out of its wrapper, it would go through
    `for_agent` again and register its activities a second time. Temporal keeps no registry to observe that in, so
    the test counts `_bind_for_agent` calls.
    """
    durability = TemporalDurability()
    agent = Agent(
        _durability_fn_model,
        name=f'durability_override_{case.id}',
        capabilities=[WrapperCapability(wrapped=durability) if case.wrap_durability else durability],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    capabilities = case.capabilities(agent, bound)

    with patch.object(
        TemporalDurability,
        '_bind_for_agent',
        autospec=True,
        side_effect=TemporalDurability._bind_for_agent,  # pyright: ignore[reportPrivateUsage]
    ) as bind_for_agent:
        with pytest.raises(UserError, match='must keep, unchanged, the item'):
            with agent.override(capabilities=capabilities):
                pass
    assert bind_for_agent.call_count == 0


def test_durability_temporal_activities_rejects_child_workflow_metadata_capability():
    """Selector-based child workflow metadata also requires plugin registration."""
    agent = Agent(
        _durability_fn_model,
        name='test',
        capabilities=[
            SetToolMetadata(temporal={'child_workflow': ChildWorkflowConfig()}),
            TemporalDurability(),
        ],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None

    with pytest.raises(
        UserError,
        match=r'cannot be used when a tool is configured to run as a child workflow(?s:.*)`AgentPlugin\(agent, register_workflows=False\)`',
    ):
        _ = bound.temporal_activities


# --- _find_model_id rejects unregistered models ---


_rt_primary_model = FunctionModel(_durability_model_fn, model_name='primary')


_rt_alt_model = FunctionModel(
    lambda messages, info: ModelResponse(parts=[TextPart(content='alt-response')]),
    model_name='alt',
)


_rt_durability = TemporalDurability(models={'alt': _rt_alt_model}, activity_config=BASE_ACTIVITY_CONFIG)


_rt_agent = Agent(_rt_primary_model, name='runtime_model_test', capabilities=[_rt_durability])


@workflow.defn
class RuntimeModelWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _rt_agent.run(prompt, model=_rt_alt_model)
        return result.output


async def test_durability_runtime_registered_model_is_used(client: Client):
    """agent.run(model=registered_model) routes through the registered model's activity."""
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[RuntimeModelWorkflow], plugins=[AgentPlugin(_rt_agent)]
    ):
        output = await client.execute_workflow(
            RuntimeModelWorkflow.run,
            args=['ignored'],
            id='RuntimeModelWorkflow',
            task_queue=TASK_QUEUE,
        )
    assert output == 'alt-response'


# --- Deps-aware model resolution via the `ResolveModelId` capability ---


def _tenant_resolver(ctx: ModelResolutionContext[str], model_id: str) -> FunctionModel | None:
    """Resolve the 'tenant-model' alias to a model built from the run's deps.

    Matches the alias exactly: the run's original model-id string (not the resolved
    model's `'function:tenant-model'`) is what crosses the durable boundary, so the
    worker-side re-resolution sees the same string the caller wrote.
    """
    if model_id != 'tenant-model':
        return None
    tenant = ctx.deps

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=f'tenant:{tenant}')])

    return FunctionModel(fn, model_name='tenant-model')


_tenant_agent = Agent(
    _rt_primary_model,
    name='tenant_resolver_test',
    deps_type=str,
    capabilities=[ResolveModelId(_tenant_resolver), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class TenantModelWorkflow:
    @workflow.run
    async def run(self, tenant: str) -> str:
        result = await _tenant_agent.run('hi', model='tenant-model', deps=tenant)
        # A string the resolver doesn't recognize defers to the default `infer_model` flow.
        fallthrough = await _tenant_agent.run('hi', model='test', deps=tenant)
        return f'{result.output} | {fallthrough.output}'


async def test_durability_resolve_model_id_capability_is_deps_aware(client: Client):
    """A deps-aware `ResolveModelId` resolver rebuilds the model with the run's deps inside the activity.

    The response content is produced by the model *inside* the model-request activity, so it
    proves the activity re-ran the capability chain with the deserialized deps — not just that
    the workflow-side resolution saw them.

    The resolver is deliberately *synchronous*: workflow-side resolution runs before
    `TemporalDurability.wrap_run`'s `disable_threads()` guard is active, so this also pins
    that `ResolveModelId` invokes sync resolvers inline rather than via a thread executor
    (which is unavailable inside the deterministic workflow sandbox and would hang).
    """
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[TenantModelWorkflow], plugins=[AgentPlugin(_tenant_agent)]
    ):
        for tenant in ('acme', 'globex'):
            output = await client.execute_workflow(
                TenantModelWorkflow.run,
                args=[tenant],
                id=f'TenantModelWorkflow-{tenant}',
                task_queue=TASK_QUEUE,
            )
            assert output == f'tenant:{tenant} | success (no tool calls)'


_alias_default_agent = Agent(
    'tenant-model',
    name='alias_default_test',
    deps_type=str,
    capabilities=[ResolveModelId(_tenant_resolver), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class AliasDefaultWorkflow:
    @workflow.run
    async def run(self, tenant: str) -> str:
        result = await _alias_default_agent.run('hi', deps=tenant)
        return result.output


async def test_durability_alias_default_model(client: Client):
    """An agent whose *default* model is an alias only a `ResolveModelId` capability can resolve.

    `infer_model` can't build `'tenant-model'`, so binding registers no concrete default;
    every request carries the raw alias string across the activity boundary and the
    worker-side chain re-resolves it with the run's deps.
    """
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[AliasDefaultWorkflow], plugins=[AgentPlugin(_alias_default_agent)]
    ):
        output = await client.execute_workflow(
            AliasDefaultWorkflow.run,
            args=['acme'],
            id='AliasDefaultWorkflow',
            task_queue=TASK_QUEUE,
        )
    assert output == 'tenant:acme'


# --- Outer capability swaps `request_context.model` inside a workflow ---


# The swapped-in model never runs — the request is rejected before it is dispatched — so this
# reuses the shared durability model function rather than defining an unreachable one.
_swap_target_registered = FunctionModel(_durability_model_fn)


class _SwapModelCapability(AbstractCapability[Any]):
    """Outer capability that swaps the request's model to a fresh, unregistered instance."""

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request_context.model = FunctionModel(_durability_model_fn)
        return request_context


_swap_model_durability = TemporalDurability(
    # A *different* instance is registered under the same `model_id`: registration is matched by
    # identity, so the swapped-in instance is still unregistered.
    models={_swap_target_registered.model_id: _swap_target_registered},
    activity_config=BASE_ACTIVITY_CONFIG,
)


_swap_model_agent = Agent(
    _durability_fn_model,
    name='durability_swap_model_agent',
    capabilities=[_SwapModelCapability(), _swap_model_durability],
)


@workflow.defn
class SwapModelWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _swap_model_agent.run(prompt)
        return result.output  # pragma: no cover


async def test_durability_outer_capability_model_swap_rejected(client: Client):
    """A model swapped in by an outer capability's `before_model_request` is rejected too.

    Managed-style capabilities sit outside the durability capability and may replace
    `request_context.model` with a freshly-built instance the registry has never seen. Another
    instance registered under the same `model_id` doesn't make it registered — registration is
    matched by identity, and rebuilding from a `model_id` is exactly the assumption this rejects.
    Such a capability should supply its model through `resolve_model_id` (from a string) instead.
    """
    async with Worker(
        client, task_queue=TASK_QUEUE, workflows=[SwapModelWorkflow], plugins=[AgentPlugin(_swap_model_agent)]
    ):
        with workflow_raises(
            UserError,
            snapshot(
                "The model instance 'function:function:_durability_model_fn:' was not registered with `TemporalDurability`, so it cannot be used inside a workflow. A `Model` instance cannot be serialized across the activity boundary, and rebuilding it from its `model_id` would build a different model — the same model name on the provider the worker environment implies — so the request would go to another endpoint with other credentials. Register the instance in `models=` on `TemporalDurability` and reference it by key (or pass the registered instance), or pass a model-name string and build the instance from it with a `ResolveModelId` capability."
            ),
        ):
            await client.execute_workflow(
                SwapModelWorkflow.run,
                args=['ignored'],
                id='SwapModelWorkflow',
                task_queue=TASK_QUEUE,
            )


# --- `register_model()` after construction ---


_register_later_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)


_register_later_agent = Agent(_rt_primary_model, name='register_model_later', capabilities=[_register_later_durability])


@workflow.defn
class RegisterModelLaterWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        # `agent.override` is a context variable, so it has to be entered where `agent.run` is: in the workflow.
        with _register_later_agent.override(model='test'):
            by_key = await _register_later_agent.run(prompt)
        with _register_later_agent.override(model=_rt_alt_model):
            by_instance = await _register_later_agent.run(prompt)
        return [by_key.output, by_instance.output]


async def test_durability_register_model_after_construction(client: Client):
    """A model registered with `register_model` after the agent was built is selected by key or instance.

    The workflow runs unsandboxed so it shares the test's agent and registry: a sandboxed workflow re-imports
    the agent's module, so a registration made in test setup wouldn't reach it.
    """
    _register_later_durability.register_model('test', _rt_alt_model)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RegisterModelLaterWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        plugins=[AgentPlugin(_register_later_agent)],
    ):
        output = await client.execute_workflow(
            RegisterModelLaterWorkflow.run,
            args=['hello'],
            id='RegisterModelLaterWorkflow',
            task_queue=TASK_QUEUE,
        )
    assert output == ['alt-response', 'alt-response']


# --- Unregistered `Model` instances are rejected ---


# A per-tenant endpoint and API key: rebuilding this from `'openai:gpt-5.6-sol'` on the worker
# would quietly send the request to `api.openai.com` with the ambient key instead.
_tenant_endpoint_model = OpenAIChatModel(
    'gpt-5.6-sol',
    provider=OpenAIProvider(api_key='tenant-key', base_url='https://tenant.example.com/v1', http_client=http_client),
)


_unregistered_instance_agent = Agent(
    _rt_primary_model,
    name='durability_unregistered_instance',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class UnregisteredModelInstanceWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _unregistered_instance_agent.run(prompt, model=_tenant_endpoint_model)
        return result.output  # pragma: no cover


async def test_durability_unregistered_model_instance_errors(client: Client):
    """An unregistered `Model` instance is rejected in the workflow, before any activity runs.

    A `Model` can't be serialized into an activity, and rebuilding this one from its `model_id`
    would build the same model name on the default provider — dropping the tenant's `base_url` and
    API key, so the request would silently go to `api.openai.com` with the worker's credentials.
    Registering the instance in `models=`, or passing a string a `ResolveModelId` capability builds
    on the worker, are the two supported paths.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnregisteredModelInstanceWorkflow],
        plugins=[AgentPlugin(_unregistered_instance_agent)],
    ):
        with workflow_raises(
            UserError,
            snapshot(
                "The model instance 'openai:gpt-5.6-sol' was not registered with `TemporalDurability`, so it cannot be used inside a workflow. A `Model` instance cannot be serialized across the activity boundary, and rebuilding it from its `model_id` would build a different model — the same model name on the provider the worker environment implies — so the request would go to another endpoint with other credentials. Register the instance in `models=` on `TemporalDurability` and reference it by key (or pass the registered instance), or pass a model-name string and build the instance from it with a `ResolveModelId` capability."
            ),
        ):
            await client.execute_workflow(
                UnregisteredModelInstanceWorkflow.run,
                args=['ignored'],
                id='UnregisteredModelInstanceWorkflow',
                task_queue=TASK_QUEUE,
            )


# --- Runtime capability validation ---


async def test_per_run_hooks_only_capability_allowed_inside_workflow():
    """Temporal permits hooks-only per-run capabilities but rejects executing toolsets.

    Not a VCR test: the workflow context is faked to reach the guard, which makes no provider request.
    """

    @dataclass
    class _BaseOne(AbstractCapability[None]):
        pass

    @dataclass
    class _BaseTwo(AbstractCapability[None]):
        pass

    @dataclass
    class _ExtraOne(AbstractCapability[None]):
        pass

    @dataclass
    class _ExtraTwo(AbstractCapability[None]):
        def get_toolset(self) -> FunctionToolset[None]:
            return FunctionToolset()

    @dataclass
    class _SkipRequest(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            raise SkipModelRequest(ModelResponse(parts=[TextPart(content='skipped')]))

    def base_factory(ctx: RunContext[None]) -> AbstractCapability[None]:
        return CombinedCapability([_BaseOne(), _BaseTwo(), _SkipRequest()])

    def extra_factory(ctx: RunContext[None]) -> AbstractCapability[None]:
        return CombinedCapability([_ExtraOne(), _ExtraTwo()])

    agent = Agent(
        TestModel(),
        name='runtime_capability_layers',
        deps_type=type(None),
        capabilities=[base_factory, WrapperCapability(wrapped=TemporalDurability())],
    )

    # Only `in_workflow` is faked, so keep the default-ID hook and replay telemetry off the real workflow APIs.
    with (
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.in_workflow', return_value=True),
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.patched', return_value=False),
        patch(
            'pydantic_ai.durable_exec.temporal._durability.workflow.unsafe.is_replaying_history_events',
            return_value=False,
        ),
    ):
        result = await agent.run('hello', capabilities=[_ExtraOne()])
        assert result.output == 'skipped'

        with pytest.raises(UserError, match='Capabilities added per-run inside a Temporal workflow'):
            await agent.run('hello', capabilities=[extra_factory])


@dataclass
class _SkipEveryModelRequest(AbstractCapability[None]):
    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        raise SkipModelRequest(ModelResponse(parts=[TextPart(content='skipped')]))


@dataclass
class _PerRunExternalToolset(AbstractCapability[None]):
    def get_toolset(self) -> ExternalToolset[None]:
        return ExternalToolset(tool_defs=[ToolDefinition(name='per_run_external')], id='per_run_external')


@dataclass
class _PerRunFunctionToolset(AbstractCapability[None]):
    opt_out: Literal['metadata', 'durable'] | None = None

    def get_toolset(self) -> FunctionToolset[None]:
        toolset = FunctionToolset[None](id='per_run_function')

        @toolset.tool_plain(
            metadata={'temporal': False} if self.opt_out == 'metadata' else None, durable=self.opt_out != 'durable'
        )
        async def per_run_tool() -> str:  # pragma: no cover
            return 'ran'

        return toolset


@dataclass
class _PerRunDynamicToolset(AbstractCapability[None]):
    def get_toolset(self) -> Callable[[RunContext[None]], FunctionToolset[None]]:
        def factory(ctx: RunContext[None]) -> FunctionToolset[None]:  # pragma: no cover
            return FunctionToolset()

        return factory


@dataclass
class _PerRunDurableOperation(AbstractCapability[None]):
    id: str | None = 'per_run_operation'

    @durable_operation('fetch')
    async def fetch(self, ctx: RunContext[None]) -> str:  # pragma: no cover
        return 'fetched'


@dataclass
class _PerRunModelResolver(AbstractCapability[None]):
    async def resolve_model_id(
        self, ctx: ModelResolutionContext[None], *, model_id: str
    ) -> Model | None:  # pragma: no cover
        return None


@dataclass
class _PerRunModelSupplier(AbstractCapability[None]):
    def get_model(self) -> Model:
        return TestModel()


@dataclass
class _PerRunModelWrapper(AbstractCapability[None]):
    def get_wrapper_model(self, model: Model) -> Model | None:  # pragma: no cover
        return None


@dataclass
class _HooksOnlyWrapper(WrapperCapability[None]):
    pass


@dataclass
class _PerRunToolsetWrapper(AbstractCapability[None]):
    def get_wrapper_toolset(self, toolset: AbstractToolset[None]) -> AbstractToolset[None] | None:  # pragma: no cover
        return None


class _ToolsetWrappingCombined(CombinedCapability[None]):
    def get_wrapper_toolset(self, toolset: AbstractToolset[None]) -> AbstractToolset[None] | None:  # pragma: no cover
        return None


@dataclass
class _PerRunWorkspace(AbstractCapability[None]):
    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        return None


@dataclass
class _ModelWrappingWrapper(WrapperCapability[None]):
    def get_wrapper_model(self, model: Model) -> Model | None:  # pragma: no cover
        return None


@dataclass
class _ToolsetWrappingWrapper(WrapperCapability[None]):
    def get_wrapper_toolset(self, toolset: AbstractToolset[None]) -> AbstractToolset[None] | None:  # pragma: no cover
        return None


class _ModelWrappingCombined(CombinedCapability[None]):
    def get_wrapper_model(self, model: Model) -> Model | None:  # pragma: no cover
        return None


@pytest.mark.parametrize(
    ('capability', 'allowed'),
    [
        pytest.param(_PerRunExternalToolset(), True, id='non-executing-toolset'),
        pytest.param(_PerRunFunctionToolset(opt_out='metadata'), True, id='opted-out-function-toolset'),
        pytest.param(_PerRunFunctionToolset(opt_out='durable'), True, id='non-durable-function-toolset'),
        pytest.param(_PerRunFunctionToolset(), False, id='function-toolset'),
        pytest.param(_HooksOnlyWrapper(wrapped=_SkipEveryModelRequest()), True, id='hooks-only-wrapper'),
        pytest.param(_PerRunDynamicToolset(), False, id='dynamic-toolset'),
        pytest.param(_PerRunDurableOperation(), False, id='durable-operation'),
        pytest.param(_HooksOnlyWrapper(wrapped=_PerRunDurableOperation()), False, id='wrapper-over-durable-operation'),
        pytest.param(_PerRunModelResolver(), False, id='resolve-model-id'),
        pytest.param(_PerRunModelSupplier(), False, id='supplies-model'),
        pytest.param(_PerRunModelWrapper(), False, id='wraps-model'),
        pytest.param(
            _HooksOnlyWrapper(wrapped=CombinedCapability([_PerRunModelWrapper()])),
            False,
            id='wrapper-over-combined-wraps-model',
        ),
        pytest.param(
            _HooksOnlyWrapper(wrapped=_ModelWrappingCombined([_SkipEveryModelRequest()])),
            False,
            id='wrapper-over-model-wrapping-combined',
        ),
        pytest.param(_PerRunToolsetWrapper(), False, id='wraps-toolsets'),
        pytest.param(
            _HooksOnlyWrapper(wrapped=_ToolsetWrappingCombined([_SkipEveryModelRequest()])),
            False,
            id='toolset-wrapping-combined',
        ),
        pytest.param(
            _HooksOnlyWrapper(wrapped=CombinedCapability([_PerRunToolsetWrapper()])),
            False,
            id='wrapper-over-combined-wraps-toolsets',
        ),
        pytest.param(_ModelWrappingWrapper(wrapped=_SkipEveryModelRequest()), False, id='model-wrapping-wrapper'),
        pytest.param(_ToolsetWrappingWrapper(wrapped=_SkipEveryModelRequest()), False, id='toolset-wrapping-wrapper'),
        pytest.param(_PerRunWorkspace(), False, id='supplies-workspace'),
    ],
)
async def test_per_run_capability_needing_registration_rejected_inside_workflow(
    capability: AbstractCapability[None], allowed: bool
):
    """A per-run capability is only allowed when nothing it adds needs registering when the agent is built.

    Durable operations are registered for construction-time capabilities only, and only the model ID crosses into
    the model request activity, so per-run capabilities that choose the model are refused too. Not a VCR test: the
    workflow context is faked to reach the guard, which makes no provider request.
    """
    agent = Agent(
        TestModel(),
        name='runtime_capability_registration',
        deps_type=type(None),
        capabilities=[_SkipEveryModelRequest(), TemporalDurability()],
    )

    with (
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.in_workflow', return_value=True),
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.patched', return_value=False),
        patch(
            'pydantic_ai.durable_exec.temporal._durability.workflow.unsafe.is_replaying_history_events',
            return_value=False,
        ),
    ):
        if allowed:
            result = await agent.run('hello', capabilities=[capability])
            assert result.output == 'skipped'
        else:
            with pytest.raises(UserError, match='Capabilities added per-run inside a Temporal workflow'):
                await agent.run('hello', capabilities=[capability])


def test_durability_plugin_requires_durability_capability():
    """`AgentPlugin` raises a clear error when the agent has no `TemporalDurability`."""
    plain_agent = Agent(_durability_fn_model, name='no_cap_agent')
    with pytest.raises(UserError, match='no `TemporalDurability` capability'):
        AgentPlugin(plain_agent)


def test_durability_unwrapped_toolset_without_id_is_allowed():
    """An unwrapped leaf toolset doesn't need an ID because it isn't registered as an activity."""
    durability = TemporalDurability()
    agent = Agent(
        _durability_fn_model,
        name='no_id_test',
        toolsets=[ExternalToolset(tool_defs=[ToolDefinition(name='ext_tool')])],
        capabilities=[durability],
    )
    assert TemporalDurability.from_agent(agent) is not None


# --- Capability events emitted workflow-side reach the handler activity ---


@dataclass
class _EmittingCapability(AbstractCapability[Any]):
    """Emits a capability event from a hook, which runs in workflow code."""

    event_factory: Any = None

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        await ctx.emit(self.event_factory())
        return request_context


_emitted_handler_events: list[tuple[str, str, bool]] = []


async def _capability_event_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        # `isinstance` against the class this module imported, which is the point: the sandbox
        # re-executes application modules, and the payload still validates into the host's class.
        if isinstance(event, DurableCheckpointEvent):
            _emitted_handler_events.append((type(event).__name__, event.label, activity.in_activity()))


_capability_event_agent = Agent(
    TestModel(custom_output_text='done'),
    name='durability_capability_event_agent',
    capabilities=[
        _EmittingCapability(id='emitter', event_factory=lambda: DurableCheckpointEvent(label='one')),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_capability_event_handler),
    ],
)


@workflow.defn
class CapabilityEventWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _capability_event_agent.run(prompt)).output


async def test_durability_capability_event_reaches_event_stream_handler_activity(client: Client) -> None:
    """A capability event emitted workflow-side reaches the handler activity as a typed event.

    Hooks run in workflow code, so the event reaches the run's event stream directly, rather than being
    carried in an activity's result, and is dispatched to the durability handler in its own activity,
    where it has to survive the payload round trip rather than degrading to `UnknownCapabilityEvent`.

    Class identity survives too. The sandbox re-executes application modules, so the workflow side
    holds its own copy of the event class, but `set_replay_isolation_guard` keeps the host's class
    registered and the family schema canonicalizes the copy on the way out. The handler's own
    `isinstance` check is what asserts it.
    """
    _emitted_handler_events.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CapabilityEventWorkflow],
        plugins=[AgentPlugin(_capability_event_agent)],
    ):
        assert (
            await client.execute_workflow(
                CapabilityEventWorkflow.run,
                args=['Hello'],
                id=CapabilityEventWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )
            == 'done'
        )

    assert _emitted_handler_events == [('DurableCheckpointEvent', 'one', True)]


class _Unserializable:
    pass


_unserializable_event_agent = Agent(
    TestModel(custom_output_text='done'),
    name='durability_unserializable_event_agent',
    capabilities=[
        _EmittingCapability(id='emitter', event_factory=lambda: DurableUnserializableEvent(blob=_Unserializable())),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_capability_event_handler),
    ],
)


@workflow.defn
class UnserializableEventWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _unserializable_event_agent.run(prompt)).output


async def test_durability_unserializable_event_payload_names_events(client: Client) -> None:
    """An event payload that can't be serialized reports the surfaces that ride activity payloads."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnserializableEventWorkflow],
        plugins=[AgentPlugin(_unserializable_event_agent)],
    ):
        with workflow_raises(
            UserError,
            f'A value passed to a Temporal activity failed to be serialized '
            f'(Unable to serialize unknown type: {_Unserializable!r}). '
            "Temporal requires all values that are passed to activities to be serializable using Pydantic's "
            '`TypeAdapter`. Besides `deps`, this includes `model_settings`, the `RunContext` `metadata` and '
            '`tool_call_metadata`, tool `metadata`, and the payload fields of any emitted `CustomEvent` or '
            '`CapabilityEvent`, which ride the event stream handler activity.',
        ):
            await client.execute_workflow(
                UnserializableEventWorkflow.run,
                args=['Hello'],
                id=UnserializableEventWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )


@dataclass
class _TemporalDynamicToolCapability(AbstractCapability[Any]):
    def get_toolset(self) -> FunctionToolset[Any]:
        toolset = FunctionToolset[Any]()

        @toolset.tool_plain
        def dynamic_capability_tool() -> str:
            assert activity.in_activity()
            return 'called in activity'

        return toolset


def _temporal_dynamic_capability_factory(ctx: RunContext[Any]) -> AbstractCapability[Any]:
    return _TemporalDynamicToolCapability()


_temporal_dynamic_capability_agent = Agent(
    TestModel(),
    name='temporal_dynamic_capability_agent',
    capabilities=[
        DynamicCapability(_temporal_dynamic_capability_factory, id='dyn'),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class TemporalDynamicCapabilityWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _temporal_dynamic_capability_agent.run('Call the tool')).output


async def test_durability_dynamic_capability_tool_runs_in_activity(client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalDynamicCapabilityWorkflow],
        plugins=[AgentPlugin(_temporal_dynamic_capability_agent)],
    ):
        output = await client.execute_workflow(
            TemporalDynamicCapabilityWorkflow.run,
            id='test_temporal_dynamic_capability',
            task_queue=TASK_QUEUE,
        )
    assert output == '{"dynamic_capability_tool":"called in activity"}'


_temporal_per_step_tools_seen: list[list[str]] = []


def _temporal_refund_status() -> str:
    assert activity.in_activity()
    return 'refund issued'


def _temporal_per_step_factory(ctx: RunContext[object]) -> AbstractCapability[object] | None:
    if ctx.run_step < 2:
        return None
    return Capability[object](
        id='refunds', description='Refund tools.', tools=[_temporal_refund_status], defer_loading=True
    )


def _temporal_per_step_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    revealed = info.model_request_parameters.revealed_tool_names
    _temporal_per_step_tools_seen.append(
        sorted(
            tool_def.name for tool_def in info.function_tools if not tool_def.defer_loading or tool_def.name in revealed
        )
    )
    step = sum(isinstance(message, ModelResponse) for message in messages)
    if step == 0:
        return ModelResponse(parts=[ToolCallPart('_temporal_ping', {}, tool_call_id='ping')])
    if step == 1:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
    if step == 2:
        return ModelResponse(parts=[ToolCallPart('_temporal_refund_status', {}, tool_call_id='status')])
    return ModelResponse(parts=[TextPart('done')])


def _temporal_ping() -> str:
    return 'pong'


_temporal_per_step_capability_agent = Agent(
    FunctionModel(_temporal_per_step_model),
    name='temporal_per_step_capability_agent',
    tools=[_temporal_ping],
    capabilities=[
        DynamicCapability(_temporal_per_step_factory, id='dyn_per_step', per_run_step=True),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class TemporalPerStepCapabilityWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _temporal_per_step_capability_agent.run('Refund my order')).output


async def test_durability_per_step_dynamic_capability_appearing_mid_run(client: Client):
    """An on-demand capability a per-step factory first returns mid-run stays hidden until loaded, then runs in an activity."""
    _temporal_per_step_tools_seen.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalPerStepCapabilityWorkflow],
        plugins=[AgentPlugin(_temporal_per_step_capability_agent)],
    ):
        output = await client.execute_workflow(
            TemporalPerStepCapabilityWorkflow.run,
            id='test_temporal_per_step_capability',
            task_queue=TASK_QUEUE,
        )
    assert output == 'done'
    # The model is offered the tools it can call: `_temporal_refund_status` only once `refunds` is loaded.
    assert _temporal_per_step_tools_seen == snapshot(
        [
            ['_temporal_ping', 'load_capability'],
            ['_temporal_ping', 'load_capability'],
            ['_temporal_ping', '_temporal_refund_status', 'load_capability'],
            ['_temporal_ping', '_temporal_refund_status', 'load_capability'],
        ]
    )


def _temporal_leaving_factory(ctx: RunContext[object]) -> AbstractCapability[object] | None:
    if ctx.run_step == 4:
        return None
    return Capability[object](
        id='refunds', description='Refund tools.', tools=[_temporal_refund_status], defer_loading=True
    )


def _temporal_leaving_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    revealed = info.model_request_parameters.revealed_tool_names
    _temporal_per_step_tools_seen.append(
        sorted(
            tool_def.name for tool_def in info.function_tools if not tool_def.defer_loading or tool_def.name in revealed
        )
    )
    step = sum(isinstance(message, ModelResponse) for message in messages)
    if step in (0, 4):
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id=f'load-{step}')])
    if step in (1, 5):
        return ModelResponse(parts=[ToolCallPart('_temporal_refund_status', {}, tool_call_id=f'status-{step}')])
    if step in (2, 3):
        return ModelResponse(parts=[ToolCallPart('_temporal_ping', {}, tool_call_id=f'ping-{step}')])
    return ModelResponse(parts=[TextPart('done')])


_temporal_leaving_capability_agent = Agent(
    FunctionModel(_temporal_leaving_model),
    name='temporal_leaving_capability_agent',
    tools=[_temporal_ping],
    capabilities=[
        DynamicCapability(_temporal_leaving_factory, id='dyn_leaving', per_run_step=True),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class TemporalLeavingCapabilityWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        result = await _temporal_leaving_capability_agent.run('Refund my order')
        return [
            f'message {index}: unloaded {part.unloaded}'
            for index, message in enumerate(result.all_messages())
            for part in message.parts
            if isinstance(part, CapabilityLoadDeltaPart)
        ]


@pytest.mark.moves_cache_prefix(reason='a loaded capability that leaves mid-run takes its tools out of the request')
async def test_durability_per_step_dynamic_capability_leaving_is_unloaded(client: Client):
    """A loaded capability a per-step factory stops returning is unloaded at that step, and loaded again on return."""
    _temporal_per_step_tools_seen.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalLeavingCapabilityWorkflow],
        plugins=[AgentPlugin(_temporal_leaving_capability_agent)],
    ):
        unloads = await client.execute_workflow(
            TemporalLeavingCapabilityWorkflow.run,
            id='test_temporal_per_step_capability_leaving',
            task_queue=TASK_QUEUE,
        )
    assert unloads == snapshot(["message 6: unloaded ['refunds']"])
    assert _temporal_per_step_tools_seen == snapshot(
        [
            ['_temporal_ping', 'load_capability'],
            ['_temporal_ping', '_temporal_refund_status', 'load_capability'],
            ['_temporal_ping', '_temporal_refund_status', 'load_capability'],
            ['_temporal_ping', 'load_capability'],
            ['_temporal_ping', 'load_capability'],
            ['_temporal_ping', '_temporal_refund_status', 'load_capability'],
            ['_temporal_ping', '_temporal_refund_status', 'load_capability'],
        ]
    )


def test_durability_dynamic_capability_requires_id() -> None:
    with pytest.raises(UserError, match=r"DynamicCapability\(\.\.\., id='user-tools'\)"):
        Agent(
            TestModel(),
            name='idless_dynamic_capability',
            capabilities=[
                DynamicCapability(_temporal_dynamic_capability_factory),
                TemporalDurability(),
            ],
        )


async def test_durability_dynamic_capability_transparent_outside_workflow():
    """Outside a workflow, dynamic-capability tools resolve and run inline, not via activities.

    The durable wrapper's `for_run` must hand the run the *resolved* dynamic toolset:
    delegating to the unresolved construction-time factory would silently contribute no tools.
    """
    in_activity_flags: list[bool] = []

    def dynamic_tool() -> str:
        in_activity_flags.append(activity.in_activity())
        return 'inline result'

    def factory(ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return Capability(tools=[dynamic_tool])

    agent = Agent(
        TestModel(),
        name='temporal_dynamic_capability_outside',
        capabilities=[
            DynamicCapability(factory, id='dyn_outside'),
            TemporalDurability(),
        ],
    )

    result = await agent.run('Call the tool')
    assert result.output == '{"dynamic_tool":"inline result"}'
    assert in_activity_flags == [False]


# --- ImageGeneration through a durable run ---


class _DurabilityImageGenerationModel(TestImageGenerationModel):
    """Fails the activity unless the direct generator ran inside one."""

    async def generate(
        self,
        prompt: str,
        *,
        images: Sequence[ImageGenerationInput] | None = None,
        settings: ImageGenerationSettings | None = None,
    ) -> ImageGenerationResult:
        assert activity.in_activity()
        return await super().generate(prompt, images=images, settings=settings)


def _durability_image_generation_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('generate_image', {'prompt': 'A tiny test image'})])
    image = next(
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )
    assert isinstance(image, BinaryImage), image
    return ModelResponse(parts=[TextPart(f'{image.media_type} {len(image.data)}')])


_durability_image_generation_agent = Agent(
    FunctionModel(_durability_image_generation_fn),
    name='durability_image_generation_agent',
    capabilities=[
        ImageGeneration(
            native=False,
            local=ImageGenerator(_DurabilityImageGenerationModel()),
            id='images',
        ),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class TemporalImageGenerationWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _durability_image_generation_agent.run('Generate an image')).output


async def test_durability_image_generation_capability_runs_in_activity(client: Client):
    """An `ImageGeneration` capability generates inside an activity, and the bytes cross back.

    The pieces are pinned separately elsewhere — a `BinaryImage` as an activity result payload, the
    capability toolset resolving activity-side — but not the combination this exercises: an agent
    carrying `ImageGeneration(id=...)` registering its `generate_image` toolset with the worker and
    running it in a durable workflow, with the generated image returned as the tool-result payload.

    The tool return is only observable inside `_durability_image_generation_fn`, which is where the
    `BinaryImage` check lives; the workflow hands back the agent's `str` output, so the projection is
    how that observation gets out. `67` is the length of the fixed 1x1 PNG `TestImageGenerationModel`
    returns, so the pair pins that a 67-byte `image/png` crossed the activity boundary intact.

    A generator that ran in workflow code instead trips the `activity.in_activity()` assert above,
    where an `AssertionError` is a workflow-*task* failure that Temporal retries forever — hence the
    short `execution_timeout`, so that regression fails the test instead of hanging it.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TemporalImageGenerationWorkflow],
        plugins=[AgentPlugin(_durability_image_generation_agent)],
    ):
        output = await client.execute_workflow(
            TemporalImageGenerationWorkflow.run,
            id='test_temporal_image_generation',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == snapshot('image/png 67')


def _deferred_billing_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Loads `billing` and calls its tool only when asked about an invoice, then answers with what the tool said."""
    prompt = ''.join(
        str(part.content)
        for m in messages
        if isinstance(m, ModelRequest)
        for part in m.parts
        if isinstance(part, UserPromptPart)
    )
    returns = {
        part.tool_name: part.content
        for m in messages
        if isinstance(m, ModelRequest)
        for part in m.parts
        if isinstance(part, ToolReturnPart)
    }
    if 'billing_invoice' in returns:
        return ModelResponse(parts=[TextPart(str(returns['billing_invoice']))])
    if any(tool.name == 'billing_invoice' for tool in info.function_tools):
        return ModelResponse(parts=[ToolCallPart('billing_invoice', {})])
    if 'invoice' in prompt and 'load_capability' not in returns:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'billing'})])
    return ModelResponse(parts=[TextPart('Nothing to bill.')])


def _deferred_billing_tools(ctx: RunContext[None]) -> FunctionToolset[None]:
    toolset = FunctionToolset[None](id='deferred_billing_inner')

    @toolset.tool_plain
    def billing_invoice() -> str:
        return 'Invoice paid.'

    return toolset


# A dynamic toolset, which `main` listed in a discovery activity on every step even while its capability was unloaded.
_deferred_billing_agent = Agent(
    FunctionModel(_deferred_billing_model),
    name='deferred_billing_agent',
    deps_type=type(None),
    capabilities=[
        Capability[None](
            id='billing',
            description='Billing tools.',
            toolsets=[DynamicToolset(_deferred_billing_tools, id='invoice_lookup')],
            defer_loading=True,
        ),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DeferredBillingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _deferred_billing_agent.run(prompt)).output


async def test_durability_deferred_capability_toolset_is_listed_by_an_activity_only_once_loaded(client: Client):
    """A run that never loads a deferred dynamic toolset's capability schedules nothing for it; one that does, at the load, and replays.

    Not a VCR test: it pins the activity history and replay of a `FunctionModel` workflow, which a provider cassette
    can't show.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DeferredBillingWorkflow],
        plugins=[AgentPlugin(_deferred_billing_agent)],
    ):
        quiet = await client.start_workflow(
            DeferredBillingWorkflow.run, args=['Hello'], id='quiet-deferred', task_queue=TASK_QUEUE
        )
        assert await quiet.result() == 'Nothing to bill.'
        quiet_history = await quiet.fetch_history()
        loading = await client.start_workflow(
            DeferredBillingWorkflow.run, args=['Was my invoice paid?'], id='loading-deferred', task_queue=TASK_QUEUE
        )
        assert await loading.result() == 'Invoice paid.'
        loading_history = await loading.fetch_history()

    assert [name for name in scheduled_activity_types(quiet_history) if 'invoice_lookup' in name] == []
    assert [name for name in scheduled_activity_types(loading_history) if 'invoice_lookup' in name]
    for history in (quiet_history, loading_history):
        replay = await Replayer(workflows=[DeferredBillingWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(
            history
        )
        assert replay.replay_failure is None


# --- A loaded capability's instruction block across workflows ---


def _loaded_instructions_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if not any(isinstance(message, ModelResponse) for message in messages):
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'loaded-notes'}, tool_call_id='load')])
    return ModelResponse(parts=[TextPart('noted')])


_loaded_instructions_agent = Agent(
    FunctionModel(_loaded_instructions_model),
    name='loaded_instructions_agent',
    deps_type=type(None),
    capabilities=[
        Capability[None](id='loaded-notes', description='Notes.', instructions='Keep notes short.', defer_loading=True),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class LoadedInstructionsWorkflow:
    @workflow.run
    async def run(self, prompt: str, message_history: list[ModelMessage] | None) -> list[ModelMessage]:
        result = await _loaded_instructions_agent.run(prompt, message_history=message_history)
        return result.all_messages()


async def test_durability_loaded_capability_instructions_keep_their_id(client: Client):
    """A loaded capability's instruction block keeps its `capability:<id>` id through the payload converter.

    History returned from one workflow and passed to the next crosses the converter twice, so the next run's
    instruction tracking sees the block as the capability's and doesn't state it again.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[LoadedInstructionsWorkflow],
        plugins=[AgentPlugin(_loaded_instructions_agent)],
    ):
        first = await client.execute_workflow(
            LoadedInstructionsWorkflow.run,
            args=['take a note', None],
            id=f'{LoadedInstructionsWorkflow.__name__}-first',
            task_queue=TASK_QUEUE,
        )
        second = await client.execute_workflow(
            LoadedInstructionsWorkflow.run,
            args=['another note', first],
            id=f'{LoadedInstructionsWorkflow.__name__}-second',
            task_queue=TASK_QUEUE,
        )

    statements = [
        (str(part.id), part.content)
        for message in second
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]
    assert statements == [('capability:loaded-notes', 'Keep notes short.')]


# --- Loading a deferred capability from code with `ctx.load_capability` ---


def _code_load_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Opens a case, calls `code_load_invoice` once it's visible, then answers with its result."""
    returns = {
        part.tool_name: part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    if 'code_load_invoice' in returns:
        return ModelResponse(parts=[TextPart(str(returns['code_load_invoice']))])
    if 'code_load_invoice' in {tool.name for tool in info.function_tools}:
        return ModelResponse(parts=[ToolCallPart('code_load_invoice', {}, tool_call_id='invoice')])
    return ModelResponse(parts=[ToolCallPart('open_case', {}, tool_call_id='open')])


def _code_load_billing() -> Capability[None]:
    billing = Capability[None](
        id='code-load-billing', description='Billing.', instructions='Quote the invoice.', defer_loading=True
    )

    @billing.tool_plain
    def code_load_invoice() -> str:
        return 'Invoice paid.'

    return billing


_code_load_hooks = Hooks[None]()


@_code_load_hooks.on.after_tool_execute
async def _load_billing_after_open_case(
    ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any], result: Any
) -> Any:
    if tool_def.name == 'open_case':
        ctx.load_capability('code-load-billing')
    return result


_code_load_hook_agent = Agent(
    FunctionModel(_code_load_model),
    name='code_load_hook_agent',
    deps_type=type(None),
    capabilities=[_code_load_billing(), _code_load_hooks, TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@_code_load_hook_agent.tool_plain(name='open_case')
def _code_load_open_case() -> str:
    return 'Case opened.'


@workflow.defn
class CodeLoadHookWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _code_load_hook_agent.run('Was my invoice paid?')).output


async def test_durability_load_capability_from_tool_hook(client: Client):
    """A tool hook runs in the workflow, so it can load a capability whose tool then runs in an activity, and it replays."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CodeLoadHookWorkflow],
        plugins=[AgentPlugin(_code_load_hook_agent)],
    ):
        handle = await client.start_workflow(
            CodeLoadHookWorkflow.run, id=CodeLoadHookWorkflow.__name__, task_queue=TASK_QUEUE
        )
        output = await handle.result()
        history = await handle.fetch_history()

    replay = await Replayer(workflows=[CodeLoadHookWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)

    assert (output, replay.replay_failure) == ('Invoice paid.', None)


_code_load_tool_agent = Agent(
    FunctionModel(_code_load_model),
    name='code_load_tool_agent',
    deps_type=type(None),
    capabilities=[_code_load_billing(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@_code_load_tool_agent.tool(name='open_case')
async def _code_load_open_case_and_load(ctx: RunContext[None]) -> str:
    ctx.load_capability('code-load-billing')
    return 'Case opened.'  # pragma: no cover


@workflow.defn
class CodeLoadToolWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _code_load_tool_agent.run('Open a billing case.')).output


async def test_durability_load_capability_from_tool_raises(client: Client):
    """A tool runs in an activity, whose recorded result replays without re-running it, so loading from it raises."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CodeLoadToolWorkflow],
        plugins=[AgentPlugin(_code_load_tool_agent)],
    ):
        with workflow_activity_raises(
            UserError,
            '`ctx.load_capability()` is not supported inside a durable execution activity, step, or task, whose '
            'recorded result is replayed without re-running your code. Load the capability from a tool hook such as '
            '`after_tool_execute` instead.',
        ):
            await client.execute_workflow(
                CodeLoadToolWorkflow.run, id=CodeLoadToolWorkflow.__name__, task_queue=TASK_QUEUE
            )


_load_before_run_hooks = Hooks[None]()


@_load_before_run_hooks.on.before_run
async def _load_billing_before_run(ctx: RunContext[None]) -> None:
    ctx.load_capability('code-load-billing')


_load_before_request_hooks = Hooks[None]()


@_load_before_request_hooks.on.before_model_request
async def _load_billing_before_request(
    ctx: RunContext[None], request_context: ModelRequestContext
) -> ModelRequestContext:
    ctx.load_capability('code-load-billing')
    return request_context


_load_after_request_hooks = Hooks[None]()


@_load_after_request_hooks.on.after_model_request
async def _load_billing_after_request(
    ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
) -> ModelResponse:
    if response.tool_calls:
        ctx.load_capability('code-load-billing')
    return response


_code_load_after_request_agent = Agent(
    FunctionModel(_code_load_model),
    name='code_load_after_request_agent',
    deps_type=type(None),
    capabilities=[
        _code_load_billing(),
        _load_after_request_hooks,
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@_code_load_after_request_agent.tool_plain(name='open_case')
def _code_load_after_request_open_case() -> str:
    return 'Case opened.'


@workflow.defn
class CodeLoadAfterRequestWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _code_load_after_request_agent.run('Was my invoice paid?')).output


_code_load_before_run_agent = Agent(
    FunctionModel(_code_load_model),
    name='code_load_before_run_agent',
    deps_type=type(None),
    capabilities=[
        _code_load_billing(),
        _load_before_run_hooks,
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


_code_load_before_request_agent = Agent(
    FunctionModel(_code_load_model),
    name='code_load_before_request_agent',
    deps_type=type(None),
    capabilities=[
        _code_load_billing(),
        _load_before_request_hooks,
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class CodeLoadBeforeRunWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _code_load_before_run_agent.run('Was my invoice paid?')).output


@workflow.defn
class CodeLoadBeforeRequestWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _code_load_before_request_agent.run('Was my invoice paid?')).output


@pytest.mark.parametrize(
    'agent, workflow_cls',
    [
        (_code_load_before_run_agent, CodeLoadBeforeRunWorkflow),
        (_code_load_before_request_agent, CodeLoadBeforeRequestWorkflow),
        (_code_load_after_request_agent, CodeLoadAfterRequestWorkflow),
    ],
    ids=['before_run', 'before_model_request', 'after_model_request'],
)
async def test_durability_load_capability_from_a_capability_hook(
    client: Client, agent: Agent[None, str], workflow_cls: type[Any]
):
    """Capability hooks run in the workflow, so a load from one takes effect on the request that follows and replays.

    From `before_run` or `before_model_request` that's the first request; from `after_model_request` on the response
    that opens a case, the next one. Either way the model calls the capability's tool once it has it.
    """
    async with Worker(client, task_queue=TASK_QUEUE, workflows=[workflow_cls], plugins=[AgentPlugin(agent)]):
        handle = await client.start_workflow(workflow_cls.run, id=workflow_cls.__name__, task_queue=TASK_QUEUE)
        output = await handle.result()
        history = await handle.fetch_history()

    replay = await Replayer(workflows=[workflow_cls], plugins=[PydanticAIPlugin()]).replay_workflow(history)

    assert (output, replay.replay_failure) == ('Invoice paid.', None)


# --- Capability-contributed toolsets ---


def _durability_call_where_am_i(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart(str(part.content))])
    return ModelResponse(parts=[ToolCallPart('where_am_i', {}, tool_call_id='call-1')])


def where_am_i() -> str:
    return 'activity' if activity.in_activity() else 'workflow'


_durability_cap_toolset_agent = Agent(
    FunctionModel(_durability_call_where_am_i),
    name='durability_cap_toolset_agent',
    capabilities=[
        Toolset(FunctionToolset([where_am_i], id='cap_tools')),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DurabilityCapabilityToolsetWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _durability_cap_toolset_agent.run(prompt)
        return result.output


async def test_durability_temporalizes_capability_contributed_toolsets(allow_model_requests: None, client: Client):
    """Toolsets contributed by other capabilities run as Temporal activities.

    Durability capabilities are in the `innermost` ordering tier, so `Agent.__init__` binds
    them only after every other capability's contributed toolsets have been extracted into
    `agent.toolsets`. Without that two-phase binding, the `Toolset(...)` capability's tools
    would be invisible to `for_agent` and run unwrapped (non-deterministically) inside the
    workflow instead of in an activity.
    """
    durability = TemporalDurability.from_agent(_durability_cap_toolset_agent)
    assert durability is not None
    assert 'agent__durability_cap_toolset_agent__toolset__cap_tools__call_tool' in [
        ActivityDefinition.must_from_callable(act).name  # pyright: ignore[reportUnknownMemberType]
        for act in durability.temporal_activities
    ]

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityCapabilityToolsetWorkflow],
        plugins=[AgentPlugin(_durability_cap_toolset_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityCapabilityToolsetWorkflow.run,
            args=['Where does the tool run?'],
            id=DurabilityCapabilityToolsetWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == 'activity'


@dataclass
class _ReplacedDesk(AbstractCapability[Any]):
    """A capability whose `for_run` replaces it with a group, as Harness `Skills` does."""

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        # A member with no toolset: Temporal refuses a toolset added at run time.
        return CombinedCapability([Thinking()])


replaced_desk_durable_agent = Agent(
    TestModel(),
    name='durability_replaced_desk_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG), _ReplacedDesk(id='support')],
)


@workflow.defn
class ReplacedDeskWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await replaced_desk_durable_agent.run(prompt)).output


async def test_durability_run_span_records_a_capability_its_for_run_replaced(
    allow_model_requests: None, client_with_logfire: Client, capfire: CaptureLogfire
):
    """The workflow's run span records the configured capability with the id the user gave it and what it became."""
    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[ReplacedDeskWorkflow],
        plugins=[AgentPlugin(replaced_desk_durable_agent)],
    ):
        await client_with_logfire.execute_workflow(
            ReplacedDeskWorkflow.run, args=['Hello'], id=ReplacedDeskWorkflow.__name__, task_queue=TASK_QUEUE
        )

    [run_span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict()
        if span['name'] == 'invoke_agent durability_replaced_desk_agent'
    ]
    capabilities = json.loads(run_span['attributes']['pydantic_ai.capabilities'])
    [desk] = capabilities['pydantic_ai.capabilities.AbstractCapability']
    assert desk['id'] == 'support'
    assert desk['members'] == {
        'pydantic_ai.capabilities.Thinking': [{'id': 'thinking', 'defer_loading': False, 'active': True}]
    }


# --- Mid-run tool population changes (https://github.com/pydantic/pydantic-ai/issues/7251) ---


def _population_change_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `unlock`, then `later` once it is advertised, then finish."""
    returned = {part.tool_name for message in messages for part in message.parts if isinstance(part, ToolReturnPart)}
    if 'unlock' not in returned:
        return ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')])
    if 'later' not in returned and any(tool.name == 'later' for tool in info.function_tools):
        return ModelResponse(parts=[ToolCallPart('later', {}, tool_call_id='c2')])
    return ModelResponse(parts=[TextPart('done')])


async def _admit_later_from_step_two(ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    # Workflow-side and derived from the run step, so replay resolves the same population.
    return [tool_def for tool_def in tool_defs if tool_def.name != 'later' or ctx.run_step > 1]


def _unlock() -> str:
    return 'unlocked'


def _later() -> str:
    return 'later ran'


population_change_agent = Agent(
    FunctionModel(_population_change_model_fn),
    name='durability_population_change',
    toolsets=[
        FunctionToolset(tools=[Tool(_unlock, name='unlock'), Tool(_later, name='later')], id='population_change')
    ],
    capabilities=[
        PrepareTools(_admit_later_from_step_two),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class PopulationChangeWorkflow:
    @workflow.run
    async def run(self) -> list[list[str]]:
        result = await population_change_agent.run('go')
        return [
            part.tools_added
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolAvailabilityDeltaPart)
        ]


async def test_population_change_delta_is_recorded_once_and_replays(client: Client):
    """A mid-run newcomer is recorded once in the workflow, and replaying the workflow history reproduces it exactly.

    The diff runs in workflow code, so a replay re-derives the same baseline from the same steps and
    writes the same delta: any divergence would surface as a non-determinism `replay_failure`.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[PopulationChangeWorkflow],
        plugins=[AgentPlugin(population_change_agent)],
    ):
        handle = await client.start_workflow(
            PopulationChangeWorkflow.run,
            id=f'{PopulationChangeWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        deltas = await handle.result()
        history = await handle.fetch_history()

    assert deltas == [['later']]
    replay = await Replayer(workflows=[PopulationChangeWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    assert replay.replay_failure is None


# --- Delta events take an `event_stream_handler` activity of their own ---
#
# `ToolAvailabilityDeltaEvent` for a mid-run tool population change (2.60, #9405) and `ModelSettingsDeltaEvent` for a
# named `thinking` level (2.62, #11111) are dispatched to the durability's `event_stream_handler` like any other
# workflow-side event, so each adds an activity that histories recorded before those releases don't have.

_delta_handler_events: list[str] = []


async def _delta_event_handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for event in stream:
        _delta_handler_events.append(type(event).__name__)


async def _done_stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


async def _population_change_stream_fn(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    """Stream what `_population_change_model_fn` returns: a handler makes every model request a streamed one."""
    part = _population_change_model_fn(messages, info).parts[0]
    if isinstance(part, ToolCallPart):
        yield {0: DeltaToolCall(name=part.tool_name, json_args='{}', tool_call_id=part.tool_call_id)}
    else:
        yield 'done'


thinking_level_handler_agent = Agent(
    FunctionModel(stream_function=_done_stream_fn),
    name='durability_thinking_level_handler',
    model_settings={'thinking': 'low'},
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_delta_event_handler)],
)


population_change_handler_agent = Agent(
    FunctionModel(stream_function=_population_change_stream_fn),
    name='durability_population_change_handler',
    toolsets=[
        FunctionToolset(tools=[Tool(_unlock, name='unlock'), Tool(_later, name='later')], id='population_change')
    ],
    capabilities=[
        PrepareTools(_admit_later_from_step_two),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG, event_stream_handler=_delta_event_handler),
    ],
)


@workflow.defn
class ThinkingLevelHandlerWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await thinking_level_handler_agent.run('go')).output


@workflow.defn
class PopulationChangeHandlerWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await population_change_handler_agent.run('go')).output


async def _record_delta_event_history(
    client: Client, workflow_type: type[Any], agent: Agent[None, str]
) -> WorkflowHistory:
    task_queue = f'{workflow_type.__name__}-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[workflow_type],
        plugins=[AgentPlugin(agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            workflow_type.__name__, id=task_queue, task_queue=task_queue, result_type=str
        )
        assert await handle.result() == 'done'
        return await handle.fetch_history()


def _scheduled_activity_kinds(history: WorkflowHistory) -> list[str]:
    return [
        event.activity_task_scheduled_event_attributes.activity_type.name.rsplit('__', 1)[-1]
        for event in history.events
        if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
    ]


@pytest.mark.parametrize(
    ('workflow_type', 'agent', 'delta_event_type', 'activities', 'earlier_activities', 'handled_events'),
    [
        pytest.param(
            ThinkingLevelHandlerWorkflow,
            thinking_level_handler_agent,
            ModelSettingsDeltaEvent,
            snapshot(['event_stream_handler', 'model_request_stream']),
            snapshot(['model_request_stream']),
            snapshot(['ModelSettingsDeltaEvent', 'PartStartEvent', 'FinalResultEvent', 'PartEndEvent']),
            id='thinking-level',
        ),
        pytest.param(
            PopulationChangeHandlerWorkflow,
            population_change_handler_agent,
            ToolAvailabilityDeltaEvent,
            snapshot(
                [
                    'model_request_stream',
                    'event_stream_handler',
                    'call_tool',
                    'event_stream_handler',
                    'event_stream_handler',
                    'model_request_stream',
                    'event_stream_handler',
                    'call_tool',
                    'event_stream_handler',
                    'model_request_stream',
                ]
            ),
            snapshot(
                [
                    'model_request_stream',
                    'event_stream_handler',
                    'call_tool',
                    'event_stream_handler',
                    'model_request_stream',
                    'event_stream_handler',
                    'call_tool',
                    'event_stream_handler',
                    'model_request_stream',
                ]
            ),
            snapshot(
                [
                    'PartStartEvent',
                    'PartEndEvent',
                    'FunctionToolCallEvent',
                    'FunctionToolResultEvent',
                    'ToolAvailabilityDeltaEvent',
                    'PartStartEvent',
                    'PartEndEvent',
                    'FunctionToolCallEvent',
                    'FunctionToolResultEvent',
                    'PartStartEvent',
                    'FinalResultEvent',
                    'PartEndEvent',
                ]
            ),
            id='tool-population-change',
        ),
    ],
)
async def test_delta_event_handler_activity_breaks_replay_of_earlier_histories(
    client: Client,
    monkeypatch: pytest.MonkeyPatch,
    workflow_type: type[Any],
    agent: Agent[None, str],
    delta_event_type: type[AgentStreamEvent],
    activities: list[str],
    earlier_activities: list[str],
    handled_events: list[str],
):
    """A delta event takes a handler activity of its own, so a history recorded without it fails replay with `TMPRL1100`.

    Pins the activity sequence these events produce today: changing it breaks replay of in-flight workflows the
    same way again, which `docs/harness/temporal.md` documents for the upgrades that introduced them.

    The earlier history is recorded with the event left out of handler dispatch, which is the activity sequence
    the releases before it recorded, since they didn't emit it. Unsandboxed, so the patched dispatch is the one the
    workflow runs.
    """
    _delta_handler_events.clear()
    history = await _record_delta_event_history(client, workflow_type, agent)
    assert _scheduled_activity_kinds(history) == activities
    assert _delta_handler_events == handled_events

    with monkeypatch.context() as patch_dispatch:
        patch_dispatch.setattr(
            'pydantic_ai.durable_exec._base.MODEL_RESPONSE_STREAM_EVENT_TYPES',
            (*MODEL_RESPONSE_STREAM_EVENT_TYPES, delta_event_type),
        )
        earlier_history = await _record_delta_event_history(client, workflow_type, agent)
    assert _scheduled_activity_kinds(earlier_history) == earlier_activities

    replayer = Replayer(
        workflows=[workflow_type], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    )
    assert (await replayer.replay_workflow(history)).replay_failure is None
    replay = await replayer.replay_workflow(earlier_history, raise_on_replay_failure=False)
    assert isinstance(replay.replay_failure, NondeterminismError)
    assert (
        f"[TMPRL1100] Nondeterminism error: Activity type of scheduled event 'agent__{agent.name}__model_request_stream'"
        f" does not match activity type of activity command 'agent__{agent.name}__event_stream_handler'"
    ) in str(replay.replay_failure)


# --- The replay patch hook a capability asks through `ctx.durability` ---

_REPLAY_PATCH = 'tests:replay_patch_hook'


@dataclass
class _AsksReplayPatch(AbstractCapability[None]):
    """Asks whether the run takes a patched path as it starts, as code that adds durable units behind a patch would.

    `asks=False` stands in for the code before the patch, which never asked.
    """

    asks: bool = True
    answers: list[tuple[str, bool]] = field(default_factory=list[tuple[str, bool]])

    async def before_run(self, ctx: RunContext[None]) -> None:
        if self.asks:
            self.answers.append(('run', await replay_patched(ctx, _REPLAY_PATCH)))


_asks_replay_patch = _AsksReplayPatch()


def _ask_in_unit_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('ask_in_unit', {}, tool_call_id='ask')])
    return ModelResponse(parts=[TextPart('done')])


_replay_patch_agent = Agent(
    FunctionModel(_ask_in_unit_then_finish),
    name='replay_patch',
    deps_type=type(None),
    capabilities=[_asks_replay_patch, TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG)],
)


@_replay_patch_agent.tool
async def ask_in_unit(ctx: RunContext[None]) -> str:
    _asks_replay_patch.answers.append(('unit', await replay_patched(ctx, _REPLAY_PATCH)))
    return 'asked'


@workflow.defn
class ReplayPatchWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _replay_patch_agent.run(prompt)).output


@pytest.mark.parametrize(
    'started_with_patch', [True, False], ids=['started with the patch', 'recorded before the patch']
)
async def test_replay_patch_hook_replays_the_answer_the_history_recorded(
    client: Client, monkeypatch: pytest.MonkeyPatch, started_with_patch: bool
) -> None:
    """A history recorded before the patch replays with `_patched` `False`; one started with it replays `True`.

    The recording run doesn't ask when it stands for the code before the patch, so its history holds no marker, as
    that code's would. The tool asks in its activity, where nothing replays the code, so it gets `True` and records no
    marker. Not a VCR test: it pins the markers Temporal records and replays; the model is a `FunctionModel`.
    """
    _asks_replay_patch.answers.clear()
    monkeypatch.setattr(_asks_replay_patch, 'asks', started_with_patch)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ReplayPatchWorkflow],
        plugins=[AgentPlugin(_replay_patch_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            ReplayPatchWorkflow.run, args=['Ask.'], id=f'replay-patch-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        assert await handle.result() == 'done'
    history = await handle.fetch_history()
    assert _asks_replay_patch.answers == [*([('run', True)] if started_with_patch else []), ('unit', True)]
    assert (_REPLAY_PATCH in _patch_ids(history)) is started_with_patch

    monkeypatch.undo()
    _asks_replay_patch.answers.clear()
    replay = await _wrapped_hook_replayer(ReplayPatchWorkflow).replay_workflow(history)
    assert replay.replay_failure is None
    assert _asks_replay_patch.answers == [('run', started_with_patch)]


async def test_replay_patch_hook_is_applied_outside_a_workflow() -> None:
    """Outside a workflow nothing replays the run, so `_patched` is `True` without asking `workflow.patched`."""
    _asks_replay_patch.answers.clear()
    assert (await _replay_patch_agent.run('Ask.')).output == 'done'
    assert _asks_replay_patch.answers == [('run', True), ('unit', True)]
