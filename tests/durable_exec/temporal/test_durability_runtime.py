from __future__ import annotations

import json
import sys
import uuid
from collections.abc import (
    Mapping,
    Sequence,
)
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import timedelta
from types import NoneType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    computed_field,
    field_serializer,
)
from pydantic_core import PydanticSerializationError, to_json

from pydantic_ai import (
    Agent,
    BinaryContent,
    BinaryImage,
    DocumentUrl,
    FunctionToolset,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    MultiModalContent,
    RequestUsage,
    RunContext,
    RunUsage,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai._ssrf import DownloadTooLargeError
from pydantic_ai.agent import WrapperAgent
from pydantic_ai.capabilities import (
    FileUnderstanding,
    Instrumentation,
    durable_operation,
)
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
    AgentNode,
    NodeResult,
    WrapRunHandler,
)
from pydantic_ai.capabilities.combined import CombinedCapability
from pydantic_ai.exceptions import (
    UserError,
)
from pydantic_ai.messages import CapabilitySource, OperatorSource, StatePart, UploadedFile
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.run import AgentRunResult, PendingMessagePriority
from pydantic_ai.workspaces import CommandResult, Workspace, WorkspaceBackend, WorkspaceRef, WrapperWorkspace
from pydantic_graph import End, GraphBuilder, StepContext

try:
    from temporalio import activity, workflow
    from temporalio.client import (
        Client,
        WorkflowFailureError,
        WorkflowHistory,
    )
    from temporalio.common import RetryPolicy
    from temporalio.contrib.pydantic import ToJsonOptions
    from temporalio.converter import DataConverter
    from temporalio.exceptions import ActivityError, ApplicationError
    from temporalio.worker import (
        ActivityInboundInterceptor,
        ExecuteActivityInput,
        Interceptor,
        Replayer,
        UnsandboxedWorkflowRunner,
        Worker,
    )
    from temporalio.workflow import (
        ActivityConfig,
        ChildWorkflowConfig,
    )

    from pydantic_ai.durable_exec.temporal import (
        AgentPlugin,
        PydanticAIPayloadConverter,
        PydanticAIPlugin,
        TemporalDurability,
    )
    from pydantic_ai.durable_exec.temporal._durability import worker_registrations
    from pydantic_ai.durable_exec.temporal._run_context import TemporalRunContext

    from .main_recorded_unserializable import (
        MAIN_RECORDED_UNSERIALIZABLE_HISTORY,
        MAIN_RECORDED_UNSERIALIZABLE_WORKFLOW_ID,
        MainRecordedUnserializableWorkflow,
        main_recorded_unserializable_agent,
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
    from ...conftest import IsDatetime, IsSameStr, IsStr
    from ...models.conftest import scale_download_limits, serve_text_files
    from ...workspace_fakes import FakeWorkspace
    from ..decision_spans import ShipIt, ShipItDecisionModel, decide_span_lineage

    # `_shared` loads the same sandbox-sensitive modules, so import it passed-through as well.
    from ._shared import (
        BASE_ACTIVITY_CONFIG,
        TASK_QUEUE,
        _durability_fn_model,  # pyright: ignore[reportPrivateUsage]
        workflow_activity_raises,
    )


# No `xdist_group`: see `temporal_env` in `conftest.py`.


def test_durability_engine_spec_declares_how_workflow_code_runs():
    """Workflow code replays and runs on a loop other threads can't wake.

    Not a VCR test: the spec is a static declaration that involves no provider request for a cassette to cover.
    """
    spec = TemporalDurability.engine_spec
    assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (True, False)
    assert spec._records_unit_failures is True  # pyright: ignore[reportPrivateUsage]


_sync_graph_builder = GraphBuilder(name='run_sync_graph', input_type=str, output_type=str)


@_sync_graph_builder.step
async def _echo_step(ctx: StepContext[None, None, str]) -> str:
    return ctx.inputs  # pragma: no cover


_sync_graph_builder.add(
    _sync_graph_builder.edge_from(_sync_graph_builder.start_node).to(_echo_step),
    _sync_graph_builder.edge_from(_echo_step).to(_sync_graph_builder.end_node),
)


_sync_graph = _sync_graph_builder.build()


@workflow.defn
class GraphRunSyncWorkflow:
    @workflow.run
    async def run(self) -> str:
        return _sync_graph.run_sync(inputs='hello')


async def test_durability_graph_run_sync_in_workflow_fails_the_workflow(client: Client):
    """`Graph.run_sync()` inside a workflow fails the workflow too, not just the workflow task.

    `pydantic_graph`'s sync entry points raise `UnsupportedEventLoopError` directly rather than going
    through the `pydantic_ai` wrapper that converts it to `UserError`, so the plugin has to recognize
    that type as well; otherwise this path keeps hanging with a good message nobody ever sees.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[GraphRunSyncWorkflow],
    ):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                GraphRunSyncWorkflow.run,
                id=GraphRunSyncWorkflow.__name__,
                task_queue=TASK_QUEUE,
            )

    assert 'does not implement `run_until_complete()`' in str(exc_info.value.cause)


# --- `RunContext.in_durable_context` ---


def _in_durable_context_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart(content=f'activity: {part.content}')])
    return ModelResponse(parts=[ToolCallPart(tool_name='tool_in_durable_context', args='{}')])


async def tool_in_durable_context(ctx: RunContext[None]) -> bool:
    return ctx.in_durable_context


class _ReportInDurableContext(AbstractCapability[Any]):
    async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        return replace(result, output=f'workflow: {ctx.in_durable_context}, {result.output}')


_in_durable_context_agent = Agent(
    FunctionModel(_in_durable_context_model_fn),
    name='durability_in_durable_context',
    toolsets=[FunctionToolset(tools=[tool_in_durable_context], id='in_durable_context')],
    capabilities=[_ReportInDurableContext(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class InDurableContextWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _in_durable_context_agent.run(prompt)
        return result.output


async def test_durability_run_context_in_durable_context(client: Client):
    """`ctx.in_durable_context` is `True` in workflow code only, not in activities or outside a workflow."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[InDurableContextWorkflow],
        plugins=[AgentPlugin(_in_durable_context_agent)],
    ):
        output = await client.execute_workflow(
            InDurableContextWorkflow.run,
            args=['Hello'],
            id=InDurableContextWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
    assert output == 'workflow: True, activity: False'

    result = await _in_durable_context_agent.run('Hello')
    assert result.output == 'workflow: False, activity: False'


# --- Default `run_id` and `conversation_id` ---


def _stable_ids_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    if returns < 2:
        return ModelResponse(parts=[ToolCallPart(tool_name='record_ids', args='{}', tool_call_id=f'call-{returns}')])
    return ModelResponse(parts=[TextPart(content='done')])


_stable_ids_seen: list[tuple[str | None, str | None]] = []


async def record_ids(ctx: RunContext[object]) -> str:
    _stable_ids_seen.append((ctx.run_id, ctx.conversation_id))
    return 'ok'


_stable_ids_agent = Agent(
    FunctionModel(_stable_ids_model_fn),
    name='durability_stable_ids',
    toolsets=[FunctionToolset(tools=[record_ids], id='stable_ids')],
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


_stable_ids_later_draws: list[str] = []


@workflow.defn
class StableIdsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        result = await _stable_ids_agent.run(prompt)
        # What the workflow's own code draws next depends on how many draws the agent run made.
        _stable_ids_later_draws.append(str(workflow.uuid4()))
        return [result.run_id, result.conversation_id]


async def test_durability_default_ids_survive_replay(client: Client):
    """Without `run_id=` or `conversation_id=`, every replay of the workflow resolves the same IDs.

    With workflow caching off, the worker replays the workflow from history for each activity result,
    so before the IDs were replay-stable, each tool activity saw a different `run_id`.
    """
    _stable_ids_seen.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StableIdsWorkflow],
        plugins=[AgentPlugin(_stable_ids_agent)],
        max_cached_workflows=0,
    ):
        handle = await client.start_workflow(
            StableIdsWorkflow.run, args=['Hello'], id=f'stable-ids-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        run_id, conversation_id = await handle.result()
    assert _stable_ids_seen == [(run_id, conversation_id)] * 2
    assert run_id.startswith(f'{handle.result_run_id}:')
    assert conversation_id != run_id


# --- Each step of each run sees its own run's context ---


_step_run_marker: ContextVar[str | None] = ContextVar('_step_run_marker', default=None)


_step_scope_seen: list[tuple[str, str | None, bool]] = []


@dataclass
class _MarkRunInWrapRun(AbstractCapability[str]):
    """Sets a context variable in `wrap_run`, and records what each node hook sees of it and of the run context."""

    async def wrap_run(self, ctx: RunContext[str], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        _step_run_marker.set(ctx.deps)
        return await handler()

    async def before_node_run(self, ctx: RunContext[str], *, node: AgentNode[str]) -> AgentNode[str]:
        current = get_current_run_context()
        _step_scope_seen.append(
            (ctx.deps, _step_run_marker.get(), current is not None and current.run_id == ctx.run_id)
        )
        return node


async def _count_step(ctx: RunContext[str]) -> str:
    return ctx.deps


_step_scope_agent = Agent(
    TestModel(call_tools=['_count_step']),
    name='durability_step_scope',
    deps_type=str,
    toolsets=[FunctionToolset(tools=[_count_step], id='step_scope')],
    capabilities=[_MarkRunInWrapRun(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class StepScopeWorkflow:
    @workflow.run
    async def run(self) -> tuple[list[tuple[str, str | None, bool]], list[str]]:
        # The hooks run in the workflow, so each replay records what they see afresh.
        _step_scope_seen.clear()
        async with (
            _step_scope_agent.iter('a', deps='A') as run_a,
            _step_scope_agent.iter('b', deps='B') as run_b,
        ):
            runs = [run_a, run_b]
            nodes: list[NodeResult[str]] = [run_a.next_node, run_b.next_node]
            while not all(isinstance(node, End) for node in nodes):
                for index, agent_run in enumerate(runs):
                    node = nodes[index]
                    nodes[index] = node if isinstance(node, End) else await agent_run.next(node)
        assert run_a.result is not None and run_b.result is not None
        return list(_step_scope_seen), [run_a.result.output, run_b.result.output]


async def test_durability_each_step_sees_its_own_run_with_two_runs_advanced_and_no_workflow_cache(client: Client):
    """Two runs opened with `iter()` in one workflow and advanced in turn, with workflow caching off.

    The worker evicts the workflow after each activity and replays it from history, so a step can end in another
    `Context` than it began in. Each node hook of each run still sees its own run's context and the value its own
    `wrap_run` set.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StepScopeWorkflow],
        plugins=[AgentPlugin(_step_scope_agent)],
        max_cached_workflows=0,
    ):
        seen, outputs = await client.execute_workflow(
            StepScopeWorkflow.run, id=f'step-scope-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
    assert len(outputs) == 2
    # (deps, value its `wrap_run` set, whether its own run context is current) at every node hook of both runs.
    assert {tuple(entry) for entry in seen} == {('A', 'A', True), ('B', 'B', True)}


async def test_durability_replays_history_recorded_before_stable_default_ids(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    """A history recorded before every run drew a default `run_id` replays without drawing one.

    Unsandboxed, so the module-level list sees the workflow's draws in both the original run and the replay.
    """
    _stable_ids_later_draws.clear()

    # Without the patch marker, the workflow runs the way it did before: no draw from the workflow's
    # random sequence, and a random `run_id`.
    def unpatched(patch_id: str) -> bool:
        return False

    monkeypatch.setattr(workflow, 'patched', unpatched)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StableIdsWorkflow],
        plugins=[AgentPlugin(_stable_ids_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            StableIdsWorkflow.run, args=['Hello'], id=f'legacy-ids-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        run_id, _ = await handle.result()
    assert ':' not in run_id
    monkeypatch.undo()

    history = await handle.fetch_history()
    replay = await Replayer(
        workflows=[StableIdsWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=UnsandboxedWorkflowRunner()
    ).replay_workflow(history)
    assert replay.replay_failure is None
    # The replay drew nothing for the run's ID, so the workflow's next draw matches the recorded one.
    assert len(_stable_ids_later_draws) == 2 and _stable_ids_later_draws[0] == _stable_ids_later_draws[1]


# --- Durability wrap_run disables threads ---


_threads_durability = TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)


_threads_agent = Agent(_durability_fn_model, name='sync_tool_test', capabilities=[_threads_durability])


@workflow.defn
class ThreadsDurableWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _threads_agent.run(prompt)
        return result.output


async def test_durability_wrap_run_disables_threads(client: Client):
    """wrap_run disables threads when inside a Temporal workflow."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ThreadsDurableWorkflow],
        plugins=[AgentPlugin(_threads_agent)],
    ):
        output = await client.execute_workflow(
            ThreadsDurableWorkflow.run,
            args=['test'],
            id='ThreadsDurableWorkflow',
            task_queue=TASK_QUEUE,
        )
        assert output == 'Echo: test'


# --- Durability validation ---


def test_durability_requires_agent_name():
    """TemporalDurability raises UserError when agent has no name."""
    durability = TemporalDurability()
    with pytest.raises(UserError, match='unique `name`'):
        Agent(_durability_fn_model, capabilities=[durability])


def test_durability_rejects_a_second_engine():
    with pytest.raises(
        UserError,
        match=r'An agent can have only one durable execution engine, but this one would have 2: '
        r'`TemporalDurability`, `TemporalDurability`\.',
    ):
        Agent(
            _durability_fn_model,
            name='duplicate_durability',
            capabilities=[TemporalDurability(), TemporalDurability()],
        )


def test_durability_from_agent_rejects_duplicates():
    """`Agent` refuses a second engine before binding, but `from_agent` accepts any `AbstractAgent`."""

    class _TwoEngines(WrapperAgent[None, str]):
        @property
        def root_capability(self) -> CombinedCapability[None]:
            return CombinedCapability([TemporalDurability(), TemporalDurability()])

    agent = _TwoEngines(Agent(_durability_fn_model, name='duplicate_durability'))
    with pytest.raises(
        UserError,
        match=r'Multiple TemporalDurability capabilities are attached to this agent; attach at most one\.',
    ):
        TemporalDurability.from_agent(agent)


def test_durability_rejects_construction_inside_workflow(monkeypatch: pytest.MonkeyPatch):
    """`TemporalDurability.for_agent` rejects construction inside a workflow.

    Activities have to be registered with the worker before the workflow runs, so
    `for_agent` (which discovers and registers activities) must run at module level
    or in worker setup code — not inside `@workflow.run`.
    """
    from temporalio import workflow as _wf

    monkeypatch.setattr(_wf, 'in_workflow', lambda: True)
    with pytest.raises(UserError, match=r'must be constructed outside of a Temporal workflow'):
        Agent(_durability_fn_model, name='test', capabilities=[TemporalDurability()])


def test_durability_temporal_activities():
    """temporal_activities returns all registered activities after for_agent."""
    agent = Agent(_durability_fn_model, name='test', capabilities=[TemporalDurability()])
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None
    # 5 base activities + call/validation activities for the agent's <agent> FunctionToolset + the external-event `ask`
    assert len(bound.temporal_activities) == 8


def test_durability_temporal_registrations_before_binding():
    """An unbound capability has no Temporal registrations."""
    assert worker_registrations(TemporalDurability()) == ([], [])


def test_durability_temporal_activities_rejects_omitting_child_workflows():
    """Direct activity registration must fail before a worker can omit required workflows."""

    async def child_tool() -> str:
        return 'done'  # pragma: no cover

    toolset = FunctionToolset(id='child_tools')
    toolset.add_function(
        child_tool,
        metadata={'temporal': {'child_workflow': ChildWorkflowConfig()}},
    )
    agent = Agent(
        _durability_fn_model,
        name='test',
        toolsets=[toolset],
        capabilities=[TemporalDurability()],
    )
    bound = TemporalDurability.from_agent(agent)
    assert bound is not None

    with pytest.raises(
        UserError,
        match=r'cannot be used when a tool is configured to run as a child workflow(?s:.*)`AgentPlugin\(agent, register_workflows=False\)`',
    ):
        _ = bound.temporal_activities


def test_durability_activity_config_not_mutated():
    """The capability normalizes the retry policy on copies of the caller's config.

    A `RetryPolicy` (or `ActivityConfig`) shared with other Temporal activities must not
    gain the capability's non-retryable error types, and constructing multiple capabilities
    from the same config must not accumulate duplicate entries.
    """
    retry_policy = RetryPolicy(non_retryable_error_types=['MyError'])
    config = ActivityConfig(start_to_close_timeout=timedelta(seconds=60), retry_policy=retry_policy)

    durability = TemporalDurability(activity_config=config)
    TemporalDurability(activity_config=config)

    assert retry_policy.non_retryable_error_types == ['MyError']
    assert config.get('retry_policy') is retry_policy
    normalized = durability.activity_config.get('retry_policy')
    assert normalized is not None
    assert normalized is not retry_policy
    assert normalized.non_retryable_error_types == [
        'MyError',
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


def test_durability_shared_instance_across_agents():
    """Same TemporalDurability instance can be reused across multiple agents.

    for_agent returns a new bound copy; the original stays pristine.
    """
    durability = TemporalDurability()
    a1 = Agent(_durability_fn_model, name='a1', capabilities=[durability])
    a2 = Agent(_durability_fn_model, name='a2', capabilities=[durability])
    # Original is unbound
    assert durability.name == ''
    assert durability.temporal_activities == []
    # Each agent has its own bound copy
    b1 = TemporalDurability.from_agent(a1)
    b2 = TemporalDurability.from_agent(a2)
    assert b1 is not None and b2 is not None
    assert b1 is not b2
    assert b1.name == 'a1'
    assert b2.name == 'a2'


# --- get_serialization_name returns None ---


class _SentinelContinueAsNew(BaseException):
    """Stand in for `temporalio.workflow.ContinueAsNewError`, which cannot be instantiated directly."""


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('is_async', [False, True])
async def test_durability_continue_as_new_invokes_user_callable(stream: bool, is_async: bool):
    received_contexts: list[RunContext[None]] = []

    def sync_continue_as_new(ctx: RunContext[None]) -> None:
        received_contexts.append(ctx)
        raise _SentinelContinueAsNew

    async def async_continue_as_new(ctx: RunContext[None]) -> None:
        sync_continue_as_new(ctx)

    agent = Agent(
        TestModel(),
        name='can_invoked',
        deps_type=NoneType,
        capabilities=[TemporalDurability(continue_as_new=async_continue_as_new if is_async else sync_continue_as_new)],
    )

    with (
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.in_workflow', return_value=True),
        patch('pydantic_ai.durable_exec.temporal._durability.workflow.patched', return_value=False),
        patch(
            'pydantic_ai.durable_exec.temporal._durability.workflow.info',
            return_value=SimpleNamespace(is_continue_as_new_suggested=lambda: True),
        ),
    ):
        with pytest.raises(_SentinelContinueAsNew):
            if stream:
                async with agent.run_stream('hello'):
                    pass  # pragma: no cover
            else:
                await agent.run('hello')

    assert len(received_contexts) == 1
    assert received_contexts[0].messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        ]
    )


_continue_as_new_model_requests: list[list[ModelMessage]] = []


def _continue_as_new_model_fn(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
    _continue_as_new_model_requests.append(messages)
    tool_return = next(
        (
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'record_transition'
        ),
        None,
    )
    if tool_return is None:
        return ModelResponse(
            parts=[ToolCallPart('record_transition', {'value': 'first request completed'}, tool_call_id='transition')],
            usage=RequestUsage(input_tokens=2, output_tokens=3),
        )
    return ModelResponse(
        parts=[TextPart(f'successor received: {tool_return.content}')],
        usage=RequestUsage(input_tokens=5, output_tokens=7),
    )


def _continue_as_new(ctx: RunContext[None]) -> None:
    workflow.continue_as_new(args=[None, ctx.messages, ctx.usage])


_continue_as_new_durability = TemporalDurability(
    activity_config=BASE_ACTIVITY_CONFIG,
    continue_as_new=_continue_as_new,
)


_continue_as_new_agent = Agent(
    FunctionModel(_continue_as_new_model_fn),
    name='continue_as_new_agent',
    deps_type=NoneType,
    capabilities=[_continue_as_new_durability],
)


@_continue_as_new_agent.tool_plain
def record_transition(value: str) -> str:
    return value


@dataclass
class ContinueAsNewResult:
    output: str
    messages: list[ModelMessage]
    usage: RunUsage
    continued_run_id: str | None


@workflow.defn
class ContinueAsNewWorkflow:
    @workflow.run
    async def run(
        self,
        prompt: str | None,
        message_history: list[ModelMessage] | None = None,
        usage: RunUsage | None = None,
    ) -> ContinueAsNewResult:
        result = await _continue_as_new_agent.run(prompt, message_history=message_history, usage=usage)
        return ContinueAsNewResult(
            output=result.output,
            messages=result.all_messages(),
            usage=result.usage,
            continued_run_id=workflow.info().continued_run_id,
        )


async def test_durability_continue_as_new_real_workflow_transition(client: Client):
    _continue_as_new_model_requests.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ContinueAsNewWorkflow],
        plugins=[AgentPlugin(_continue_as_new_agent)],
    ):
        result = await client.execute_workflow(
            ContinueAsNewWorkflow.run,
            args=['start', None, None],
            id=ContinueAsNewWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert result.output == 'successor received: first request completed'
    assert result.continued_run_id is not None
    assert result.usage == RunUsage(requests=2, input_tokens=7, output_tokens=10, tool_calls=1)
    # The successor run continues the conversation (same `conversation_id`) under a new `run_id`;
    # everything up to the tool return was recorded by the predecessor run.
    predecessor_run_id = IsSameStr()
    conversation_id = IsSameStr()
    assert result.messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='start', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=predecessor_run_id,
                conversation_id=conversation_id,
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='record_transition',
                        args={'value': 'first request completed'},
                        tool_call_id='transition',
                    )
                ],
                usage=RequestUsage(input_tokens=2, output_tokens=3),
                model_name='function:_continue_as_new_model_fn:',
                model_id='function:function:_continue_as_new_model_fn:',
                timestamp=IsDatetime(),
                run_id=predecessor_run_id,
                conversation_id=conversation_id,
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='record_transition',
                        content='first request completed',
                        tool_call_id='transition',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=predecessor_run_id,
                conversation_id=conversation_id,
            ),
            ModelResponse(
                parts=[TextPart(content='successor received: first request completed')],
                usage=RequestUsage(input_tokens=5, output_tokens=7),
                model_name='function:_continue_as_new_model_fn:',
                model_id='function:function:_continue_as_new_model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=conversation_id,
            ),
        ]
    )
    assert result.messages[3].run_id != result.messages[0].run_id
    # The predecessor's request, then the successor's, which resends the carried-over history.
    assert _continue_as_new_model_requests == [result.messages[:1], result.messages[:3]]


_continue_as_new_pending_requests: list[list[ModelMessage]] = []


def _continue_as_new_prompts(messages: Sequence[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


@dataclass
class ContinueAsNewQueuedMessages:
    priority: PendingMessagePriority
    messages: list[ModelMessage]


@dataclass
class ContinueAsNewPendingResult:
    output: str
    messages: list[ModelMessage]
    requests: int
    continued_run_id: str | None


def _continue_as_new_pending_model_fn(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
    _continue_as_new_pending_requests.append(messages)
    prompts = _continue_as_new_prompts(messages)
    if 'follow up when idle' in prompts:
        delivered = ', '.join(prompts)
        return ModelResponse(
            parts=[TextPart(f'followed up after: {delivered}')],
            usage=RequestUsage(input_tokens=11, output_tokens=13),
        )
    if any(
        isinstance(part, ToolReturnPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    ):
        return ModelResponse(
            parts=[TextPart('nothing left to do')],
            usage=RequestUsage(input_tokens=5, output_tokens=7),
        )
    return ModelResponse(
        parts=[ToolCallPart('queue_followups', {}, tool_call_id='queue')],
        usage=RequestUsage(input_tokens=2, output_tokens=3),
    )


def _continue_as_new_with_pending(ctx: RunContext[None]) -> None:
    """Carry the messages still queued along with the history, as the documented example does."""
    queued = [
        ContinueAsNewQueuedMessages(priority=pending.priority, messages=pending.messages)
        for pending in ctx.pending_messages or []
    ]
    workflow.continue_as_new(args=[None, ctx.messages, ctx.usage, queued])


_continue_as_new_pending_agent = Agent(
    FunctionModel(_continue_as_new_pending_model_fn),
    name='continue_as_new_pending_agent',
    deps_type=NoneType,
    capabilities=[
        TemporalDurability(
            activity_config=BASE_ACTIVITY_CONFIG,
            continue_as_new=_continue_as_new_with_pending,
        )
    ],
)


@_continue_as_new_pending_agent.tool
def queue_followups(ctx: RunContext[None]) -> str:
    ctx.enqueue('nudge now', priority='asap')
    ctx.enqueue('follow up when idle', priority='when_idle')
    return 'queued'


@workflow.defn
class ContinueAsNewPendingWorkflow:
    @workflow.run
    async def run(
        self,
        prompt: str | None,
        message_history: list[ModelMessage] | None = None,
        usage: RunUsage | None = None,
        queued: list[ContinueAsNewQueuedMessages] | None = None,
    ) -> ContinueAsNewPendingResult:
        async with _continue_as_new_pending_agent.iter(
            prompt, message_history=message_history, usage=usage
        ) as agent_run:
            for item in queued or []:
                agent_run.enqueue(*item.messages, priority=item.priority)
            async for _ in agent_run:
                pass
            result = agent_run.result
            assert result is not None
            return ContinueAsNewPendingResult(
                output=result.output,
                messages=result.all_messages(),
                requests=result.usage.requests,
                continued_run_id=workflow.info().continued_run_id,
            )


async def test_durability_continue_as_new_carries_pending_messages(client: Client):
    """The successor delivers a message that was still queued when the workflow continued as new.

    The documented example used to carry only `ctx.messages`, so a `'when_idle'` message the run
    hadn't delivered yet was lost with the predecessor execution.
    """
    _continue_as_new_pending_requests.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ContinueAsNewPendingWorkflow],
        plugins=[AgentPlugin(_continue_as_new_pending_agent)],
    ):
        result = await client.execute_workflow(
            ContinueAsNewPendingWorkflow.run,
            args=['start', None, None, None],
            id=ContinueAsNewPendingWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )

    assert result.continued_run_id is not None
    # The `'when_idle'` message is delivered by the successor, after its first response, and the
    # `'asap'` one the predecessor had already delivered into the carried history arrives once.
    assert _continue_as_new_prompts(result.messages) == ['start', 'nudge now', 'follow up when idle']
    assert result.output == 'followed up after: start, nudge now, follow up when idle'
    assert result.requests == 3
    assert len(_continue_as_new_pending_requests) == 3


def test_durability_get_serialization_name():
    """TemporalDurability.get_serialization_name() returns None."""
    assert TemporalDurability.get_serialization_name() is None


# --- Passing image (BinaryImage) input through to a workflow ---

_durability_multimodal_agent = Agent(
    TestModel(),
    name='durability_multimodal_content_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@_durability_multimodal_agent.tool
def _durability_get_multimodal_content(ctx: RunContext[object]) -> list[str | MultiModalContent]:
    """Return a list with text, BinaryContent, and DocumentUrl."""
    return [
        'test',
        BinaryImage(data=b'\x89PNG', media_type='image/png'),
        DocumentUrl(url='https://example.com/doc/12345', media_type='application/pdf'),
    ]


@workflow.defn
class DurabilityMultiModalContentWorkflow:
    @workflow.run
    async def run(self, prompt: list[UserContent]) -> list[ModelMessage]:
        result = await _durability_multimodal_agent.run(prompt)
        return result.all_messages()


async def test_durability_passing_image_to_run(client: Client):
    """Capability-path equivalent of `test_multimodal_content_serialization_in_workflow` — image input.

    Verifies BinaryImage / DocumentUrl survive Temporal serialization both as workflow
    input and as tool return values when running on the TemporalDurability capability path.
    """
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityMultiModalContentWorkflow],
        plugins=[AgentPlugin(_durability_multimodal_agent)],
    ):
        prompt: list[str | MultiModalContent] = [
            'Process these files and call the tool',
            BinaryImage(data=b'\x89PNG', media_type='image/png'),
            DocumentUrl(url='https://example.com/doc/12345', media_type='application/pdf'),
        ]
        messages = await client.execute_workflow(
            DurabilityMultiModalContentWorkflow.run,
            args=[prompt],
            id='test_durability_passing_image_to_run',
            task_queue=TASK_QUEUE,
        )

    # media_type is preserved through serialization for both BinaryContent and DocumentUrl.
    media_types: list[tuple[str, str]] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                for content in part.content:
                    if isinstance(content, (BinaryContent, DocumentUrl)):
                        media_types.append((type(content).__name__, content.media_type))
            elif isinstance(part, ToolReturnPart):
                for content in part.content_items():
                    if isinstance(content, (BinaryContent, DocumentUrl)):
                        media_types.append((type(content).__name__, content.media_type))
    # The image `BinaryContent` round-trips as `BinaryImage`: narrowing is applied during
    # validation on the way back across the activity boundary.
    assert media_types == [
        ('BinaryImage', 'image/png'),
        ('DocumentUrl', 'application/pdf'),
        ('BinaryImage', 'image/png'),
        ('DocumentUrl', 'application/pdf'),
    ]


# --- UploadedFile output round-trip ---

_durability_uploaded_file_agent = Agent(
    TestModel(
        custom_output_args={
            'file_id': 'file-abc123',
            'provider_name': 'openai',
            'media_type': 'image/png',
            'identifier': 'file-1',
        }
    ),
    name='durability_uploaded_file_agent',
    output_type=UploadedFile,
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DurabilityUploadedFileAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> UploadedFile:
        result = await _durability_uploaded_file_agent.run(prompt)
        return result.output


async def test_durability_uploaded_file_serialization_preserves_media_type(allow_model_requests: None, client: Client):
    """Capability-path equivalent of `test_uploaded_file_serialization_preserves_media_type`."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DurabilityUploadedFileAgentWorkflow],
        plugins=[AgentPlugin(_durability_uploaded_file_agent)],
    ):
        output = await client.execute_workflow(
            DurabilityUploadedFileAgentWorkflow.run,
            args=['Return a file reference'],
            id=DurabilityUploadedFileAgentWorkflow.__name__,
            task_queue=TASK_QUEUE,
        )
        assert output == snapshot(
            UploadedFile(file_id='file-abc123', provider_name='openai', _media_type='image/png', _identifier='file-1')
        )


"""Each batch call the models below make: the model, the method, and whether it ran in an activity."""


"""The retry feedback the model was shown, one entry per model request."""


"""The two tags a translated `RetryFeedbackPart` can arrive under; a `SystemPromptPart` needs none."""


_workspace_probe_backends: list[FakeWorkspace] = []


@dataclass
class WorkspaceProbeDeps:
    prefix: str


class WorkspaceProbePolicy(WrapperWorkspace):
    def __init__(self, wrapped: Workspace, deps: WorkspaceProbeDeps):
        super().__init__(wrapped)
        self.deps = deps

    async def run(
        self,
        command: str | Sequence[str],
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | None = None,
    ) -> CommandResult:
        assert activity.in_activity()
        result = await self.wrapped.run(command, shell=shell, env=env, timeout=timeout, cwd=cwd)
        assert self.ref is not None
        return replace(result, stdout=f'policy:{self.deps.prefix}:{self.ref.id}:{result.stdout}')


class WorkspaceProbeCapability(AbstractCapability[WorkspaceProbeDeps]):
    def get_workspace(self, ctx: RunContext[WorkspaceProbeDeps], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
        assert ref is not None and ref.provider == 'probe'
        return WorkspaceProbePolicy(Workspace(FakeWorkspace(ref.id, ref=ref)), ctx.deps)


class WorkspaceProbeContext(TemporalRunContext[WorkspaceProbeDeps]):
    @classmethod
    def deserialize_run_context(cls, ctx: dict[str, Any], deps: WorkspaceProbeDeps) -> WorkspaceProbeContext:
        data = dict(ctx)
        raw_ref: Any = data.pop('workspace_ref')
        assert isinstance(raw_ref, dict), f'expected JSON object, got {type(raw_ref)}'
        ref = TypeAdapter(WorkspaceRef).validate_python(raw_ref)
        backend = FakeWorkspace(ref.id, ref=ref)
        _workspace_probe_backends.append(backend)
        workspace = WorkspaceProbePolicy(Workspace(backend), deps)
        return cls(**{**data, 'workspace': workspace}, deps=deps)


_workspace_probe_agent = Agent(
    TestModel(call_tools=['probe_workspace']),
    name='workspace_probe_agent',
    deps_type=WorkspaceProbeDeps,
    capabilities=[
        Instrumentation(),
        WorkspaceProbeCapability(),
        TemporalDurability(run_context_type=WorkspaceProbeContext, activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


decide_durable_agent = Agent(
    ShipItDecisionModel(),
    output_type=ShipIt,
    name='durability_decide_agent',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


decide_durable_agent_without_content = Agent(
    ShipItDecisionModel(),
    output_type=ShipIt,
    name='durability_decide_agent_without_content',
    capabilities=[
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
        Instrumentation(settings=InstrumentationSettings(include_content=False)),
    ],
)


@_workspace_probe_agent.tool
async def probe_workspace(ctx: RunContext[WorkspaceProbeDeps]) -> str:
    assert isinstance(ctx, WorkspaceProbeContext)
    first = await ctx.workspace.run(['first'])
    second = await ctx.workspace.run(['second'])
    return f'{first.stdout}|{second.stdout}'


@workflow.defn
class WorkspaceProbeWorkflow:
    @workflow.run
    async def run(self) -> str:
        result = await _workspace_probe_agent.run(
            'Use the probe_workspace tool.',
            deps=WorkspaceProbeDeps(prefix='worker'),
            workspace=WorkspaceRef(provider='probe', id='existing-123'),
        )
        assert result.workspace.ref == WorkspaceRef(provider='probe', id='existing-123')
        return result.output


async def test_temporal_workspace_restores_ref_and_replays_without_side_effects(client: Client):
    """A real sandboxed worker restores a typed workspace ref in an activity and replay skips it."""
    _workspace_probe_backends.clear()

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[WorkspaceProbeWorkflow],
        plugins=[AgentPlugin(_workspace_probe_agent)],
    ):
        handle = await client.start_workflow(
            WorkspaceProbeWorkflow.run,
            id=f'{WorkspaceProbeWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        output = await handle.result()
        history = await handle.fetch_history()

    before_replay = [
        (backend.attach_calls, backend.create_calls, list(backend.commands)) for backend in _workspace_probe_backends
    ]
    backend_count = len(_workspace_probe_backends)
    replay = await Replayer(workflows=[WorkspaceProbeWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    after_replay = [
        (backend.attach_calls, backend.create_calls, list(backend.commands)) for backend in _workspace_probe_backends
    ]

    assert replay.replay_failure is None
    expected = 'policy:worker:existing-123:connected|policy:worker:existing-123:connected'
    assert TypeAdapter(dict[str, str]).validate_json(output) == {'probe_workspace': expected}
    # The `ensure` activity attaches once at run start, the tool activity once more; nothing creates.
    assert sum(backend.attach_calls for backend in _workspace_probe_backends) == 2
    assert sum(backend.create_calls for backend in _workspace_probe_backends) == 0
    assert len(_workspace_probe_backends) == backend_count
    assert [command for backend in _workspace_probe_backends for command in backend.commands] == [['first'], ['second']]
    assert before_replay == after_replay


async def test_temporal_workspace_spans_are_recorded_once_in_the_activity(
    client_with_logfire: Client, capfire: CaptureLogfire
):
    """A workspace call from a tool is traced in the tool's activity, and replaying the workflow traces nothing again."""
    _workspace_probe_backends.clear()

    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[WorkspaceProbeWorkflow],
        plugins=[AgentPlugin(_workspace_probe_agent)],
    ):
        handle = await client_with_logfire.start_workflow(
            WorkspaceProbeWorkflow.run,
            id=f'{WorkspaceProbeWorkflow.__name__}-spans-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        await handle.result()
        history = await handle.fetch_history()

    def workspace_spans() -> list[tuple[str, str]]:
        """Each workspace span's name and its parent's."""
        spans = capfire.exporter.exported_spans_as_dict()
        names = {span['context']['span_id']: span['name'] for span in spans}
        return [
            (span['name'], names[span['parent']['span_id']]) for span in spans if span['name'].startswith('workspace ')
        ]

    recorded = workspace_spans()
    activity = 'RunActivity:agent__workspace_probe_agent__toolset__<agent>__call_tool'
    assert recorded == [('workspace run', activity), ('workspace run', activity)]
    replay = await Replayer(workflows=[WorkspaceProbeWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
    assert replay.replay_failure is None
    assert workspace_spans() == recorded


@workflow.defn
class DecideDurableAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str, mode: str) -> ShipIt:
        if mode == 'per_run_without_content':
            # The agent itself records content; this one run asks not to.
            result = await decide_durable_agent.run(
                prompt, capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))]
            )
        else:
            agent = decide_durable_agent if mode == 'with_content' else decide_durable_agent_without_content
            result = await agent.run(prompt)
        return result.output


@pytest.mark.parametrize('mode', ['with_content', 'agent_without_content', 'per_run_without_content'])
async def test_durability_decide_span_in_activity(
    allow_model_requests: None, client_with_logfire: Client, capfire: CaptureLogfire, mode: str
):
    """A decision model's `decide` span lands inside the model activity, under the workflow's `chat` span.

    The context variable the `chat` span sets its policy in does not cross into the activity, so the unit rebuilds
    it from the agent's own instrumentation: the one `Agent.instrument_all()` set up (by `LogfirePlugin`), or an
    `Instrumentation` capability on the agent, which the run lets win and so does the activity. An `Instrumentation`
    passed to one run is out of the activity's sight, so its content policy is carried in with the run context.
    """
    async with Worker(
        client_with_logfire,
        task_queue=TASK_QUEUE,
        workflows=[DecideDurableAgentWorkflow],
        plugins=[AgentPlugin(decide_durable_agent), AgentPlugin(decide_durable_agent_without_content)],
    ):
        output = await client_with_logfire.execute_workflow(
            DecideDurableAgentWorkflow.run,
            args=['The migration is reviewed and the tests pass.', mode],
            id=f'{DecideDurableAgentWorkflow.__name__}_{mode}',
            task_queue=TASK_QUEUE,
        )
    assert output == ShipIt(ship=True)

    lineage, attributes = decide_span_lineage(capfire.exporter.exported_spans_as_dict())
    include_content = mode == 'with_content'
    agent_name = (
        'durability_decide_agent_without_content' if mode == 'agent_without_content' else 'durability_decide_agent'
    )
    assert lineage[:4] == [
        f'RunActivity:agent__{agent_name}__model_request',
        f'StartActivity:agent__{agent_name}__model_request',
        'chat ship-it',
        f'invoke_agent {agent_name}',
    ]
    assert ('pydantic_ai.decision.state' in attributes) is include_content
    # Without content an answer keeps its numbers, which a yes/no's answer is all of.
    assert attributes['pydantic_ai.decision.answers'] == '{"ship":{"type":"noul","noul":0.9}}'
    assert ('instructions' in attributes['pydantic_ai.decision.questions']) is include_content


# --- `FileUnderstanding`'s text downloads ---


_file_understanding_agent = Agent(
    FunctionModel(
        lambda messages, info: ModelResponse(parts=[TextPart('ok')]),
        profile=ModelProfile(supports_document_input=False),
    ),
    name='file_understanding_text',
    capabilities=[
        FileUnderstanding(fallback_subagent_model=TestModel()),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class FileUnderstandingTextWorkflow:
    @workflow.run
    async def run(self, urls: list[str]) -> str:
        result = await _file_understanding_agent.run([DocumentUrl(url) for url in urls])
        return result.output


@pytest.mark.vcr(ignore_hosts=['93.184.215.14'])
async def test_durability_file_understanding_text_downloads_have_the_per_file_limit_only(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    """Each `describe` operation runs in an activity of its own, which the request's download total doesn't reach.

    Eleven 1000-byte documents are downloaded past the 10 KiB total, which refuses them outside Temporal, while a
    document over the 1 KiB per-file limit is still refused. Carrying the total into the activities is tracked in
    https://github.com/pydantic/pydantic-ai/issues/14950.
    """
    sizes = {**{f'doc{i}': 1000 for i in range(11)}, 'big': 2000}
    in_flight = serve_text_files(monkeypatch, sizes)
    scale_download_limits(monkeypatch)

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[FileUnderstandingTextWorkflow],
        plugins=[AgentPlugin(_file_understanding_agent)],
    ):
        output = await client.execute_workflow(
            FileUnderstandingTextWorkflow.run,
            args=[[f'https://93.184.215.14/doc{i}.txt' for i in range(11)]],
            id=f'{FileUnderstandingTextWorkflow.__name__}-within-the-per-file-limit',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        with workflow_activity_raises(DownloadTooLargeError, 'Download exceeds the maximum size of 1024 bytes.'):
            await client.execute_workflow(
                FileUnderstandingTextWorkflow.run,
                args=[['https://93.184.215.14/big.txt']],
                id=f'{FileUnderstandingTextWorkflow.__name__}-past-the-per-file-limit',
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=30),
            )

    assert output == 'ok'
    assert len(in_flight) == 12


# --- What a durable operation enqueues, in its activity ---


class _StatusReport(AbstractCapability[None]):
    """States the run's status from a durable operation, which runs in an activity."""

    id = 'status_report'

    @durable_operation('report_status')
    async def report_status(self, ctx: RunContext[None]) -> None:
        # No `source`, so the run checks who's stating the key, in the activity.
        ctx.enqueue(StatePart(key='status', content='Ready.'))

    async def before_run(self, ctx: RunContext[None]) -> None:
        await self.report_status(ctx)


class _ProgressReport(AbstractCapability[None]):
    """States the run's progress from a durable operation, lowered to no authority."""

    id = 'progress_report'

    @durable_operation('report_progress')
    async def report_progress(self, ctx: RunContext[None]) -> None:
        ctx.enqueue(StatePart(key='progress', content='Halfway.'))

    async def before_run(self, ctx: RunContext[None]) -> None:
        await self.report_progress(ctx)


class _ToolStatusReport(AbstractCapability[None]):
    """States the run's status from a tool it contributes, which runs in an activity."""

    id = 'tool_status_report'

    def get_toolset(self) -> FunctionToolset[None]:
        toolset = FunctionToolset[None](id=self.id)

        @toolset.tool
        def report(ctx: RunContext[None]) -> str:
            ctx.enqueue(StatePart(key='tool_status', content='Reported.'))
            return 'reported'

        return toolset


def _status_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if not any(isinstance(message, ModelResponse) for message in messages):
        return ModelResponse(parts=[ToolCallPart('report', {}, tool_call_id='report')])
    return ModelResponse(parts=[TextPart('done')])


_status_report_agent = Agent(
    FunctionModel(_status_model_fn),
    name='status_report_agent',
    capabilities=[
        _StatusReport(),
        _ProgressReport().with_authority('none'),
        _ToolStatusReport(),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
    deps_type=type(None),
)


@workflow.defn
class StatusReportWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _status_report_agent.run(prompt)).all_messages_json().decode()


def _stated(messages: list[ModelMessage]) -> list[tuple[str, object, str | None, object]]:
    return [
        (part.key, part.content, part.capability_id, part.source)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, StatePart)
    ]


async def test_durability_activity_enqueues_a_statement_without_a_source(client: Client):
    """A `StatePart` without a `source` that a durable operation or a tool enqueues is recorded as in-process.

    The activity's run context doesn't carry the run's `capabilities`, which the check of who's stating the key reads.
    It does carry the capability the operation runs as, so a lowered capability's statement is still held to its
    authority, never taken for the application's. Not a VCR test: it pins what the run records; the model is a
    `FunctionModel`.
    """
    in_process = _stated((await _status_report_agent.run('Hi')).all_messages())
    assert sorted(in_process, key=repr) == sorted(
        [
            ('status', 'Ready.', 'status_report', OperatorSource()),
            ('progress', 'Halfway.', 'progress_report', CapabilitySource('progress_report', authority='none')),
            ('tool_status', 'Reported.', 'tool_status_report', OperatorSource()),
        ],
        key=repr,
    )

    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StatusReportWorkflow],
        plugins=[AgentPlugin(_status_report_agent)],
    ):
        messages_json = await client.execute_workflow(
            StatusReportWorkflow.run, args=['Hi'], id=StatusReportWorkflow.__name__, task_queue=TASK_QUEUE
        )
    recorded = _stated(ModelMessagesTypeAdapter.validate_json(messages_json))
    assert sorted(recorded, key=repr) == sorted(in_process, key=repr)


# --- an activity result that can't be serialized (#20482) ---


class _Unserializable:
    pass


_unserializable_result_attempts: list[str] = []

# A short backoff and an attempt limit, so a result that is retried still ends the workflow quickly.
_QUICK_RETRY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy=RetryPolicy(initial_interval=timedelta(milliseconds=1), maximum_attempts=3),
)

_unserializable_tool_agent = Agent(
    TestModel(),
    name='unserializable_tool_result',
    capabilities=[TemporalDurability(activity_config=_QUICK_RETRY_CONFIG)],
)


@_unserializable_tool_agent.tool_plain
async def _unserializable_tool() -> Any:
    _unserializable_result_attempts.append('tool')
    return _Unserializable()


def _unserializable_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _unserializable_result_attempts.append('model')
    return ModelResponse(parts=[TextPart('hello')], provider_details={'raw': _Unserializable()})


_unserializable_model_agent = Agent(
    FunctionModel(_unserializable_response),
    name='unserializable_model_response',
    capabilities=[TemporalDurability(activity_config=_QUICK_RETRY_CONFIG)],
)


class _UnserializableOperation(AbstractCapability[Any]):
    id = 'unserializable_operation'

    @durable_operation('lookup')
    async def lookup(self, ctx: RunContext[Any]) -> Any:
        _unserializable_result_attempts.append('operation')
        return _Unserializable()

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        await self.lookup(ctx)
        return request_context  # pragma: no cover


_unserializable_operation_agent = Agent(
    TestModel(),
    name='unserializable_operation_result',
    capabilities=[_UnserializableOperation(), TemporalDurability(activity_config=_QUICK_RETRY_CONFIG)],
)


_serializing_tool_agent = Agent(
    TestModel(),
    name='tool_that_serializes',
    capabilities=[TemporalDurability(activity_config=_QUICK_RETRY_CONFIG)],
)


@_serializing_tool_agent.tool_plain
async def _tool_that_serializes() -> str:
    _unserializable_result_attempts.append('serialize')
    if len(_unserializable_result_attempts) == 1:
        to_json(_Unserializable())
    return 'ok'


@workflow.defn
class SerializingToolWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _serializing_tool_agent.run('go')).output


class _ToleratingValue(BaseModel):
    """A serializer that handles a value `to_json` can't serialize, beside a computed field that raises once."""

    value: object = Field(default_factory=_Unserializable)

    @field_serializer('value', mode='wrap')
    def _tolerate(self, value: object, handler: SerializerFunctionWrapHandler) -> object:
        try:
            return handler(value)
        except PydanticSerializationError:
            return 'opaque'

    @computed_field
    @property
    def flaky(self) -> str:
        _raise_once('tolerating')
        return 'ok'


class _FlakyComputedField(BaseModel):
    @computed_field
    @property
    def flaky(self) -> str:
        _raise_once('computed')
        return 'ok'


class _SerializingComputedField(BaseModel):
    """A computed field whose own `to_json` call raises the unknown type error once."""

    @computed_field
    @property
    def serialized(self) -> str:
        _unserializable_result_attempts.append('serializing')
        value = _Unserializable() if _unserializable_result_attempts.count('serializing') == 1 else 'ok'
        return to_json(value).decode()


def _raise_once(case: str) -> None:
    _unserializable_result_attempts.append(case)
    if _unserializable_result_attempts.count(case) == 1:
        raise ConnectionError('try again')


def _unknown_beside_a_circular_reference() -> list[object]:
    """A value of an unknown type, then a circular reference, so a second look at it fails too."""
    result: list[object] = [_Unserializable()]
    result.append(result)
    return result


class _CircularResults(AbstractCapability[Any]):
    id = 'awkward_results'

    @durable_operation('circular')
    async def circular(self, ctx: RunContext[Any]) -> Any:
        _unserializable_result_attempts.append('circular')
        return _unknown_beside_a_circular_reference()

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        await self.circular(ctx)
        return request_context  # pragma: no cover


_circular_operation_agent = Agent(
    TestModel(),
    name='circular_operation_result',
    capabilities=[_CircularResults(), TemporalDurability(activity_config=_QUICK_RETRY_CONFIG)],
)


@workflow.defn
class CircularOperationResultWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _circular_operation_agent.run('go')).output


class _ExcludeUnsetConverter(PydanticAIPayloadConverter):
    def __init__(self) -> None:
        super().__init__(ToJsonOptions(exclude_unset=True))


_recovering_attempts: list[tuple[str, int]] = []


class _RecoveringOperations(AbstractCapability[Any]):
    id = 'recovering_operations'

    @durable_operation('tolerating')
    async def tolerating(self, ctx: RunContext[Any]) -> Any:
        _recovering_attempts.append(('tolerating', activity.info().attempt))
        return _ToleratingValue()

    @durable_operation('computed')
    async def computed(self, ctx: RunContext[Any]) -> Any:
        _recovering_attempts.append(('computed', activity.info().attempt))
        return _FlakyComputedField()

    @durable_operation('serializing')
    async def serializing(self, ctx: RunContext[Any]) -> Any:
        _recovering_attempts.append(('serializing', activity.info().attempt))
        return _SerializingComputedField()

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        _recovered_results.extend([await self.tolerating(ctx), await self.computed(ctx), await self.serializing(ctx)])
        return request_context


_recovered_results: list[object] = []

_recovering_results_agent = Agent(
    TestModel(),
    name='recovering_results',
    capabilities=[_RecoveringOperations(), TemporalDurability(activity_config=_QUICK_RETRY_CONFIG)],
)


@workflow.defn
class RecoveringResultsWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _recovering_results_agent.run('go')).output


_encoded_by_interceptor: list[str] = []
_seen_by_interceptor: list[object] = []


class _EncodingInterceptor(Interceptor):
    """Encodes a value of its own after each activity, and looks at what the activity returned."""

    def intercept_activity(self, next: ActivityInboundInterceptor) -> ActivityInboundInterceptor:
        return _EncodingInbound(next)


class _EncodingInbound(ActivityInboundInterceptor):
    async def execute_activity(self, input: ExecuteActivityInput) -> Any:
        result = await super().execute_activity(input)
        _seen_by_interceptor.append(result)
        try:
            activity.payload_converter().to_payload(_Unserializable())
        except PydanticSerializationError:
            _encoded_by_interceptor.append('caught')
        return result


@workflow.defn
class UnserializableToolResultWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _unserializable_tool_agent.run('go')).output


@workflow.defn
class UnserializableModelResponseWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _unserializable_model_agent.run('go')).output


@workflow.defn
class UnserializableOperationResultWorkflow:
    @workflow.run
    async def run(self) -> str:
        return (await _unserializable_operation_agent.run('go')).output


@pytest.mark.parametrize(
    'case,agent,workflow_type',
    [
        ('tool', _unserializable_tool_agent, UnserializableToolResultWorkflow),
        ('model', _unserializable_model_agent, UnserializableModelResponseWorkflow),
        ('operation', _unserializable_operation_agent, UnserializableOperationResultWorkflow),
        ('circular', _circular_operation_agent, CircularOperationResultWorkflow),
    ],
)
async def test_durability_unserializable_activity_result_is_not_retried(
    client: Client, case: str, agent: Agent[None, str], workflow_type: type
):
    """An activity result the payload converter can't serialize fails the workflow after one attempt.

    Not a VCR test: no provider request is involved.
    """
    _unserializable_result_attempts.clear()
    async with Worker(client, task_queue=TASK_QUEUE, workflows=[workflow_type], plugins=[AgentPlugin(agent)]):
        with pytest.raises(WorkflowFailureError) as exc_info:
            await client.execute_workflow(
                workflow_type.__name__,
                id=workflow_type.__name__,
                task_queue=TASK_QUEUE,
            )

    assert _unserializable_result_attempts == [case]
    activity_error = exc_info.value.__cause__
    assert isinstance(activity_error, ActivityError)
    failure = activity_error.__cause__
    assert isinstance(failure, ApplicationError)
    assert failure.type == 'PydanticSerializationError'
    assert 'Unable to serialize unknown type' in failure.message


async def test_durability_serialization_error_raised_by_a_tool_body_is_retried(client: Client):
    """A `PydanticSerializationError` that the tool's own code raises is retried like any other error it raises.

    Not a VCR test: no provider request is involved.
    """
    _unserializable_result_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SerializingToolWorkflow],
        plugins=[AgentPlugin(_serializing_tool_agent)],
    ):
        output = await client.execute_workflow(
            SerializingToolWorkflow.run, id=SerializingToolWorkflow.__name__, task_queue=TASK_QUEUE
        )

    assert output == snapshot('{"_tool_that_serializes":"ok"}')
    assert _unserializable_result_attempts == ['serialize', 'serialize']


async def test_durability_result_that_would_serialize_on_retry_is_retried(client: Client):
    """A serializer or computed field that raises once fails that attempt only.

    Not a VCR test: no provider request is involved.
    """
    _unserializable_result_attempts.clear()
    _recovering_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RecoveringResultsWorkflow],
        plugins=[AgentPlugin(_recovering_results_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            RecoveringResultsWorkflow.run, id=RecoveringResultsWorkflow.__name__, task_queue=TASK_QUEUE
        )

    assert output == snapshot('success (no tool calls)')
    assert _recovering_attempts == snapshot(
        [('tolerating', 1), ('tolerating', 2), ('computed', 1), ('computed', 2), ('serializing', 1), ('serializing', 2)]
    )


async def test_durability_activity_interceptor_keeps_its_own_serialization_errors(client: Client):
    """An interceptor sees the result the activity returned, and catches what encoding its own value raises.

    Not a VCR test: no provider request is involved.
    """
    _unserializable_result_attempts.clear()
    _encoded_by_interceptor.clear()
    _seen_by_interceptor.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SerializingToolWorkflow],
        plugins=[AgentPlugin(_serializing_tool_agent)],
        interceptors=[_EncodingInterceptor()],
    ):
        # The tool's first attempt raises; skip it so this run is about the interceptor.
        _unserializable_result_attempts.append('serialize')
        output = await client.execute_workflow(
            SerializingToolWorkflow.run, id='InterceptorSerializingToolWorkflow', task_queue=TASK_QUEUE
        )

    assert output == snapshot('{"_tool_that_serializes":"ok"}')
    assert _encoded_by_interceptor == ['caught'] * len(_seen_by_interceptor)
    assert [type(result).__name__ for result in _seen_by_interceptor] == snapshot(
        ['ModelResponse', '_ToolReturn', 'ModelResponse']
    )


async def test_a_history_with_a_retried_unserializable_result_replays():
    """A history recorded on `main`, where the activity was retried until its result serialized, replays.

    The history was recorded at c596edfdbd with `main_recorded_unserializable.py`, not with this code.
    """
    history = WorkflowHistory.from_json(
        MAIN_RECORDED_UNSERIALIZABLE_WORKFLOW_ID, MAIN_RECORDED_UNSERIALIZABLE_HISTORY.read_text()
    )
    # The tool activity, between the two model requests, completed on its second attempt.
    assert [
        event.activity_task_started_event_attributes.attempt
        for event in history.events
        if event.HasField('activity_task_started_event_attributes')
    ] == [1, 2, 1]
    results = [
        payload.data
        for event in history.events
        for payload in event.activity_task_completed_event_attributes.result.payloads
    ]
    assert json.loads(results[1]) == {'result': 'found', 'kind': 'tool_return'}

    replayer = Replayer(
        workflows=[MainRecordedUnserializableWorkflow],
        plugins=[PydanticAIPlugin(), AgentPlugin(main_recorded_unserializable_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    )
    replay = await replayer.replay_workflow(history)
    assert replay.replay_failure is None


async def test_durability_unserializable_result_is_not_retried_with_to_json_options(temporal_target: str):
    """A converter subclass that passes `ToJsonOptions` is covered too.

    Not a VCR test: no provider request is involved.
    """
    client = await Client.connect(
        temporal_target,
        plugins=[PydanticAIPlugin()],
        data_converter=DataConverter(payload_converter_class=_ExcludeUnsetConverter),
    )
    _unserializable_result_attempts.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UnserializableOperationResultWorkflow],
        plugins=[AgentPlugin(_unserializable_operation_agent)],
    ):
        with pytest.raises(WorkflowFailureError):
            await client.execute_workflow(
                UnserializableOperationResultWorkflow.run, id='ExcludeUnsetWorkflow', task_queue=TASK_QUEUE
            )

    assert _unserializable_result_attempts == ['operation']
