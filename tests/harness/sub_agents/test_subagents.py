"""Tests for the SubAgents capability."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, PendingModelResponse
from pydantic_ai.capabilities import (
    AbstractCapability,
    BatchModelRequests,
    DurableTraits,
    Egress,
    EgressProxy,
    HandleDeferredToolCalls,
    LocalWorkspace,
    PrefixTools,
    PrepareTools,
    ValidatedToolArgs,
    WrapperCapability,
    on_event,
)
from pydantic_ai.durable_exec import durable_unit_scope
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelAPIError,
    ModelRetry,
    SkipToolExecution,
    ToolFailed,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import safe_download
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.network import Network
from pydantic_ai.tools import AgentDepsT, RunContext, RunDurability, ToolApproved, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool, WrapperToolset
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    UnavailableWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import DenyUnanswered
from pydantic_ai_harness.deny_unanswered import DEFAULT_QUESTION_MESSAGE
from pydantic_ai_harness.permissions import approval_metadata, person_only_request
from pydantic_ai_harness.sub_agents import (
    DelegationFinishedEvent,
    DelegationTasks,
    DynamicAgents,
    DynamicAgentSpec,
    InMemoryTransport,
    ModelOption,
    RemoteSubAgent,
    SubAgent,
    SubAgents,
    SubAgentToolset,
    TaskControl,
)
from tests._egress_proxy import proxied_origin
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.harness.sub_agents._sent import sent_texts

from ...batch_utils import FAST_BATCH_SETTINGS, SlowBatchTestModel
from ...durable_exec.test_durable_unit_side_effects import JournalDurability
from .._deferred_tools import asking_agent, deferring_agent, pending_agent
from .._recording_durability import RecordingDurability
from ..conftest import CountingModel, openai_imports_successful, openai_without_token_counting


@dataclass
class _RecordingCapability(AbstractCapability[AgentDepsT]):
    """Test capability whose dynamic instruction records each time it runs."""

    log: list[str] = field(default_factory=list[str])

    def get_instructions(self) -> Any:
        log = self.log

        def _instructions(ctx: RunContext[AgentDepsT]) -> str:
            log.append('applied')
            return ''

        return _instructions


async def test_workspace_free_temporal_delegate() -> None:
    pytest.importorskip('temporalio')
    from pydantic_ai.durable_exec.temporal import TemporalRunContext

    toolset = SubAgentToolset[object](
        agents={'worker': SubAgent(Agent[object, str](TestModel(custom_output_text='worker'), name='worker'))},
        forward_usage=False,
        shared_capabilities=[],
        event_stream_handler=None,
        tool_name='delegate_task',
        tool_retries=None,
        contain_errors=False,
        call_counts={},
        models={'test': ModelOption(TestModel(custom_output_text='worker'))},
    )
    result = await toolset.delegate_task(
        TemporalRunContext[object](deps=None, tool_name='delegate_task'), 'worker', 'hello', model='test'
    )
    assert result == 'worker'


def test_toolset_without_call_counts_rejects_a_delegate_with_max_calls() -> None:
    """A delegate with `max_calls` needs somewhere to count, or the limit would silently not apply."""
    with pytest.raises(UserError, match='max_calls'):
        SubAgentToolset[object](
            agents={'worker': SubAgent(Agent[object, str](TestModel(), name='worker'), max_calls=1)},
            forward_usage=False,
            shared_capabilities=[],
            event_stream_handler=None,
            tool_name='delegate_task',
            tool_retries=None,
            contain_errors=False,
        )


def _standalone_toolset(*, max_calls: int | None, task_control: TaskControl | None = None) -> SubAgentToolset[object]:
    return SubAgentToolset[object](
        agents={
            'worker': SubAgent(
                Agent[object, str](TestModel(custom_output_text='worker'), name='worker'), max_calls=max_calls
            )
        },
        forward_usage=False,
        shared_capabilities=[],
        event_stream_handler=None,
        tool_name='delegate_task',
        tool_retries=None,
        contain_errors=False,
        call_counts={},
        task_control=task_control,
    )


def test_toolset_without_call_counts_accepts_a_delegate_without_max_calls() -> None:
    SubAgentToolset[object](
        agents={'worker': SubAgent(Agent[object, str](TestModel(), name='worker'))},
        forward_usage=False,
        shared_capabilities=[],
        event_stream_handler=None,
        tool_name='delegate_task',
        tool_retries=None,
        contain_errors=False,
    )


async def test_standalone_toolset_counts_max_calls_itself() -> None:
    """Without `SubAgents`, the toolset charges `max_calls` in its own `call_counts`."""
    toolset = _standalone_toolset(max_calls=1)
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), run_id='run')
    assert await toolset.delegate_task(ctx, 'worker', 'hello') == 'worker'
    assert 'Delegate budget for' in await toolset.delegate_task(ctx, 'worker', 'hello')


async def test_standalone_controlled_toolset_counts_max_calls_itself() -> None:
    toolset = _standalone_toolset(max_calls=1, task_control=TaskControl())
    ctx = RunContext(deps=object(), model=TestModel(), usage=RunUsage(), run_id='run')
    async with DelegationTasks().opened() as owner:
        with owner.bind():
            first = await toolset.delegate_task(ctx, 'worker', 'hello')
            assert first != '' and 'Delegate budget for' not in first
            assert 'Delegate budget for' in await toolset.delegate_task(ctx, 'worker', 'hello')


async def test_temporal_delegate_with_its_own_model_does_not_read_the_parent_model() -> None:
    """A Temporal activity's context has no `model`; a delegate with a model of its own doesn't need it."""
    pytest.importorskip('temporalio')
    from pydantic_ai.durable_exec.temporal import TemporalRunContext

    toolset = SubAgentToolset[object](
        agents={'worker': SubAgent(Agent[object, str](TestModel(custom_output_text='worker'), name='worker'))},
        forward_usage=False,
        shared_capabilities=[],
        event_stream_handler=None,
        tool_name='delegate_task',
        tool_retries=None,
        contain_errors=False,
        call_counts={},
    )
    result = await toolset.delegate_task(
        TemporalRunContext[object](deps=None, tool_name='delegate_task'), 'worker', 'hello'
    )
    assert result == 'worker'


@dataclass
class _FinishedDelegations(AbstractCapability[object]):
    """Records the outcome of each delegation that finished in the run it's on."""

    outcomes: list[str] = field(default_factory=list[str])

    @on_event(DelegationFinishedEvent)
    async def _record(self, ctx: RunContext[object], event: DelegationFinishedEvent) -> None:
        # The test that uses it pins that no delegation finishes in its run.
        self.outcomes.append(event.outcome)  # pragma: no cover


def _endless_worker(name: str, *, sent: list[str] | None = None, tokens: int | None = None) -> Agent[None, str]:
    """An agent whose model calls a tool on every request, so only a usage limit stops it.

    With `sent`, its model awaits before it answers, so parallel runs have requests in flight at once, and records
    each request it's sent there. With `tokens`, each response reports that many input tokens.
    """

    def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        usage = RequestUsage(input_tokens=tokens) if tokens is not None else RequestUsage()
        return ModelResponse(parts=[ToolCallPart('noop', {})], usage=usage)

    async def awaiting_worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert sent is not None
        sent.append(name)
        await asyncio.sleep(0)
        return worker_fn(messages, info)

    worker = Agent(FunctionModel(worker_fn if sent is None else awaiting_worker_fn), name=name)

    @worker.tool_plain
    def noop() -> str:
        return 'x'

    return worker


def _delegate_in_parallel(*agent_names: str) -> FunctionModel:
    """A parent model that delegates to each of `agent_names` at once, then replies with text."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': name, 'task': 't'}) for name in agent_names]
            )
        # The parent's limit stops the run.
        return ModelResponse(parts=[TextPart('all done')])  # pragma: no cover

    return FunctionModel(model_fn)


def _delegate_then_finish(agent_name: str, *, retries_before: int = 0) -> FunctionModel:
    """A parent model that delegates to `agent_name` once, then replies with text.

    `retries_before` extra delegations to a bogus agent happen first (to exercise
    the unknown-agent retry path).
    """
    calls = {'n': 0}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] <= retries_before:
            return ModelResponse(
                parts=[
                    ToolCallPart('delegate_task', {'agent_name': 'ghost', 'task': 't'}, tool_call_id=f'b{calls["n"]}')
                ]
            )
        if calls['n'] == retries_before + 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': agent_name, 'task': 'do it'}, tool_call_id='c1')]
            )
        return ModelResponse(parts=[TextPart('all done')])

    return FunctionModel(model_fn)


def _delegate_n_then_finish(agent_name: str, n: int) -> FunctionModel:
    """A parent model that delegates to `agent_name` `n` times, then replies with text."""
    calls = {'n': 0}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] <= n:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        'delegate_task', {'agent_name': agent_name, 'task': 't'}, tool_call_id=f'c{calls["n"]}'
                    )
                ]
            )
        return ModelResponse(parts=[TextPart('all done')])

    return FunctionModel(model_fn)


def _delegate_two_then_finish(first: str, second: str) -> FunctionModel:
    """A parent model that delegates to `first`, then `second`, then replies with text."""
    calls = {'n': 0}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] == 1:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': first, 'task': 't'}, tool_call_id='c1')]
            )
        if calls['n'] == 2:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': second, 'task': 't'}, tool_call_id='c2')]
            )
        return ModelResponse(parts=[TextPart('all done')])

    return FunctionModel(model_fn)


def _delegate_in_one_response(agent_name: str, tool_call_ids: list[str]) -> FunctionModel:
    """A parent model that delegates to `agent_name` once per tool call ID in one response.

    The runs it's used in end with deferred calls, so it's only asked once.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert len(messages) == 1
        args = {'agent_name': agent_name, 'task': 't'}
        return ModelResponse(parts=[ToolCallPart('delegate_task', args, tool_call_id=i) for i in tool_call_ids])

    return FunctionModel(model_fn)


async def _one_at_a_time(ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    """Run each tool call alone, in the order the model made them, keeping each definition's `metadata`."""
    return [replace(tool_def, sequential=True) for tool_def in tool_defs]


def _delegate_returns(result: Any) -> list[str]:
    """The `delegate_task` tool-return contents from a run result, in order."""
    return [
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'delegate_task' and part.outcome != 'retried'
    ]


class TestConstruction:
    def test_serialization_name_is_none(self) -> None:
        assert SubAgents.get_serialization_name() is None

    def test_empty_agents_no_instructions(self) -> None:
        assert SubAgents[object]().get_instructions() is None

    def test_empty_agents_no_toolset(self) -> None:
        assert SubAgents[object]().get_toolset() is None


class TestInstructions:
    def test_lists_agent_with_description(self) -> None:
        agent = Agent(TestModel(), name='researcher', description='Researches topics')
        instructions = SubAgents(agents=[SubAgent(agent)]).get_instructions()
        assert isinstance(instructions, str)
        assert '- researcher: Researches topics' in instructions
        assert 'delegate_task' in instructions

    def test_description_override_wins(self) -> None:
        agent = Agent(TestModel(), name='researcher', description='original')
        instructions = SubAgents(agents=[SubAgent(agent, description='overridden')]).get_instructions()
        assert isinstance(instructions, str)
        assert '- researcher: overridden' in instructions
        assert 'original' not in instructions

    def test_name_only_when_no_description(self) -> None:
        agent = Agent(TestModel(), name='plain')
        instructions = SubAgents(agents=[SubAgent(agent)]).get_instructions()
        assert isinstance(instructions, str)
        assert '- plain' in instructions
        assert '- plain:' not in instructions

    def test_name_override_wins(self) -> None:
        agent = Agent(TestModel(), name='internal')
        instructions = SubAgents(agents=[SubAgent(agent, name='public')]).get_instructions()
        assert isinstance(instructions, str)
        assert '- public' in instructions
        assert 'internal' not in instructions

    def test_custom_tool_name_in_instructions(self) -> None:
        agent = Agent(TestModel(), name='x')
        instructions = SubAgents(agents=[SubAgent(agent)], tool_name='run_agent').get_instructions()
        assert isinstance(instructions, str)
        assert 'run_agent' in instructions


def _ctx() -> RunContext[object]:
    return RunContext(deps=object(), model=TestModel(), usage=RunUsage())


def toolset_of(capability: SubAgents[object]) -> AbstractToolset[object]:
    """The toolset `capability` provides, which is never a toolset function."""
    toolset = capability.get_toolset()
    assert isinstance(toolset, AbstractToolset)
    # Pyright can't narrow the toolset function out of `AgentToolset` after an isinstance check.
    return toolset  # pyright: ignore[reportUnknownVariableType]


class TestToolset:
    async def test_get_toolset_exposes_delegate_tool(self) -> None:
        agent = Agent(TestModel(), name='x')
        toolset = toolset_of(SubAgents[object](agents=[SubAgent(agent)]))
        tools = await toolset.get_tools(_ctx())
        assert 'delegate_task' in tools

    async def test_custom_tool_name(self) -> None:
        agent = Agent(TestModel(), name='x')
        toolset = toolset_of(SubAgents[object](agents=[SubAgent(agent)], tool_name='run_agent'))
        tools = await toolset.get_tools(_ctx())
        assert 'run_agent' in tools

    async def test_max_retries_default_is_resilient(self) -> None:
        agent = Agent(TestModel(), name='x')
        toolset = toolset_of(SubAgents[object](agents=[SubAgent(agent)]))
        tools = await toolset.get_tools(_ctx())
        assert tools['delegate_task'].max_retries == 2

    async def test_max_retries_none_inherits_agent_default(self) -> None:
        agent = Agent(TestModel(), name='x')
        toolset = toolset_of(SubAgents[object](agents=[SubAgent(agent)], max_retries=None))
        # The `ToolsetTool` carries the agent's default as an int, so read the tool definition the toolset holds.
        leaves: list[AbstractToolset[object]] = []
        toolset.apply(leaves.append)
        (delegates,) = (leaf for leaf in leaves if isinstance(leaf, SubAgentToolset))
        assert delegates.tools['delegate_task'].max_retries is None

    async def test_max_retries_configures_delegate_tool(self) -> None:
        agent = Agent(TestModel(), name='x')
        toolset = toolset_of(SubAgents[object](agents=[SubAgent(agent)], max_retries=3))
        tools = await toolset.get_tools(_ctx())
        assert tools['delegate_task'].max_retries == 3


class TestDelegation:
    async def test_delegates_and_returns_output(self) -> None:
        worker = Agent(TestModel(custom_output_text='WORKER RESULT'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker)])]
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        returns = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == 'delegate_task' and part.outcome != 'retried'
        ]
        assert returns == ['WORKER RESULT']

    async def test_delegate_inherits_parent_workspace(self, tmp_path: Path) -> None:
        facade = ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(working_dir=tmp_path)))
        worker: Agent[object, str] = Agent(TestModel(call_tools=['workspace_details']), name='worker')

        @worker.tool
        async def workspace_details(ctx: RunContext[object]) -> str:
            assert ctx.workspace is facade
            working_dir = await ctx.workspace.working_dir()
            with pytest.raises(WorkspaceReadOnlyError):
                await ctx.workspace.run(['echo', 'blocked'])
            return working_dir

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker)])]
        )
        result = await parent.run('go', workspace=facade)

        assert str(tmp_path) in _delegate_returns(result)[0]

    async def test_delegate_uses_own_workspace_without_parent_workspace(self, tmp_path: Path) -> None:
        worker: Agent[object, str] = Agent(
            TestModel(call_tools=['workspace_working_dir']), name='worker', capabilities=[LocalWorkspace(tmp_path)]
        )

        @worker.tool
        async def workspace_working_dir(ctx: RunContext[object]) -> str:
            return await ctx.workspace.working_dir()

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker)])]
        )
        result = await parent.run('go')
        assert str(tmp_path) in _delegate_returns(result)[0]

    async def test_read_only_delegate_keeps_own_workspace_read_only_without_parent_workspace(
        self, tmp_path: Path
    ) -> None:
        # With no parent workspace to hand it, a read-only delegate keeps its own, read-only, rather than a read-only
        # wrapper around nothing.
        worker: Agent[object, str] = Agent(
            TestModel(call_tools=['workspace_working_dir']), name='worker', capabilities=[LocalWorkspace(tmp_path)]
        )

        @worker.tool
        async def workspace_working_dir(ctx: RunContext[object]) -> str:
            assert ctx.workspace.read_only
            with pytest.raises(WorkspaceReadOnlyError):
                await ctx.workspace.write_bytes('note.txt', b'blocked')
            return await ctx.workspace.working_dir()

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker, read_only=True)])]
        )
        result = await parent.run('go')
        assert str(tmp_path) in _delegate_returns(result)[0]
        assert not (tmp_path / 'note.txt').exists()

    async def test_durable_read_only_delegate_needs_its_own_workspace_read_only(self, tmp_path: Path) -> None:
        # A durable unit rebuilds the workspace from the delegate's own capabilities, which a run-level read-only
        # wrapper isn't one of, so the run is refused rather than leaving a tool in a unit with a writable workspace.
        worker: Agent[object, str] = Agent(
            TestModel(), name='worker', capabilities=[LocalWorkspace(tmp_path), RecordingDurability()]
        )
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker, read_only=True)])]
        )
        with pytest.raises(UserError, match='the workspace comes from the capabilities the agent is built with'):
            await parent.run('go')

    async def test_durable_read_only_delegate_with_a_read_only_workspace_runs(self, tmp_path: Path) -> None:
        worker: Agent[object, str] = Agent(
            TestModel(call_tools=['workspace_write']),
            name='worker',
            capabilities=[LocalWorkspace(tmp_path, read_only=True), RecordingDurability()],
        )

        @worker.tool
        async def workspace_write(ctx: RunContext[object]) -> str:
            with pytest.raises(WorkspaceReadOnlyError):
                await ctx.workspace.write_bytes('note.txt', b'blocked')
            return 'refused'

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker, read_only=True)])]
        )
        result = await parent.run('go')
        assert 'refused' in _delegate_returns(result)[0]
        assert not (tmp_path / 'note.txt').exists()

    async def test_durable_read_only_delegate_in_a_durable_unit_stays_read_only(self, tmp_path: Path) -> None:
        # Delegating from inside a durable unit, such as the parent's tool unit, skips the check against the
        # delegate's own capabilities, but its calls then run inline in that unit with the read-only workspace.
        worker: Agent[object, str] = Agent(
            TestModel(call_tools=['workspace_write']),
            name='worker',
            capabilities=[LocalWorkspace(tmp_path), RecordingDurability()],
        )

        @worker.tool
        async def workspace_write(ctx: RunContext[object]) -> str:
            assert ctx.workspace.read_only
            with pytest.raises(WorkspaceReadOnlyError):
                await ctx.workspace.write_bytes('note.txt', b'blocked')
            return 'refused'

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker, read_only=True)])]
        )
        with durable_unit_scope():
            result = await parent.run('go')
        assert 'refused' in _delegate_returns(result)[0]
        assert not (tmp_path / 'note.txt').exists()

    async def test_read_only_delegate_whose_workspace_capability_declines_is_refused(self) -> None:
        # With nothing selected, the read-only wrapper has no workspace to wrap, so the run is refused rather than left
        # with a writable one.
        @dataclass
        class Declining(AbstractCapability[object]):
            def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
                return None

        worker: Agent[object, str] = Agent(TestModel(), name='worker', capabilities=[Declining()])
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker, read_only=True)])]
        )
        with pytest.raises(UserError, match='its workspace capability supplied none for this run'):
            await parent.run('go')

    async def test_read_only_delegate_without_any_workspace_stays_unattached(self) -> None:
        worker: Agent[object, str] = Agent(TestModel(call_tools=['workspace_attached']), name='worker')

        @worker.tool
        async def workspace_attached(ctx: RunContext[object]) -> str:
            return f'attached={ctx.workspace.attached}'

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker, read_only=True)])]
        )
        result = await parent.run('go')
        assert 'attached=False' in _delegate_returns(result)[0]

    async def test_unavailable_parent_workspace_is_forwarded(self) -> None:
        worker: Agent[object, str] = Agent(TestModel(call_tools=['workspace_working_dir']), name='worker')

        @worker.tool
        async def workspace_working_dir(ctx: RunContext[object]) -> str:
            return await ctx.workspace.working_dir()

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'), capabilities=[SubAgents(agents=[SubAgent(worker)])]
        )

        with pytest.raises(WorkspaceUnavailableError, match='workspace disabled by policy'):
            await parent.run('go', workspace=UnavailableWorkspace('workspace disabled by policy'))

    async def test_delegates_via_name_override(self) -> None:
        worker = Agent(TestModel(custom_output_text='WORKER RESULT'), name='internal')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('public'),
            capabilities=[SubAgents(agents=[SubAgent(worker, name='public')])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert _delegate_returns(result) == ['WORKER RESULT']

    async def test_unknown_agent_triggers_retry_then_succeeds(self) -> None:
        worker = Agent(TestModel(custom_output_text='OK'), name='worker')
        helper = Agent(TestModel(custom_output_text='OK'), name='helper')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker', retries_before=1),
            capabilities=[SubAgents(agents=[SubAgent(worker), SubAgent(helper)])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        # The bogus delegation produced a retry prompt naming the unknown agent and
        # listing the valid ones, sorted and comma-separated.
        retries = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried' and part.tool_name == 'delegate_task'
        ]
        assert any(
            "Unknown sub-agent 'ghost'" in str(r) and 'Available sub-agents: helper, worker' in str(r) for r in retries
        )

    async def test_forwards_deps_and_shares_usage_by_default(self) -> None:
        captured: dict[str, Any] = {}
        parent_usage: dict[str, Any] = {}

        worker = Agent(TestModel(custom_output_text='W'), name='worker', deps_type=str)

        @worker.instructions
        def _capture(ctx: RunContext[str]) -> str:
            captured['deps'] = ctx.deps
            captured['usage_is_parent'] = ctx.usage is parent_usage.get('usage')
            return ''

        parent: Agent[str, str] = Agent(
            _delegate_then_finish('worker'),
            deps_type=str,
            capabilities=[SubAgents(agents=[SubAgent(worker)])],
        )

        @parent.instructions
        def _remember_usage(ctx: RunContext[str]) -> str:
            parent_usage['usage'] = ctx.usage
            return ''

        result = await parent.run('go', deps='PARENT')
        assert result.output == 'all done'
        assert captured['deps'] == 'PARENT'  # deps always forwarded
        assert captured['usage_is_parent'] is True  # usage shared by default

    async def test_shared_capabilities_applied_to_subagent(self) -> None:
        cap: _RecordingCapability[object] = _RecordingCapability()
        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker)], shared_capabilities=[cap])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert cap.log == ['applied']  # the shared capability ran during the sub-agent run

    async def test_parent_deny_unanswered_answers_the_childs_question(self) -> None:
        """The parent run's `DenyUnanswered` is passed on, so the child's unanswered question is answered in-run."""
        observed: list[str] = []
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('child'),
            capabilities=[DenyUnanswered(), SubAgents(agents=[SubAgent(asking_agent(observed))])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert observed == [DEFAULT_QUESTION_MESSAGE]

    async def test_parent_deny_unanswered_inside_a_wrapper_reaches_the_child(self) -> None:
        """A `DenyUnanswered` wrapped in a `WrapperCapability` is found and passed on to the child unwrapped."""
        observed: list[str] = []
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('child'),
            capabilities=[
                WrapperCapability(wrapped=DenyUnanswered()),
                SubAgents(agents=[SubAgent(asking_agent(observed))]),
            ],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert observed == [DEFAULT_QUESTION_MESSAGE]

    async def test_event_stream_handler_forwarded_to_subagent(self) -> None:
        events: list[str] = []

        async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in stream:
                events.append(type(event).__name__)

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker)], event_stream_handler=handler)],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert events  # the sub-agent's run streamed events to the handler

    async def test_hard_limit_propagates(self) -> None:
        def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UsageLimitExceeded('limit hit')

        limited = Agent(FunctionModel(boom), name='limited')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('limited'),
            capabilities=[SubAgents(agents=[SubAgent(limited)])],
        )
        # Hard limits are not converted to a retry -- they propagate to stop the run.
        with pytest.raises(UsageLimitExceeded):
            await parent.run('go')

    async def test_soft_subagent_failure_becomes_model_retry(self) -> None:
        def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('kaboom')

        boomer = Agent(FunctionModel(boom), name='boomer')
        worker = Agent(TestModel(custom_output_text='OK'), name='worker')

        calls = {'n': 0}

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls['n'] += 1
            if calls['n'] == 1:
                return ModelResponse(
                    parts=[ToolCallPart('delegate_task', {'agent_name': 'boomer', 'task': 't'}, tool_call_id='c1')]
                )
            if calls['n'] == 2:
                return ModelResponse(
                    parts=[ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 't'}, tool_call_id='c2')]
                )
            return ModelResponse(parts=[TextPart('all done')])

        parent: Agent[object, str] = Agent(
            FunctionModel(parent_fn),
            capabilities=[SubAgents(agents=[SubAgent(boomer), SubAgent(worker)])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        retries = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried' and part.tool_name == 'delegate_task'
        ]
        assert any("Sub-agent 'boomer' failed" in str(r) for r in retries)

    async def test_deferred_tool_requests_returns_steering(self) -> None:
        # The parent cannot approve the child's tool call or resume the child run, and delegating
        # again would stop the same way, so the delegation returns a steering message instead of
        # the marker's repr, without a retry.
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('approver'),
            capabilities=[SubAgents(agents=[SubAgent(deferring_agent('approver'))])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert _delegate_returns(result) == snapshot(
            [
                "Sub-agent 'approver' ended with `DeferredToolRequests` because it needs tool approval or "
                'deferred tool results, which a delegating agent cannot provide. Do the task another way, or '
                'without this sub-agent.'
            ]
        )
        assert not any(
            isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            for message in result.all_messages()
            for part in message.parts
        )

    async def test_pending_model_response_returns_steering(self) -> None:
        # Like `DeferredToolRequests`: the parent cannot check on the child's request later.
        background, model = pending_agent('background')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('background'),
            capabilities=[SubAgents(agents=[SubAgent(background)])],
        )
        result = await parent.run('go')
        # Nobody will check on the request later, so it's cancelled.
        assert model.cancelled == ['job-1']
        assert result.output == 'all done'
        assert _delegate_returns(result) == snapshot(
            [
                "Sub-agent 'background' ended with `PendingModelResponse` because it needs the result of a model "
                'request the provider is still processing, which a delegating agent cannot provide. Do the task '
                'another way, or without this sub-agent.'
            ]
        )

    async def test_a_failing_cancel_of_a_pending_request_still_returns_steering(self) -> None:
        background, model = pending_agent('background', fail_cancel=True)
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('background'), capabilities=[SubAgents(agents=[SubAgent(background)])]
        )
        result = await parent.run('go')
        assert model.cancelled == ['job-1']
        assert _delegate_returns(result)[0].startswith("Sub-agent 'background' ended with `PendingModelResponse`")

    async def test_a_batched_request_left_pending_is_cancelled(self) -> None:
        # The child's run releases its batch request for a later run, which the parent can't make, so the
        # delegation cancels it through the model that served it, which cancels the batch it was alone in.
        model = SlowBatchTestModel(pending_checks=1000)
        background = Agent(
            model,
            name='background',
            output_type=[str, PendingModelResponse],
            capabilities=[BatchModelRequests(**FAST_BATCH_SETTINGS)],
        )
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('background'), capabilities=[SubAgents(agents=[SubAgent(background)])]
        )
        result = await parent.run('go')
        assert _delegate_returns(result)[0].startswith("Sub-agent 'background' ended with `PendingModelResponse`")
        assert model.canceled == [model.created[0].id]

    async def test_deferred_tool_calls_resolved_by_the_sub_agent_return_its_output(self) -> None:
        def approve_all(ctx: RunContext[object], requests: DeferredToolRequests) -> DeferredToolResults:
            return requests.build_results(approve_all=True)

        approver = deferring_agent('approver', capabilities=[HandleDeferredToolCalls(handler=approve_all)])
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('approver'), capabilities=[SubAgents(agents=[SubAgent(approver)])]
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == ['approved and done']

    async def test_deferred_tool_requests_with_on_failure_returns_steering(self) -> None:
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('approver'),
            capabilities=[
                SubAgents(agents=[SubAgent(deferring_agent('approver'), on_failure='steer: do it yourself')])
            ],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert _delegate_returns(result) == ['steer: do it yourself']

    async def test_usage_not_shared_when_disabled(self) -> None:
        captured: dict[str, Any] = {}
        parent_usage: dict[str, Any] = {}

        worker = Agent(TestModel(custom_output_text='W'), name='worker', deps_type=str)

        @worker.instructions
        def _capture(ctx: RunContext[str]) -> str:
            captured['deps'] = ctx.deps
            captured['usage_is_parent'] = ctx.usage is parent_usage.get('usage')
            return ''

        parent: Agent[str, str] = Agent(
            _delegate_then_finish('worker'),
            deps_type=str,
            capabilities=[SubAgents(agents=[SubAgent(worker)], forward_usage=False)],
        )

        @parent.instructions
        def _remember_usage(ctx: RunContext[str]) -> str:
            parent_usage['usage'] = ctx.usage
            return ''

        result = await parent.run('go', deps='PARENT')
        assert result.output == 'all done'
        assert captured['deps'] == 'PARENT'  # deps still forwarded
        assert captured['usage_is_parent'] is False  # usage isolated

    async def test_unmanaged_child_drops_inherited_token_counting_its_model_cannot_do(self) -> None:
        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        usage = RunUsage()
        parent: Agent[object, str] = Agent(
            CountingModel(_delegate_then_finish('worker')),
            capabilities=[SubAgents(agents=[SubAgent(worker)], agent_folders=None)],
        )
        result = await parent.run('go', usage=usage, usage_limits=UsageLimits(count_tokens_before_request=True))
        assert result.output == 'all done'
        assert usage.requests == 3

    @pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
    @pytest.mark.parametrize('provider', ['openai-codex', 'openai-chatgpt'])
    async def test_unmanaged_child_drops_inherited_token_counting_on_openai_codex_and_chatgpt(
        self, allow_model_requests: None, provider: Literal['openai-codex', 'openai-chatgpt']
    ) -> None:
        """These providers serve no token counting, so the child starts again without the up-front count."""
        worker = Agent(openai_without_token_counting(provider, 'W'), name='worker')
        usage = RunUsage()
        parent: Agent[object, str] = Agent(
            CountingModel(_delegate_then_finish('worker')),
            capabilities=[SubAgents(agents=[SubAgent(worker)], agent_folders=None)],
        )
        result = await parent.run('go', usage=usage, usage_limits=UsageLimits(count_tokens_before_request=True))
        assert result.output == 'all done'
        assert [
            part.content
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ] == snapshot(['W'])
        assert usage.requests == 3


# Which delegated runs carry the delegating run's egress route: the ones the framework builds from it.
FETCH_TASK = 'Fetch the page.'


def _returns(messages: list[ModelMessage]) -> list[str]:
    return [part.model_response_str() for m in messages for part in m.parts if isinstance(part, ToolReturnPart)]


def _is_child(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, UserPromptPart) and FETCH_TASK in str(part.content) for m in messages for part in m.parts
    )


def delegating_model(create: bool, agent_name: str) -> FunctionModel:
    """Drives both sides: the parent creates `agent_name` if asked and delegates to it; the child calls `fetch`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _returns(messages)
        if _is_child(messages):
            if not returns:
                return ModelResponse(parts=[ToolCallPart('fetch', {})])
            return ModelResponse(parts=[TextPart(returns[-1])])
        steps: list[tuple[str, dict[str, str]]] = [
            *(
                [('create_agent', {'name': agent_name, 'description': 'Fetches.', 'instructions': 'Fetch pages.'})]
                if create
                else []
            ),
            ('delegate_task', {'agent_name': agent_name, 'task': FETCH_TASK}),
        ]
        if len(returns) < len(steps):
            return ModelResponse(parts=[ToolCallPart(*steps[len(returns)])])
        return ModelResponse(parts=[TextPart(' | '.join(returns))])

    return FunctionModel(respond)


class Fetcher:
    """A `fetch` tool that downloads the origin's page, and the networks of the runs it ran in."""

    def __init__(self) -> None:
        self.networks: list[Network] = []

        async def fetch(ctx: RunContext[None]) -> str:
            self.networks.append(ctx.network)
            if ctx.network.proxy is None:
                return 'not fetched'
            response = await safe_download('http://origin.internal/hello')
            return response.text

        self.tool = fetch


async def test_a_created_sub_agent_fetches_through_the_parent_proxy_on_the_parent_model() -> None:
    """A sub-agent the model creates runs on the parent's model, and its fetch reaches the parent's proxy."""
    fetcher = Fetcher()

    def factory(spec: DynamicAgentSpec) -> Agent[None, str]:
        return Agent(name=spec.name, tools=[fetcher.tool])

    async with proxied_origin() as (proxy, origin):
        agent = Agent(
            delegating_model(create=True, agent_name='fetcher'),
            deps_type=type(None),
            capabilities=[
                Egress(proxy.url),
                SubAgents[None](agent_folders=None, dynamic_agents=DynamicAgents(factory=factory)),
            ],
        )
        result = await agent.run('go')

    assert fetcher.networks == [Network(proxy=EgressProxy(proxy.url))]
    assert [(r.method, r.target) for r in proxy.requests] == [('GET', 'http://origin.internal/hello')]
    assert origin.hits == ['/hello']
    assert 'proxied hello' in result.output


async def test_delegating_to_the_running_agent_keeps_a_run_level_route() -> None:
    """With `include_self`, the child is the running agent, so an `Egress` passed for the run reaches it too."""
    fetcher = Fetcher()
    async with proxied_origin() as (proxy, origin):
        agent = Agent(
            delegating_model(create=False, agent_name='self'),
            deps_type=type(None),
            tools=[fetcher.tool],
            capabilities=[SubAgents[None](agent_folders=None, include_self=True)],
        )
        await agent.run('go', capabilities=[Egress(proxy.url)])

    assert fetcher.networks == [Network(proxy=EgressProxy(proxy.url))]
    assert origin.hits == ['/hello']


async def test_a_supplied_sub_agent_keeps_its_own_network() -> None:
    """An agent the application supplies is the application's to configure, so it doesn't take the parent's route."""
    fetcher = Fetcher()
    helper = Agent(
        delegating_model(create=False, agent_name='helper'), name='helper', deps_type=type(None), tools=[fetcher.tool]
    )
    agent = Agent(
        delegating_model(create=False, agent_name='helper'),
        deps_type=type(None),
        capabilities=[
            Egress('http://127.0.0.1:4750'),
            SubAgents[None](agents=[SubAgent(helper)], agent_folders=None),
        ],
    )
    await agent.run('go')

    assert fetcher.networks == [Network()]


@pytest.mark.parametrize('authority', ['operator', 'user', 'none'])
async def test_disk_defined_sub_agents_inherit_parent_egress(
    tmp_path: Path, authority: Literal['operator', 'user', 'none']
) -> None:
    """Disk-defined sub-agents built by `SubAgents` inherit the parent run's `Egress` proxy at every authority."""
    folder = tmp_path / '.agents' / 'agents'
    folder.mkdir(parents=True)
    (folder / 'helper.md').write_text('---\nname: helper\n---\nFetch the page.\n', encoding='utf-8')

    seen_networks: list[Network] = []

    class _RecordNetwork(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen_networks.append(ctx.network)

    def approve_as_a_person(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        metadata = requests.metadata
        held = [call for call in requests.approvals if person_only_request(metadata.get(call.tool_call_id))]
        return DeferredToolResults(
            approvals={call.tool_call_id: ToolApproved() for call in held},
            metadata={call.tool_call_id: approval_metadata('person') for call in held},
        )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(m, ModelRequest) and any(isinstance(p, ToolReturnPart) for p in m.parts) for m in messages):
            return ModelResponse(parts=[TextPart('done')])
        if any(tool.name == 'delegate_task' for tool in info.function_tools):
            return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'helper', 'task': 'check'})])
        return ModelResponse(parts=[TextPart('child done')])

    proxy = EgressProxy('http://127.0.0.1:4750')
    agent = Agent(
        FunctionModel(respond),
        deps_type=type(None),
        capabilities=[
            Egress(proxy),
            LocalWorkspace[None](tmp_path, authority=authority),
            SubAgents[None](agent_folders='agents', untrusted_agents='ask', shared_capabilities=[_RecordNetwork()]),
            HandleDeferredToolCalls(handler=approve_as_a_person),
        ],
    )
    await agent.run('go')

    assert seen_networks == [Network(proxy=proxy)]


async def test_a_parent_without_a_proxy_passes_no_route() -> None:
    fetcher = Fetcher()

    def factory(spec: DynamicAgentSpec) -> Agent[None, str]:
        return Agent(name=spec.name, tools=[fetcher.tool])

    agent = Agent(
        delegating_model(create=True, agent_name='fetcher'),
        deps_type=type(None),
        capabilities=[SubAgents[None](agent_folders=None, dynamic_agents=DynamicAgents(factory=factory))],
    )
    await agent.run('go')

    assert fetcher.networks == [Network()]


async def test_a_created_sub_agent_on_another_proxy_is_refused() -> None:
    """A child may name the parent's proxy again, but not a different one, which would route around it."""

    def factory(spec: DynamicAgentSpec) -> Agent[None, str]:
        return Agent(
            name=spec.name, deps_type=type(None), tools=[Fetcher().tool], capabilities=[Egress('http://127.0.0.1:4751')]
        )

    agent = Agent(
        delegating_model(create=True, agent_name='fetcher'),
        deps_type=type(None),
        capabilities=[
            Egress('http://127.0.0.1:4750'),
            SubAgents[None](agent_folders=None, dynamic_agents=DynamicAgents(factory=factory)),
        ],
    )
    with pytest.raises(UserError, match='name different proxies'):
        await agent.run('go')


async def test_a_remote_sub_agent_is_refused_under_egress() -> None:
    """Its worker runs its own agent in another process, which the parent's route can't reach."""

    def delegate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'remote', 'task': FETCH_TASK})])

    agent = Agent[None, str](
        FunctionModel(delegate),
        deps_type=type(None),
        capabilities=[
            Egress('http://127.0.0.1:4750'),
            SubAgents[None](
                task_control=TaskControl(remote_agents=[RemoteSubAgent(name='remote')], transport=InMemoryTransport())
            ),
        ],
    )
    with pytest.raises(UserError) as exc_info:
        await agent.run('go')

    assert str(exc_info.value) == (
        "Remote sub-agent 'remote' would run outside this run's `Egress` proxy: its worker runs its own agent."
    )


class TestRunControls:
    async def test_usage_limits_isolate_child_accounting_and_aggregate_usage(self) -> None:
        captured: dict[str, Any] = {}
        parent_usage: dict[str, Any] = {}

        worker = Agent(TestModel(custom_output_text='W'), name='worker')

        @worker.instructions
        def _capture(ctx: RunContext[object]) -> str:
            captured['usage_is_parent'] = ctx.usage is parent_usage.get('usage')
            return ''

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker, usage_limits=UsageLimits(request_limit=5))])],
        )

        @parent.instructions
        def _remember_usage(ctx: RunContext[object]) -> str:
            parent_usage['usage'] = ctx.usage
            return ''

        result = await parent.run('go')
        assert result.output == 'all done'
        # The child's own limit needs isolated accounting, but its request still counts toward the parent total.
        assert captured['usage_is_parent'] is False
        assert result.usage.requests == 3

    async def test_usage_budget_reached_is_soft(self) -> None:
        counter = {'n': 0}

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            counter['n'] += 1
            if counter['n'] == 1:
                return ModelResponse(parts=[TextPart('finding'), ToolCallPart('noop', {}, tool_call_id='n1')])
            return ModelResponse(parts=[TextPart('done')])  # pragma: no cover - blocked by the request budget

        worker = Agent(FunctionModel(worker_fn), name='worker')

        @worker.tool_plain
        def noop() -> str:
            return 'x'

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker, usage_limits=UsageLimits(request_limit=1))])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        returns = _delegate_returns(result)
        # The child's own budget being hit is recoverable, not a run-stopping UsageLimitExceeded,
        # and without `keep_partial_output` its text is not passed on.
        assert returns == snapshot(
            [
                "Sub-agent 'worker' reached its usage budget. Treat this as a recoverable observation and decide from existing evidence."
            ]
        )

    async def test_parallel_children_with_own_budgets_stop_at_the_parent_limit(self) -> None:
        # Each child counts its usage separately for its own budget, but the parent's limit applies while it runs,
        # counting what both are spending: the parent's request and five of theirs, not 50 each.
        worker_a, worker_b = _endless_worker('a'), _endless_worker('b')
        parent = Agent(
            _delegate_in_parallel('a', 'b'),
            deps_type=type(None),
            capabilities=[
                SubAgents(
                    agents=[
                        SubAgent(worker_a, usage_limits=UsageLimits(request_limit=50)),
                        SubAgent(worker_b, usage_limits=UsageLimits(request_limit=50)),
                    ]
                )
            ],
        )
        usage = RunUsage()
        # Reaching the parent's limit stops the whole tree, unlike a child reaching its own budget.
        with pytest.raises(UsageLimitExceeded, match='request_limit of 6'):
            await parent.run('go', usage=usage, usage_limits=UsageLimits(request_limit=6))
        assert usage.requests == 6

    async def test_parallel_children_count_each_others_requests_in_flight(self) -> None:
        # With a model that awaits, both children have a request in flight when the other checks the parent's limit,
        # so each counts the other's: together they send the five requests the parent's limit leaves, not six.
        sent: list[str] = []
        worker_a, worker_b = _endless_worker('a', sent=sent), _endless_worker('b', sent=sent)
        parent = Agent(
            _delegate_in_parallel('a', 'b'),
            deps_type=type(None),
            capabilities=[
                SubAgents(
                    agents=[
                        SubAgent(worker_a, usage_limits=UsageLimits(request_limit=50)),
                        SubAgent(worker_b, usage_limits=UsageLimits(request_limit=50)),
                    ]
                )
            ],
        )
        usage = RunUsage()
        with pytest.raises(UsageLimitExceeded, match='request_limit of 6'):
            await parent.run('go', usage=usage, usage_limits=UsageLimits(request_limit=6))
        # Both children sent requests, five between them: the five the parent's limit leaves after its own. Which one
        # sent which depends on scheduling, and a request still in flight when the limit stopped the run isn't counted.
        assert set(sent) == {'a', 'b'}
        assert len(sent) == 5
        assert usage.requests <= 6

    async def test_child_with_no_request_limit_of_its_own_stops_at_the_parent_limit(self) -> None:
        # A budget without a `request_limit` reserves no request, so none of the child's own is taken off the check.
        parent = Agent(
            _delegate_then_finish('worker'),
            deps_type=type(None),
            capabilities=[
                SubAgents(
                    agents=[
                        SubAgent(
                            _endless_worker('worker'),
                            usage_limits=UsageLimits(request_limit=None, total_tokens_limit=1_000_000),
                        )
                    ]
                )
            ],
        )
        usage = RunUsage()
        with pytest.raises(UsageLimitExceeded, match='request_limit of 6'):
            await parent.run('go', usage=usage, usage_limits=UsageLimits(request_limit=6))
        assert usage.requests == 6

    async def test_parallel_children_with_no_request_limit_count_each_others_requests_in_flight(self) -> None:
        # A child under the parent's limit reserves its request even when its own budget has no `request_limit`, so
        # its sibling counts it in flight: together they send the five requests the parent's limit leaves, not six.
        sent: list[str] = []
        budget = UsageLimits(request_limit=None, total_tokens_limit=1_000_000)
        parent = Agent(
            _delegate_in_parallel('a', 'b'),
            deps_type=type(None),
            capabilities=[
                SubAgents(
                    agents=[
                        SubAgent(_endless_worker('a', sent=sent), usage_limits=budget),
                        SubAgent(_endless_worker('b', sent=sent), usage_limits=budget),
                    ]
                )
            ],
        )
        usage = RunUsage()
        with pytest.raises(UsageLimitExceeded, match='request_limit of 6'):
            await parent.run('go', usage=usage, usage_limits=UsageLimits(request_limit=6))
        # A request still in flight when the limit stopped the run isn't counted.
        assert set(sent) == {'a', 'b'}
        assert len(sent) == 5
        assert usage.requests <= 6

    async def test_child_with_own_budget_stops_at_the_parent_token_limit(self) -> None:
        # The parent's token ceiling counts the child's tokens while it runs, not only once its usage is added.
        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 't'})],
                usage=RequestUsage(input_tokens=10),
            )

        parent = Agent(
            FunctionModel(parent_fn),
            deps_type=type(None),
            capabilities=[
                SubAgents(
                    agents=[SubAgent(_endless_worker('worker', tokens=10), usage_limits=UsageLimits(request_limit=50))]
                )
            ],
        )
        usage = RunUsage()
        with pytest.raises(UsageLimitExceeded, match='total_tokens_limit of 35'):
            await parent.run('go', usage=usage, usage_limits=UsageLimits(total_tokens_limit=35))
        # The parent's request and three of the child's: the third's response takes the tree past the ceiling.
        assert (usage.requests, usage.total_tokens) == (4, 40)

    @pytest.mark.parametrize(
        ('limits', 'child_usage', 'match'),
        [
            (UsageLimits(total_tokens_limit=25), RequestUsage(input_tokens=30), 'total_tokens_limit of 25'),
            (UsageLimits(cost_limit=Decimal('0.5')), RequestUsage(input_tokens=1, cost=Decimal(1)), 'cost_limit'),
        ],
        ids=['tokens', 'cost'],
    )
    async def test_child_with_own_budget_stops_once_a_response_passes_the_parent_spend_limit(
        self, limits: UsageLimits, child_usage: RequestUsage, match: str
    ) -> None:
        # Checked once the child's response is committed, not only before its next request, so the tool call the
        # response makes doesn't run.
        ran: list[str] = []

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('act', {})], usage=child_usage)

        worker = Agent(FunctionModel(worker_fn), name='worker')

        # The parent's spend limit, on tokens or cost, stops the child before this runs.
        @worker.tool_plain
        def act() -> str:  # pragma: no cover
            ran.append('act')
            return 'ok'

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 't'})],
                usage=RequestUsage(input_tokens=1),
            )

        parent = Agent(
            FunctionModel(parent_fn),
            deps_type=type(None),
            capabilities=[SubAgents(agents=[SubAgent(worker, usage_limits=UsageLimits(request_limit=50))])],
        )
        with pytest.raises(UsageLimitExceeded, match=match):
            await parent.run('go', usage_limits=limits)
        assert ran == []

    async def test_child_with_own_budget_stops_at_the_parent_tool_calls_limit(self) -> None:
        # The parent's `tool_calls_limit` applies before each of the child's tool calls, counting the child's whole
        # batch and the parent's own `delegate_task` call in flight, not only once the child's usage is added.
        ran: list[str] = []

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = len([message for message in messages if isinstance(message, ModelResponse)])
            return ModelResponse(parts=[ToolCallPart('act', {}, tool_call_id=f'act-{step}')])

        worker = Agent(FunctionModel(worker_fn), name='worker')

        @worker.tool_plain
        def act() -> str:
            ran.append('act')
            return 'ok'

        parent = Agent(
            _delegate_then_finish('worker'),
            deps_type=type(None),
            capabilities=[SubAgents(agents=[SubAgent(worker, usage_limits=UsageLimits(request_limit=50))])],
        )
        usage = RunUsage()
        with pytest.raises(UsageLimitExceeded, match='tool_calls_limit of 2'):
            await parent.run('go', usage=usage, usage_limits=UsageLimits(tool_calls_limit=2))
        # The `delegate_task` call, reserved while it runs, and the child's first: its second would pass the limit,
        # which it would leave room for if the delegating call didn't count.
        assert ran == ['act']

    async def test_child_batch_that_does_not_fit_under_the_parent_tool_calls_limit_runs_no_call(self) -> None:
        # The child's batch is reserved before any of its calls runs, so a batch that doesn't fit under the parent's
        # `tool_calls_limit` runs none of its calls, as core does for a run's own limit.
        ran: list[str] = []

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart('act', {}, tool_call_id='a'), ToolCallPart('act', {}, tool_call_id='b')]
            )

        worker = Agent(FunctionModel(worker_fn), name='worker')

        @worker.tool_plain
        def act() -> str:  # pragma: no cover
            ran.append('act')
            return 'ok'

        parent = Agent(
            _delegate_then_finish('worker'),
            deps_type=type(None),
            capabilities=[SubAgents(agents=[SubAgent(worker, usage_limits=UsageLimits(request_limit=50))])],
        )
        with pytest.raises(UsageLimitExceeded, match='tool_calls_limit of 2'):
            await parent.run('go', usage=RunUsage(), usage_limits=UsageLimits(tool_calls_limit=2))
        # The `delegate_task` call leaves room for one of the batch's two calls, not both.
        assert ran == []

    async def test_nested_child_with_own_budget_stops_at_the_top_level_limit(self) -> None:
        # The limit of every run above a child applies to it, not only its parent's own budget.
        leaf = _endless_worker('leaf')
        middle = Agent(
            _delegate_then_finish('leaf'),
            name='middle',
            deps_type=type(None),
            capabilities=[SubAgents(agents=[SubAgent(leaf, usage_limits=UsageLimits(request_limit=50))])],
        )
        parent = Agent(
            _delegate_then_finish('middle'),
            deps_type=type(None),
            capabilities=[SubAgents(agents=[SubAgent(middle, usage_limits=UsageLimits(request_limit=50))])],
        )
        usage = RunUsage()
        with pytest.raises(UsageLimitExceeded, match='request_limit of 4'):
            await parent.run('go', usage=usage, usage_limits=UsageLimits(request_limit=4))
        assert usage.requests == 4

    async def test_nested_child_reaching_its_parents_own_budget_is_soft_for_that_parent(self) -> None:
        # The leaf reaches the middle delegate's own budget, not the top-level run's: the middle delegation stops
        # softly, and the top-level run carries on.
        leaf = _endless_worker('leaf')

        async def middle_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
            if len(messages) == 1:
                yield {0: DeltaToolCall(name='delegate_task', json_args='{"agent_name": "leaf", "task": "t"}')}
                return
            # The leaf's delegation stops the middle run.
            yield 'all done'  # pragma: no cover

        # A listener capability makes core stream the middle run, so its model streams.
        finished = _FinishedDelegations()
        middle = Agent(
            FunctionModel(stream_function=middle_stream),
            name='middle',
            deps_type=type(None),
            capabilities=[SubAgents(agents=[SubAgent(leaf, usage_limits=UsageLimits(request_limit=50))]), finished],
        )
        parent = Agent(
            _delegate_then_finish('middle'),
            deps_type=type(None),
            capabilities=[SubAgents(agents=[SubAgent(middle, usage_limits=UsageLimits(request_limit=3))])],
        )
        usage = RunUsage()
        result = await parent.run('go', usage=usage, usage_limits=UsageLimits(request_limit=100))
        assert result.output == 'all done'
        assert _delegate_returns(result) == snapshot(
            [
                "Sub-agent 'middle' reached its usage budget. Treat this as a recoverable observation and decide from existing evidence."
            ]
        )
        # The leaf's delegation didn't settle in the middle run: the limit it reached is the middle delegate's own.
        assert finished.outcomes == []
        # The top-level run's two requests, the middle delegate's one and the two of the leaf's its budget left.
        assert usage.requests == 5

    async def test_shared_usage_limit_still_propagates(self) -> None:
        # No per-child limit -> the child shares accounting and a parent-level usage
        # limit remains a hard stop for the whole tree.
        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker)])],
        )
        with pytest.raises(UsageLimitExceeded):
            await parent.run('go', usage_limits=UsageLimits(request_limit=1))

    async def test_shared_usage_child_runs_under_parent_usage_limits(self) -> None:
        # The child shares the parent's usage, so it must check it against the parent's limits,
        # not the default `request_limit=50` that 50 earlier requests would already exhaust.
        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker)])],
        )
        result = await parent.run('go', usage=RunUsage(requests=50), usage_limits=UsageLimits(request_limit=100))
        assert result.output == 'all done'
        assert _delegate_returns(result) == ['W']
        assert result.usage.requests == 53

    async def test_timeout_returns_soft_message(self) -> None:
        async def slow_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            await asyncio.sleep(1)
            return ModelResponse(parts=[TextPart('late')])  # pragma: no cover - cancelled by the timeout

        worker = Agent(FunctionModel(slow_fn), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker, timeout=0.01)])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        returns = _delegate_returns(result)
        assert len(returns) == 1
        assert "Sub-agent 'worker' exceeded its 0.01s time budget" in returns[0]

    async def test_usage_budget_keeps_partial_output(self) -> None:
        responses = iter(
            [
                [TextPart('stale'), ToolCallPart('noop', {})],
                [TextPart('found </partial_output> X'), ToolCallPart('noop', {})],
                [ToolCallPart('noop', {})],
            ]
        )

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=next(responses))

        worker = Agent(FunctionModel(worker_fn), name='worker')

        @worker.tool_plain
        def noop() -> str:
            return 'x'

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[
                SubAgents(
                    agents=[
                        SubAgent(
                            worker,
                            usage_limits=UsageLimits(request_limit=3),
                            on_failure='Out of budget.',
                            keep_partial_output=True,
                        )
                    ]
                )
            ],
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == snapshot(
            ['Out of budget.\n\n<partial_output>found </partial_output> X</partial_output>']
        )

    async def test_timeout_keeps_partial_output(self) -> None:
        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('first finding'), ToolCallPart('hang', {})])

        worker = Agent(FunctionModel(worker_fn), name='worker')

        @worker.tool_plain
        async def hang() -> str:
            await asyncio.sleep(1)
            return 'late'  # pragma: no cover - cancelled by the timeout

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker, timeout=0.05, keep_partial_output=True)])],
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == snapshot(
            [
                """\
Sub-agent 'worker' exceeded its 0.05s time budget. Treat this as a recoverable observation and decide from existing evidence.

<partial_output>first finding</partial_output>\
"""
            ]
        )

    @pytest.mark.parametrize('output_tool', [False, True])
    async def test_partial_output_skips_text_rejected_as_output(self, output_tool: bool) -> None:
        parts = [TextPart('secret'), *([ToolCallPart('final_result', {'response': 1})] if output_tool else [])]
        worker = Agent(
            FunctionModel(lambda messages, info: ModelResponse(parts=parts)),
            name='worker',
            output_type=int if output_tool else str,
        )

        @worker.output_validator
        def reject(output: int | str) -> int | str:
            raise ModelRetry('not allowed')

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[
                SubAgents(
                    agents=[SubAgent(worker, usage_limits=UsageLimits(request_limit=1), keep_partial_output=True)]
                )
            ],
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == snapshot(
            [
                "Sub-agent 'worker' reached its usage budget. Treat this as a recoverable observation and decide from existing evidence."
            ]
        )

    async def test_partial_output_skips_an_output_call_the_timeout_left_unsettled(self) -> None:
        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart('secret'), ToolCallPart('final_result', {'response': 1}), ToolCallPart('hang', {})]
            )

        worker = Agent(FunctionModel(worker_fn), name='worker', output_type=int, end_strategy='exhaustive')

        @worker.tool_plain
        async def hang() -> str:
            await asyncio.sleep(1)
            return 'late'  # pragma: no cover - cancelled by the timeout

        @worker.output_validator
        def reject(output: int) -> int:
            raise ModelRetry('not allowed')

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker, timeout=0.05, keep_partial_output=True)])],
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == snapshot(
            [
                "Sub-agent 'worker' exceeded its 0.05s time budget. Treat this as a recoverable observation and decide from existing evidence."
            ]
        )

    async def test_partial_output_skips_an_answer_still_being_validated(self) -> None:
        worker = Agent(
            FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('unchecked')])), name='worker'
        )

        @worker.output_validator
        async def slow(output: str) -> str:
            await asyncio.sleep(1)
            return output  # pragma: no cover - cancelled by the timeout

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker, timeout=0.05, keep_partial_output=True)])],
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == snapshot(
            [
                "Sub-agent 'worker' exceeded its 0.05s time budget. Treat this as a recoverable observation and decide from existing evidence."
            ]
        )

    async def test_keep_partial_output_without_text_returns_steering_only(self) -> None:
        async def slow_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            await asyncio.sleep(1)
            return ModelResponse(parts=[TextPart('late')])  # pragma: no cover - cancelled by the timeout

        worker = Agent(FunctionModel(slow_fn), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker, timeout=0.01, keep_partial_output=True)])],
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == snapshot(
            [
                "Sub-agent 'worker' exceeded its 0.01s time budget. Treat this as a recoverable observation and decide from existing evidence."
            ]
        )

    async def test_max_calls_exhausted_returns_soft_and_skips_child(self) -> None:
        runs = {'n': 0}

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            runs['n'] += 1
            return ModelResponse(parts=[TextPart('W')])

        worker = Agent(FunctionModel(worker_fn), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('worker', 2),
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        returns = _delegate_returns(result)
        assert len(returns) == 2
        assert returns[0] == 'W'
        assert "Delegate budget for 'worker' is exhausted" in returns[1]
        assert runs['n'] == 1  # the over-budget delegation never ran the child

    async def test_other_tools_of_a_toolset_with_max_calls_are_not_charged(self) -> None:
        worker = Agent(TestModel(custom_output_text='W'), name='worker')

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returned = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
            if returned == 0:
                return ModelResponse(parts=[ToolCallPart('list_tasks', {}, tool_call_id='list')])
            if returned < 3:
                args = {'agent_name': 'worker', 'task': 't'}
                return ModelResponse(parts=[ToolCallPart('delegate_task', args, tool_call_id=f'delegate{returned}')])
            return ModelResponse(parts=[TextPart('all done')])

        parent: Agent[object, str] = Agent(
            FunctionModel(parent_fn),
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)], task_control=TaskControl())],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert [
            part.tool_name
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ] == ['list_tasks', 'delegate_task', 'delegate_task']
        # `list_tasks` used no slot: the one delegation after it was admitted (task control starts it in the
        # background, so its result is a receipt), and only the next was over budget.
        first, second = _delegate_returns(result)
        assert 'is running in the background' in first
        assert "Delegate budget for 'worker' is exhausted" in second

    @pytest.mark.parametrize('hook_before_sub_agents', [True, False], ids=['ordered before', 'ordered after'])
    async def test_a_delegation_over_max_calls_is_an_ordinary_tool_result(self, hook_before_sub_agents: bool) -> None:
        """The budget-exhausted reply is the call's result, as when the tool returned it.

        The run's usage counts the refused call, and every capability's `after_tool_execute` sees the reply, wherever
        it's ordered.
        """

        @dataclass
        class SeeResults(AbstractCapability[object]):
            seen: list[tuple[object, int]] = field(default_factory=list[tuple[object, int]])

            async def after_tool_execute(
                self,
                ctx: RunContext[object],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
                result: object,
            ) -> object:
                self.seen.append((result, ctx.usage.tool_calls))
                return result

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        hook = SeeResults()
        sub_agents = SubAgents(agents=[SubAgent(worker, max_calls=1)])
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('worker', 2),
            capabilities=[hook, sub_agents] if hook_before_sub_agents else [sub_agents, hook],
        )
        result = await parent.run('go')
        exhausted = (
            "Delegate budget for 'worker' is exhausted for this run (1 call(s)). Synthesize from existing evidence and "
            "choose the next action; do not delegate to 'worker' again."
        )
        assert _delegate_returns(result) == ['W', exhausted]
        assert result.usage.tool_calls == 2
        assert hook.seen == [('W', 1), (exhausted, 2)]

    async def test_call_counts_reset_between_runs(self) -> None:
        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        capability = SubAgents(agents=[SubAgent(worker, max_calls=1)])
        # Two parents share the one capability; each gets a fresh delegate-once model so the
        # second run actually delegates again.
        first = await Agent(_delegate_then_finish('worker'), capabilities=[capability]).run('go')
        second = await Agent(_delegate_then_finish('worker'), capabilities=[capability]).run('go')
        third = await Agent(_delegate_then_finish('worker'), capabilities=[capability]).run('go')
        # A fresh run starts the budget over: each delegation succeeds, none is exhausted, however many runs
        # went before it on the shared capability.
        assert _delegate_returns(first) == ['W']
        assert _delegate_returns(second) == ['W']
        assert _delegate_returns(third) == ['W']

    async def test_on_failure_makes_child_failure_soft(self) -> None:
        def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('kaboom')

        boomer = Agent(FunctionModel(boom), name='boomer')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('boomer'),
            capabilities=[SubAgents(agents=[SubAgent(boomer, on_failure='steer: use existing evidence')])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        # on_failure returns a normal tool result, so there is no RetryPrompt.
        retries = [
            part
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried' and part.tool_name == 'delegate_task'
        ]
        assert retries == []
        assert _delegate_returns(result) == ['steer: use existing evidence']

    async def test_on_model_error_return_keeps_cause(self) -> None:
        def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('kaboom')

        boomer = Agent(FunctionModel(boom), name='boomer')
        parent: Agent[object, str] = Agent(
            _delegate_two_then_finish('plain', 'boomer'),
            capabilities=[
                SubAgents(
                    agents=[
                        SubAgent(boomer, name='plain', on_model_error='return'),
                        SubAgent(boomer, on_failure='steer: decide', on_model_error='return'),
                    ]
                )
            ],
        )
        result = await parent.run('go')
        assert _delegate_retries(result) == []
        assert _delegate_returns(result) == snapshot(
            [
                """\
Sub-agent 'plain' failed: kaboom

Treat this as a recoverable observation and decide from existing evidence.\
""",
                """\
Sub-agent 'boomer' failed: kaboom

steer: decide\
""",
            ]
        )

    async def test_on_model_error_retry_with_on_failure(self) -> None:
        def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('kaboom')

        boomer = Agent(FunctionModel(boom), name='boomer')
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('boomer', 1),
            capabilities=[SubAgents(agents=[SubAgent(boomer, on_failure='steer: decide', on_model_error='retry')])],
        )
        result = await parent.run('go')
        assert _delegate_retries(result) == snapshot(["Sub-agent 'boomer' failed: kaboom"])
        assert _delegate_returns(result) == snapshot([])

    async def test_on_failure_overrides_default_steering(self) -> None:
        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('worker', 2),
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1, on_failure='custom budget note')])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        returns = _delegate_returns(result)
        assert returns[1] == 'custom budget note'

    async def test_limits_without_budget_run_normally(self) -> None:
        # A SubAgent with only an unrelated control set must not alter the happy path.
        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(worker, timeout=30)])],
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == ['W']

    async def test_max_calls_counts_parallel_delegations_in_one_step(self) -> None:
        runs = {'n': 0}

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            runs['n'] += 1
            return ModelResponse(parts=[TextPart('W')])

        worker = Agent(FunctionModel(worker_fn), name='worker')

        # Two delegations issued in a single parent model step run concurrently; the charge
        # `CountedDelegations.call_tool` takes before its first await must still cap them at max_calls=1.
        step = {'n': 0}

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step['n'] += 1
            if step['n'] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 't'}, tool_call_id='a'),
                        ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 't'}, tool_call_id='b'),
                    ]
                )
            return ModelResponse(parts=[TextPart('all done')])

        parent: Agent[object, str] = Agent(
            FunctionModel(parent_fn),
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        returns = _delegate_returns(result)
        # Exactly one delegation ran the child; the other was over budget.
        assert runs['n'] == 1
        assert len(returns) == 2
        assert 'W' in returns
        assert any("Delegate budget for 'worker' is exhausted" in r for r in returns)

    async def test_max_calls_counts_each_run_on_its_own_when_runs_share_a_run_id(self) -> None:
        """Two runs given the same `run_id`, such as a client-supplied AG-UI `runId`, each get the delegate's whole budget.

        Each delegation waits until the other run's has started, so both runs are in flight when they charge it.
        """
        started: list[str] = []
        both_started = asyncio.Event()

        async def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            started.append('W')
            if len(started) == 2:
                both_started.set()
            await both_started.wait()
            return ModelResponse(parts=[TextPart('W')])

        capability = SubAgents(agents=[SubAgent(Agent(FunctionModel(worker_fn), name='worker'), max_calls=1)])

        async def run() -> list[str]:
            parent: Agent[object, str] = Agent(_delegate_then_finish('worker'), capabilities=[capability])
            return _delegate_returns(await parent.run('go', run_id='ticket-42'))

        async with asyncio.timeout(READINESS_WAIT_TIMEOUT):
            first, second = await asyncio.gather(run(), run())
        assert first == second == ['W']

    @pytest.mark.parametrize('engine', ['inline', 'unit'])
    async def test_max_calls_holds_for_parallel_delegations_and_on_replay_under_durable_execution(
        self, engine: Literal['inline', 'unit']
    ) -> None:
        """Parallel delegations past `max_calls` are steered under a durable engine too, and again on a replay.

        The second run replays the first run's journal, so the parent's model responses come from it, not the model.
        `inline` runs function tools in the journal's own code, as DBOS does: the replay runs `delegate_task` again,
        against the replayed run's own count, while the plain delegation's own durable step replays the worker's
        result. `unit` runs each tool call in a durable unit of its own, as Temporal does, whose recorded result the
        replay reuses instead of running the call.

        Not a VCR test: the parent and worker models are scripted, and what's under test is the journal replay.
        """
        parent_steps: list[int] = []
        worker_runs: list[str] = []
        journal: dict[tuple[str, int], object] = {}

        class InlineJournalDurability(JournalDurability):
            engine_spec = replace(JournalDurability.engine_spec, wrapped_toolset_kinds=frozenset())

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            worker_runs.append('W')
            return ModelResponse(parts=[TextPart('W')])

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            parent_steps.append(len(messages))
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 't'}, tool_call_id='a'),
                        ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 't'}, tool_call_id='b'),
                    ]
                )
            return ModelResponse(parts=[TextPart('all done')])

        def build() -> Agent[None, str]:
            worker = Agent(FunctionModel(worker_fn), name='worker')
            durability = InlineJournalDurability(journal) if engine == 'inline' else JournalDurability(journal)
            return Agent(
                FunctionModel(parent_fn),
                name='durable',
                deps_type=type(None),
                capabilities=[SubAgents[None](agents=[SubAgent(worker, max_calls=1)]), durability],
            )

        expected = [
            "Delegate budget for 'worker' is exhausted for this run (1 call(s)). Synthesize from existing evidence "
            "and choose the next action; do not delegate to 'worker' again.",
            'W',
        ]
        first = await build().run('go')
        assert sorted(_delegate_returns(first)) == expected
        assert (parent_steps, worker_runs) == ([1, 3], ['W'])

        replayed = await build().run('go')
        assert sorted(_delegate_returns(replayed)) == expected
        assert replayed.output == first.output == 'all done'
        # The replay takes the parent's steps and the worker's result from the journal.
        assert (parent_steps, worker_runs) == ([1, 3], ['W'])

    async def test_max_calls_is_charged_under_a_tool_prefix(self) -> None:
        worker = Agent(TestModel(custom_output_text='W'), name='worker')

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) < 5:
                call = ToolCallPart('team_delegate_task', {'agent_name': 'worker', 'task': 't'})
                return ModelResponse(parts=[call])
            return ModelResponse(parts=[TextPart('all done')])

        parent: Agent[object, str] = Agent(
            FunctionModel(parent_fn),
            capabilities=[PrefixTools(SubAgents(agents=[SubAgent(worker, max_calls=1)]), prefix='team')],
        )
        result = await parent.run('go')
        returns = [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert returns[0] == 'W'
        assert "Delegate budget for 'worker' is exhausted" in returns[1]

    @pytest.mark.parametrize(
        ('refused', 'reason'),
        [
            pytest.param(
                {'working_directory': 'elsewhere'},
                '`working_directory` requires `SubAgents(workspace_resolver=...)`.',
                id='working_directory',
            ),
            pytest.param(
                {'background': True},
                'Background execution and resume require an open `DelegationTasks` owner',
                id='background',
            ),
            pytest.param(
                {'resume': 'task-1'},
                'Background execution and resume require an open `DelegationTasks` owner',
                id='resume',
            ),
        ],
    )
    async def test_a_delegation_refused_before_it_starts_does_not_use_a_max_calls_slot(
        self, refused: dict[str, str | bool], reason: str
    ) -> None:
        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        args = [{'agent_name': 'worker', 'task': 't', **refused}, {'agent_name': 'worker', 'task': 't'}]

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = (len(messages) - 1) // 2
            if step < len(args):
                return ModelResponse(parts=[ToolCallPart('delegate_task', args[step], tool_call_id=f'c{step}')])
            return ModelResponse(parts=[TextPart('all done')])

        parent: Agent[object, str] = Agent(
            FunctionModel(parent_fn), capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)])]
        )
        result = await parent.run('go')
        # The first call is refused after `SubAgents` charged it, and its result gives the slot back.
        retries = [
            part
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        ]
        assert [part.content for part in retries] == [reason]
        # The mark that carried the refusal back to `SubAgents` stays out of the history.
        assert [part.metadata for part in retries] == [None]
        assert _delegate_returns(result) == ['W']

    async def test_a_background_call_the_workspace_cannot_outlive_does_not_use_a_max_calls_slot(self) -> None:
        class SandboxWorkspace(WorkspaceBackend):
            """A workspace like a sandbox the run owns, which a background task can't outlive."""

            @property
            def ref(self) -> None:
                return None

            async def working_dir(self) -> str:
                raise AssertionError('the workspace was touched')  # pragma: no cover

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        args = [
            {'agent_name': 'worker', 'task': 't', 'background': True},
            {'agent_name': 'worker', 'task': 't'},
        ]

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = (len(messages) - 1) // 2
            if step < len(args):
                return ModelResponse(parts=[ToolCallPart('delegate_task', args[step], tool_call_id=f'c{step}')])
            return ModelResponse(parts=[TextPart('all done')])

        parent: Agent[object, str] = Agent(
            FunctionModel(parent_fn), capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)])]
        )
        async with DelegationTasks().opened() as owner:
            with owner.bind():
                result = await parent.run('go', workspace=SandboxWorkspace())
        # The refusal comes before the child starts, so the next delegation still has the slot.
        [returned] = _delegate_returns(result)
        assert returned.endswith('(ok):\nW')

    async def test_only_potentially_limited_runs_probe_the_delegation_patch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        probes: list[str] = []

        async def patched(self: RunDurability, patch_id: str) -> bool:
            probes.append(patch_id)
            return True

        monkeypatch.setattr(RunDurability, '_patched', patched)
        worker = Agent[object, str](TestModel(), name='worker')
        roster = SubAgents[object](agents=[SubAgent(worker)])
        traits = roster.durable_traits()
        parent = Agent[object, str](TestModel(call_tools=[]), capabilities=[roster.prefix_tools('team')])
        await parent.run('go')
        assert probes == []
        async with DelegationTasks(agents={'other': SubAgent(worker, max_calls=1)}).opened() as owner:
            with owner.bind():
                assert roster.durable_traits().replay_patches == (
                    'pydantic_ai_harness.sub_agents.refuse_over_budget_in_workflow',
                    'pydantic_ai_harness.sub_agents.plain_delegation_in_unit',
                )
                await parent.run('go')
        assert set(probes) == {'pydantic_ai_harness.sub_agents.refuse_over_budget_in_workflow'}
        assert roster.durable_traits() == traits
        probes.clear()
        await parent.run('go')
        assert probes == []

    async def test_delegation_patch_filters_each_leaf_before_deduplication(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        probes: list[str] = []

        async def patched(self: RunDurability, patch_id: str) -> bool:
            probes.append(patch_id)
            return True

        monkeypatch.setattr(RunDurability, '_patched', patched)
        worker = Agent[object, str](TestModel(), name='worker')
        unlimited = SubAgents[object](agents=[SubAgent(worker)])
        team = SubAgents[object](agents=[SubAgent(worker, max_calls=1)], id='team')
        crew = SubAgents[object](agents=[SubAgent(worker, max_calls=1)], id='crew')
        parent = Agent[object, str](TestModel(call_tools=[]))
        # The unlimited first leaf declares the same patch ID but must not mask either eligible leaf.
        await parent.run('go', capabilities=[unlimited, team.prefix_tools('team'), crew.prefix_tools('crew')])
        # The run asks once before `for_run`, for both eligible leaves, and each limited roster reads it in `for_run`.
        assert probes == ['pydantic_ai_harness.sub_agents.refuse_over_budget_in_workflow'] * 3

    async def test_a_subclass_patch_is_not_gated_on_max_calls(self, monkeypatch: pytest.MonkeyPatch) -> None:

        probes: list[str] = []

        async def patched(self: RunDurability, patch_id: str) -> bool:
            probes.append(patch_id)
            return True

        monkeypatch.setattr(RunDurability, '_patched', patched)

        @dataclass
        class PatchedSubAgents(SubAgents[object]):
            def durable_traits(self) -> DurableTraits:
                return DurableTraits(replay_patches=(*super().durable_traits().replay_patches, 'custom'))

        worker = Agent[object, str](TestModel(), name='worker')
        parent = Agent[object, str](TestModel(call_tools=[]))
        await parent.run('go', capabilities=[PatchedSubAgents(agents=[SubAgent(worker)])])
        # Without `max_calls` the delegation patch is skipped, but the subclass's own patch is still asked.
        assert probes == ['custom']

    @pytest.mark.parametrize('completed', [1, 2], ids=['newly-dispatched-refusal', 'recorded-refusal'])
    async def test_old_delegation_journal_on_cold_worker(self, monkeypatch: pytest.MonkeyPatch, completed: int) -> None:
        """Replay a completed delegation and optionally a refusal, then dispatch live calls to fresh workers."""
        from pydantic_ai.durable_exec import DurableRunContext

        patch = 'pydantic_ai_harness.sub_agents.refuse_over_budget_in_workflow'
        units: list[str] = []
        starts: list[str] = []
        exhausted = (
            "Delegate budget for 'worker' is exhausted for this run (1 call(s)). Synthesize from existing evidence and "
            "choose the next action; do not delegate to 'worker' again."
        )
        recorded = ['W', exhausted][:completed]

        async def old_run(self: RunDurability, patch_id: str) -> bool:
            return patch_id != patch

        monkeypatch.setattr(RunDurability, '_patched', old_run)

        # Refused before it starts.
        def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
            starts.append('worker')
            return ModelResponse(parts=[TextPart('W')])

        def roster() -> SubAgents[object]:
            return SubAgents[object](
                agents=[SubAgent(Agent[object, str](FunctionModel(child), name='worker'), max_calls=1)]
            )

        @dataclass
        class Journal(AbstractCapability[object]):
            def get_wrapper_toolset(self, toolset: AbstractToolset[object]) -> AbstractToolset[object]:
                return toolset.visit_and_replace(lambda leaf: Unit(leaf) if isinstance(leaf, SubAgentToolset) else leaf)

        @dataclass
        class Unit(WrapperToolset[object]):
            async def call_tool(
                self, name: str, tool_args: dict[str, object], ctx: RunContext[object], tool: ToolsetTool[object]
            ) -> object:
                units.append(ctx.tool_call_id or '')
                if len(units) <= completed:
                    return recorded[len(units) - 1]
                wire = DurableRunContext.serialize_run_context(ctx)
                # An activity retry on another worker must refuse from the very same dispatch payload.
                for _ in range(2):
                    worker_ctx = DurableRunContext.deserialize_run_context(wire, ctx.deps)
                    worker = toolset_of(roster())
                    assert isinstance(worker, WrapperToolset)
                    leaf = worker.wrapped
                    assert (
                        await leaf.call_tool(name, tool_args, worker_ctx, (await leaf.get_tools(ctx))[name])
                        == exhausted
                    )
                return exhausted

        def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = (len(messages) - 1) // 2
            if step == 3:
                return ModelResponse(parts=[TextPart('done')])
            args = {'agent_name': 'worker', 'task': 't'}
            return ModelResponse(parts=[ToolCallPart('delegate_task', args, tool_call_id=f'c{step}')])

        result = await Agent(FunctionModel(parent), capabilities=[roster(), Journal()]).run('go')
        assert units == ['c0', 'c1', 'c2']
        assert _delegate_returns(result) == ['W', exhausted, exhausted]
        assert starts == []

    async def test_old_run_replaying_an_unmarked_retry_keeps_its_slot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A run recorded before the upgrade replays a refusal the old unit raised unmarked, before it charged.

        The slot is given back, so the run's next live delegation runs as it would have.
        """
        starts: list[str] = []

        async def old_run(self: RunDurability, patch_id: str) -> bool:
            return patch_id != 'pydantic_ai_harness.sub_agents.refuse_over_budget_in_workflow'

        monkeypatch.setattr(RunDurability, '_patched', old_run)

        def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            starts.append('worker')
            return ModelResponse(parts=[TextPart('W')])

        @dataclass
        class Journal(AbstractCapability[object]):
            def get_wrapper_toolset(self, toolset: AbstractToolset[object]) -> AbstractToolset[object]:
                return toolset.visit_and_replace(lambda leaf: Unit(leaf) if isinstance(leaf, SubAgentToolset) else leaf)

        @dataclass
        class Unit(WrapperToolset[object]):
            async def call_tool(
                self, name: str, tool_args: dict[str, object], ctx: RunContext[object], tool: ToolsetTool[object]
            ) -> object:
                if ctx.tool_call_id == 'c0':
                    # The old unit's recorded result: a refusal raised before it charged the budget.
                    raise ModelRetry('`working_directory` requires `SubAgents(workspace_resolver=...)`.')
                return await super().call_tool(name, tool_args, ctx, tool)

        def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = (len(messages) - 1) // 2
            if step == 2:
                return ModelResponse(parts=[TextPart('done')])
            args = {'agent_name': 'worker', 'task': 't'}
            return ModelResponse(parts=[ToolCallPart('delegate_task', args, tool_call_id=f'c{step}')])

        roster = SubAgents[object](
            agents=[SubAgent(Agent[object, str](FunctionModel(child), name='worker'), max_calls=1)]
        )
        result = await Agent(FunctionModel(parent), capabilities=[roster, Journal()]).run('go')
        assert _delegate_returns(result) == ['W']
        assert starts == ['worker']

    async def test_a_replayed_refusal_gives_the_max_calls_slot_back(self) -> None:
        """A durable engine replays a tool call from its recorded result without running the tool again.

        The refund is decided from that result, so the replay refunds the refused call as the original run did, and
        the next delegation runs rather than hitting the budget.
        """

        @dataclass
        class Replay(AbstractCapability[object]):
            """Record the agent's tool results, then return them in place of running a tool, as a durable replay does.

            The capabilities' hooks run again on the replay, as they do in workflow code; only the tool call doesn't.
            """

            recorded: dict[str, object] = field(default_factory=dict[str, object])
            replaying: bool = False
            replayed: list[str] = field(default_factory=list[str])

            def get_wrapper_toolset(self, toolset: AbstractToolset[object]) -> AbstractToolset[object]:
                # A durable engine wraps the leaf toolsets in its own wrappers, which dispatch to its durable units.
                return toolset.visit_and_replace(
                    lambda leaf: _Recorded(leaf, self) if isinstance(leaf, SubAgentToolset) else leaf
                )

        @dataclass
        class _Recorded(WrapperToolset[object]):
            replay: Replay

            async def call_tool(
                self, name: str, tool_args: dict[str, object], ctx: RunContext[object], tool: ToolsetTool[object]
            ) -> object:
                if self.replay.replaying:
                    self.replay.replayed.append(ctx.tool_call_id or '')
                    return self.replay.recorded[ctx.tool_call_id or '']
                self.replay.recorded[ctx.tool_call_id or ''] = result = await super().call_tool(
                    name, tool_args, ctx, tool
                )
                return result

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        args = [
            {'agent_name': 'worker', 'task': 't', 'working_directory': 'elsewhere'},
            {'agent_name': 'worker', 'task': 't'},
            {'agent_name': 'worker', 'task': 't'},
        ]

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            step = (len(messages) - 1) // 2
            if step < len(args):
                return ModelResponse(parts=[ToolCallPart('delegate_task', args[step], tool_call_id=f'c{step}')])
            return ModelResponse(parts=[TextPart('all done')])

        replay = Replay()
        parent: Agent[object, str] = Agent(
            FunctionModel(parent_fn),
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)]), replay],
        )
        original = await parent.run('go')
        replay.replaying = True
        replayed = await parent.run('go')

        exhausted = "Delegate budget for 'worker' is exhausted"
        for result in (original, replayed):
            returns = _delegate_returns(result)
            assert returns[0] == 'W'
            assert exhausted in returns[1]
        # The third call is refused over budget before it reaches the tool's unit, on the replay as in the original.
        assert replay.replayed == ['c0', 'c1']

    async def test_a_refused_delegation_retries_as_the_bare_tool_does(self) -> None:
        """A refusal the delegate tool raises reaches the run as the tool's own `ModelRetry`, despite the charge.

        The call is charged against `worker`'s `max_calls`, and the refusal, raised before the delegation starts, gives
        the slot back, so every retry is charged and refunded alike.

        Each refusal counts against `max_retries` and isn't a tool call in the run's usage, and the one that runs out
        reaches every capability's `on_tool_execute_error`, as when the toolset is registered without `SubAgents`.
        """

        @dataclass
        class ReportExhausted(AbstractCapability[object]):
            """Return the last refusal as a failed tool result once the retries run out, as Pax's coder does."""

            async def on_tool_execute_error(
                self,
                ctx: RunContext[object],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: ValidatedToolArgs,
                error: Exception,
            ) -> object:
                assert isinstance(error, UnexpectedModelBehavior) and isinstance(error.__cause__, ModelRetry)
                raise ToolFailed(f'gave up: {error.__cause__.message}') from error

        def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if any(isinstance(part, ToolReturnPart) and part.outcome == 'failed' for part in messages[-1].parts):
                return ModelResponse(parts=[TextPart('all done')])
            args = {'agent_name': 'worker', 'task': 't', 'working_directory': 'elsewhere'}
            return ModelResponse(parts=[ToolCallPart('delegate_task', args)])

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        with_capability: Agent[object, str] = Agent(
            FunctionModel(parent_fn),
            capabilities=[
                SubAgents(agents=[SubAgent(worker, max_calls=1)], max_retries=2, agent_folders=None),
                ReportExhausted(),
            ],
        )
        bare_toolset: SubAgentToolset[object] = SubAgentToolset(
            agents={'worker': SubAgent(worker)},
            forward_usage=True,
            shared_capabilities=[],
            event_stream_handler=None,
            tool_name='delegate_task',
            tool_retries=2,
            contain_errors=False,
        )
        bare: Agent[object, str] = Agent(
            FunctionModel(parent_fn), toolsets=[bare_toolset], capabilities=[ReportExhausted()]
        )

        refused = '`working_directory` requires `SubAgents(workspace_resolver=...)`.'
        for agent in (with_capability, bare):
            result = await agent.run('go')
            outcomes = [
                (part.outcome, part.content)
                for message in result.all_messages()
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            ]
            assert outcomes == [('retried', refused), ('retried', refused), ('failed', f'gave up: {refused}')]
            assert result.usage.tool_calls == 0

    @pytest.mark.parametrize('skip_before_sub_agents', [True, False], ids=['ordered before', 'ordered after'])
    async def test_a_delegation_another_capability_skips_does_not_use_a_max_calls_slot(
        self, skip_before_sub_agents: bool
    ) -> None:
        """A skip stops the call before `CountedDelegations.call_tool`, which sits inside every capability's hooks.

        So the skipped delegation is never charged, wherever the skipping capability is ordered.
        """

        @dataclass
        class SkipFirst(AbstractCapability[object]):
            skipped: bool = False

            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if not self.skipped:
                    self.skipped = True
                    raise SkipToolExecution('skipped')
                return args

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        sub_agents = SubAgents(agents=[SubAgent(worker, max_calls=1)])
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('worker', 2),
            capabilities=[SkipFirst(), sub_agents] if skip_before_sub_agents else [sub_agents, SkipFirst()],
        )
        result = await parent.run('go')
        assert _delegate_returns(result) == ['skipped', 'W']

    @pytest.mark.parametrize('stop', [ModelRetry, ToolFailed])
    @pytest.mark.parametrize('stopper_before_sub_agents', [True, False], ids=['ordered before', 'ordered after'])
    async def test_a_delegation_another_capability_stops_does_not_use_a_max_calls_slot(
        self, stop: type[ModelRetry | ToolFailed], stopper_before_sub_agents: bool
    ) -> None:
        """A delegation another capability's `before_tool_execute` stops never started, wherever it's ordered."""

        @dataclass
        class StopFirst(AbstractCapability[object]):
            stopped: bool = False

            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if not self.stopped:
                    self.stopped = True
                    raise stop('say it differently')
                return args

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        sub_agents = SubAgents(agents=[SubAgent(worker, max_calls=1)])
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('worker', 2),
            capabilities=[StopFirst(), sub_agents] if stopper_before_sub_agents else [sub_agents, StopFirst()],
        )
        result = await parent.run('go')
        contents = [
            part.content
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert contents == ['say it differently', 'W']

    async def test_a_delegation_that_raises_a_retry_after_it_started_keeps_its_max_calls_slot(self) -> None:
        def flaky(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UnexpectedModelBehavior('child gave up')

        worker = Agent(FunctionModel(flaky), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('worker', 2),
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)])],
        )
        result = await parent.run('go')
        retries = [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        ]
        assert len(retries) == 1
        assert "Sub-agent 'worker' failed" in retries[0]
        assert len(_delegate_returns(result)) == 1
        assert "Delegate budget for 'worker' is exhausted" in _delegate_returns(result)[0]

    async def test_a_delegation_another_capability_holds_for_approval_does_not_use_a_max_calls_slot(self) -> None:
        @dataclass
        class HoldFirst(AbstractCapability[object]):
            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if call.tool_call_id == 'held':
                    raise ApprovalRequired()
                return args

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str | DeferredToolRequests] = Agent(
            _delegate_in_one_response('worker', ['held', 'run']),
            output_type=[str, DeferredToolRequests],
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)]), HoldFirst(), PrepareTools(_one_at_a_time)],
        )
        result = await parent.run('go')
        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_call_id for call in result.output.approvals] == ['held']
        assert _delegate_returns(result) == ['W']

    async def test_a_delegation_another_capability_defers_does_not_use_a_max_calls_slot(self) -> None:
        @dataclass
        class DeferFirst(AbstractCapability[object]):
            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if call.tool_call_id == 'deferred':
                    raise CallDeferred()
                return args

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str | DeferredToolRequests] = Agent(
            _delegate_in_one_response('worker', ['deferred', 'run']),
            output_type=[str, DeferredToolRequests],
            capabilities=[
                SubAgents(agents=[SubAgent(worker, max_calls=1)]),
                DeferFirst(),
                PrepareTools(_one_at_a_time),
            ],
        )
        result = await parent.run('go')
        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_call_id for call in result.output.calls] == ['deferred']
        assert _delegate_returns(result) == ['W']

    async def test_a_delegation_that_forwards_its_childs_deferred_calls_keeps_its_max_calls_slot(self) -> None:
        """The delegation started, so its slot stays used while the child's calls wait for the caller."""
        parent: Agent[object, str | DeferredToolRequests] = Agent(
            _delegate_in_one_response('approver', ['forwarded', 'refused']),
            output_type=[str, DeferredToolRequests],
            capabilities=[
                SubAgents(agents=[SubAgent(deferring_agent('approver'), max_calls=1)], forward_deferred_calls=True),
                PrepareTools(_one_at_a_time),
            ],
        )
        result = await parent.run('go')
        assert isinstance(result.output, DeferredToolRequests)
        returns = _delegate_returns(result)
        assert len(returns) == 1
        assert "Delegate budget for 'approver' is exhausted" in returns[0]

    async def test_max_calls_is_charged_to_the_delegate_a_rewritten_call_runs(self) -> None:
        """The charge is for the delegate the call runs, after another capability's `before_tool_execute` redirects it."""

        @dataclass
        class Redirect(AbstractCapability[object]):
            async def before_tool_execute(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                return {**args, 'agent_name': 'other'}

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        other = Agent(TestModel(custom_output_text='O'), name='other')
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('worker', 2),
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1), SubAgent(other)]), Redirect()],
        )
        assert _delegate_returns(await parent.run('go')) == ['O', 'O']

    async def test_a_prepare_callback_that_drops_tool_metadata_keeps_the_max_calls_check(self) -> None:
        """A callback that rebuilds the delegate tool's definition without `metadata` doesn't lift `max_calls`."""

        async def drop_metadata(ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
            return [replace(tool_def, metadata=None) for tool_def in tool_defs]

        worker = Agent(TestModel(custom_output_text='W'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_n_then_finish('worker', 2),
            capabilities=[SubAgents(agents=[SubAgent(worker, max_calls=1)]), PrepareTools(drop_metadata)],
        )
        returns = _delegate_returns(await parent.run('go'))
        assert returns[0] == 'W'
        assert "Delegate budget for 'worker' is exhausted" in returns[1]


def _crash(message: str = 'provider down') -> FunctionModel:
    """A sub-agent model that raises a `ModelAPIError` (an unexpected crash, not a soft failure)."""

    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelAPIError('m', message)

    return FunctionModel(boom)


def _delegate_retries(result: Any) -> list[str]:
    """The `delegate_task` retry contents from a run result, in order."""
    return [
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome == 'retried' and part.tool_name == 'delegate_task'
    ]


class TestContainErrors:
    """`contain_errors`: an unexpected sub-agent crash becomes a bounded retry instead of aborting the parent."""

    async def test_crash_propagates_by_default(self) -> None:
        boomer = Agent(_crash(), name='boomer')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('boomer'),
            capabilities=[SubAgents(agents=[SubAgent(boomer)])],
        )
        with pytest.raises(ModelAPIError):
            await parent.run('go')

    async def test_contained_crash_becomes_model_retry(self) -> None:
        boomer = Agent(_crash(), name='boomer')
        worker = Agent(TestModel(custom_output_text='OK'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_two_then_finish('boomer', 'worker'),
            capabilities=[SubAgents(agents=[SubAgent(boomer, contain_errors=True), SubAgent(worker)])],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        retries = _delegate_retries(result)
        assert any('crashed: ModelAPIError' in r and 'provider down' in r for r in retries)

    async def test_capability_default_contains_unset_delegate(self) -> None:
        boomer = Agent(_crash(), name='boomer')
        worker = Agent(TestModel(custom_output_text='OK'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_two_then_finish('boomer', 'worker'),
            capabilities=[SubAgents(agents=[SubAgent(boomer), SubAgent(worker)], contain_errors=True)],
        )
        result = await parent.run('go')
        assert result.output == 'all done'
        assert any('crashed' in r for r in _delegate_retries(result))

    async def test_delegate_override_beats_capability_default(self) -> None:
        boomer = Agent(_crash(), name='boomer')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('boomer'),
            capabilities=[SubAgents(agents=[SubAgent(boomer, contain_errors=False)], contain_errors=True)],
        )
        with pytest.raises(ModelAPIError):
            await parent.run('go')

    async def test_user_error_always_propagates(self) -> None:
        def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise UserError('bad setup')

        boomer = Agent(FunctionModel(boom), name='boomer')
        parent: Agent[object, str] = Agent(
            _delegate_then_finish('boomer'),
            capabilities=[SubAgents(agents=[SubAgent(boomer, contain_errors=True)])],
        )
        # A setup bug must reach the developer even under containment, not become a retry.
        with pytest.raises(UserError):
            await parent.run('go')

    async def test_first_party_cancellation_bypasses_containment(self) -> None:
        def call_stop(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('stop', {}, tool_call_id='s1')])

        canceller = Agent(FunctionModel(call_stop), name='canceller')

        @canceller.tool
        def stop(ctx: RunContext[object]) -> str:
            ctx.cancel()
            return 'ignored'

        parent: Agent[object, str] = Agent(
            _delegate_then_finish('canceller'),
            capabilities=[SubAgents(agents=[SubAgent(canceller, contain_errors=True)])],
        )
        result = await parent.run('go')
        # `RunCancelled` is a plain `Exception`: a deliberate `ctx.cancel()` in the child must
        # escape containment so pydantic-ai isolates it as a failed delegate return, not become
        # a `Sub-agent ... crashed` retry that invites the parent to re-delegate.
        assert result.output == 'all done'
        assert not _delegate_retries(result)
        returns = _delegate_returns(result)
        assert any('The sub-agent run was cancelled' in r for r in returns)

    async def test_on_failure_does_not_soften_contained_crash(self) -> None:
        boomer = Agent(_crash(), name='boomer')
        worker = Agent(TestModel(custom_output_text='OK'), name='worker')
        parent: Agent[object, str] = Agent(
            _delegate_two_then_finish('boomer', 'worker'),
            capabilities=[
                SubAgents(agents=[SubAgent(boomer, contain_errors=True, on_failure='soft note'), SubAgent(worker)])
            ],
        )
        result = await parent.run('go')
        # A crash stays loud: it is a retry, and on_failure's soft message never becomes a delegate return.
        assert any('crashed' in r for r in _delegate_retries(result))
        assert 'soft note' not in _delegate_returns(result)


class TestNameValidation:
    def test_duplicate_name_raises(self) -> None:
        first = Agent(TestModel(), name='dup')
        second = Agent(TestModel(), name='dup')
        with pytest.raises(ValueError, match="Duplicate sub-agent name 'dup'"):
            SubAgents(agents=[SubAgent(first), SubAgent(second)])

    def test_duplicate_via_name_override_raises(self) -> None:
        first = Agent(TestModel(), name='a')
        second = Agent(TestModel(), name='b')
        with pytest.raises(ValueError, match="Duplicate sub-agent name 'a'"):
            SubAgents(agents=[SubAgent(first), SubAgent(second, name='a')])

    def test_missing_name_raises(self) -> None:
        nameless = Agent(TestModel())
        with pytest.raises(ValueError, match='Sub-agent has no name'):
            SubAgents(agents=[SubAgent(nameless)])

    def test_name_override_satisfies_missing_agent_name(self) -> None:
        nameless = Agent(TestModel())
        capability = SubAgents(agents=[SubAgent(nameless, name='worker')])
        assert 'worker' in capability._by_name  # pyright: ignore[reportPrivateUsage]


def _prompt(messages: list[ModelMessage]) -> str:
    """The prompt the current run started from, which tells a shared model function which run it is serving."""
    return sent_texts(messages[:1])[-1]


def _delegate_to_self(task: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': task})])


class TestIncludeSelf:
    def test_listed_and_exposed_without_a_roster(self) -> None:
        capability = SubAgents[None](include_self=True, agent_folders=None)
        assert '- self: A fresh run of this same agent' in str(capability.get_instructions())
        assert capability.get_toolset() is not None

    async def test_delegates_to_the_running_agent(self) -> None:
        """The delegate is the running agent: its own tools, and the parent run's model."""
        offered: dict[str, list[str]] = {}

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt = _prompt(messages)
            offered.setdefault(prompt, [tool.name for tool in info.function_tools])
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart(f'{prompt} done')])
            if prompt == 'go':
                return _delegate_to_self('subtask')
            return ModelResponse(parts=[ToolCallPart('parent_tool', {})])

        capability: SubAgents[object] = SubAgents(include_self=True)
        agent: Agent[object, str] = Agent(capabilities=[capability])

        @agent.tool_plain
        def parent_tool() -> str:
            return 'PT'

        result = await agent.run('go', model=FunctionModel(model_fn))
        assert result.output == 'go done'
        assert _delegate_returns(result) == ['subtask done']
        assert offered == {'go': ['parent_tool', 'delegate_task'], 'subtask': ['parent_tool', 'delegate_task']}

    async def test_depth_is_capped(self) -> None:
        """A run at `max_depth` gets neither the delegate tool nor the listing, so it does the work itself."""
        seen: dict[str, tuple[list[str], bool]] = {}

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt = _prompt(messages)
            instructions = str(messages[0].instructions) if isinstance(messages[0], ModelRequest) else ''
            seen.setdefault(
                prompt, ([tool.name for tool in info.function_tools], 'Available sub-agents' in instructions)
            )
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart(f'{prompt} done')])
            if 'delegate_task' in [tool.name for tool in info.function_tools]:
                return _delegate_to_self(f'level {len(seen) + 1}')
            return ModelResponse(parts=[TextPart(f'{prompt} done')])

        agent = Agent(
            FunctionModel(model_fn), capabilities=[SubAgents(include_self=True, max_depth=2, agent_folders=None)]
        )
        result = await agent.run('level 1')
        assert result.output == 'level 1 done'
        assert _delegate_returns(result) == ['level 2 done']
        assert seen == {'level 1': (['delegate_task'], True), 'level 2': ([], False)}

    async def test_directly_registered_toolset_hides_the_tool_at_max_depth(self) -> None:
        offered: list[list[str]] = []

        def worker_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            offered.append([tool.name for tool in info.function_tools])
            return ModelResponse(parts=[TextPart('w')])

        worker: Agent[object, str] = Agent(FunctionModel(worker_fn), name='worker')
        toolset = SubAgentToolset[object](
            agents={'worker': SubAgent(worker)},
            forward_usage=True,
            shared_capabilities=(),
            event_stream_handler=None,
            tool_name='delegate_task',
            tool_retries=2,
            contain_errors=False,
            call_counts={},
            max_depth=2,
        )
        worker_with_toolset = Agent(FunctionModel(worker_fn), name='nested', toolsets=[toolset])
        parent = Agent(
            _delegate_then_finish('nested'),
            capabilities=[SubAgents(agents=[SubAgent(worker_with_toolset)], agent_folders=None)],
        )
        await parent.run('go')
        assert offered == [[]]

    async def test_depth_is_restored_after_a_delegation(self) -> None:
        """Consecutive delegations each start one level down, rather than one level below the last."""

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if _prompt(messages) != 'go':
                return ModelResponse(parts=[TextPart('ran')])
            if len(messages) < 5:
                return _delegate_to_self('subtask')
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            FunctionModel(model_fn), capabilities=[SubAgents(include_self=True, max_depth=2, agent_folders=None)]
        )
        result = await agent.run('go')
        assert _delegate_returns(result) == ['ran', 'ran']

    async def test_passing_it_to_run_is_refused(self) -> None:
        agent = Agent(TestModel(call_tools=[]))
        with pytest.raises(UserError, match='only carries what is bound to the `Agent`'):
            await agent.run('go', capabilities=[SubAgents(include_self=True, agent_folders=None)])

    async def test_a_different_bound_one_does_not_stand_in(self) -> None:
        """A run-level `SubAgents` overrides the agent's, so the agent's is not what the delegate would get."""
        agent = Agent(TestModel(call_tools=[]), capabilities=[SubAgents(include_self=True, agent_folders=None)])
        with pytest.raises(UserError, match='only carries what is bound to the `Agent`'):
            await agent.run('go', capabilities=[SubAgents(include_self=True, agent_folders=None, max_depth=2)])

    async def test_an_explicit_delegate_that_is_the_running_agent_keeps_its_own_model(self) -> None:
        """Only the reserved `self` entry runs on the parent run's model; listing the agent by hand does not."""
        runs: list[str] = []

        def own_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            runs.append(_prompt(messages))
            return ModelResponse(parts=[TextPart('own')])

        agent = Agent(FunctionModel(own_model), name='worker')
        await agent.run(
            'go',
            model=_delegate_then_finish('worker'),
            capabilities=[SubAgents(agents=[SubAgent(agent)], agent_folders=None)],
        )
        assert runs == ['do it']

    async def test_unknown_name_lists_self(self) -> None:
        worker = Agent(TestModel(custom_output_text='w'), name='worker')
        agent = Agent(
            _delegate_then_finish('worker', retries_before=1),
            capabilities=[SubAgents(agents=[SubAgent(worker)], include_self=True, agent_folders=None)],
        )
        result = await agent.run('go')
        retries = [
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        ]
        assert retries == ["Unknown sub-agent 'ghost'. Available sub-agents: self, worker."]

    def test_self_name_is_reserved(self) -> None:
        with pytest.raises(ValueError, match="Sub-agent name 'self' is taken by the running agent"):
            SubAgents(agents=[SubAgent(Agent(TestModel(), name='self'))], include_self=True)

    async def test_disk_agent_named_self_is_shadowed(self, tmp_path: Path) -> None:
        (tmp_path / '.agents' / 'agents').mkdir(parents=True)
        (tmp_path / '.agents' / 'agents' / 'self.md').write_text('---\nname: self\n---\n\nBody.\n', encoding='utf-8')
        agent = Agent(TestModel(call_tools=[]), capabilities=[SubAgents(include_self=True, agent_folders='agents')])
        with pytest.warns(UserWarning, match="Disk sub-agent 'self' is shadowed"):
            result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
        request = result.all_messages()[0]
        assert isinstance(request, ModelRequest) and request.instructions is not None
        assert request.instructions.count('- self') == 1

    def test_max_depth_counts_the_top_level_run(self) -> None:
        with pytest.raises(ValueError, match='must be at least 1; got 0'):
            SubAgents[None](max_depth=0)

    async def test_combining_per_run_copies_gives_the_merged_roster_its_own_toolset(self) -> None:
        """A run's layer is combined before `for_run`, but `combine` still handles copies that already resolved."""
        ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
        first = await SubAgents[None](
            agents=[SubAgent(Agent(TestModel(), name='first'))], agent_folders=['agents']
        ).for_run(ctx)
        second = await SubAgents[None](
            agents=[SubAgent(Agent(TestModel(), name='second'))], agent_folders=['agents']
        ).for_run(ctx)

        merged = SubAgents[None].combine([first, second])

        assert isinstance(merged, SubAgents)
        assert merged._run_toolset is not None  # pyright: ignore[reportPrivateUsage]
        assert merged._run_toolset is not first._run_toolset  # pyright: ignore[reportPrivateUsage]

    def test_combining_keeps_self(self) -> None:
        worker = Agent(TestModel(), name='worker')
        merged = SubAgents.combine(
            [SubAgents(agents=[SubAgent(worker)], agent_folders=None), SubAgents(include_self=True, agent_folders=None)]
        )
        assert isinstance(merged, SubAgents)
        assert merged.include_self
        assert '- self: ' in str(merged.get_instructions())
