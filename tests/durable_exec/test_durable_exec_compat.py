from __future__ import annotations

import ast
import inspect
import io
import pickle
import sys
import textwrap
from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from typing import Annotated, Any, cast

import pytest
from pydantic import BeforeValidator, Discriminator, JsonValue, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AgentStreamEvent,
    DeferredToolRequests,
    DeferredToolResults,
    FunctionToolset,
    ModelRequestAttempt,
    ModelResponse,
    ModelResponseRejectedEvent,
    RunContext,
    TextPart,
    Tool,
    durable_exec,
)
from pydantic_ai._agent_graph import GraphAgentState
from pydantic_ai._run_context import durable_unit_scope
from pydantic_ai._tool_execution import _ToolCallProcessor  # pyright: ignore[reportPrivateUsage]
from pydantic_ai._utils import get_union_args
from pydantic_ai.capabilities import AbstractCapability, SetToolMetadata, WrapperCapability, durable_operation
from pydantic_ai.durable_exec import (
    IDENTITY_CODEC,
    JSON_CODEC,
    BaseDurabilityCapability,
    CallableOperationBackend,
    CapabilityOperationId,
    DurabilityEngineSpec,
    DurableOperationId,
    EventStreamHandlerId,
    JournalOperationNamer,
    ModelCancelSuspendedResponseId,
    ModelCompactMessagesId,
    ModelCountTokensId,
    ModelRequestId,
    OperationConfigRole,
    ToolsetCallToolId,
    ToolsetGetInstructionsId,
    ToolsetGetToolsId,
    ToolsetValidateToolArgumentsId,
)
from pydantic_ai.durable_exec._capability_operation import (
    CapabilityOperationResult,
    ModelRequestContextProjection,
    capability_operation_result_type,
)
from pydantic_ai.durable_exec._toolset import (
    CallToolResult,
    ToolConfig,
    _ApprovalRequired,  # pyright: ignore[reportPrivateUsage]
    _CallDeferred,  # pyright: ignore[reportPrivateUsage]
    _ModelRetry,  # pyright: ignore[reportPrivateUsage]
    _RunCancelled,  # pyright: ignore[reportPrivateUsage]
    _ToolContentResult,  # pyright: ignore[reportPrivateUsage]
    _ToolFailed,  # pyright: ignore[reportPrivateUsage]
    _ToolReturn,  # pyright: ignore[reportPrivateUsage]
    _ValidationError,  # pyright: ignore[reportPrivateUsage]
    _ValidationErrorDetail,  # pyright: ignore[reportPrivateUsage]
    run_args_validator,
    unwrap_recorded_tool_call_result,
    unwrap_tool_call_result,
    validate_tool_args,
    wrap_tool_call_result,
)
from pydantic_ai.durable_exec._utils import unwrap_model
from pydantic_ai.durable_exec._workspace import WORKSPACE_OPERATION_ID
from pydantic_ai.exceptions import RunCancelled, RunTimedOut, UserError
from pydantic_ai.messages import (
    BinaryContent,
    CapabilityEvent,
    CapabilityLoadDeltaEvent,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionEndEvent,
    CompactionPart,
    CompactionRecord,
    CompactionStartEvent,
    CustomEvent,
    DataCapabilityPart,
    DeferredToolCallsWaitEndEvent,
    DeferredToolCallsWaitStartEvent,
    DeferredToolRequestsEvent,
    DeferredToolResultsEvent,
    DocumentUrl,
    EnqueuedMessagesEvent,
    FilePart,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponsePart,
    ModelResponsePartDelta,
    ModelSettingsDeltaEvent,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    OperatorSource,
    OutputToolCallEvent,
    OutputToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RealtimeInputSpeechEndEvent,
    RealtimeInputSpeechStartEvent,
    RealtimeInputTranscriptionErrorEvent,
    RealtimeOutputSpeechEndEvent,
    RealtimeOutputSpeechStartEvent,
    RealtimeResponseInterruptedEvent,
    RealtimeSessionErrorEvent,
    RealtimeSessionReconnectEvent,
    RealtimeTurnCompleteEvent,
    RetryFeedbackPart,
    RetryInfo,
    SpeechPart,
    SpeechPartDelta,
    SystemPromptPart,
    TextContent,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolAvailabilityDeltaEvent,
    ToolAvailabilityDeltaPart,
    ToolCallEvent,
    ToolCallPart,
    ToolCallPartDelta,
    ToolKind,
    ToolResultEvent,
    ToolReturn,
    ToolReturnPart,
    ToolSearchCallPart,
    ToolSearchReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import RunDurability, ToolDefinition
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef

from ..manifests import union_members
from ..workspace_fakes import FakeWorkspace


def test_public_engine_builder_exports() -> None:
    assert durable_exec.__all__ == [
        'BaseDurabilityCapability',
        'UnitRunner',
        'conversation_id_from_run_id',
        'ToolsetCallToolId',
        'CallableOperationBackend',
        'ModelCancelSuspendedResponseId',
        'CapabilityOperationId',
        'ModelCompactMessagesId',
        'ModelCountTokensId',
        'DurabilityCodec',
        'DurabilityEngineSpec',
        'DurableOperationBackend',
        'DurableOperationId',
        'DurableOperationNamer',
        'EventStreamHandlerId',
        'ToolsetGetInstructionsId',
        'ToolsetGetToolsId',
        'IDENTITY_CODEC',
        'JSON_CODEC',
        'JournalCallableOperationBackend',
        'JournalOperationNamer',
        'ModelRequestId',
        'OperationConfigRole',
        'RegisteredOperationBackend',
        'RoleBasedOperationConfig',
        'ToolsetKind',
        'ToolsetValidateToolArgumentsId',
        'BoundDurableOperation',
        'CacheIdentity',
        'CallToolResult',
        'capability_operation_result_type',
        'CapabilityMethodDeclaration',
        'CapabilityOperationParams',
        'durable_unit_scope',
        'DurableOperation',
        'DurableOperationConfig',
        'DurableRunContext',
        'DynamicToolsetCallToolParams',
        'DynamicToolsResult',
        'EventStreamHandlerParams',
        'ModelCancelSuspendedResponseParams',
        'ModelCompactMessagesParams',
        'ModelRequestContextProjection',
        'ModelRequestParams',
        'ParameterTransport',
        'ParameterTransports',
        'ResultCodec',
        'ToolsetCallToolParams',
        'ToolsetGetToolsParams',
        'revalidate_function_call',
        'WorkspaceCall',
        'WorkspaceCallParams',
        'WorkspaceCallResult',
        'ExternalEventError',
        'ExternalEventWaiter',
        'external_event_scope',
        'record_durable_unit',
        'replay_scope',
        'model_error_retry_after',
        'NON_RETRYABLE_ERRORS',
        'is_non_retryable',
    ]
    assert all(getattr(durable_exec, name) is not None for name in durable_exec.__all__)


def test_engine_spec_orchestrator_code_defaults() -> None:
    """An engine that declares nothing is assumed to replay container code, on an ordinary loop.

    Not a VCR test: these are static declared defaults that involve no provider request for a cassette to cover.
    """
    spec = DurabilityEngineSpec(engine_name='Defaults', durable_unit_noun='unit', durable_container_noun='container')
    assert (spec.replays_orchestrator_code, spec.thread_wakeable_loop) == (True, True)


def test_unwrap_model_removes_nested_wrappers() -> None:
    model = TestModel()
    assert unwrap_model(WrapperModel(WrapperModel(model))) is model


JOURNAL_OPERATION_NAMES = {
    'compat__model.request',
    'compat__model.request.registered',
    'compat__model.request_stream',
    'compat__model.request_stream.registered',
    'compat__model.cancel_suspended_response',
    'compat__model.cancel_suspended_response.registered',
    'compat__model.compact_messages',
    'compat__model.compact_messages.registered',
    'compat__model.count_tokens',
    'compat__model.count_tokens.registered',
    'compat__event_stream_handler',
    'compat__function_toolset__functions.call_tool:function_tool',
    'compat__function_toolset__functions.validate_args',
    'compat__mcp_server__mcp.get_tools',
    'compat__mcp_server__mcp.get_instructions',
    'compat__mcp_server__mcp.call_tool',
    'compat__dynamic_toolset__dynamic.get_tools',
    'compat__dynamic_toolset__dynamic.call_tool:dynamic_tool',
    'compat__dynamic_toolset__dynamic.validate_args',
    'compat__capability__compat.operation',
}

# Bound only for an agent with a construction-time workspace supplier; the sets above stay as they are without one.
JOURNAL_WORKSPACE_NAMES = {'compat__capability__workspace.call'}
PREFECT_WORKSPACE_NAMES = {'Capability: workspace.call'}
TEMPORAL_WORKSPACE_NAMES = {'agent__compat__capability__workspace__call'}

PREFECT_OPERATION_NAMES = {
    'Model Request: test',
    'Model Request (Streaming): test',
    'Cancel Suspended Response: test',
    'Compact Messages: test',
    'Count Tokens: test',
    'Handle Stream Event',
    'Get MCP Tools: mcp',
    'Get MCP Instructions: mcp',
    'Discover Tools: dynamic',
    'Call Tool: function_tool',
    'Validate Tool Args: function_tool',
    'Call MCP Tool: mcp_tool',
    'Call Tool: dynamic_tool',
    'Validate Tool Args: dynamic_tool',
    'Capability: compat.operation',
}

TEMPORAL_ACTIVITY_NAMES = {
    'agent__compat__model_request',
    'agent__compat__model_request_stream',
    'agent__compat__model_cancel_suspended_response',
    'agent__compat__model_compact_messages',
    'agent__compat__model_count_tokens',
    'agent__compat__event_stream_handler',
    'agent__compat__toolset__<agent>__call_tool',
    'agent__compat__toolset__<agent>__validate_args',
    'agent__compat__toolset__functions__call_tool',
    'agent__compat__toolset__functions__validate_args',
    'agent__compat__mcp_server__mcp__get_tools',
    'agent__compat__mcp_server__mcp__get_instructions',
    'agent__compat__mcp_server__mcp__call_tool',
    'agent__compat__dynamic_toolset__dynamic__get_tools',
    'agent__compat__dynamic_toolset__dynamic__call_tool',
    'agent__compat__dynamic_toolset__dynamic__validate_args',
    'agent__compat__capability__compat__operation',
    'agent__compat__external_event_ask',
}

TEMPORAL_CHILD_WORKFLOW_NAMES = {
    'agent__compat__toolset__<agent>__call_tool__child_workflow',
    'agent__compat__toolset__functions__call_tool__child_workflow',
}

HATCHET_OPERATION_NAMES = {
    'compat__model.request',
    'compat__model.request.registered',
    'compat__model.request_stream',
    'compat__model.request_stream.registered',
    'compat__model.cancel_suspended_response',
    'compat__model.cancel_suspended_response.registered',
    'compat__model.compact_messages',
    'compat__model.compact_messages.registered',
    'compat__model.count_tokens',
    'compat__model.count_tokens.registered',
    'compat__event_stream_handler',
    'compat__function_toolset__functions.call_tool',
    'compat__function_toolset__functions.validate_args',
    'compat__mcp_server__mcp.get_tools',
    'compat__mcp_server__mcp.get_instructions',
    'compat__mcp_server__mcp.call_tool',
    'compat__dynamic_toolset__dynamic.get_tools',
    'compat__dynamic_toolset__dynamic.call_tool',
    'compat__dynamic_toolset__dynamic.validate_args',
    'compat__capability__compat.operation',
}

DBOS_OPERATION_NAMES = {
    'compat__model.request',
    'compat__model.request_stream',
    'compat__model.cancel_suspended_response',
    'compat__model.compact_messages',
    'compat__model.count_tokens',
    'compat__event_stream_handler',
    'compat__mcp_server__mcp.get_tools',
    'compat__mcp_server__mcp.get_instructions',
    'compat__mcp_server__mcp.call_tool',
    'compat__dynamic_toolset__dynamic.get_tools',
    'compat__dynamic_toolset__dynamic.call_tool',
    'compat__dynamic_toolset__dynamic.validate_args',
    'compat__capability__compat.operation',
}

DBOS_CHILD_WORKFLOW_NAMES = {
    'compat__function_toolset__<agent>.call_tool__child_workflow',
    'compat__function_toolset__functions.call_tool__child_workflow',
}

RENDER_TASK_NAMES = {
    'compat__model.request',
    'compat__model.request_stream',
    'compat__model.cancel_suspended_response',
    'compat__model.compact_messages',
    'compat__model.count_tokens',
    'compat__event_stream_handler',
    'compat__function_toolset__<agent>.call_tool',
    'compat__function_toolset__<agent>.validate_args',
    'compat__function_toolset__functions.call_tool',
    'compat__function_toolset__functions.validate_args',
    'compat__mcp_server__mcp.get_tools',
    'compat__mcp_server__mcp.get_instructions',
    'compat__mcp_server__mcp.call_tool',
    'compat__dynamic_toolset__dynamic.get_tools',
    'compat__dynamic_toolset__dynamic.call_tool',
    'compat__dynamic_toolset__dynamic.validate_args',
    'compat__capability__compat.operation',
}


def _operation_ids() -> list[DurableOperationId]:
    return [
        ModelRequestId(None, streaming=False, model_name='test'),
        ModelRequestId('registered', streaming=False, model_name='test'),
        ModelRequestId(None, streaming=True, model_name='test'),
        ModelRequestId('registered', streaming=True, model_name='test'),
        ModelCancelSuspendedResponseId(None, model_name='test'),
        ModelCancelSuspendedResponseId('registered', model_name='test'),
        ModelCompactMessagesId(None, model_name='test'),
        ModelCompactMessagesId('registered', model_name='test'),
        ModelCountTokensId(None, model_name='test'),
        ModelCountTokensId('registered', model_name='test'),
        EventStreamHandlerId(),
        ToolsetCallToolId('function', toolset_id='functions'),
        ToolsetValidateToolArgumentsId('function', toolset_id='functions'),
        ToolsetGetToolsId('mcp', toolset_id='mcp'),
        ToolsetGetInstructionsId('mcp'),
        ToolsetCallToolId('mcp', toolset_id='mcp'),
        ToolsetGetToolsId('dynamic', toolset_id='dynamic'),
        ToolsetCallToolId('dynamic', toolset_id='dynamic'),
        ToolsetValidateToolArgumentsId('dynamic', toolset_id='dynamic'),
        CapabilityOperationId('compat', operation='operation'),
    ]


class CompatWorkspaceSupplier(AbstractCapability[Any]):
    id = 'compat_workspace'

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
        return FakeWorkspace('compat', ref=ref)


def _operation_label(operation_id: DurableOperationId) -> str | None:
    if isinstance(operation_id, (ToolsetCallToolId, ToolsetValidateToolArgumentsId)):
        return {'function': 'function_tool', 'mcp': 'mcp_tool', 'dynamic': 'dynamic_tool'}[operation_id.toolset_kind]
    return None


class CompatCapability(AbstractCapability[Any]):
    id = 'compat'

    @durable_operation('operation')
    async def operation(self, ctx: RunContext[Any]) -> None:
        pass


class _JournalConfig:
    def base(self, role: OperationConfigRole, operation_id: DurableOperationId) -> ToolConfig:
        return {}

    def for_tool(
        self, role: OperationConfigRole, operation_id: DurableOperationId, tool: object | None, tool_name: str
    ) -> ToolConfig:
        return {}


class _JournalBackend(CallableOperationBackend[ToolConfig]):
    def __init__(self, durability: JournalDurability) -> None:
        super().__init__(namer=JournalOperationNamer(durability.name), config=_JournalConfig())
        self._durability = durability

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: object,
    ) -> object:
        self._durability.recorded_names.append(name)
        return await body()


class JournalDurability(BaseDurabilityCapability[Any]):
    engine_spec = DurabilityEngineSpec(
        engine_name='Journal compatibility stub',
        durable_unit_noun='unit',
        durable_container_noun='journal',
        codec=JSON_CODEC,
    )

    @property
    def in_durable_context(self) -> bool:
        return True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.recorded_names: list[str] = []

    def get_durable_operation_backend(self) -> durable_exec.DurableOperationBackend[ToolConfig]:
        return _JournalBackend(self)


async def test_journal_operation_name_assembly_sequence() -> None:
    async def function_tool() -> str:
        return 'function'

    async def dynamic_tool() -> str:
        return 'dynamic'

    function_toolset = FunctionToolset(tools=[function_tool], id='functions')
    dynamic_toolset = DynamicToolset(lambda _: FunctionToolset(tools=[dynamic_tool]), id='dynamic')
    agent = Agent(
        TestModel(),
        name='compat',
        toolsets=[function_toolset, dynamic_toolset],
        capabilities=[CompatCapability(), JournalDurability(event_stream_handler=_event_handler)],
    )

    result = await agent.run('Call every tool')

    assert result.output == '{"function_tool":"function","dynamic_tool":"dynamic"}'
    durability = JournalDurability.from_agent(agent)
    assert durability is not None
    assert durability.recorded_names == [
        'compat__dynamic_toolset__dynamic.get_tools',
        'compat__model.request_stream',
        'compat__event_stream_handler',
        'compat__event_stream_handler',
        'compat__function_toolset__functions.call_tool:function_tool',
        'compat__dynamic_toolset__dynamic.call_tool:dynamic_tool',
        'compat__event_stream_handler',
        'compat__event_stream_handler',
        'compat__dynamic_toolset__dynamic.get_tools',
        'compat__model.request_stream',
    ]
    assert set(durability.recorded_names) <= JOURNAL_OPERATION_NAMES


def test_default_journal_operation_name_matrix() -> None:
    namer = JournalOperationNamer('compat')
    names = {
        namer.invocation_name(operation_id, label=_operation_label(operation_id)).operation_name
        for operation_id in _operation_ids()
    }
    assert names == JOURNAL_OPERATION_NAMES
    assert {namer.operation_name(WORKSPACE_OPERATION_ID)} == JOURNAL_WORKSPACE_NAMES


async def test_journal_workspace_operation_binds_only_with_a_supplier() -> None:
    plain = JournalDurability()
    await Agent(TestModel(), name='compat', capabilities=[CompatCapability(), plain]).run('go')
    assert not [name for name in plain.recorded_names if 'workspace' in name]

    durability = JournalDurability()
    agent = Agent(TestModel(), name='compat', capabilities=[CompatWorkspaceSupplier(), durability])
    result = await agent.run('go')
    await result.workspace.write_text('a.txt', 'a')
    assert [name for name in durability.recorded_names if 'workspace' in name] == [
        'compat__capability__workspace.call',
        'compat__capability__workspace.call',
    ]


def test_prefect_operation_name_matrix() -> None:
    pytest.importorskip('prefect')
    from pydantic_ai.durable_exec.prefect._operation_names import PrefectOperationNamer

    namer = PrefectOperationNamer()
    names = {
        namer.invocation_name(operation_id, label=_operation_label(operation_id)).operation_name
        for operation_id in _operation_ids()
    }
    assert names == PREFECT_OPERATION_NAMES
    assert {namer.operation_name(WORKSPACE_OPERATION_ID)} == PREFECT_WORKSPACE_NAMES


def test_prefect_operation_name_assembly_completeness() -> None:
    pytest.importorskip('prefect')
    from pydantic_ai.durable_exec._toolset import DurableDynamicToolset, DurableFunctionToolset, DurableMCPToolset
    from pydantic_ai.durable_exec.prefect import PrefectDurability
    from pydantic_ai.durable_exec.prefect._operation_names import PrefectOperationNamer

    agent = Agent(
        TestModel(),
        name='compat',
        toolsets=list(_synthetic_toolsets()),
        capabilities=[CompatCapability(), PrefectDurability(event_stream_handler=_event_handler)],
    )
    durability = PrefectDurability.from_agent(agent)
    assert durability is not None
    assert {type(toolset) for toolset in durability._toolsets_by_id.values()} >= {  # pyright: ignore[reportPrivateUsage]
        DurableFunctionToolset,
        DurableMCPToolset,
        DurableDynamicToolset,
    }
    namer = PrefectOperationNamer()
    assembled_names = {
        namer.invocation_name(operation_id, label=_operation_label(operation_id)).operation_name
        for operation_id in _operation_ids()
    }
    assert assembled_names == PREFECT_OPERATION_NAMES


def test_hatchet_task_name_matrix() -> None:
    """Hatchet registers each operation as a task under this name, so a renamed task strands the runs in flight."""
    pytest.importorskip('hatchet_sdk')
    from pydantic_ai.durable_exec.hatchet._operation_backend import HatchetOperationNamer

    namer = HatchetOperationNamer('compat')
    names = {
        namer.invocation_name(operation_id, label=_operation_label(operation_id)).operation_name
        for operation_id in _operation_ids()
    }
    assert names == HATCHET_OPERATION_NAMES
    assert {namer.operation_name(WORKSPACE_OPERATION_ID)} == JOURNAL_WORKSPACE_NAMES


def test_dbos_operation_name_matrix_and_assembly_completeness() -> None:
    pytest.importorskip('dbos')
    from pydantic_ai.durable_exec._toolset import DurableDynamicToolset, DurableMCPToolset
    from pydantic_ai.durable_exec.dbos import DBOSDurability

    agent = Agent(
        TestModel(),
        name='compat',
        toolsets=list(_synthetic_toolsets()),
        capabilities=[CompatCapability(), DBOSDurability(event_stream_handler=_event_handler)],
    )
    durability = DBOSDurability.from_agent(agent)
    assert durability is not None
    assert {type(toolset) for toolset in durability._toolsets_by_id.values()} >= {  # pyright: ignore[reportPrivateUsage]
        DurableMCPToolset,
        DurableDynamicToolset,
    }
    backend = durability._operation_backend  # pyright: ignore[reportPrivateUsage]
    assert backend is not None
    registered_names = {cast(Any, registration).dbos_function_name for registration in backend.registrations()}
    assert registered_names == DBOS_OPERATION_NAMES
    # Child workflows are registered only for toolsets that can select one.
    assert durability._child_workflow_toolsets == {}  # pyright: ignore[reportPrivateUsage]
    child_workflow_agent = Agent(
        TestModel(),
        name='compat',
        toolsets=list(_synthetic_toolsets()),
        capabilities=[SetToolMetadata(dbos={'child_workflow': {}}), DBOSDurability()],
    )
    child_workflow_durability = DBOSDurability.from_agent(child_workflow_agent)
    assert child_workflow_durability is not None
    child_workflow_names = {
        registration.dbos_function_name
        for toolset in child_workflow_durability._child_workflow_toolsets.values()  # pyright: ignore[reportPrivateUsage]
        for registration in toolset.durable_registrations
    }
    assert child_workflow_names == DBOS_CHILD_WORKFLOW_NAMES

    with_workspace = Agent(
        TestModel(),
        name='compat',
        capabilities=[CompatWorkspaceSupplier(), DBOSDurability()],
    )
    workspace_durability = DBOSDurability.from_agent(with_workspace)
    assert workspace_durability is not None
    workspace_backend = workspace_durability._operation_backend  # pyright: ignore[reportPrivateUsage]
    assert workspace_backend is not None
    workspace_names = {cast(Any, registration).dbos_function_name for registration in workspace_backend.registrations()}
    assert workspace_names - DBOS_OPERATION_NAMES == JOURNAL_WORKSPACE_NAMES


@pytest.mark.parametrize('workspace', [False, True])
def test_render_task_name_matrix_and_assembly_completeness(workspace: bool) -> None:
    pytest.importorskip('render')
    pytest.importorskip('pydantic_ai_harness')
    from pydantic_ai_harness import RenderWorkflows

    from ..harness.render.conftest import RecordingWorkflows

    app = RecordingWorkflows()
    capabilities: list[AbstractCapability[Any]] = [
        CompatCapability(),
        RenderWorkflows(app, models={'registered': TestModel()}, event_stream_handler=_event_handler),
    ]
    if workspace:
        capabilities.append(CompatWorkspaceSupplier())
    Agent(TestModel(), name='compat', toolsets=list(_synthetic_toolsets()), capabilities=capabilities)

    names = app.registered_task_names
    expected = RENDER_TASK_NAMES | (JOURNAL_WORKSPACE_NAMES if workspace else set[str]())
    assert set(names) == expected
    assert len(names) == len(expected)


def _synthetic_toolsets() -> tuple[FunctionToolset[Any], DynamicToolset[Any], Any]:
    pytest.importorskip('mcp')
    from fastmcp.client.transports import StdioTransport

    from pydantic_ai.mcp import MCPToolset

    # Assembly inspects this tool's definition but never executes its body.
    async def function_tool() -> None: """Declaration used only for toolset assembly."""  # fmt: skip  # pragma: no branch

    function_toolset = FunctionToolset(id='functions')
    function_toolset.add_function(function_tool)
    dynamic_toolset = DynamicToolset(lambda _: FunctionToolset(tools=[function_tool]), id='dynamic')
    mcp_toolset = MCPToolset(StdioTransport(command='python', args=['-m', 'tests.mcp_server']), id='mcp')
    return function_toolset, dynamic_toolset, mcp_toolset


async def _event_handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


def test_temporal_activity_name_matrix_and_assembly_completeness() -> None:
    pytest.importorskip('temporalio')
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]

    from pydantic_ai.durable_exec.temporal import TemporalDurability
    from pydantic_ai.durable_exec.temporal._durability import worker_registrations

    agent = Agent(
        TestModel(),
        name='compat',
        toolsets=list(_synthetic_toolsets()),
        capabilities=[CompatCapability(), TemporalDurability(event_stream_handler=_event_handler)],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    names = {
        ActivityDefinition.must_from_callable(item).name  # pyright: ignore[reportUnknownMemberType]
        for item in durability.temporal_activities
    }
    assert names == TEMPORAL_ACTIVITY_NAMES

    from temporalio.workflow import ChildWorkflowConfig, _Definition as WorkflowDefinition

    # Child workflow definitions are registered only for toolsets that can select one.
    assert worker_registrations(durability)[1] == []
    child_workflow_agent = Agent(
        TestModel(),
        name='compat',
        toolsets=list(_synthetic_toolsets()),
        capabilities=[
            SetToolMetadata(temporal={'child_workflow': ChildWorkflowConfig()}),
            TemporalDurability(event_stream_handler=_event_handler),
        ],
    )
    child_workflow_durability = TemporalDurability.from_agent(child_workflow_agent)
    assert child_workflow_durability is not None
    workflow_names = {
        WorkflowDefinition.must_from_class(item).name for item in worker_registrations(child_workflow_durability)[1]
    }
    assert workflow_names == TEMPORAL_CHILD_WORKFLOW_NAMES
    with_workspace = Agent(
        TestModel(),
        name='compat',
        capabilities=[CompatWorkspaceSupplier(), TemporalDurability()],
    )
    workspace_durability = TemporalDurability.from_agent(with_workspace)
    assert workspace_durability is not None
    workspace_names = {
        ActivityDefinition.must_from_callable(item).name  # pyright: ignore[reportUnknownMemberType]
        for item in workspace_durability.temporal_activities
    }
    assert workspace_names - TEMPORAL_ACTIVITY_NAMES == TEMPORAL_WORKSPACE_NAMES


def test_the_ask_of_a_wait_for_an_external_event_has_a_pinned_operation_name() -> None:
    """A token handler with an `id` runs its wait's `ask` as the capability's `ask` operation, whose name is persisted."""
    pytest.importorskip('temporalio')
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]

    from pydantic_ai.capabilities import HandleDeferredToolCalls
    from pydantic_ai.durable_exec.temporal import TemporalDurability

    def handler(ctx: RunContext[Any], requests: DeferredToolRequests, token: str) -> None: ...  # pragma: no cover

    agent = Agent(
        TestModel(),
        name='compat',
        capabilities=[HandleDeferredToolCalls(handler, id='approvals'), TemporalDurability()],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    names = {
        ActivityDefinition.must_from_callable(item).name  # pyright: ignore[reportUnknownMemberType]
        for item in durability.temporal_activities
    }
    assert 'agent__compat__capability__approvals__ask' in names
    assert 'agent__compat__external_event_ask' in names

    # Both names are persisted: the Temporal activity name above (`__ask`), and the step name the journal engines
    # (DBOS, Absurd, pgtask, Prefect) record for the same operation (`.ask`).
    operation_id = CapabilityOperationId('approvals', operation='ask')
    assert JournalOperationNamer('compat').operation_name(operation_id) == 'compat__capability__approvals.ask'


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        (_ToolReturn('ok'), {'result': 'ok', 'kind': 'tool_return'}),
        (_ApprovalRequired({'scope': 'write'}), {'metadata': {'scope': 'write'}, 'kind': 'approval_required'}),
        (_CallDeferred({'ticket': 7}), {'metadata': {'ticket': 7}, 'kind': 'call_deferred'}),
        (
            _CallDeferred({'ticket': 7}, call_kind='question'),
            {'metadata': {'ticket': 7}, 'call_kind': 'question', 'kind': 'call_deferred'},
        ),
        (_ModelRetry('retry me'), {'message': 'retry me', 'kind': 'model_retry'}),
        (
            _ValidationError(
                'int',
                errors=[_ValidationErrorDetail('int_parsing', loc=['value'], msg='bad integer', input='x')],
            ),
            {
                'title': 'int',
                'errors': [{'type': 'int_parsing', 'loc': ['value'], 'msg': 'bad integer', 'input': 'x'}],
                'kind': 'validation_error',
            },
        ),
        (_ToolFailed('failed'), {'message': 'failed', 'kind': 'tool_failed'}),
        (_RunCancelled('stopped'), {'message': 'stopped', 'timed_out': False, 'kind': 'run_cancelled'}),
        (
            _RunCancelled('deadline', timed_out=True),
            {'message': 'deadline', 'timed_out': True, 'kind': 'run_cancelled'},
        ),
    ],
)
def test_call_tool_result_json_payload_goldens(value: CallToolResult, expected: dict[str, Any]) -> None:
    assert JSON_CODEC.dump(CallToolResult, value) == expected
    assert IDENTITY_CODEC.dump(CallToolResult, value) is value
    assert IDENTITY_CODEC.load(CallToolResult, value) is value


def _source_tree(source: type | Callable[..., object]) -> ast.AST:
    return ast.parse(textwrap.dedent(inspect.getsource(source)))


def _caught_exception_names(tree: ast.AST) -> set[str]:
    return {
        exception.attr if isinstance(exception, ast.Attribute) else ast.unparse(exception)
        for handler in ast.walk(tree)
        if isinstance(handler, ast.ExceptHandler) and handler.type is not None
        for exception in (handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type])
    }


def test_call_tool_result_carries_every_tool_manager_control_flow_exception() -> None:
    """Every exception core handles around a toolset call must cross a durable unit as a value.

    A durable toolset runs the tool call (or its argument validation) inside a unit:
    `wrap_tool_call_result` turns each control-flow exception into a `CallToolResult` member there,
    and `unwrap_tool_call_result` raises it again on the other side, where `ToolManager` or
    `_ToolCallProcessor._call_tool` handles it. An exception either of them starts handling without a
    matching arm leaves the unit as an ordinary error, so the engine retries or fails the unit instead
    of the agent seeing a retry, a deferral or a failed tool return. The sets are read from the source
    rather than copied, so a new `except` arm in either fails here until it gets a `CallToolResult`
    member or a `handled_caller_side_only` entry with its reason. Not a VCR test: no request differs
    when an arm is missing.
    """
    handled_caller_side_only = {
        'BaseException',  # `handle_call` tells a realtime session its call failed validation, then re-raises
        'Exception',  # routes an ordinary tool error to `on_tool_execute_error`; such an error fails the unit as itself
        'SkipToolExecution',  # raised by tool-execute hooks, which run around the durable tool call, not inside it
        'SkipToolValidation',  # raised by tool-validate hooks, which run around the durable validation, not inside it
        'ToolRetryError',  # core's own wrapper, raised once an unwrapped `ModelRetry` or `ValidationError` is handled
        'ToolFailedError',  # core's own wrapper, raised once an unwrapped `ToolFailed` is handled
        '_ValidationDeferral',  # core's own wrapper for a deferral its argument validator raised
        '_ToolWithdrawn',  # raised and handled while resolving the called tool, before any durable unit runs
    }
    core_handled = _caught_exception_names(_source_tree(ToolManager)) | _caught_exception_names(
        _source_tree(_ToolCallProcessor[Any, Any]._call_tool)  # pyright: ignore[reportPrivateUsage]
    )
    carried = _caught_exception_names(_source_tree(wrap_tool_call_result))
    reraised = {
        ast.unparse(raised.exc.func.value if isinstance(raised.exc.func, ast.Attribute) else raised.exc.func)
        for raised in ast.walk(_source_tree(unwrap_tool_call_result))
        if isinstance(raised, ast.Raise) and isinstance(raised.exc, ast.Call)
    }
    recorded_members = {
        node.id
        for call in ast.walk(_source_tree(unwrap_recorded_tool_call_result))
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'isinstance'
        for node in ast.walk(call.args[1])
        if isinstance(node, ast.Name)
    }

    # `unwrap_tool_call_result` may raise a subclass of the exception a member carries (`RunTimedOut`).
    toolset_namespace = vars(sys.modules[wrap_tool_call_result.__module__])
    reraised_arms = {
        next((base.__name__ for base in toolset_namespace[name].__mro__ if base.__name__ in carried), name)
        for name in reraised
    }
    assert carried == reraised_arms, '`wrap_tool_call_result` and `unwrap_tool_call_result` disagree'
    assert handled_caller_side_only - core_handled == set(), 'stale `handled_caller_side_only` entries'
    assert carried & handled_caller_side_only == set()
    assert core_handled - handled_caller_side_only == carried, (
        'Add a `CallToolResult` member and wrap/unwrap arms for each new exception core handles, '
        'or list it in `handled_caller_side_only` with its reason.'
    )
    assert recorded_members == {member.__name__ for member in get_union_args(CallToolResult)}, (
        '`unwrap_recorded_tool_call_result` passes a `CallToolResult` member through as a raw recorded value'
    )


@pytest.mark.parametrize(
    ('tp', 'value', 'expected'),
    [
        (
            ModelResponse,
            ModelResponse(parts=[TextPart('hello')]),
            {
                'parts': [
                    {
                        'content': 'hello',
                        'id': None,
                        'provider_name': None,
                        'provider_details': None,
                        'citations': None,
                        'part_kind': 'text',
                    }
                ],
                'usage': {
                    'input_tokens': 0,
                    'cache_write_tokens': 0,
                    'cache_write_1h_tokens': 0,
                    'cache_read_tokens': 0,
                    'output_tokens': 0,
                    'output_reasoning_tokens': 0,
                    'input_audio_tokens': 0,
                    'cache_audio_read_tokens': 0,
                    'output_audio_tokens': 0,
                    'audio_seconds': 0.0,
                    'details': {},
                    'cost': None,
                },
                'model_name': None,
                'model_id': None,
                'timestamp': '2020-01-01T00:00:00Z',
                'request_timestamp': None,
                'duration': None,
                'kind': 'response',
                'provider_name': None,
                'provider_url': None,
                'pricing_provider': None,
                'canonical_system': None,
                'provider_details': None,
                'provider_response_id': None,
                'finish_reason': None,
                'run_id': None,
                'conversation_id': None,
                'metadata': None,
                'workspace_ref': None,
                'history_digest': None,
                'failed_attempts': None,
                'state': 'complete',
            },
        ),
        (
            dict[str, ToolDefinition],
            {'tool': ToolDefinition(name='tool', description='Do it', parameters_json_schema={'type': 'object'})},
            {
                'tool': {
                    'name': 'tool',
                    'parameters_json_schema': {'type': 'object'},
                    'description': 'Do it',
                    'outer_typed_dict_key': None,
                    'strict': None,
                    'sequential': False,
                    'kind': 'function',
                    'metadata': None,
                    'annotations': None,
                    'timeout': None,
                    'durable': None,
                    'ui_visibility': None,
                    'defer_loading': False,
                    'unless_native': None,
                    'with_native': None,
                    'tool_kind': None,
                    'unless_tool_kind': None,
                    'return_schema': None,
                    'include_return_schema': None,
                    'toolset_id': None,
                    'capability_id': None,
                }
            },
        ),
        (str | None, 'instructions', 'instructions'),
        (str | None, None, None),
        (type(None), None, None),
    ],
)
def test_json_and_identity_codec_payload_goldens(tp: Any, value: Any, expected: Any) -> None:
    if isinstance(value, ModelResponse):
        value.timestamp = value.timestamp.replace(year=2020, month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    assert JSON_CODEC.dump(tp, value) == expected
    assert IDENTITY_CODEC.dump(tp, value) is value
    assert IDENTITY_CODEC.load(tp, value) is value


def test_capability_operation_result_payload_golden() -> None:
    delta = RunUsage(requests=1, tool_calls=2, input_tokens=3, details={'cached': 4})
    result = CapabilityOperationResult(5, usage_delta=delta)
    result_type = capability_operation_result_type(int)

    assert JSON_CODEC.dump(result_type, result) == {
        'value': 5,
        'usage_delta': {
            'input_tokens': 3,
            'cache_write_tokens': 0,
            'cache_write_1h_tokens': 0,
            'cache_read_tokens': 0,
            'output_tokens': 0,
            'output_reasoning_tokens': 0,
            'input_audio_tokens': 0,
            'cache_audio_read_tokens': 0,
            'output_audio_tokens': 0,
            'audio_seconds': 0.0,
            'details': {'cached': 4},
            'cost': None,
            'requests': 1,
            'tool_calls': 2,
        },
    }
    assert IDENTITY_CODEC.dump(result_type, result) is result


def test_model_request_context_projection_payload_golden() -> None:
    projection = ModelRequestContextProjection(
        [],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        model_id='restricted',
        streaming=False,
    )

    assert JSON_CODEC.dump(ModelRequestContextProjection, projection) == {
        'messages': [],
        'model_settings': None,
        'model_request_parameters': {
            'function_tools': [],
            'native_tools': [],
            'tool_visibility': None,
            'revealed_tool_names': [],
            'introduced_tool_names': [],
            'deferred_capability_ids': [],
            'deferred_capabilities': [],
            'output_mode': 'text',
            'output_object': None,
            'output_tools': [],
            'prompted_output_template': None,
            'allow_text_output': True,
            'allow_image_output': False,
            'instruction_parts': None,
            'instruction_visibility': None,
            'thinking': None,
            'cache': None,
        },
        'model_id': 'restricted',
        'streaming': False,
        'attempt': 1,
    }
    # A payload recorded before `attempt` was projected is the first attempt.
    recorded = JSON_CODEC.dump(ModelRequestContextProjection, projection)
    del recorded['attempt']
    assert JSON_CODEC.load(ModelRequestContextProjection, recorded) == projection


def test_model_request_context_projection_is_exhaustive() -> None:
    """Every `ModelRequestContext` field must be projected across a durable boundary or excluded with a reason.

    `ModelRequestContextProjection` carries a model-request hook's context into a durable unit
    (`build_context`) and the hook's changes back out (`apply`). A field it leaves out is reset to
    its default inside the unit, and whatever a durable hook sets on it is dropped on the way back.
    This fails when a field is added to `ModelRequestContext` until it is projected or listed in
    `intentionally_not_projected` with its reason. Not a VCR test: the projection never reaches a
    provider request.
    """
    intentionally_not_projected = {
        # Live `Model`, not serializable; crosses as `model_id`, re-resolved worker-side, and
        # caller-side only when the hook changed it.
        'model',
        # Private usage record the agent graph appends to caller-side as the model responds; `apply`
        # updates the caller's own context in place, so the record stays with the run.
        '_usage_response_ledger',
        # The live wrapper a capability's `get_wrapper_model` built around `model`, with the model it wraps; the
        # durable unit re-applies the hook to the model it rebuilds, so it's never carried across.
        '_serving_wrapper',
        # The live model a `RetryModelRequest`'s string was resolved to, which tells caller-side whether `model_id`
        # still names `model`; only that string crosses.
        '_model_id_resolved_to',
        # The request's messages as the hooks left them, set caller-side after every hook has run, for readers of
        # the request (such as `TrajectoryJudge`) in `after_model_request`; a durable hook never sees it.
        '_hooked_messages',
        # The messages every attempt starts from, set caller-side for each attempt, where a lowered
        # `on_model_request_error`'s edits to their shared parts are held; a durable hook never sees it.
        '_attempt_messages',
        # Whether the consumer read a streamed response to its end, set caller-side just before `after_model_request`
        # judges it, for `ModelFallback` and the agent's own re-attempt check; a durable hook never sees it.
        '_stream_reattemptable',
        # Set by `ModelFallback.prepare_model_request` for the first attempt of a new pass and read by
        # `RetryOnModelErrors.prepare_model_request` right after it, both caller-side; a durable hook never sees it.
        '_new_fallback_pass',
    }
    projected = {field.name for field in fields(ModelRequestContextProjection)}
    context_fields = {field.name for field in fields(ModelRequestContext)}

    assert projected - context_fields == set(), 'projection fields with no `ModelRequestContext` counterpart'
    assert projected & intentionally_not_projected == set(), 'fields both projected and excluded'
    assert context_fields - projected - intentionally_not_projected == set(), (
        'Project each new `ModelRequestContext` field in `ModelRequestContextProjection` (`from_context`, '
        '`build_context` and `apply`), or list it in `intentionally_not_projected` with its reason.'
    )

    # Field names alone don't prove the wiring: every projected field must also make it through
    # `from_context` and back out through both `build_context` (worker-side) and `apply` (caller-side).
    model = TestModel()
    model_settings: ModelSettings = {'temperature': 0.5}
    context = ModelRequestContext(
        model=model,
        messages=[ModelRequest(parts=[UserPromptPart('hello')])],
        model_settings=model_settings,
        model_request_parameters=ModelRequestParameters(allow_text_output=False),
        model_id='test:alias',
        streaming=True,
    )
    context.attempt = 2
    default_context = ModelRequestContext(
        model=model, messages=[], model_settings=None, model_request_parameters=ModelRequestParameters()
    )
    assert [name for name in projected if getattr(context, name) == getattr(default_context, name)] == [], (
        'give each projected field a non-default value in `context` so the round trip below checks it'
    )
    projection = ModelRequestContextProjection.from_context(context)
    assert projection.build_context(model) == context
    projection.apply(default_context)
    assert default_context == context


@dataclass(kw_only=True)
class GoldenProgressEvent(CustomEvent, name='golden_progress'):
    percent: int


@dataclass(kw_only=True)
class GoldenCheckpointEvent(CapabilityEvent, namespace='golden', name='checkpoint'):
    label: str


@dataclass(kw_only=True)
class GoldenReportPart(DataCapabilityPart, namespace='golden', name='report', tag='report', attributes=('label',)):
    label: str


def test_event_payload_goldens() -> None:
    """Pin the wire shape of both event families, tag included.

    An event's tag is derived from its class name unless an explicit `name=` overrides it, and it
    rides Temporal activity history, Prefect cache keys, and the buffered event stream in
    `GraphAgentState`. Renaming a class would silently change the tag, so the tags below are a
    compatibility surface rather than an implementation detail.
    """
    assert JSON_CODEC.dump(AgentStreamEvent, GoldenProgressEvent(percent=50)) == {
        'name': 'golden_progress',
        'tool_call_id': None,
        'tool_name': None,
        'event_kind': 'custom',
        'percent': 50,
    }
    assert JSON_CODEC.dump(AgentStreamEvent, GoldenCheckpointEvent(label='start', capability_id='golden')) == {
        'kind': 'golden.checkpoint',
        'capability_id': 'golden',
        'tool_call_id': None,
        'tool_name': None,
        'event_kind': 'capability',
        'label': 'start',
    }


class _StockArgs(TypedDict):
    sku: str


class _StockResult(TypedDict):
    in_stock: bool


_stock_kind = ToolKind('durable_compat', 'stock', args=_StockArgs, content=_StockResult)


class _StockCallPart(ToolCallPart[_StockArgs], kind=_stock_kind):
    pass


class _StockReturnPart(ToolReturnPart[_StockResult], kind=_stock_kind):
    pass


class _StockNativeCallPart(NativeToolCallPart[_StockArgs], kind=_stock_kind):
    pass


class _StockNativeReturnPart(NativeToolReturnPart[_StockResult], kind=_stock_kind):
    pass


def _typed_part_events() -> list[AgentStreamEvent]:
    """Each event field that carries a tool part, holding the typed part of a core kind and of a namespaced one."""
    calls: list[ToolCallPart] = [
        ToolSearchCallPart(args={'queries': ['weather']}, tool_call_id='search'),
        LoadCapabilityCallPart(args={'id': 'refunds'}, tool_call_id='load'),
        _StockCallPart('check_stock', {'sku': 'A-1'}, tool_call_id='stock', tool_kind=_stock_kind.id),
    ]
    returns: list[ToolReturnPart] = [
        ToolSearchReturnPart(content={'discovered_tools': []}, tool_call_id='search'),
        LoadCapabilityReturnPart(content={'instructions': 'loaded'}, tool_call_id='load'),
        _StockReturnPart('check_stock', {'in_stock': True}, tool_call_id='stock', tool_kind=_stock_kind.id),
    ]
    native: list[ModelResponsePart] = [
        _StockNativeCallPart('check_stock', {'sku': 'A-1'}, tool_call_id='native', tool_kind=_stock_kind.id),
        _StockNativeReturnPart('check_stock', {'in_stock': True}, tool_call_id='native', tool_kind=_stock_kind.id),
    ]
    return [
        *(PartStartEvent(index=0, part=part) for part in [*calls, *native]),
        *(PartEndEvent(index=0, part=part) for part in [*calls, *native]),
        *(FunctionToolCallEvent(part=part) for part in calls),
        *(OutputToolCallEvent(part=part) for part in calls),
        *(FunctionToolResultEvent(part=part) for part in returns),
        *(OutputToolResultEvent(part=part) for part in returns),
        EnqueuedMessagesEvent(enqueue_id='enqueued', messages=(), parts=tuple(returns)),
    ]


def _carried_classes(event: AgentStreamEvent) -> list[type]:
    if isinstance(event, EnqueuedMessagesEvent):
        return [type(part) for part in event.parts]
    assert isinstance(event, PartStartEvent | PartEndEvent | ToolCallEvent | ToolResultEvent)
    return [type(event.part)]


def test_loaded_events_keep_typed_tool_parts_through_the_json_codec() -> None:
    """A handler behind a durable boundary reads the same typed parts as one in the run.

    Not a VCR test: the round trip happens between engine and worker, never on a provider request.
    """
    for event in _typed_part_events():
        loaded = JSON_CODEC.load(AgentStreamEvent, JSON_CODEC.dump(AgentStreamEvent, event))
        assert _carried_classes(loaded) == _carried_classes(event)
        assert loaded == event


@pytest.mark.skipif(find_spec('temporalio') is None, reason='temporalio not installed')
async def test_loaded_events_keep_typed_tool_parts_through_the_temporal_payload_converter() -> None:
    """An activity or a stream subscriber decodes an event as `AgentStreamEvent`.

    Not a VCR test: the conversion happens between workflow and worker, never on a provider request.
    """
    from temporalio.converter import DataConverter

    from pydantic_ai.durable_exec.temporal import PydanticAIPayloadConverter

    converter = DataConverter(payload_converter_class=PydanticAIPayloadConverter)
    events = _typed_part_events()
    [loaded] = await converter.decode(await converter.encode([events]), [list[AgentStreamEvent]])
    assert [_carried_classes(event) for event in loaded] == [_carried_classes(event) for event in events]
    assert loaded == events


def test_loaded_events_leave_a_part_that_cannot_be_promoted_as_it_was() -> None:
    """A loaded part is replaced only when nothing but its class changes, so every event dumps as it did.

    Not a VCR test: no provider produces these parts, they are built by hand.
    """
    failed = ToolReturnPart('check_stock', 'boom', tool_call_id='c', tool_kind=_stock_kind.id, outcome='failed')
    base_parts_by_event: list[AgentStreamEvent] = [
        FunctionToolCallEvent(part=ToolCallPart('tool', {'a': 1}, tool_call_id='c', tool_kind='gone.kind')),
        FunctionToolCallEvent(part=ToolCallPart('check_stock', {'a': 1}, tool_call_id='c', tool_kind=_stock_kind.id)),
        FunctionToolResultEvent(part=failed),
        FunctionToolCallEvent(part=ToolCallPart('search_tools', {'a': 1}, tool_call_id='c', tool_kind='tool-search')),
        FunctionToolResultEvent(part=ToolReturnPart('search_tools', 'nope', tool_call_id='c', tool_kind='tool-search')),
        FunctionToolCallEvent(
            part=ToolCallPart('search_tools', '{"queries": ["a"]', tool_call_id='c', tool_kind='gone.kind')
        ),
        FunctionToolResultEvent(
            part=ToolReturnPart('search_tools', '{"discovered_tools": []}', tool_call_id='c', tool_kind='tool-search')
        ),
        PartStartEvent(
            index=0, part=NativeToolCallPart('check_stock', {'a': 1}, tool_call_id='c', tool_kind=_stock_kind.id)
        ),
        PartEndEvent(
            index=0, part=NativeToolReturnPart('check_stock', 'nope', tool_call_id='c', tool_kind=_stock_kind.id)
        ),
    ]
    # A call's arguments are never rewritten, so a JSON string of them is promoted and stays a string.
    string_args_call = FunctionToolCallEvent(
        part=ToolCallPart('search_tools', '{"queries": ["a"]}', tool_call_id='c', tool_kind='tool-search')
    )
    dumped = JSON_CODEC.dump(AgentStreamEvent, string_args_call)
    loaded = JSON_CODEC.load(AgentStreamEvent, dumped)
    assert _carried_classes(loaded) == [ToolSearchCallPart]
    assert JSON_CODEC.dump(AgentStreamEvent, loaded) == dumped
    promotable = FunctionToolCallEvent(
        part=ToolCallPart('check_stock', {'sku': 'A-1'}, tool_call_id='c', tool_kind=_stock_kind.id)
    )
    for event in base_parts_by_event:
        dumped = JSON_CODEC.dump(AgentStreamEvent, event)
        loaded = JSON_CODEC.load(AgentStreamEvent, dumped)
        assert JSON_CODEC.dump(AgentStreamEvent, loaded) == dumped
        assert _carried_classes(loaded) == _carried_classes(event)
        assert loaded == event
    loaded = JSON_CODEC.load(AgentStreamEvent, JSON_CODEC.dump(AgentStreamEvent, promotable))
    assert _carried_classes(loaded) == [_StockCallPart]


class _Incomparable(list[int]):
    """A value that cannot be compared, as a NumPy array of more than one element cannot."""

    def __eq__(self, value: object) -> bool:
        raise RuntimeError('cannot be compared')  # pragma: no cover


class _Uncopyable(list[int]):
    def __deepcopy__(self, memo: object) -> _Uncopyable:
        raise TypeError('cannot be copied')


def _sort_in_place(items: list[str]) -> list[str]:
    items.sort()
    return items


class _Basket(TypedDict):
    items: Annotated[list[str], BeforeValidator(_sort_in_place)]


_basket_kind = ToolKind('durable_compat', 'basket', args=_Basket, content=_Basket)


class _BasketCallPart(ToolCallPart[_Basket], kind=_basket_kind):
    pass


class _BasketReturnPart(ToolReturnPart[_Basket], kind=_basket_kind):
    pass


def _raise_key_error(value: object) -> object:
    raise KeyError('missing')


class _Broken(TypedDict):
    sku: Annotated[str, BeforeValidator(_raise_key_error)]


_broken_kind = ToolKind('durable_compat', 'broken', args=_Broken, content=_Broken)


class _BrokenCallPart(ToolCallPart[_Broken], kind=_broken_kind):  # pyright: ignore[reportUnusedClass]
    pass


class _BrokenReturnPart(ToolReturnPart[_Broken], kind=_broken_kind):  # pyright: ignore[reportUnusedClass]
    pass


_event_adapter = TypeAdapter[AgentStreamEvent](AgentStreamEvent)


def test_events_loaded_from_a_mapping_keep_the_part_instances_in_it() -> None:
    """Only a part loaded from data is promoted, so an instance is neither replaced nor compared.

    Not a VCR test: no provider is involved in validating an event from Python objects.
    """
    call = ToolCallPart('check_stock', {'sku': 'A-1'}, tool_call_id='c', tool_kind=_stock_kind.id)
    returned = ToolReturnPart('check_stock', _Incomparable([1, 2]), tool_call_id='c')
    cases: list[tuple[dict[str, object], AgentStreamEvent]] = [
        ({'event_kind': 'part_start', 'index': 0, 'part': call}, PartStartEvent(index=0, part=call)),
        ({'event_kind': 'part_end', 'index': 0, 'part': call}, PartEndEvent(index=0, part=call)),
        ({'event_kind': 'function_tool_call', 'part': call}, FunctionToolCallEvent(part=call)),
        ({'event_kind': 'function_tool_result', 'part': returned}, FunctionToolResultEvent(part=returned)),
    ]
    for data, built in cases:
        loaded = _event_adapter.validate_python(data)
        assert isinstance(loaded, PartStartEvent | PartEndEvent | ToolCallEvent | ToolResultEvent)
        assert loaded.part is data['part']
        assert JSON_CODEC.dump(AgentStreamEvent, loaded) == JSON_CODEC.dump(AgentStreamEvent, built)

    enqueued = _event_adapter.validate_python(
        {'event_kind': 'enqueued_messages', 'enqueue_id': 'q', 'messages': [], 'parts': [returned]}
    )
    assert isinstance(enqueued, EnqueuedMessagesEvent)
    assert enqueued.parts[0] is returned
    assert JSON_CODEC.dump(AgentStreamEvent, enqueued) == JSON_CODEC.dump(
        AgentStreamEvent, EnqueuedMessagesEvent(enqueue_id='q', messages=(), parts=(returned,))
    )


def test_loaded_events_do_not_compare_the_values_a_part_holds() -> None:
    """Not a VCR test: only a value built in Python can refuse comparison."""
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    metadata = _Incomparable([1])
    plain: dict[str, object] = {'in_stock': True}
    # Promotion reads `content`, so the value has to load from there too, not only from `metadata`.
    holding: dict[str, object] = {'in_stock': True, 'handle': _Incomparable([1])}
    for tool_kind, content, expected in (
        (None, plain, ToolReturnPart),
        (_stock_kind.id, plain, _StockReturnPart),
        (_stock_kind.id, holding, _StockReturnPart),
    ):
        part: dict[str, object] = {
            'part_kind': 'tool-return',
            'tool_name': 'check_stock',
            'content': content,
            'tool_call_id': 'c',
            'tool_kind': tool_kind,
            'metadata': metadata,
            'timestamp': timestamp,
        }
        loaded = _event_adapter.validate_python({'event_kind': 'function_tool_result', 'part': part})
        assert _carried_classes(loaded) == [expected]
        built = FunctionToolResultEvent(
            part=ToolReturnPart(
                'check_stock',
                content,
                tool_call_id='c',
                tool_kind=tool_kind,
                metadata=metadata,
                timestamp=timestamp,
            )
        )
        assert JSON_CODEC.dump(AgentStreamEvent, loaded) == JSON_CODEC.dump(AgentStreamEvent, built)


def test_loading_an_event_does_not_let_a_validator_rewrite_the_part() -> None:
    """Not a VCR test: the validator runs while an event is loaded, never on a provider request."""
    data = {'items': ['b', 'a']}
    cases: list[tuple[AgentStreamEvent, type]] = [
        (
            FunctionToolCallEvent(part=ToolCallPart('t', data, tool_call_id='c', tool_kind=_basket_kind.id)),
            _BasketCallPart,
        ),
        (
            FunctionToolResultEvent(part=ToolReturnPart('t', data, tool_call_id='c', tool_kind=_basket_kind.id)),
            _BasketReturnPart,
        ),
    ]
    for event, expected in cases:
        dumped = JSON_CODEC.dump(AgentStreamEvent, event)
        loaded = JSON_CODEC.load(AgentStreamEvent, dumped)
        assert _carried_classes(loaded) == [expected]
        assert JSON_CODEC.dump(AgentStreamEvent, loaded) == dumped


def test_loading_an_event_does_not_fail_when_a_validator_raises() -> None:
    """Not a VCR test: the validator runs while an event is loaded, never on a provider request."""
    cases: list[tuple[AgentStreamEvent, type]] = [
        (
            FunctionToolCallEvent(part=ToolCallPart('t', {'sku': 'a'}, tool_call_id='c', tool_kind=_broken_kind.id)),
            ToolCallPart,
        ),
        (
            FunctionToolResultEvent(
                part=ToolReturnPart('t', {'sku': 'a'}, tool_call_id='c', tool_kind=_broken_kind.id)
            ),
            ToolReturnPart,
        ),
    ]
    for event, expected in cases:
        dumped = JSON_CODEC.dump(AgentStreamEvent, event)
        loaded = JSON_CODEC.load(AgentStreamEvent, dumped)
        assert _carried_classes(loaded) == [expected]
        assert JSON_CODEC.dump(AgentStreamEvent, loaded) == dumped


def test_a_loaded_part_whose_data_cannot_be_copied_stays_a_base_part() -> None:
    """Not a VCR test: only a value built in Python can refuse to be copied."""
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    content = {'in_stock': True, 'handle': _Uncopyable([1])}
    part: dict[str, object] = {
        'part_kind': 'tool-return',
        'tool_name': 'check_stock',
        'content': content,
        'tool_call_id': 'c',
        'tool_kind': _stock_kind.id,
        'timestamp': timestamp,
    }
    loaded = _event_adapter.validate_python({'event_kind': 'function_tool_result', 'part': part})
    assert _carried_classes(loaded) == [ToolReturnPart]
    built = FunctionToolResultEvent(
        part=ToolReturnPart('check_stock', content, tool_call_id='c', tool_kind=_stock_kind.id, timestamp=timestamp)
    )
    assert JSON_CODEC.dump(AgentStreamEvent, loaded) == JSON_CODEC.dump(AgentStreamEvent, built)


def test_every_stream_event_and_message_part_round_trips_through_the_json_codec() -> None:
    """Every member of the event and part unions must survive the codec a durable boundary uses.

    Events cross a durable unit one at a time as `AgentStreamEvent` (the event-stream-handler
    operation), and parts cross inside `ModelMessage` lists (model request parameters, the model
    request context projection, the returned `ModelResponse`). A new union member with a field the
    codec can't serialize or rebuild breaks every durable run that produces it. The coverage asserts
    fail until a new member has an instance below, so it is round-tripped too. Not a VCR test: the
    round trip happens between engine and worker, never on a provider request. Each capability part's source,
    authority and frame through every engine's serializer is checked in `test_capability_part_serializers.py`.
    """
    request_parts: list[ModelRequestPart] = [
        SystemPromptPart('system'),
        UserPromptPart('user'),
        SpeechPart(speaker='user'),
        ToolSearchReturnPart(content={'discovered_tools': []}),
        LoadCapabilityReturnPart(content={'instructions': 'loaded'}),
        ToolReturnPart('tool', 'result', tool_call_id='call'),
        RetryFeedbackPart('retry', retry=RetryInfo('model_retry')),
        ToolAvailabilityDeltaPart(),
        CapabilityLoadDeltaPart(loaded=['refunds'], tool_call_id='call'),
        ModelSettingsDeltaPart(settings={'thinking': 'high'}),
        InstructionDeltaPart(id=None, content='delta'),
        InstructionBaselinePart(instructions=[InstructionPart('baseline')]),
        CompactionPart(content='summary'),
        GoldenReportPart(content='report', source=OperatorSource(), label='l'),
    ]
    response_parts: list[ModelResponsePart] = [
        TextPart('text'),
        ToolSearchCallPart(),
        LoadCapabilityCallPart(),
        ToolCallPart('tool', {'arg': 1}, tool_call_id='call'),
        NativeToolSearchCallPart(),
        NativeToolCallPart('web_search', {'query': 'q'}, tool_call_id='native'),
        NativeToolSearchReturnPart(content={'discovered_tools': []}),
        NativeToolReturnPart('web_search', {'results': []}, tool_call_id='native'),
        ThinkingPart('thinking'),
        CompactionPart(),
        FilePart(content=BinaryContent(data=b'file', media_type='application/pdf')),
        SpeechPart(speaker='assistant'),
    ]
    deltas: list[ModelResponsePartDelta] = [
        TextPartDelta('text'),
        ThinkingPartDelta(content_delta='thinking'),
        ToolCallPartDelta(args_delta='{}'),
        SpeechPartDelta(),
    ]
    events: list[AgentStreamEvent] = [
        *(PartStartEvent(index=0, part=part) for part in response_parts),
        *(PartDeltaEvent(index=0, delta=delta) for delta in deltas),
        PartEndEvent(index=0, part=TextPart('text')),
        FinalResultEvent(tool_name=None, tool_call_id=None),
        EnqueuedMessagesEvent(enqueue_id='enqueued', messages=(ModelRequest(parts=[UserPromptPart('steer')]),)),
        FunctionToolCallEvent(part=ToolCallPart('tool', tool_call_id='call')),
        FunctionToolResultEvent(part=ToolReturnPart('tool', 'result', tool_call_id='call')),
        ToolAvailabilityDeltaEvent(part=ToolAvailabilityDeltaPart()),
        CapabilityLoadDeltaEvent(part=CapabilityLoadDeltaPart(loaded=['refunds'])),
        ModelSettingsDeltaEvent(part=ModelSettingsDeltaPart(settings={'thinking': 'high'})),
        CompactionStartEvent(
            reason='manual', focus='decisions', model_name='m', provider_name='p', messages_before=4, cancelled=True
        ),
        CompactionEndEvent(
            record=CompactionRecord(
                part=CompactionPart(content='summary'),
                handler='summarize',
                reason='threshold',
                model_name='m',
                provider_name='p',
                messages_before=4,
                messages_after=2,
                kept_from=1,
                part_message_index=0,
                part_index=0,
            ),
            usage=RequestUsage(input_tokens=100, output_tokens=10),
        ),
        OutputToolCallEvent(part=ToolCallPart('final_result', tool_call_id='output')),
        OutputToolResultEvent(part=ToolReturnPart('final_result', 'done', tool_call_id='output')),
        DeferredToolRequestsEvent(requests=DeferredToolRequests(calls=[ToolCallPart('tool', tool_call_id='call')])),
        DeferredToolResultsEvent(results=DeferredToolResults(calls={'call': 'result'})),
        DeferredToolCallsWaitStartEvent(
            requests=DeferredToolRequests(calls=[ToolCallPart('tool', tool_call_id='call')]),
            name='deferred_tool_calls',
        ),
        DeferredToolCallsWaitEndEvent(name='deferred_tool_calls', tool_call_ids=['call'], error='timed out'),
        ModelResponseRejectedEvent(
            response=ModelResponse(parts=[TextPart('rejected')]),
            reason=RetryFeedbackPart(content='try again', retry=RetryInfo(cause='model_retry')),
            run_step=1,
            attempt=1,
        ),
        ModelResponseRejectedEvent(
            response=ModelResponse(parts=[TextPart('replaced')]),
            reason=ModelRequestAttempt(
                model_name='model',
                outcome='rejected',
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                duration=timedelta(seconds=1),
            ),
            run_step=1,
            attempt=2,
        ),
        RealtimeTurnCompleteEvent(),
        RealtimeInputSpeechStartEvent(),
        RealtimeInputSpeechEndEvent(),
        RealtimeOutputSpeechStartEvent(),
        RealtimeOutputSpeechEndEvent(),
        RealtimeResponseInterruptedEvent(),
        RealtimeInputTranscriptionErrorEvent(message='transcription failed'),
        RealtimeSessionReconnectEvent(),
        RealtimeSessionErrorEvent(message='session failed'),
        GoldenProgressEvent(percent=50),
        GoldenCheckpointEvent(label='start', capability_id='golden'),
    ]

    # `RetryPromptPart` stays in the union for type checking and the published JSON schema: the
    # discriminator translates a legacy payload into one of its replacements, so it never
    # round-trips as itself. Parts and deltas match by exact type, since several members subclass
    # another member, except `CapabilityPart`, which is covered by a registered subclass; events match
    # by `isinstance`, as `CustomEvent` and `CapabilityEvent` are covered by registered subclasses.
    assert {
        member.__name__
        for member in union_members(ModelRequestPart)
        if not any(
            isinstance(part, member) if member is CapabilityPart else type(part) is member for part in request_parts
        )
    } == {'RetryPromptPart'}
    assert [
        member.__name__
        for member in union_members(ModelResponsePart)
        if not any(type(part) is member for part in response_parts)
    ] == []
    assert [
        member.__name__
        for member in union_members(ModelResponsePartDelta)
        if not any(type(delta) is member for delta in deltas)
    ] == []
    assert [
        member.__name__
        for member in union_members(AgentStreamEvent)
        if not any(isinstance(event, member) for event in events)
    ] == []

    assert [
        event
        for event in events
        if JSON_CODEC.load(AgentStreamEvent, JSON_CODEC.dump(AgentStreamEvent, event)) != event
    ] == []
    messages: list[ModelMessage] = [ModelRequest(parts=request_parts), ModelResponse(parts=response_parts)]
    assert JSON_CODEC.load(list[ModelMessage], JSON_CODEC.dump(list[ModelMessage], messages)) == messages


def test_pre_wrapper_tool_result_upgrade_paths() -> None:
    raw_payload = {'answer': 42}
    assert unwrap_recorded_tool_call_result(raw_payload) is raw_payload
    with pytest.raises(ValidationError):
        JSON_CODEC.load(CallToolResult, raw_payload)


async def test_validation_error_crosses_call_tool_result_boundary() -> None:
    async def invalid_tool_body() -> None:
        TypeAdapter(int).validate_python('invalid-from-tool-body')

    payload = await wrap_tool_call_result(invalid_tool_body())
    assert isinstance(payload, _ValidationError)
    with pytest.raises(ValidationError, match='valid integer'):
        unwrap_tool_call_result(payload)

    async def typed(value: int) -> None:
        pass

    toolset = FunctionToolset(tools=[typed])
    tool = (await toolset.get_tools(RunContext(deps=None, model=TestModel(), usage=RunUsage())))['typed']
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    payload = await wrap_tool_call_result(validate_tool_args(tool, {'value': 'not-an-int'}, ctx))
    with pytest.raises(ValidationError, match='valid integer'):
        unwrap_tool_call_result(payload)

    def non_serializable_input(ctx: RunContext[None], value: int) -> None:
        TypeAdapter(int).validate_python(object())

    unsafe_toolset = FunctionToolset(tools=[Tool(typed, args_validator=non_serializable_input)])
    unsafe_tool = (await unsafe_toolset.get_tools(ctx))['typed']
    payload = await wrap_tool_call_result(run_args_validator(unsafe_tool, {'value': 1}, ctx))
    dumped = JSON_CODEC.dump(CallToolResult, payload)
    sanitized = dumped['errors'][0]['input']
    assert sanitized['type'] == 'builtins.object'
    assert sanitized['repr'].startswith('<object object at 0x')

    class BrokenRepr:
        def __repr__(self) -> str:
            raise RuntimeError('broken repr')

    def broken_repr_input(ctx: RunContext[None], value: int) -> None:
        TypeAdapter(int).validate_python(BrokenRepr())

    broken_toolset = FunctionToolset(tools=[Tool(typed, args_validator=broken_repr_input)])
    broken_tool = (await broken_toolset.get_tools(ctx))['typed']
    payload = await wrap_tool_call_result(run_args_validator(broken_tool, {'value': 1}, ctx))
    dumped = JSON_CODEC.dump(CallToolResult, payload)
    assert dumped['errors'][0]['input'] == {
        'type': f'{BrokenRepr.__module__}.{BrokenRepr.__qualname__}',
        'repr': '<repr failed>',
    }

    def invalid_args_validator(ctx: RunContext[None], value: int) -> None:
        TypeAdapter(int).validate_python('invalid-from-args-validator')

    validated_toolset = FunctionToolset(tools=[Tool(typed, args_validator=invalid_args_validator)])
    validated_tool = (await validated_toolset.get_tools(ctx))['typed']
    payload = await wrap_tool_call_result(run_args_validator(validated_tool, {'value': 1}, ctx))
    with pytest.raises(ValidationError, match='valid integer'):
        unwrap_tool_call_result(payload)

    async def invalid_async_args_validator(ctx: RunContext[None], value: int) -> None:
        TypeAdapter(int).validate_python('invalid-from-async-args-validator')

    async_validated_toolset = FunctionToolset(tools=[Tool(typed, args_validator=invalid_async_args_validator)])
    async_validated_tool = (await async_validated_toolset.get_tools(ctx))['typed']
    payload = await wrap_tool_call_result(run_args_validator(async_validated_tool, {'value': 1}, ctx))
    with pytest.raises(ValidationError, match='valid integer'):
        unwrap_tool_call_result(payload)


@pytest.mark.parametrize('is_async', [False, True])
async def test_args_validator_signature_matched_args_across_boundary(is_async: bool) -> None:
    """A validator that mirrors a `*args` tool runs inside the durable unit on JSON-decoded arguments.

    Not a VCR test: it checks argument binding across the JSON codec, which no provider request exercises.
    """
    received: list[tuple[Any, ...]] = []

    def typed(ctx: RunContext[None], first: int, /, *rest: int) -> int:
        return first + sum(rest)

    def validate(ctx: RunContext[None], first: int, /, *rest: int) -> None:
        received.append((first, rest))

    async def validate_async(ctx: RunContext[None], first: int, /, *rest: int) -> None:
        received.append((first, rest))

    toolset = FunctionToolset(tools=[Tool(typed, args_validator=validate_async if is_async else validate)])
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['typed']

    args = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], {'first': 1, 'rest': [2, 3]}))
    await run_args_validator(tool, args, ctx)
    assert await toolset.call_tool('typed', args, ctx, tool) == 6
    assert args == {'first': 1, 'rest': [2, 3]}
    assert received == [(1, (2, 3))]


@pytest.mark.parametrize('exc_type', [RunCancelled, RunTimedOut])
async def test_run_cancelled_crosses_call_tool_result_boundary(exc_type: type[RunCancelled]) -> None:
    """A sub-agent's `RunCancelled` raised in a durable unit is raised again, with its type, on the other side.

    `_ToolCallProcessor._call_tool` then turns it into a failed tool return, as it does in-process.
    The payload goes through `JSON_CODEC` as it would across a Temporal activity boundary. Not a VCR
    test: the exception type never reaches a model request, only hooks on the calling side.
    """

    async def cancelled_sub_agent() -> None:
        raise exc_type('the sub-agent stopped')

    payload = JSON_CODEC.load(
        CallToolResult, JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(cancelled_sub_agent()))
    )
    with pytest.raises(exc_type, match='the sub-agent stopped') as exc_info:
        unwrap_recorded_tool_call_result(payload)
    assert type(exc_info.value) is exc_type


class _StartOrderJournalDurability(JournalDurability):
    engine_spec = DurabilityEngineSpec(
        engine_name='Start-order journal stub',
        durable_unit_noun='unit',
        durable_container_noun='journal',
        codec=JSON_CODEC,
        steps_identified_by_start_order=True,
    )


@pytest.mark.parametrize('start_order', [False, True])
async def test_in_flight_under_user_chosen_sequential_mode_follows_the_engine(start_order: bool) -> None:
    """Choosing sequential tool execution yourself doesn't refuse `ctx.in_flight`; only the engine's start order does.

    Not a VCR test: the outcome comes from a stub engine's spec flag, decided in a run hook before any model request,
    so no provider exchange takes part.
    """
    outcomes: list[str] = []

    class StartsWork(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            try:
                outcomes.append(f'live work: {len(ctx.in_flight.live())}')
            except UserError as error:
                outcomes.append(str(error))

    durability = _StartOrderJournalDurability() if start_order else JournalDurability()
    agent = Agent(
        TestModel(), name='in_flight_sequential', deps_type=type(None), capabilities=[StartsWork(), durability]
    )

    with agent.parallel_tool_call_execution_mode('sequential'):
        await agent.run('go')

    assert outcomes == [
        '`ctx.in_flight` is not supported in Start-order journal stub runs yet: Start-order journal stub identifies '
        'each recorded unit by the order it starts in, so on recovery work running alongside the run could start its '
        'units in a different order and read the recorded result of another unit '
        '(see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.'
        if start_order
        else 'live work: 0'
    ]


async def test_in_flight_follows_an_engine_passed_per_run() -> None:
    """An engine passed to `run(capabilities=...)` refuses `ctx.in_flight` as one on the agent does.

    Not a VCR test: the outcome comes from a stub engine's spec flag, decided in a run hook before any model request,
    so no provider exchange takes part.
    """
    outcomes: list[str] = []

    class StartsWork(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            try:
                outcomes.append(f'live work: {len(ctx.in_flight.live())}')
            except UserError as error:
                outcomes.append(str(error))

    agent = Agent(TestModel(), name='in_flight_per_run', deps_type=type(None), capabilities=[StartsWork()])

    with agent.parallel_tool_call_execution_mode('sequential'):
        await agent.run('go', capabilities=[_StartOrderJournalDurability()])

    assert outcomes == [
        '`ctx.in_flight` is not supported in Start-order journal stub runs yet: Start-order journal stub identifies '
        'each recorded unit by the order it starts in, so on recovery work running alongside the run could start its '
        'units in a different order and read the recorded result of another unit '
        '(see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call itself instead.'
    ]


async def test_run_context_durability_is_the_engine_on_the_agent_or_the_run() -> None:
    """`ctx.durability` describes the run's engine, from the agent or passed per run, and is inactive without one.

    It's found through a `WrapperCapability` around the engine too, wherever the wrapper is attached.

    Not a VCR test: the outcome comes from which stub engine a run hook finds, before any model request, so no provider
    exchange takes part.
    """
    seen: list[tuple[bool, str | None]] = []

    class ReadsDurability(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            seen.append((ctx.durability.active, ctx.durability.name))

    agent = Agent(TestModel(), name='durability_lookup', deps_type=type(None), capabilities=[ReadsDurability()])
    await agent.run('go')
    await agent.run('go', capabilities=[JournalDurability()])
    on_agent = Agent(
        TestModel(),
        name='durability_on_agent',
        deps_type=type(None),
        capabilities=[ReadsDurability(), _StartOrderJournalDurability()],
    )
    await on_agent.run('go')
    await agent.run('go', capabilities=[WrapperCapability[None](wrapped=JournalDurability())])
    wrapped_on_agent = Agent(
        TestModel(),
        name='wrapped_durability_on_agent',
        deps_type=type(None),
        capabilities=[ReadsDurability(), WrapperCapability[None](wrapped=_StartOrderJournalDurability())],
    )
    await wrapped_on_agent.run('go')

    assert seen == [
        (False, None),
        (True, 'Journal compatibility stub'),
        (True, 'Start-order journal stub'),
        (True, 'Journal compatibility stub'),
        (True, 'Start-order journal stub'),
    ]


def test_run_durability_answers_from_the_engine_spec_and_is_neutral_outside_it() -> None:
    """`RunDurability` reads the engine spec only while its container runs this code, and is neutral otherwise.

    Not a VCR test: it reads properties of a stub engine, with no model request.
    """
    outside = RunDurability(None)
    assert (
        outside.active,
        outside.replays_code,
        outside.thread_wakeable_loop,
        outside.suspends_by_ending_run,
        outside.runs_function_tools_inline,
        outside.nondeterminism_error_types,
        outside.name,
        outside.container_noun,
        outside.waits_for_external_events,
        outside.keeps_tasks_across_waits,
    ) == (False, False, True, False, False, (), None, None, True, True)

    # The defaults: no waiter, so a wait is refused, and a run that isn't ended to park keeps its tasks.
    plain = RunDurability(JournalDurability())
    assert (plain.waits_for_external_events, plain.keeps_tasks_across_waits) == (False, True)

    class Suspended(Exception):
        pass

    class Diverged(Exception):
        pass

    class Waiter(durable_exec.ExternalEventWaiter):
        async def wait(
            self, name: str, *, ask: Callable[[str], Awaitable[JsonValue]], timeout: timedelta | None
        ) -> JsonValue:
            raise NotImplementedError

    class UnusualJournalDurability(JournalDurability):
        """Every spec field `RunDurability` reads set away from its default, so each property's mapping is pinned."""

        engine_spec = replace(
            JournalDurability.engine_spec,
            engine_name='Unusual journal stub',
            durable_container_noun='ledger',
            replays_orchestrator_code=False,
            thread_wakeable_loop=False,
            control_flow_error_types=(Suspended,),
            wrapped_toolset_kinds=frozenset({'mcp', 'dynamic'}),
            nondeterminism_error_types=(Diverged,),
            _suspends_by_ending_run=True,
        )

        def external_event_waiter(self) -> Waiter:
            return Waiter()

    class InactiveJournalDurability(JournalDurability):
        """No waiter and parks by ending the run, but this code runs outside its container."""

        engine_spec = replace(JournalDurability.engine_spec, _suspends_by_ending_run=True)

        @property
        def in_durable_context(self) -> bool:
            return False

    # Outside the container the engine's waiter and spec don't apply: the run waits in process.
    inactive = RunDurability(InactiveJournalDurability())
    assert (inactive.active, inactive.waits_for_external_events, inactive.keeps_tasks_across_waits) == (
        False,
        True,
        True,
    )

    durability = RunDurability(UnusualJournalDurability())
    assert (
        durability.active,
        durability.replays_code,
        durability.thread_wakeable_loop,
        durability.suspends_by_ending_run,
        durability.runs_function_tools_inline,
        durability.nondeterminism_error_types,
        durability.name,
        durability.container_noun,
        durability.waits_for_external_events,
        durability.keeps_tasks_across_waits,
    ) == (True, False, False, True, True, (Diverged,), 'Unusual journal stub', 'ledger', True, False)

    assert not outside.is_suspension_error(Suspended())
    assert not inactive.is_suspension_error(Suspended())
    assert not plain.is_suspension_error(Suspended())
    assert durability.is_suspension_error(Suspended())
    assert not durability.is_suspension_error(RuntimeError('ordinary'))


async def test_run_durability_patched_asks_the_engine_only_in_its_container() -> None:
    """`RunDurability._patched` is `True` where nothing replays the code, and the engine's answer in its container.

    An engine with no way to tell a run recorded before a patch apart keeps the base answer, `True`. Not a VCR
    test: it asks a stub engine, with no model request.
    """

    class RecordedBeforeThePatch(JournalDurability):
        """Answers as an engine replaying a run recorded before every patch would."""

        async def _patched(self, patch_id: str) -> bool:
            self.recorded_names.append(patch_id)
            return False

    assert await RunDurability(None)._patched('tests:patch')  # pyright: ignore[reportPrivateUsage]
    assert await RunDurability(JournalDurability())._patched('tests:patch')  # pyright: ignore[reportPrivateUsage]

    replaying = RecordedBeforeThePatch()
    assert not await RunDurability(replaying)._patched('tests:patch')  # pyright: ignore[reportPrivateUsage]
    with durable_unit_scope():
        assert await RunDurability(replaying)._patched('tests:in-unit')  # pyright: ignore[reportPrivateUsage]
    assert replaying.recorded_names == ['tests:patch']


_NON_USER_CONTENT_ITEMS = [
    pytest.param({'kind': 'image-url', 'url': 'https://example.com/a.png'}, id='image-url'),
    pytest.param(
        {'kind': 'image-url', 'url': 'https://example.com/a.png', 'force_download': True}, id='image-url-download'
    ),
    pytest.param(
        {'kind': 'image-url', 'url': 'https://example.com/a.png', 'force_download': False}, id='image-url-no-download'
    ),
    pytest.param({'kind': 'document-url', 'url': 'https://example.com/a.pdf'}, id='document-url'),
    pytest.param({'kind': 'uploaded-file', 'file_id': 'file-abc', 'provider_name': 'openai'}, id='uploaded-file'),
]


@pytest.mark.parametrize('item', _NON_USER_CONTENT_ITEMS)
async def test_durable_run_rejects_non_user_content_tool_return_content_like_plain_run(item: dict[str, Any]) -> None:
    """A durable run rejects a `ToolReturn.content` item that isn't `UserContent` the same way a plain run does.

    The recorded result keeps the item as the tool returned it, so the run checks the same `content`. Not a VCR
    test: `TestModel` and an in-process journal pin journal and validation behavior no provider request carries.
    """

    def tool() -> ToolReturn:
        return ToolReturn('ok', content=[cast(Any, item)])

    with pytest.raises(ValueError) as plain:
        await Agent(TestModel(), name='compat', toolsets=[FunctionToolset([tool], id='functions')]).run('go')

    durability = JournalDurability()
    with pytest.raises(ValueError) as durable:
        await Agent(
            TestModel(), name='compat', toolsets=[FunctionToolset([tool], id='functions')], capabilities=[durability]
        ).run('go')

    assert type(durable.value) is type(plain.value) is ValueError
    assert str(durable.value) == str(plain.value)
    assert str(plain.value).startswith('`UserPromptPart.content[0]` must be a `UserContent` item, got `dict`.')
    assert durability.recorded_names[-1] == 'compat__function_toolset__functions.call_tool:tool'


async def test_valid_tool_return_content_payload_is_unchanged() -> None:
    """A `ToolReturn` whose `content` is all `UserContent` records the payload it did before raw items were kept.

    Not a VCR test: the recorded `CallToolResult` is internal to the durable journal and never reaches a
    provider request, so no cassette could catch a change to it.
    """

    async def tool() -> ToolReturn:
        return ToolReturn(
            'ok',
            content=[
                'text',
                ImageUrl('https://example.com/a.png', force_download=True),
                DocumentUrl('https://example.com/a.pdf'),
                UploadedFile(file_id='file-abc', provider_name='openai'),
            ],
        )

    payload = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(tool()))

    assert payload == {
        'result': {
            'return_value': 'ok',
            'content': [
                'text',
                {
                    'url': 'https://example.com/a.png',
                    'force_download': True,
                    'vendor_metadata': None,
                    'kind': 'image-url',
                    'media_type': 'image/png',
                    'identifier': 'b86daf',
                },
                {
                    'url': 'https://example.com/a.pdf',
                    'force_download': False,
                    'vendor_metadata': None,
                    'kind': 'document-url',
                    'media_type': 'application/pdf',
                    'identifier': '390e3c',
                },
                {
                    'file_id': 'file-abc',
                    'provider_name': 'openai',
                    'vendor_metadata': None,
                    'kind': 'uploaded-file',
                    'media_type': 'application/octet-stream',
                    'identifier': 'a40aeb',
                },
            ],
            'metadata': None,
            'tools': None,
            'kind': 'tool-return',
        },
        'kind': 'tool_return',
        'content_file_digests': [
            '2291a684072cc7df0374fd268a33c1bbd709bb1baa9dfcc7c2ed0549ef081190',
            'cf02548c20cb09be0ba635500d901345ee3216a54282a4a945acd7d625272639',
            'd3de7927d7c91630bdc6c64d48402fe9425e5286a16af0c6af005984b50759ad',
        ],
    }
    assert unwrap_tool_call_result(JSON_CODEC.load(CallToolResult, payload)) == await tool()


def test_recorded_tool_return_content_loads_unchanged() -> None:
    """A `tool_return` result recorded before raw content items were kept still loads as it did.

    Not a VCR test: it loads a recorded journal payload, which no provider request carries.
    """
    recorded: dict[str, Any] = {
        'result': {
            'return_value': 'ok',
            'content': [{'kind': 'image-url', 'url': 'https://example.com/a.png', 'force_download': True}],
            'metadata': None,
            'tools': None,
            'kind': 'tool-return',
        },
        'kind': 'tool_return',
        'content_file_digests': [],
    }

    loaded = JSON_CODEC.load(CallToolResult, recorded)

    expected = ToolReturn('ok', content=[ImageUrl('https://example.com/a.png', force_download=True)])
    assert unwrap_tool_call_result(loaded) == expected
    assert unwrap_recorded_tool_call_result(loaded) == expected


class _RepairToolReturnContent(AbstractCapability[Any]):
    """Replaces each dict in a `ToolReturn`'s `content` with the `ImageUrl` it names."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def after_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: Any, result: Any
    ) -> Any:
        assert isinstance(result, ToolReturn)
        tool_return = cast(ToolReturn[Any], result)
        content = cast(list[ImageUrl | dict[str, str]], tool_return.content)
        self.seen.extend(type(item).__name__ for item in content)
        return replace(
            tool_return, content=[ImageUrl(item['url']) if isinstance(item, dict) else item for item in content]
        )


class _RecoverFromToolError(AbstractCapability[Any]):
    def __init__(self) -> None:
        self.errors: list[str] = []

    async def on_tool_execute_error(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: Any, error: Exception
    ) -> Any:
        # The tests using this assert the hook is never called.
        self.errors.append(type(error).__name__)  # pragma: no cover
        return 'recovered'  # pragma: no cover


def _mixed_content_tool() -> ToolReturn:
    return ToolReturn(
        'ok',
        content=[
            ImageUrl('https://example.com/kept.png'),
            cast(Any, {'kind': 'image-url', 'url': 'https://example.com/a.png'}),
        ],
    )


async def test_after_tool_execute_sees_tool_return_content_as_returned_in_durable_run() -> None:
    """A durable run hands the tool-execution hooks the `ToolReturn.content` the tool returned, as a plain run does.

    Not a VCR test: `TestModel` and an in-process journal pin hook behavior no provider request carries.
    """

    async def run(*capabilities: AbstractCapability[Any]) -> tuple[list[str], list[ModelMessage]]:
        repair = _RepairToolReturnContent()
        agent = Agent(
            TestModel(),
            name='compat',
            toolsets=[FunctionToolset([_mixed_content_tool], id='functions')],
            capabilities=[repair, *capabilities],
        )
        result = await agent.run('go')
        return repair.seen, result.all_messages()

    plain_seen, plain_messages = await run()
    durable_seen, durable_messages = await run(JournalDurability())

    assert plain_seen == durable_seen == ['ImageUrl', 'dict']
    user_parts = [
        [part.content for part in message.parts if isinstance(part, UserPromptPart)]
        for messages in (plain_messages, durable_messages)
        for message in messages
        if isinstance(message, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in message.parts)
    ]
    expected = [[ImageUrl('https://example.com/kept.png'), ImageUrl('https://example.com/a.png')]]
    assert user_parts == [expected, expected]


async def test_on_tool_execute_error_is_not_called_for_tool_return_content_in_durable_run() -> None:
    """`content` that isn't `UserContent` is rejected after the tool-execution hooks in both runs, so none sees it.

    Not a VCR test: `TestModel` and an in-process journal pin hook behavior no provider request carries.
    """

    async def run(*capabilities: AbstractCapability[Any]) -> tuple[list[str], str]:
        recover = _RecoverFromToolError()
        agent = Agent(
            TestModel(),
            name='compat',
            toolsets=[FunctionToolset([_mixed_content_tool], id='functions')],
            capabilities=[recover, *capabilities],
        )
        with pytest.raises(ValueError) as exc_info:
            await agent.run('go')
        return recover.errors, str(exc_info.value)

    plain_errors, plain_message = await run()
    durable_errors, durable_message = await run(JournalDurability())

    assert plain_errors == durable_errors == []
    assert durable_message == plain_message
    assert plain_message.startswith('`UserPromptPart.content[1]` must be a `UserContent` item, got `dict`.')


async def test_tool_return_with_non_user_content_payload_golden() -> None:
    """A `ToolReturn` whose `content` holds an item that isn't `UserContent` records it as returned.

    Not a VCR test: the recorded `CallToolResult` is internal to the durable journal and never reaches a
    provider request, so no cassette could catch a change to it.
    """
    payload = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(_async_value(_mixed_content_tool())))

    assert payload == {
        'result': {
            'return_value': 'ok',
            'content': [
                {
                    'url': 'https://example.com/kept.png',
                    'force_download': False,
                    'vendor_metadata': None,
                    'kind': 'image-url',
                    'media_type': 'image/png',
                    'identifier': '4845bf',
                },
                {'value': {'kind': 'image-url', 'url': 'https://example.com/a.png'}, 'kind': 'raw_content_item'},
            ],
            'metadata': None,
            'tools': None,
        },
        'kind': 'tool_return_with_raw_content',
        'content_file_digests': ['121350cdb00ce0673d307818fd6600c69b6a889c5329d44defba578cd3e6a849'],
    }
    # A payload recorded without side effects loads as carrying none.
    assert JSON_CODEC.load(CallToolResult, payload).side_effects is None
    for codec in (JSON_CODEC, IDENTITY_CODEC):
        recorded = codec.load(
            CallToolResult, codec.dump(CallToolResult, await wrap_tool_call_result(_async_value(_mixed_content_tool())))
        )
        assert unwrap_tool_call_result(recorded) == _mixed_content_tool()
        assert unwrap_recorded_tool_call_result(recorded) == _mixed_content_tool()

    # A worker predating this variant fails to decode it rather than reading it as something else.
    earlier_call_tool_result = Annotated[
        _ApprovalRequired
        | _CallDeferred
        | _ModelRetry
        | _ValidationError
        | _ToolReturn
        | _ToolContentResult
        | _ToolFailed
        | _RunCancelled,
        Discriminator('kind'),
    ]
    with pytest.raises(ValidationError):
        JSON_CODEC.load(earlier_call_tool_result, payload)


async def test_tool_return_with_raw_content_rebuilds_only_files_its_return_value_held() -> None:
    """A mapping in `return_value` shaped like a file in `content` or `metadata` loads as the mapping, as on `ToolReturn`.

    Not a VCR test: the recorded `CallToolResult` is internal to the durable journal and never reaches a
    provider request, so no cassette could catch a change to it.
    """
    file = UploadedFile(file_id='file-abc', provider_name='openai', media_type='image/png')
    file_shaped = JSON_CODEC.dump(UploadedFile, file)
    returned = ToolReturn(file_shaped, content=[file, cast(Any, {'x': 1})], metadata={'file': file})

    payload = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(_async_value(returned)))

    assert payload['kind'] == 'tool_return_with_raw_content'
    assert unwrap_recorded_tool_call_result(JSON_CODEC.load(CallToolResult, payload)) == ToolReturn(
        file_shaped, content=[file, cast(Any, {'x': 1})], metadata={'file': file_shaped}
    )


async def test_tool_return_private_tools_survive_serialization() -> None:
    """A `ToolReturn`'s private reveal names survive the durable serialize-and-rebuild, on both record shapes.

    An empty list serializes exactly as before the field existed, so older workers' payloads are unchanged.
    Not a VCR test: the recorded `CallToolResult` is internal to the durable journal and never reaches a
    provider request, so no cassette could catch a change to it.
    """
    stamped = ToolReturn(return_value='ok', tools=['secret_tool', 'gadget'], _private_tools=['secret_tool'])
    payload = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(_async_value(stamped)))
    assert unwrap_recorded_tool_call_result(JSON_CODEC.load(CallToolResult, payload)) == stamped

    raw = ToolReturn(
        return_value='ok',
        tools=['secret_tool'],
        content=[TextContent(content='hi'), cast(Any, {'raw': 1})],
        _private_tools=['secret_tool'],
    )
    raw_payload = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(_async_value(raw)))
    assert raw_payload['kind'] == 'tool_return_with_raw_content'
    assert unwrap_recorded_tool_call_result(JSON_CODEC.load(CallToolResult, raw_payload)) == raw

    empty = ToolReturn(return_value='ok', tools=['secret_tool'])
    empty_payload = JSON_CODEC.dump(CallToolResult, await wrap_tool_call_result(_async_value(empty)))
    assert '_private_tools' not in empty_payload['result']


async def _async_value(value: Any) -> Any:
    return value


def test_the_json_codec_leaves_out_what_a_compaction_replaced() -> None:
    """A JSON-mode durable operation crosses its boundary through `JSON_CODEC`, which leaves out `replaced`.

    DBOS and Prefect durability pass objects (`IDENTITY_CODEC`); DBOS's pickling of a run result is covered by
    `test_a_pickled_result_leaves_out_what_a_compaction_replaced`.
    """
    record = CompactionRecord(
        part=CompactionPart(content='summary'),
        handler='summarize',
        reason='manual',
        model_name='m',
        provider_name='p',
        messages_before=1,
        messages_after=1,
        kept_from=1,
        part_message_index=0,
        part_index=0,
        replaced=[ModelRequest(parts=[UserPromptPart('the replaced history')])],
    )
    event = CompactionEndEvent(record=record)
    assert 'replaced' not in JSON_CODEC.dump(CompactionRecord, record)
    assert 'replaced' not in JSON_CODEC.dump(AgentStreamEvent, event)['record']
    loaded = JSON_CODEC.load(AgentStreamEvent, JSON_CODEC.dump(AgentStreamEvent, event))
    assert isinstance(loaded, CompactionEndEvent)
    assert loaded.record == record and loaded.record.replaced is None


def _legacy_pickle(obj: object, missing: dict[type, set[str]]) -> bytes:
    """Pickle `obj` as a version from before the `missing` fields of each class existed."""

    class Pickler(pickle.Pickler):
        def reducer_override(self, o: object) -> Any:
            if (names := missing.get(type(o))) is None:
                return NotImplemented
            return object.__new__, (type(o),), {k: v for k, v in o.__dict__.items() if k not in names}

    buffer = io.BytesIO()
    Pickler(buffer).dump(obj)
    return buffer.getvalue()


def test_agent_run_result_from_before_state_fields():
    result = Agent(TestModel()).run_sync('Hello')
    legacy: AgentRunResult[str] = pickle.loads(
        _legacy_pickle(result, {GraphAgentState: {'appended_messages', 'compactions', 'conversation_id'}})
    )

    assert legacy.compactions == []
    assert legacy.conversation.messages == result.all_messages()
    assert legacy.conversation_id == legacy.conversation.conversation_id
    assert TypeAdapter(AgentRunResult[str]).validate_json(TypeAdapter(AgentRunResult[str]).dump_json(legacy)).output
    assert pickle.loads(pickle.dumps(legacy)).conversation.messages == result.all_messages()


def test_deferred_tools_from_before_kinds_and_answered_by():
    external = ToolCallPart('external', tool_call_id='external')
    approval = ToolCallPart('approval', tool_call_id='approval')
    requests: DeferredToolRequests = pickle.loads(
        _legacy_pickle(DeferredToolRequests(calls=[external], approvals=[approval]), {DeferredToolRequests: {'_kinds'}})
    )
    results: DeferredToolResults = pickle.loads(
        _legacy_pickle(DeferredToolResults(approvals={'approval': True}), {DeferredToolResults: {'answered_by'}})
    )

    assert requests.kind('external') == 'external'
    assert requests.remaining(results) == DeferredToolRequests(calls=[external])
    results.update(DeferredToolResults(calls={'external': 1}, answered_by={'external': 'bot'}))
    assert results == DeferredToolResults(
        calls={'external': 1}, approvals={'approval': True}, answered_by={'external': 'bot'}
    )
    assert pickle.loads(pickle.dumps(requests)) == requests
    assert pickle.loads(pickle.dumps(results)) == results
