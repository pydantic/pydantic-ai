from typing import Any, TypeAlias

from pydantic_ai._capability_state import CapabilityState, CapabilityStateScope, CapabilityStateToolAccess
from pydantic_ai._history_processor import HistoryProcessor
from pydantic_ai._instructions import AgentInstructions, SourcedInstruction
from pydantic_ai._run_context import AgentDepsT
from pydantic_ai.native_tools._tool_search import (
    ToolSearchFunc as ToolSearchFunc,
    ToolSearchLocalStrategy as ToolSearchLocalStrategy,
    ToolSearchNativeStrategy as ToolSearchNativeStrategy,
    ToolSearchStrategy as ToolSearchStrategy,
)
from pydantic_ai.output import OutputContext

from ..toolsets._tool_search import keywords_search
from ._dynamic import CapabilityFunc, DynamicCapability
from ._on_event import on_event
from ._tool_search import ToolSearch
from .abstract import (
    AbstractCapability,
    AgentModel,
    AgentNode,
    CapabilityDescription,
    CapabilityOrdering,
    CapabilityPosition,
    CapabilityRef,
    DurableTraits,
    ModelSelection,
    ModelSelector,
    NodeResult,
    RawOutput,
    RawToolArgs,
    ValidatedToolArgs,
    WrapModelRequestHandler,
    WrapNodeRunHandler,
    WrapOutputProcessHandler,
    WrapOutputValidateHandler,
    WrapRunHandler,
    WrapToolExecuteHandler,
    WrapToolValidateHandler,
)
from .batch_model_requests import BatchModelRequests
from .caching import Caching
from .capability import Capability
from .citations import Citations
from .combined import CombinedCapability
from .compaction import CompactionModelRequest, CompactionRequest, CompactionResult
from .compaction_threshold import CompactionThreshold
from .content_filter import RaiseContentFilterError
from .deferred_tool_handler import HandleDeferredToolCalls
from .durable_operation import durable_operation
from .egress import Egress, EgressProxy
from .file_understanding import FileUnderstanding
from .hooks import Hooks, HookTimeoutError
from .image_generation import ImageGeneration
from .inbox import Inbox, InboxMessage, InboxSource
from .include_return_schemas import IncludeToolReturnSchemas
from .instrumentation import Instrumentation
from .local_workspace import LocalWorkspace
from .mcp import MCP, MCPAuthorizationTokenFunc, MCPSkillsOptions
from .model_fallback import ModelFallback
from .model_from_credentials import ModelFromCredentials
from .model_instructions import ModelInstructions, ModelInstructionsFunc
from .native_compaction import NativeCompaction
from .native_or_local import NativeOrLocalTool
from .native_tool import NativeTool
from .prefix_tools import PrefixTools
from .prepare_tools import PrepareOutputTools, PrepareTools
from .process_event_stream import ProcessEventStream
from .process_history import ProcessHistory
from .reinject_system_prompt import ReinjectSystemPrompt
from .request_input import RequestInput  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RequestInput
from .resolve_model_id import ModelIdResolver, ResolveModelId
from .retry_on_model_errors import TRANSIENT_MODEL_ERRORS, RetryOnModelErrors
from .select_model import SelectModel
from .set_tool_metadata import SetToolMetadata
from .thinking import Thinking
from .thread_executor import UseThreadExecutor
from .toolset import Toolset
from .web_fetch import WebFetch
from .web_search import WebSearch
from .windows_workspace import WindowsWorkspace
from .wrapper import WrapperCapability
from .x_search import XSearch

AgentCapability: TypeAlias = AbstractCapability[AgentDepsT] | CapabilityFunc[AgentDepsT]
"""A capability or a [`CapabilityFunc`][pydantic_ai.capabilities.CapabilityFunc] that takes a run context and returns one.

Use as the item type for `Agent(capabilities=[...])` and `agent.run(capabilities=[...])`.
Functions are wrapped in a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability] automatically.
"""


CAPABILITY_TYPES: dict[str, type[AbstractCapability[Any]]] = {
    name: cls
    for cls in (
        NativeTool,
        BatchModelRequests,
        Caching,
        Citations,
        CompactionThreshold,
        RaiseContentFilterError,
        Egress,
        FileUnderstanding,
        ImageGeneration,
        IncludeToolReturnSchemas,
        Instrumentation,
        LocalWorkspace,
        MCP,
        ModelFallback,
        ModelFromCredentials,
        ModelInstructions,
        NativeCompaction,
        PrefixTools,
        PrepareTools,
        ProcessHistory,
        ReinjectSystemPrompt,
        RetryOnModelErrors,
        SetToolMetadata,
        Thinking,
        ToolSearch,
        Toolset,
        WebFetch,
        WebSearch,
        WindowsWorkspace,
        XSearch,
    )
    if (name := cls.get_serialization_name()) is not None
}
"""Registry of all capability types that have a serialization name, mapping name to class."""

# Note: OpenAICompaction and AnthropicCompaction have serialization names but can't be
# registered here due to circular imports. Use custom_capability_types in AgentSpec instead.

__all__ = [
    'AbstractCapability',
    'AgentCapability',
    'AgentInstructions',
    'AgentModel',
    'AgentNode',
    'CapabilityDescription',
    'CapabilityFunc',
    'CapabilityOrdering',
    'CapabilityPosition',
    'CapabilityRef',
    'CapabilityState',
    'CapabilityStateScope',
    'CapabilityStateToolAccess',
    'ModelSelection',
    'ModelSelector',
    'ModelIdResolver',
    'NodeResult',
    'RawToolArgs',
    'ValidatedToolArgs',
    'WrapModelRequestHandler',
    'WrapNodeRunHandler',
    'WrapRunHandler',
    'WrapToolExecuteHandler',
    'WrapToolValidateHandler',
    'RawOutput',
    'WrapOutputValidateHandler',
    'WrapOutputProcessHandler',
    'NativeTool',
    'on_event',
    'NativeOrLocalTool',
    'RaiseContentFilterError',
    'BatchModelRequests',
    'Caching',
    'Capability',
    'Citations',
    'CAPABILITY_TYPES',
    'TRANSIENT_MODEL_ERRORS',
    'FileUnderstanding',
    'ImageGeneration',
    'Inbox',
    'InboxMessage',
    'InboxSource',
    'Instrumentation',
    'IncludeToolReturnSchemas',
    'LocalWorkspace',
    'MCP',
    'MCPAuthorizationTokenFunc',
    'MCPSkillsOptions',
    'PrefixTools',
    'PrepareOutputTools',
    'PrepareTools',
    'ProcessEventStream',
    'ProcessHistory',
    'ReinjectSystemPrompt',
    'ResolveModelId',
    'RetryOnModelErrors',
    'ModelFallback',
    'ModelFromCredentials',
    'ModelInstructions',
    'ModelInstructionsFunc',
    'SelectModel',
    'SetToolMetadata',
    'SourcedInstruction',
    'Thinking',
    'ToolSearch',
    'ToolSearchFunc',
    'ToolSearchLocalStrategy',
    'ToolSearchNativeStrategy',
    'ToolSearchStrategy',
    'keywords_search',
    'Toolset',
    'UseThreadExecutor',
    'WebFetch',
    'WebSearch',
    'WindowsWorkspace',
    'WrapperCapability',
    'XSearch',
    'CombinedCapability',
    'CompactionModelRequest',
    'CompactionRequest',
    'CompactionResult',
    'CompactionThreshold',
    'DurableTraits',
    'NativeCompaction',
    'DynamicCapability',
    'durable_operation',
    'Egress',
    'EgressProxy',
    'RequestInput',
    'HandleDeferredToolCalls',
    'HistoryProcessor',
    'HookTimeoutError',
    'Hooks',
    'OutputContext',
]


def __getattr__(name: str) -> object:
    if name == 'ThreadExecutor':
        # The deprecated alias (and its warning) lives in the defining module, so
        # `pydantic_ai.capabilities.thread_executor.ThreadExecutor` lookups -- including
        # unpickling -- resolve too.
        from . import thread_executor

        return thread_executor.ThreadExecutor
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
