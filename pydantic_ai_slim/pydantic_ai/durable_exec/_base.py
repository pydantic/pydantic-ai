from __future__ import annotations

import asyncio
import copy
import uuid
from abc import abstractmethod
from collections import Counter, deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import (
    AbstractContextManager,
    AsyncExitStack,
    asynccontextmanager,
    contextmanager,
    nullcontext,
    suppress,
)
from contextvars import ContextVar, copy_context
from dataclasses import fields, replace
from functools import partial
from typing import Any, ClassVar, Literal, NamedTuple, Protocol, Self, TypeVar, cast, runtime_checkable
from weakref import ReferenceType, ref

import anyio
from opentelemetry.trace import get_current_span
from pydantic_core import PydanticSerializationError

from pydantic_ai import FunctionToolset, ToolsetTool, _run_user
from pydantic_ai._agent_graph import CallToolsNode, set_agent_graph_sleep
from pydantic_ai._enqueue import (
    note_unit_usage,
    recording_unit_side_effects,
    unit_bodies_run_here,
    unit_usage_objects,
    unit_usage_scope_active,
)
from pydantic_ai._instrumentation import ContentPolicy, open_request_policy, request_policy_scope
from pydantic_ai._request_settings import merge_request_settings, resolve_request_settings
from pydantic_ai._run_context import get_current_run_context, set_current_run_context, tool_function_scope
from pydantic_ai._utils import aclose_if_supported, get_union_args, is_str_dict
from pydantic_ai.agent import Agent, EventStreamHandler
from pydantic_ai.agent.abstract import AbstractAgent
from pydantic_ai.agent.wrapper import WrapperAgent
from pydantic_ai.capabilities import ModelFallback, ProcessEventStream, SetToolMetadata
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
    AgentNode,
    CapabilityOrdering,
    DurableTraits,
    ValidatedToolArgs,
    WrapModelRequestHandler,
    WrapRunHandler,
    WrapToolExecuteHandler,
    leaf_capabilities,
    select_workspace,
)
from pydantic_ai.capabilities.combined import CombinedCapability
from pydantic_ai.capabilities.wrapper import WrapperCapability
from pydantic_ai.exceptions import (
    UserError,
    _TokenCountingUnavailableError,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.external_events import (
    ExternalEventWaiter,
    _refuse_unsupported_external_events,  # pyright: ignore[reportPrivateUsage]
    external_event_scope,
)
from pydantic_ai.messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    AgentStreamEvent,
    FunctionToolCallEvent,
    ModelRequest,
    ModelResponse,
    ModelResponseOrigin,
    ModelResponseStreamEvent,
    ToolCallPart,
)
from pydantic_ai.models import (
    KnownModelName,
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    ModelResolutionContext,
    StreamedResponse,
    infer_model,
)
from pydantic_ai.models._continuation import mark_run_suspended
from pydantic_ai.models._request_timeout import open_durable_unit_stream
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.output import StructuredOutputMode
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tool_manager import run_tool_calls_sequentially
from pydantic_ai.tools import AgentDepsT, RunContext, Tool, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, WrapperToolset
from pydantic_ai.toolsets._capability_owned import CapabilityOwnedToolset
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.function import FunctionToolsetTool
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai.workspaces import Workspace
from pydantic_ai.workspaces.workspace import workspace_layers

from .. import _usage_attribution
from .._context_size import mark_context_window
from .._model_request_attempts import AttemptStart, AttemptTiming, mark_attempt_timing
from .._run_context import durable_unit_scope, in_durable_unit
from ..models.wrapper import serving_wrapper_scope
from ._capability_operation import (
    CapabilityBoundOperation,
    CapabilityCacheIdentity,
    CapabilityMethodDeclaration,
    CapabilityOperationParams,
    CapabilityOperationResult,
    HookHistoryWatch,
    ModelRequestContextProjection,
    _ResolvedModelRequestContext,  # pyright: ignore[reportPrivateUsage]
    bind_arguments,
    bind_declaration_body,
    call_declaration,
    capability_operation_result_type,
    collect_capability_operations,
    operation_capability,
    recover_capability,
)
from ._engine_support import dump_function_call_args
from ._operation import (
    CacheIdentity,
    CapabilityOperationId,
    DurableOperation,
    DynamicToolsetCallToolParams,
    EventStreamHandlerId,
    EventStreamHandlerParams,
    IdentityParameterTransport,
    ModelCancelSuspendedResponseId,
    ModelCancelSuspendedResponseParams,
    ModelCompactMessagesId,
    ModelCompactMessagesParams,
    ModelCountTokensId,
    ModelRequestId,
    ModelRequestParams,
    ResultCodec,
    ToolsetCallToolId,
    ToolsetCallToolParams,
    ToolsetGetInstructionsId,
    ToolsetGetToolsId,
    ToolsetGetToolsParams,
    ToolsetKind,
    ToolsetValidateToolArgumentsId,
    event_stream_handler_params,
    handled_events,
)
from ._operation_backend import (
    BoundDurableOperation,
    DurableOperationBackend,
    RegisteredOperationBackend,
)
from ._patches import replay_patched, stored_replay_patched
from ._runtime_toolsets import (
    all_tools_opt_out,
    cancellation_token_unsupported_error,
    realtime_in_container_error,
    reject_unsupported_runtime_toolsets,
    runtime_toolset_kind,
)
from ._spec import DurabilityEngineSpec
from ._toolset import (
    CallToolResult,
    DurableDynamicToolset,
    DurableFunctionToolset,
    DurableMCPToolset,
    DynamicToolsResult,
    Instructions,
    ToolConfig,
    apply_unit_side_effects,
    call_dynamic_tool,
    discovered_fingerprint_of,
    get_dynamic_tools,
    guard_run_context,
    opts_out_of_durable_unit,
    record_tool_call_result,
    resolve_tool_durable_config,
    run_args_validator,
    tool_call_side_effects,
    tool_call_usage_delta,
    toolset_for_unit,
    unwrap_recorded_tool_call_result,
    unwrap_tool_call_result,
    validate_dynamic_tool_args,
)
from ._utils import (
    CountTokensResult,
    DurableModel,
    ResolvedOutputModeResult,
    StreamedModelRequestResult,
    TimedStreamResult,
    agent_instrumentation_settings,
    consume_event_stream,
    managed_model_scope,
    mark_resolved_output_mode,
    mark_streamed_before_failing,
    unwrap_model,
)
from ._workspace import (
    WORKSPACE_OPERATION_ID,
    DurableWorkspace,
    WorkspaceCallCacheIdentity,
    WorkspaceCallParams,
    WorkspaceCallResult,
    WorkspaceEnsurer,
    execute_call,
)

_T = TypeVar('_T')


_executing_tool_call: ContextVar[str | None] = ContextVar('_executing_tool_call', default=None)
"""The run ID of the run whose tool call is executing here, so a call that run makes now is nested in it."""


def _unit_key(kind: str, run_id: str | None, *parts: object) -> str:
    """A `dispatch_concurrent_unit` key naming a unit of `kind` in a run, with `parts` naming it within the run.

    The run ID is length-prefixed, so it separates `kind` from `parts` and no two runs' keys collide. `kind` and the
    parts may contain `-`.
    """
    run = run_id or ''
    return '-'.join([kind, f'{len(run)}:{run}', *map(str, parts)])


class UnitRunner(Protocol):
    """Runs the body of a unit `BaseDurabilityCapability.dispatch_concurrent_unit` dispatched, returning its result."""

    async def __call__(self, body: Callable[[], Awaitable[_T]], /) -> _T: ...


def construction_toolsets(agent: AbstractAgent[AgentDepsT, Any]) -> Sequence[AbstractToolset[AgentDepsT]]:
    """The toolsets `agent` was built with, ignoring anything added after construction.

    `AbstractAgent.toolsets` is the wrong list to ask for here: it reflects an active
    `override(toolsets=...)` and includes toolsets a `@agent.toolset` decorator registered after
    construction. Those would land in the known-good set, and the runtime-toolset guard would wave
    through the very thing it exists to catch -- toolsets that arrive after binding and were
    therefore never wrapped for the durable engine.

    Only `Agent` can tell the two lists apart, and only durable execution needs them told apart, so
    the question is asked here rather than widened into a hook that every `AbstractAgent`
    implementation would have to answer. An agent that supports no post-construction additions has
    nothing to subtract, which is what its `toolsets` already reports.
    """
    if isinstance(agent, WrapperAgent):
        return construction_toolsets(agent.wrapped)
    if isinstance(agent, Agent):
        return agent._construction_toolsets  # pyright: ignore[reportPrivateUsage]
    return agent.toolsets


def _wrapper_toolset_leaves(agent: AbstractAgent[AgentDepsT, Any]) -> dict[str, AbstractToolset[AgentDepsT] | None]:
    """The leaves with an `id` that the agent's capabilities add in `get_wrapper_toolset`, by `id`.

    Calls the hook of each branch of the agent's capabilities once, around an empty placeholder toolset; a wrapper
    capability or capability group delegates to the capabilities inside it. `None` marks an `id` that two different
    leaves share. A leaf under an `id` one of the agent's own toolsets has is left out, as are the leaves of a branch
    in the `outermost` tier, which the companion that swaps them in may not wrap without reordering that tier. So is
    every leaf when the durability capability is inside another branch: the companion sits in another ordering tier,
    so it can't be composed inside a wrapper with it.
    """
    branches = agent.root_capability.capabilities
    if any(_holds_durability(branch) and not isinstance(branch, BaseDurabilityCapability) for branch in branches):
        return {}
    agent_ids = {leaf._explicit_id for toolset in agent.toolsets for leaf in _toolset_leaves(toolset)}  # pyright: ignore[reportPrivateUsage]
    found: dict[str, AbstractToolset[AgentDepsT] | None] = {}
    for branch in branches:
        for leaf in _added_leaves(branch):
            ts_id = leaf._explicit_id  # pyright: ignore[reportPrivateUsage]
            if ts_id is None or ts_id in agent_ids:
                continue
            if found.setdefault(ts_id, leaf) is not leaf:
                found[ts_id] = None
    return found


def _added_leaves(branch: AbstractCapability[AgentDepsT]) -> list[AbstractToolset[AgentDepsT]]:
    """The leaves a branch's `get_wrapper_toolset` adds around an empty placeholder toolset."""
    if isinstance(branch, BaseDurabilityCapability) or _in_outermost_tier(branch):
        return []
    placeholder = FunctionToolset[AgentDepsT]()
    wrapped = branch.get_wrapper_toolset(placeholder)
    if wrapped is None:
        return []
    return [leaf for leaf in _toolset_leaves(wrapped) if leaf is not placeholder]


def _same_wrapper_leaf(run_leaf: AbstractToolset[Any], registered: AbstractToolset[Any]) -> bool:
    """Whether a leaf a wrapper added for a run is equivalent to the one registered at construction.

    A `FunctionToolset` is when it was rebuilt with the same functions (or methods of the same object) and the same
    settings: every attribute of the toolset and every field of each of its tools compares equal, and so does what
    each tool's function schema sends the model and how it calls the function. Attributes are compared unless
    excluded, so one added later counts by default. Any other toolset is only when it is the registered one.
    """
    if run_leaf is registered:
        return True
    if (
        type(run_leaf) is not type(registered)
        or not isinstance(run_leaf, FunctionToolset)
        or not isinstance(registered, FunctionToolset)
    ):
        return False
    run_tools, registered_tools = run_leaf.tools, registered.tools
    return (
        _same_attributes(vars(run_leaf), vars(registered), exclude=_COMPARED_SEPARATELY)
        and run_tools.keys() == registered_tools.keys()
        and all(_same_tool(tool, registered_tools[name]) for name, tool in run_tools.items())
    )


_COMPARED_SEPARATELY = frozenset({'tools'})
"""`FunctionToolset` attributes `_same_wrapper_leaf` compares itself, tool by tool."""

_SCHEMA_COMPARED_SEPARATELY = frozenset({'function_schema'})
"""`Tool` fields `_same_tool` compares by `_COMPARED_FUNCTION_SCHEMA_FIELDS`, as the schema's validator is new each build."""

_COMPARED_FUNCTION_SCHEMA_FIELDS = (
    'name',
    'description',
    'json_schema',
    'definitions',
    'return_schema',
    'takes_ctx',
    'is_async',
    'single_arg_name',
    'single_field_name',
    'positional_fields',
    'var_positional_field',
)
"""The plain-data `FunctionSchema` fields that set what the model is sent and how the function is called."""


def _same_tool(tool: Tool[Any], registered: Tool[Any]) -> bool:
    return (
        type(tool) is type(registered)
        and _same_attributes(_field_values(tool), _field_values(registered), exclude=_SCHEMA_COMPARED_SEPARATELY)
        and all(
            getattr(tool.function_schema, name) == getattr(registered.function_schema, name)
            for name in _COMPARED_FUNCTION_SCHEMA_FIELDS
        )
    )


def _field_values(tool: Tool[Any]) -> dict[str, object]:
    return {field.name: getattr(tool, field.name) for field in fields(tool)}


def _same_attributes(values: dict[str, object], registered: dict[str, object], *, exclude: frozenset[str]) -> bool:
    """Whether the values compare equal: a function only to itself, a method to one of the same object and function."""
    names = values.keys() - exclude
    return names == registered.keys() - exclude and all(values[name] == registered[name] for name in names)


def _toolset_leaves(toolset: AbstractToolset[AgentDepsT]) -> list[AbstractToolset[AgentDepsT]]:
    leaves: list[AbstractToolset[AgentDepsT]] = []
    toolset.apply(leaves.append)
    return leaves


def _is_mcp_toolset(toolset: AbstractToolset[Any]) -> bool:
    return runtime_toolset_kind(toolset) == 'mcp'


def _unit_usage_leaf_kind(leaf: AbstractToolset[Any], key: str | None) -> str | None:
    """The wrapped-toolset kind a construction leaf needs the unit-usage patch for, if any."""
    if isinstance(leaf, DynamicToolset):
        return 'dynamic'
    if isinstance(leaf, FunctionToolset):
        return None if all_tools_opt_out(leaf, key) else 'function'
    return 'mcp' if _is_mcp_toolset(leaf) else None


def _in_outermost_tier(capability: AbstractCapability[AgentDepsT]) -> bool:
    return any(
        (ordering := leaf.get_ordering()) is not None and ordering.position == 'outermost'
        for leaf in leaf_capabilities(capability)
    )


def _holds_durability(capability: AbstractCapability[AgentDepsT]) -> bool:
    """Whether `capability` is or holds a durability capability, like `BaseDurabilityCapability._find_in` finds one."""
    for leaf in leaf_capabilities(capability):
        while isinstance(leaf, WrapperCapability):
            leaf = leaf.wrapped
        if isinstance(leaf, BaseDurabilityCapability):
            return True
    return False


@runtime_checkable
class _RestrictedRunContext(Protocol):
    def _expose_field(self, name: str) -> None: ...


MODEL_RESPONSE_STREAM_EVENT_TYPES = get_union_args(ModelResponseStreamEvent)

CHILD_WORKFLOW_USAGE_PATCH = 'pydantic_ai:child_workflow_usage'
"""Patch marker ID of the executions in which a run adds its tool calls' child workflow usage to its own."""

UNIT_USAGE_PATCH = 'pydantic_ai:unit_usage'
"""Patch marker ID of the executions in which a run adds the usage a durable unit recorded to its own.

A unit always records the usage its context added; this marker only gates applying it, so a run recorded
before it counts a unit's usage exactly as it did then. Later changes to how recorded usage is applied
join behind this same marker rather than adding another.
"""

REJECTED_EVENT_DISPATCH_PATCH = 'pydantic_ai:rejected_event_dispatch'
"""Patch ID marking durable histories in which a `ModelResponseRejectedEvent` is handed to the `event_stream_handler`.

The handler runs in a durable unit that a history recorded before the event existed doesn't have, so engines
with a patch primitive (Temporal, DBOS) dispatch the event only where it is set. The event is yielded either way.
"""

RUN_STREAM_DEFERRED_HANDLERS_PATCH = 'pydantic_ai:run_stream_deferred_handlers'
"""Patch ID marking durable histories in which `run_stream()` gives a deferred tool call it streamed to the handlers.

A history recorded before ended the run on the call there, so its next recorded unit is the caller's, not the
handler's, tool call's or next model request's. Engines with a patch primitive (Temporal, DBOS) take the new path
only where it is set.
"""

REFUSE_CALLS_TO_WITHDRAWN_TOOLS_PATCH = 'pydantic_ai:refuse_calls_to_withdrawn_tools'
"""Patch ID marking durable histories in which a call to a still-defined tool that history records as withdrawn is refused.

A history recorded before ran that call, like one to a tool a `before_model_request` hook left out of the request,
so its next recorded unit is the tool's. Engines with a patch primitive (Temporal, DBOS) refuse only where it is
set. Probed only when the refusal would apply to a tool that's still defined.
"""

COMPACTED_SIZE_PATCH = 'pydantic_ai:compacted_size'
"""Patch ID marking durable histories in which a compaction records the size of the history it left.

The record changes the token estimate of a history reloaded after it, so a run recorded before it replays without one.
"""

DEFERRED_WRAPPER_GATE_PATCH = 'pydantic_ai:deferred_wrapper_gate'
"""Patch ID marking durable histories in which a deferred capability's wrapper toolset is gated on its load.

A history recorded before offered the tools such a wrapper adds before the load, and applied a wrapper that only
relocates the agent's tools (code mode, a tool bridge), so its recorded tool calls and model requests follow from
those tools. A run recorded before replays with the wrapper applied as is. Asked once a run's capabilities are
resolved, and only when one of them is a deferred capability that can wrap the toolset.
"""

REFUSE_OUTPUT_WHILE_PENDING_PATCH = 'pydantic_ai:refuse_output_while_pending'
"""Patch ID marking durable histories in which an output tool call is refused while work runs or content is queued.

A history recorded before ended the run on that output, and its end-of-run drain sent the queued content in another
model request. The same units follow, but the request carries a refusal in place of the accepted output, so engines
with a patch primitive (Temporal, DBOS) refuse only where it is set. Probed only when the refusal would apply.
"""

_CONVERSATION_ID_NAMESPACE = uuid.UUID('b4a5470b-7dc5-4744-b6d4-27f7c81a3775')
"""Namespace for the UUID5 a durable run derives its default `conversation_id` from."""


def conversation_id_from_run_id(run_id: str) -> str:
    """Derive a run's default `conversation_id` from its `run_id`.

    Return this from
    [`get_default_conversation_id()`][pydantic_ai.capabilities.AbstractCapability.get_default_conversation_id]
    inside the durable context when the supplied `run_id` is replay-stable:
    a replayed or recovered run then gets the same `conversation_id` without drawing randomness. The
    derivation is deterministic, also for a caller-supplied `run_id`, and matches what the Temporal,
    DBOS and Prefect capabilities return.
    """
    return str(uuid.uuid5(_CONVERSATION_ID_NAMESPACE, run_id))


def selects_child_workflow(metadata: Mapping[str, Any] | None, key: str) -> bool:
    """Whether tool metadata selects a child workflow with `{key: {'child_workflow': ...}}`."""
    config = (metadata or {}).get(key)
    return isinstance(config, dict) and 'child_workflow' in config


def capability_selects_child_workflow(capability: AbstractCapability[Any], key: str) -> bool:
    """Whether `capability` is a `SetToolMetadata` selecting child workflows, which can apply to tools in any toolset."""
    return isinstance(capability, SetToolMetadata) and selects_child_workflow(capability.metadata, key)


def toolset_selects_child_workflow(toolset: FunctionToolset[Any], key: str) -> bool:
    """Whether a tool in `toolset` selects a child workflow in its own metadata."""
    return any(selects_child_workflow(tool.metadata, key) for tool in toolset.tools.values())


class _BoundModelOperations(NamedTuple):
    request: BoundDurableOperation[ModelRequestParams, Any, ModelResponse]
    request_stream: BoundDurableOperation[ModelRequestParams, Any, StreamedModelRequestResult]
    compact_messages: BoundDurableOperation[ModelCompactMessagesParams, Any, ModelResponse]
    cancel_suspended_response: BoundDurableOperation[ModelCancelSuspendedResponseParams, Any, None]
    count_tokens: BoundDurableOperation[ModelRequestParams, Any, CountTokensResult]


def _framework_metadata(request: ModelRequest) -> dict[str, Any]:
    """The `__pydantic_ai__` metadata on `request`, which only the framework writes."""
    namespace = (request.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    return namespace if is_str_dict(namespace) else {}


def _resolved_output_mode(
    params: ModelRequestParams, model: Model, streamed: StreamedResponse
) -> StructuredOutputMode | None:
    """The output mode `'auto'` resolved to in a streamed model request's unit, if the run needs to be told it.

    The run replays the response against the parameters it prepares again, in which the model resolves `'auto'`. A
    model that answers through others, like a `FallbackModel` through its candidates, leaves that to the one that
    answers, so the mode it resolved to is handed over with the response, whether the stream completed or failed
    partway through.
    """
    if (
        params.model_request_parameters.output_mode == 'auto'
        and not unwrap_model(model)._answers_requests_itself  # pyright: ignore[reportPrivateUsage]
        and (output_mode := streamed.model_request_parameters.output_mode) in ('tool', 'native', 'prompted')
    ):
        return output_mode
    return None


def _with_resolved_output_mode(
    params: ModelRequestParams, model: Model, streamed: StreamedResponse, response: ModelResponse
) -> ModelResponse | ResolvedOutputModeResult:
    """What a completed streamed model request's unit hands the run: `response`, with `_resolved_output_mode` if any."""
    if (output_mode := _resolved_output_mode(params, model, streamed)) is not None:
        return ResolvedOutputModeResult(response=response, output_mode=output_mode)
    return response


class _ResolvedRequestModel(NamedTuple):
    model_ref: ReferenceType[Model]
    model_id: str | None
    registered: bool


class _ModelRequestCacheIdentity(CacheIdentity[ModelRequestParams]):
    def project(self, params: ModelRequestParams) -> tuple[object, ...]:
        # A same-model retry changes none of the other projected values: the rejected response never enters
        # the history. Key a later attempt on its attempt number too, ahead of the run context, so a
        # hash-keyed engine doesn't replay the rejected response and the run context stays last, as the
        # compaction projection keeps it. The first attempt keeps its key, so a recorded first attempt
        # still replays.
        return (
            params.model_id,
            params.messages,
            params.model_settings,
            params.model_request_parameters,
            *((params.attempt,) if params.attempt > 1 else ()),
            params.run_context,
        )


class _CancelSuspendedResponseCacheIdentity(CacheIdentity[ModelCancelSuspendedResponseParams]):
    def project(self, params: ModelCancelSuspendedResponseParams) -> tuple[object, ...]:
        return (params.model_id, params.response, params.run_context)


class _CompactMessagesCacheIdentity(CacheIdentity[ModelCompactMessagesParams]):
    def project(self, params: ModelCompactMessagesParams) -> tuple[object, ...]:
        return (params.model_id, params.request_context, params.instructions, params.run_context)


_PENDING_EVENT_DISPATCH: ContextVar[_BatchedEventDispatch | None] = ContextVar(
    'pydantic_ai_pending_event_dispatch', default=None
)
"""The batched event dispatch whose pulled events a model request in this task waits for."""


async def _await_pending_event_dispatch(run_id: str | None) -> None:
    """Let every workflow-side event pulled before a model request reach the handler before that request does.

    A model-request unit hands its events to the handler live, so under batched dispatch it would otherwise start
    while an earlier event's handler unit is still in flight, and the handler would see the events out of order.
    Raises when one of those earlier units failed, so the request doesn't run after events the handler never saw.
    Only a request of the run whose stream is dispatched waits: tasks the stream starts, like tools, inherit the
    dispatch, and an agent such a tool delegates to must not wait for the delegating run's events.
    """
    if (dispatch := _PENDING_EVENT_DISPATCH.get()) is None or dispatch.run_id != run_id:
        return
    await dispatch.drain()
    if (error := dispatch.dispatch_error) is not None:
        raise RuntimeError(
            'The event stream handler failed for an earlier event, so this model request was not started.'
        ) from error


_DispatchItem = tuple[AgentStreamEvent, 'asyncio.Future[None]']


class _BatchedEventDispatch:
    """Hands a node's workflow-side events to the handler in bursts, while the node's stream runs ahead.

    The producer pulls the stream, which is what runs the node's tools, so tools start while earlier events are
    still being dispatched. The dispatcher sends the tool call events that became ready during the previous dispatch
    as one durable unit, and every other event in a unit of its own (see `_take_burst`). Events reach the caller in
    stream order, each dispatched one only once its unit recorded it.
    Burst boundaries follow task scheduling: see `BaseDurabilityCapability._batch_event_stream_dispatch`.
    """

    def __init__(
        self,
        dispatch_events: Callable[[list[AgentStreamEvent]], Awaitable[None]],
        stream: AsyncIterable[AgentStreamEvent],
        run_id: str | None,
    ) -> None:
        self._dispatch_events = dispatch_events
        self.run_id = run_id
        """The run whose model requests wait for this dispatch; see `_await_pending_event_dispatch`."""
        self._stream = stream
        self._ready: list[_DispatchItem] = []
        self._available = asyncio.Event()  # noqa: TID251  (runs on Temporal's deterministic workflow event loop)
        self._output: asyncio.Queue[_DispatchItem | BaseException | None] = asyncio.Queue()  # noqa: TID251  (runs on Temporal's deterministic workflow event loop)
        self._producer_done = False
        self.dispatch_error: BaseException | None = None
        """The error a burst's handler unit raised, once one has failed; no later model request starts."""
        self._last_dispatched: asyncio.Future[None] | None = None

    async def events(self) -> AsyncIterator[AgentStreamEvent]:
        # The producer pulls the stream, so the model requests the stream runs happen in its task: give that task
        # this dispatch so they wait for the events pulled before them (see `_await_pending_event_dispatch`).
        producer_context = copy_context()
        producer_context.run(_PENDING_EVENT_DISPATCH.set, self)
        producer = asyncio.create_task(self._produce(), context=producer_context)
        dispatcher = asyncio.create_task(self._dispatch())
        try:
            while item := await self._output.get():
                if isinstance(item, BaseException):
                    raise item
                event, acknowledged = item
                if isinstance(event, MODEL_RESPONSE_STREAM_EVENT_TYPES):
                    # Acknowledge only once the caller has consumed it, releasing the producer to
                    # pull the next event off the model stream. See `_produce`.
                    yield event
                    acknowledged.set_result(None)
                    continue
                # A dispatched event is only safe to hand on once its handler operation has
                # recorded it, so the burst's future gates the yield rather than following it.
                await acknowledged
                yield event
            await producer
            await dispatcher
        finally:
            # The producer closes the stream itself (see `_produce`). It always got to run before this: it was
            # scheduled before this generator could resume.
            producer.cancel()
            dispatcher.cancel()
            await asyncio.gather(producer, dispatcher, return_exceptions=True)

    async def drain(self) -> None:
        """Wait until every event pulled so far has been dispatched, or its burst has failed (see `dispatch_error`)."""
        if (pending := self._last_dispatched) is not None:
            # Not `asyncio.shield` (see `agent_docs/concurrency.md`): cancelling the waiting model request must not
            # cancel the dispatch it waits for, and `asyncio.wait` neither forwards that cancellation into `pending`
            # nor raises `pending`'s own failure, which `dispatch_error` reports.
            await asyncio.wait((pending,))  # workflow-nondeterminism-ok: one future, no completion order

    async def _produce(self) -> None:
        try:
            async for event in self._stream:
                acknowledged = asyncio.get_running_loop().create_future()
                self._output.put_nowait((event, acknowledged))
                if isinstance(event, MODEL_RESPONSE_STREAM_EVENT_TYPES):
                    # Replayed model events go to no handler, so nothing else will resolve their
                    # future: the consumer does, after yielding. Waiting for it here is what keeps
                    # the model stream's backpressure intact. Running ahead instead advances the
                    # shared stream accumulator underneath events the caller has not seen yet, so
                    # earlier events observe accumulated text and later deltas apply twice.
                    await acknowledged
                    continue
                self._ready.append((event, acknowledged))
                self._last_dispatched = acknowledged
                self._available.set()
        except asyncio.CancelledError:
            # The consumer's teardown cancelled the producer: the task ends cancelled.
            raise
        except BaseException as exc:
            self._output.put_nowait(exc)
        finally:
            self._producer_done = True
            self._available.set()
            self._output.put_nowait(None)
            # Closed in the task and context that iterated it, so the stream's teardown (a `ContextVar` reset, a
            # cancel scope's exit) runs where its setup did, even when the consumer stopped early.
            await aclose_if_supported(self._stream)

    async def _dispatch(self) -> None:
        while True:
            await self._available.wait()
            self._available.clear()
            if self._ready:
                await self._dispatch_ready()
            if self._ready:
                self._available.set()
            elif self._producer_done:
                return

    def _take_burst(self) -> list[_DispatchItem]:
        """The ready events one unit dispatches: a run of tool call events, or any other event on its own.

        The calls in one node's stream all come from one model response, which already fit in a payload, so a burst
        of them can't outgrow what one event's unit carried before batching, while results of tools run in parallel
        could. The split depends only on the events' types, so an upgrade that changes how an event serializes
        can't move it and change the number of units an in-flight run schedules.
        """
        count = 1
        if isinstance(self._ready[0][0], FunctionToolCallEvent):
            while count < len(self._ready) and isinstance(self._ready[count][0], FunctionToolCallEvent):
                count += 1
        burst, self._ready = self._ready[:count], self._ready[count:]
        return burst

    async def _dispatch_ready(self) -> None:
        burst = self._take_burst()
        try:
            await self._dispatch_events([event for event, _ in burst])
        except asyncio.CancelledError:
            # Teardown: nothing reads these futures' outcome any more.
            for _, acknowledged in burst:
                acknowledged.cancel()
            raise
        except BaseException as exc:
            self.dispatch_error = exc
            burst[0][1].set_exception(exc)
            # The rest of the burst and the events queued behind it will never be dispatched: settle their futures
            # so a model request draining this dispatch raises `dispatch_error` instead of waiting forever.
            for _, acknowledged in (*burst[1:], *self._ready):
                acknowledged.cancel()
            self._ready = []
            raise
        for _, acknowledged in burst:
            acknowledged.set_result(None)


class _EventStreamHandlerCacheIdentity(CacheIdentity[EventStreamHandlerParams]):
    def project(self, params: EventStreamHandlerParams) -> tuple[object, ...]:
        # A one-event unit keeps the single-event identity, so engines that dispatch per event keep the cache keys
        # their recorded runs were written with.
        events = handled_events(params)
        return (params.event,) if len(events) == 1 else (events,)


class _GetToolsCacheIdentity(CacheIdentity[ToolsetGetToolsParams]):
    def project(self, params: ToolsetGetToolsParams) -> tuple[object, ...]:
        return (params.ctx,)


class _FunctionCallToolCacheIdentity(CacheIdentity[ToolsetCallToolParams]):
    def project(self, params: ToolsetCallToolParams) -> tuple[object, ...]:
        return (params.name, params.tool_args, params.ctx, params.tool)


class _DynamicCallToolCacheIdentity(CacheIdentity[DynamicToolsetCallToolParams]):
    def project(self, params: DynamicToolsetCallToolParams) -> tuple[object, ...]:
        return (params.name, params.tool_args, params.ctx, params.tool_def)


class _TypedResultCodec(ResultCodec[_T]):
    """Apply the capability codec and its engine-specific serialization error mapping."""

    def __init__(self, dump: Callable[[_T], object], load: Callable[[object], _T]) -> None:
        self._dump = dump
        self._load = load

    def dump(self, value: _T) -> object:
        return self._dump(value)

    def load(self, payload: object) -> _T:
        return self._load(payload)


def _durable_policies(workspace: Workspace) -> list[tuple[object, ...]]:
    """Constructor values of each policy wrapper, outermost first.

    `workspace_layers` records only types. Two wrappers of one class can still be different policies,
    and a durable unit rebuilds the construction-time one.
    """
    policies: list[tuple[object, ...]] = []
    layer: Workspace = workspace
    while True:
        if type(layer) is not Workspace:
            policies.append(layer.durable_policy())
        backend = layer._backend  # pyright: ignore[reportPrivateUsage]
        if not isinstance(backend, Workspace):
            return policies
        layer = backend


def _same_durable_workspace(left: Workspace, right: Workspace) -> bool:
    return workspace_layers(left) == workspace_layers(right) and _durable_policies(left) == _durable_policies(right)


def _as_capability(value: object, capability: AbstractCapability[Any]) -> object:
    """Name `capability` on a `RunContext` argument, the way a durable unit's operation body sees it."""
    if isinstance(value, RunContext):
        return replace(cast(RunContext[Any], value), _capability=capability)
    return value


def _project_request_context(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Replace a model request context among the arguments with its projection, which can cross a durable boundary."""
    request_context = next(
        (value for value in (*args, *kwargs.values()) if isinstance(value, ModelRequestContext)), None
    )
    if request_context is None:
        return args, kwargs
    projection = ModelRequestContextProjection.from_context(request_context)
    return (
        tuple(projection if value is request_context else value for value in args),
        {key: projection if value is request_context else value for key, value in kwargs.items()},
    )


def _type_names(capabilities: Iterable[AbstractCapability[Any]]) -> str:
    return ', '.join(sorted(type(capability).__name__ for capability in capabilities))


def _operation_capability_id(capability: AbstractCapability[Any]) -> str | None:
    """The `id` a capability's durable operations bind under, or `None` for an id-less one that opted out of binding."""
    if capability.id is not None:
        return capability.id
    # A capability that rejects its own id-less durable runs opts out, so it keeps building without one.
    if not capability.durable_traits().operations_need_id:
        return None
    raise UserError(
        f'Capability {type(capability).__name__!r} contributes durable operations and needs an explicit '
        '`id` because persisted operation identity and worker-side recovery must remain stable. '
        f"Construct it as `{type(capability).__name__}(id='...')`."
    )


class BaseDurabilityCapability(AbstractCapability[AgentDepsT]):
    """Base for building a durable execution engine as an agent capability.

    Owns the model registry and the model round-trip across the durable boundary:
    a `Model` instance can't be serialized into an activity/step/task, so a request
    carries a `model_id` string (`None` for the agent's default, a `models=` registry
    key, or a model-name string) and the model is rebuilt on the other side -- deps-aware,
    via the agent's full [`resolve_model_id`][pydantic_ai.capabilities.AbstractCapability.resolve_model_id]
    capability chain, with the registry as backstop. Only strings cross: a `Model` instance that
    isn't registered in `models=` is rejected workflow-side, because rebuilding it from its own
    `model_id` would quietly reach a different endpoint with other credentials.
    Subclasses call
    [`_bind_models`][pydantic_ai.durable_exec._base.BaseDurabilityCapability._bind_models] on the
    bound copy in `for_agent`, [`_find_model_id`][pydantic_ai.durable_exec._base.BaseDurabilityCapability._find_model_id]
    on the workflow/flow side, and
    [`_resolve_model_for_request`][pydantic_ai.durable_exec._base.BaseDurabilityCapability._resolve_model_for_request]
    inside the activity/step/task.
    Engine authors declare serialization, toolset lifecycle, discovery, and concurrency behavior,
    then supply a `DurableOperationBackend` that connects operations to the engine SDK. See
    [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    engine_spec: ClassVar[DurabilityEngineSpec]
    """Declarative configuration for this durable execution engine."""

    # Each engine wraps every model request and tool call as its own durable unit, so a second one
    # would not add durability, it would take over dispatch from the first without either saying so.
    _one_per_agent: ClassVar[str | None] = 'durable execution engine'

    _records_wrapper_toolset_leaves: ClassVar[bool] = False
    """Whether this engine records the leaf toolsets a capability's `get_wrapper_toolset` adds.

    An engine opts in once a durable unit inserted where an earlier release ran the tool in the container is safe for
    the containers that release left in flight, as `_record_wrapper_toolset_leaves_in_run` decides per run. On an
    engine that doesn't, those tools keep running in the container, as they did on every engine before.
    """

    _times_streamed_responses: ClassVar[bool] = False
    """Whether a model stream's unit returns its timing with the response, as a `TimedStreamResult`.

    An engine opts in when a replay would otherwise hand a durable unit different input: the run times an attempt a
    hook cut short by the stream its units ran (see `_ContinuationStreamedResponse.durable_timing`), and hands the
    `ModelResponseRejectedEvent` carrying it to the event stream handler's unit. A result recorded without the timing
    leaves the attempt timed in workflow code, as it was on every engine before.
    """

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        # The model-request hooks only route a run's model calls through the engine inside a durable
        # context and pass through outside one; a realtime session makes no such calls to route.
        # Measured against this class, so a subclass that adds its own hooks still warns.
        return self._realtime_uncalled_hooks_overriding(BaseDurabilityCapability)

    def _check_realtime(self) -> None:
        """Refuse a realtime session, or the signaling for one, in this engine's container code.

        The agent calls this before it resolves anything for a session or for browser-call signaling, so
        the provider is never contacted. A live connection can't be recorded or replayed, so neither can
        run where the engine replays code. Inside a durable unit the engine records the result like any
        other I/O, and outside the container nothing is replayed, so both run as they would without
        this capability.
        """
        if self.in_durable_context and not self.in_durable_unit:
            raise realtime_in_container_error(
                engine=self.engine_name, container_noun=self.durable_container_noun, unit_noun=self.durable_unit_noun
            )

    @property
    def engine_name(self) -> str:
        """Human-readable engine name used in error messages."""
        return self.engine_spec.engine_name

    @property
    def durable_unit_noun(self) -> str:
        """Name for one durable unit of work."""
        return self.engine_spec.durable_unit_noun

    @property
    def durable_unit_plural(self) -> str:
        """Plural name for durable units of work."""
        return self.engine_spec.durable_unit_plural or f'{self.durable_unit_noun}s'

    @property
    def durable_container_noun(self) -> str:
        """Name for the durable container."""
        return self.engine_spec.durable_container_noun

    @property
    def _cancellation_error_types(self) -> tuple[type[BaseException], ...]:
        return self.engine_spec.cancellation_error_types

    @property
    def agent(self) -> AbstractAgent[AgentDepsT, Any] | None:
        """The agent bound to this capability, or `None` before binding."""
        return self._agent

    @property
    def default_model_id(self) -> str | None:
        """Persisted-name ID for the agent's default model, or `None` when it is not a string ID."""
        return self._default_model_id

    name: str
    """Unique name used to identify the agent's durable units (activities/steps/tasks). Defaults to the agent's `name`."""

    def __init__(
        self,
        *,
        models: Mapping[str, Model] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        name: str | None = None,
    ) -> None:
        self.name: str = name or ''
        self._agent: AbstractAgent[Any, Any] | None = None
        self._extra_models: dict[str, Model] = dict(models) if models else {}
        self._models_by_id: dict[str, Model] = {}
        self._default_model_id: str | None = None
        self._event_stream_handler = event_stream_handler
        self._process_event_stream = ProcessEventStream(event_stream_handler) if event_stream_handler else None
        self._toolsets_by_id: dict[str, WrapperToolset[AgentDepsT]] = {}
        # The per-run state below is keyed by `_run_scope`, as one capability can run several durable runs at once.
        self._tool_call_executions: dict[Hashable, Counter[tuple[int, str | None]]] = {}
        """How many times each durable run has executed each tool call, by run step and tool call ID."""
        self._dispatched_tool_calls: dict[Hashable, dict[tuple[int, str], deque[UnitRunner]]] = {}
        """The runners of each durable run's dispatched tool call executions, by run step and tool call ID."""
        self._unit_counts: dict[Hashable, Counter[str]] = {}
        """How many units of each kind each durable run has named with `next_concurrent_unit_key`."""
        self._undispatched_runs: set[Hashable] = set()
        """The runs resumed before their tools were prepared, whose tool calls `prepare_tools` makes sequential."""
        self._wrapper_toolset_leaf_ids: frozenset[str] = frozenset()
        self._bound_model_operations: _BoundModelOperations | None = None
        self._bound_event_operation: BoundDurableOperation[EventStreamHandlerParams, Any, None] | None = None
        self._bound_capability_operations: dict[tuple[str, str], CapabilityBoundOperation] = {}
        self._capability_declarations: dict[tuple[str, str], CapabilityMethodDeclaration] = {}
        self._stand_in_capability_ids: frozenset[str] = frozenset()
        self._bound_workspace_operation: BoundDurableOperation[WorkspaceCallParams, Any, WorkspaceCallResult] | None = (
            None
        )
        self._resolved_request_models: dict[int, _ResolvedRequestModel] = {}
        self._request_model_scope: ContextVar[AsyncExitStack | None] = ContextVar(
            f'{type(self).__name__}_request_model_scope', default=None
        )

    def register_model(self, model_id: str, model: Model) -> None:
        """Register a model instance under `model_id`, like an entry in `models=`.

        Use this to make a model instance available to a durable agent after it was built, typically
        a test model in test setup, so production code doesn't have to construct it:

        ```python {test="skip" lint="skip"}
        durability.register_model('test', FunctionModel(my_model_function))
        with agent.override(model='test'):
            ...
        ```

        The registration applies to every agent this capability is attached to, and it lives in this
        process only: a worker in another process must register the same ID before it handles the run.
        Registering an ID again replaces the earlier model.

        Args:
            model_id: The ID to select the model by, with `agent.run(model=...)` or `agent.override(model=...)`.
                `'default'` is reserved for the agent's own model.
            model: The model instance.
        """
        if model_id == 'default':
            raise UserError("Model ID 'default' is reserved for the agent's primary model.")
        # Bound copies share this dict with the capability they were copied from.
        self._extra_models[model_id] = model

    @property
    def _registered_models(self) -> dict[str, Model]:
        """The models bound at construction, plus any registered later with `register_model`."""
        return {**self._models_by_id, **self._extra_models}

    def for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> AbstractCapability[AgentDepsT]:
        """Return the capability to use with the agent: the bound copy, with any `_companion_capabilities` outside it."""
        bound = self._bind_for_agent(agent)
        companions = bound._companion_capabilities()
        if not companions:
            return bound
        return CombinedCapability([*companions, bound])

    def _companion_capabilities(self) -> list[AbstractCapability[AgentDepsT]]:
        """Capabilities to compose around the bound copy, outermost first."""
        companions: list[AbstractCapability[AgentDepsT]] = []
        if self._wrapper_toolset_leaf_ids:
            companions.append(_WrapperToolsetLeafRecorder(self))
        if self._bound_workspace_operation is not None:
            companions.append(WorkspaceEnsurer())
        return companions

    def _bind_for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> Self:
        """Bind to the agent and register this engine's durable units on a new copy."""
        self._check_bindable()
        if not (self.name or agent.name):
            raise UserError(
                f'An agent needs to have a unique `name` in order to be used with {self.engine_name} '
                f'(or pass `name=` to `{type(self).__name__}`). The name is used to identify the '
                f"agent's durable {self.durable_unit_plural}."
            )
        bound = copy.copy(self)
        bound.name = self.name or agent.name or ''
        bound._agent = agent
        bound._resolved_request_models = {}
        bound._request_model_scope = ContextVar(f'{type(self).__name__}_request_model_scope', default=None)
        bound._bind_models(agent)
        bound._toolsets_by_id = {}
        bound._bind_to_agent(agent)
        backend = bound.get_durable_operation_backend()
        # Registered engines need the complete registration set before a worker starts. Callable
        # engines bind per request because their durable unit names can depend on that request's
        # `model_id`.
        if isinstance(backend, RegisteredOperationBackend) and bound._bound_model_operations is None:
            bound._bound_model_operations = bound._bind_model_operations(backend, model_id=None, model_name='default')
        bound._bind_capability_operations(agent)
        bound._bind_workspace_operation(agent)
        return bound

    def _bind_workspace_operation(self, agent: AbstractAgent[AgentDepsT, Any]) -> None:
        """Bind the workspace operation when a construction-time capability supplies workspaces.

        Only then, so an agent without a workspace keeps its exact persisted operation names.
        """
        self._bound_workspace_operation = None
        if not agent.root_capability._has_get_workspace:  # pyright: ignore[reportPrivateUsage]
            return

        async def handler(params: WorkspaceCallParams) -> WorkspaceCallResult:
            # So the backend, which takes no `ctx`, finds the run's context inside the unit, as it does in-process.
            with self._tool_run_context_scope(params.run_context):
                return await execute_call(self._unit_workspace(params), params.call, create_token=params.create_token)

        backend = self.get_durable_operation_backend()
        self._bound_workspace_operation = backend.bind(
            DurableOperation(
                operation_id=WORKSPACE_OPERATION_ID,
                handler=handler,
                parameter_transport=backend.parameter_transports.workspace_call(),
                cache_identity=WorkspaceCallCacheIdentity(),
                result_codec=self._typed_result_codec(WorkspaceCallResult),
                config_role='capability',
            )
        )

    async def _call_workspace(self, params: WorkspaceCallParams) -> WorkspaceCallResult:
        assert self._bound_workspace_operation is not None
        return await self._bound_workspace_operation(params)

    async def _replay_stable_token(self, ctx: RunContext[AgentDepsT]) -> str | None:
        """A random token that every retry and replay of this point in the run gets again, or `None`.

        Drawn in workflow code for an `ensure` that may create an environment, and carried in its unit's
        input, so a backend can name what it creates from it and a retried `ensure` finds it. Engines that can
        record a random value override this. Engines that replay workflow code gate the draw by a patch marker,
        so a history recorded before replays without it. An engine that returns a token must carry
        `WorkspaceCallParams.create_token` across its workspace transport. `None` leaves the backend to name a
        new environment itself.
        """
        return None

    def _unit_workspace(self, params: WorkspaceCallParams) -> Workspace:
        """The workspace a unit calls, without the durable wrapper.

        In-process engines pass the run's own context, whose `DurableWorkspace` wraps it; Temporal
        rebuilds it from the serialized ref, and only a fresh environment's `ensure` builds it here.
        """
        ctx = params.run_context
        workspace = ctx.workspace
        if isinstance(workspace, DurableWorkspace):
            return workspace.wrapped
        if workspace.attached:
            return workspace
        assert ctx.root_capability is not None
        resolved = select_workspace(ctx.root_capability, ctx, ref=params.ref)
        if resolved is None:
            ref = params.ref
            named = f' {ref.id!r} from provider {ref.provider!r}' if ref is not None else ''
            raise UserError(
                f'No capability can supply the workspace{named} inside this {self.engine_name} '
                f'{self.durable_unit_noun}: every `get_workspace` returned `None`. Under {self.engine_name}, '
                '`get_workspace` may only read `deps` and the serialized run-context fields, and it must give '
                'the same answer on the worker as in the workflow.'
            )
        return resolved

    def _prepare_workspace(self, ctx: RunContext[AgentDepsT], workspace: Workspace, *, explicit: bool) -> Workspace:
        """Install the `DurableWorkspace` around the run's selected workspace inside the container.

        Outside the container, and inside a durable unit (a sub-agent run from a tool), the
        workspace is returned untouched, so a durable-capable agent used as a plain agent keeps the
        very object it selected.
        """
        if not self.in_durable_context or in_durable_unit() or not workspace.attached:
            return workspace
        if self._bound_workspace_operation is None:
            raise UserError(
                f'A workspace is attached to this run inside a {self.engine_name} {self.durable_container_noun}, '
                f'but no capability supplied workspaces when the agent was constructed, so no durable '
                f'{self.durable_unit_plural} were registered for its operations. Attach the workspace capability '
                f'at agent construction time so `{type(self).__name__}.for_agent()` can register them.'
            )
        run_capability = ctx.root_capability
        assert run_capability is not None
        if explicit:
            workspace = self._claim_explicit_workspace(run_capability, ctx, workspace)
        else:
            self._check_construction_workspace(ctx, workspace)
        durable = DurableWorkspace(workspace, durability=self, ctx=ctx)
        # Calls made before the run's steps begin use `ctx`: without this, each one gets a new backend.
        ctx.workspace = durable
        return durable

    def _check_construction_workspace(self, ctx: RunContext[AgentDepsT], workspace: Workspace) -> None:
        """Reject a run-level workspace a unit on another worker would not rebuild.

        Units rebuild the workspace from the agent's construction-time capabilities, so a policy that
        only a run-level capability adds (say `read_only=True`, or the same wrapper with different
        arguments) would be silently lost inside them.
        """
        assert self._agent is not None
        construction = select_workspace(self._agent.root_capability, ctx, ref=workspace.ref)
        if construction is None or not _same_durable_workspace(construction, workspace):
            raise UserError(
                f'Under {self.engine_name}, the workspace comes from the capabilities the agent is built with, '
                'because each durable unit rebuilds it from them. This run selected a different workspace; '
                'configure it on the agent instead of passing it to the run.'
            )

    def _claim_explicit_workspace(
        self, run_capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT], workspace: Workspace
    ) -> Workspace:
        """Turn a live `workspace=` argument into the capability-built workspace for its environment.

        A live backend or wrapper cannot cross a durable boundary, so inside the container only its
        identity is kept: a `DurableWorkspace` from a previous result or a parent run unwraps to its
        journaled ref, and any other instance must carry a ref some attached capability recognizes.
        Caller-side policy wrappers must match the capability's policy; otherwise the unit would
        silently lose them.
        """
        ref = workspace.ref
        # A `DurableWorkspace` without a ref never dispatched a unit; asking the capabilities for a
        # fresh environment is the same as passing `workspace=None`.
        rebuilt = (
            select_workspace(run_capability, ctx, ref=ref)
            if ref is not None or isinstance(workspace, DurableWorkspace)
            else None
        )
        if rebuilt is None:
            if ref is None:
                reason = (
                    'no capability on this agent supplies a workspace without a ref'
                    if isinstance(workspace, DurableWorkspace)
                    else 'it has no `WorkspaceRef` yet, so no capability could reattach to its environment'
                )
            else:
                reason = f'no capability on this agent recognizes workspace {ref.id!r} from provider {ref.provider!r}'
            raise UserError(
                f'A live workspace cannot be passed to `workspace=` inside a {self.engine_name} '
                f'{self.durable_container_noun}: a backend or wrapper cannot cross the durable boundary, and '
                f'{reason}. Pass a `WorkspaceRef` (or `result.workspace` from a run on this agent) and attach a '
                'capability whose `get_workspace` supplies it; a policy wrapper such as `ReadOnlyWorkspace` '
                'belongs on that capability (for example `LocalWorkspace(..., read_only=True)`), not around the '
                'argument.'
            )
        supplied = workspace.wrapped if isinstance(workspace, DurableWorkspace) else workspace
        supplied_layers = workspace_layers(supplied)
        # A bare backend takes the capability's policy; only a caller-side wrapper can be lost.
        if len(supplied_layers) > 1 and not _same_durable_workspace(supplied, rebuilt):
            raise UserError(
                f'Under {self.engine_name}, a `workspace=` policy would be lost across durable units; '
                'configure its wrapper on the capability instead.'
            )
        return rebuilt

    def _bind_capability_operations(self, agent: AbstractAgent[AgentDepsT, Any]) -> None:
        self._bound_capability_operations = {}
        self._capability_declarations = {}
        stand_in_capability_ids: set[str] = set()
        backend = self.get_durable_operation_backend()
        for capability in leaf_capabilities(agent.root_capability):
            declaring = operation_capability(capability)
            declarations = collect_capability_operations(declaring)
            if not declarations or (capability_id := _operation_capability_id(capability)) is None:
                continue
            if declaring is not capability:
                stand_in_capability_ids.add(capability_id)
            for operation_name, declaration in declarations.items():
                key = (capability_id, operation_name)

                async def handler(
                    params: CapabilityOperationParams,
                    *,
                    declaration: CapabilityMethodDeclaration = declaration,
                    capability_id: str = capability_id,
                ) -> Any:
                    arguments = self.engine_spec.codec.load(
                        dict[str, Any], self.engine_spec.codec.dump(dict[str, Any], params.arguments)
                    )
                    validated = cast(dict[str, Any], declaration.schema.validator.validate_python(arguments))
                    semantic_params = CapabilityOperationParams(
                        run_context=params.run_context, arguments=validated, model_id=params.model_id
                    )
                    recovered = await recover_capability(params.run_context, capability_id=capability_id)
                    if declaration.model_request_parameter is not None:
                        projection = cast(
                            ModelRequestContextProjection,
                            semantic_params.arguments[declaration.model_request_parameter],
                        )
                        async with self._durable_model_scope(projection.model_id, params.run_context) as (
                            model,
                            durable_ctx,
                        ):
                            request_context = projection.build_context(model)
                            history_watch = (
                                HookHistoryWatch(request_context) if declaration.returns_model_request_context else None
                            )
                            with (
                                recording_unit_side_effects() as effects,
                                _usage_attribution.recording_unit_usage(durable_ctx.usage) as recorded,
                            ):
                                note_unit_usage(durable_ctx.usage)
                                result = await call_declaration(
                                    declaration,
                                    recovered,
                                    params=replace(semantic_params, run_context=durable_ctx),
                                    model_request_context=request_context,
                                )
                            operation_result = self._model_request_hook_result(result, model, history_watch)
                        return CapabilityOperationResult(
                            value=operation_result,
                            usage_delta=recorded,
                            side_effects=effects or None,
                        )
                    async with self._durable_model_scope(params.model_id, params.run_context) as (_, durable_ctx):
                        semantic_params = CapabilityOperationParams(
                            run_context=durable_ctx,
                            arguments=semantic_params.arguments,
                            model_id=params.model_id,
                        )
                        with (
                            recording_unit_side_effects() as effects,
                            _usage_attribution.recording_unit_usage(durable_ctx.usage) as recorded,
                        ):
                            note_unit_usage(durable_ctx.usage)
                            result = await call_declaration(declaration, recovered, params=semantic_params)
                    return CapabilityOperationResult(value=result, usage_delta=recorded, side_effects=effects or None)

                operation = DurableOperation(
                    operation_id=CapabilityOperationId(capability_id, operation=operation_name),
                    handler=handler,
                    parameter_transport=backend.parameter_transports.capability_operation(declaration),
                    cache_identity=CapabilityCacheIdentity(),
                    result_codec=self._typed_result_codec(
                        capability_operation_result_type(declaration.result_type),
                    ),
                    config_role='capability',
                )
                self._bound_capability_operations[key] = backend.bind(operation)
                self._capability_declarations[key] = declaration
        self._stand_in_capability_ids = frozenset(stand_in_capability_ids)

    def _dispatches_wrapped_capability_operations_in_run(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether this run dispatches the operations of a capability a `WrapperCapability` stands in for.

        Asked inside the durable container as the run installs its dispatchers, before any hook can dispatch, and
        only when such a wrapper is bound, so other runs record nothing for it. An engine answers `False` for a
        container recorded while those operations ran inline in it, so it replays as recorded.
        """
        return True

    def _prepare_run_context(self, ctx: RunContext[AgentDepsT]) -> None:
        """Register dispatchers on `RunContext` for worker-side and per-run capability recovery."""
        # Mutated in place, never reassigned: the graph shares one mapping by reference into every
        # `RunContext` it builds, so an operation called from a per-request hook resolves the same
        # per-run dispatchers `before_run` does.
        operations = ctx._durable_operations  # pyright: ignore[reportPrivateUsage]
        if operations is None:
            operations = ctx._durable_operations = {}  # pyright: ignore[reportPrivateUsage]
        operations.clear()
        if ctx.agent is None:
            return
        run_capabilities = ctx._run_capabilities_by_id or {}  # pyright: ignore[reportPrivateUsage]
        if unreachable := sorted({key[0] for key in self._bound_capability_operations} - run_capabilities.keys()):
            # Without this the operations would dispatch nowhere and their methods would run inline,
            # non-durably, with nothing said — precisely what a durable operation exists to prevent.
            ids = ', '.join(repr(capability_id) for capability_id in unreachable)
            raise UserError(
                f'No capability with id {ids} is present in this run, but one was bound to the agent '
                'and contributes durable operations. A `for_run` replacement has to keep the '
                "capability's `id`: it identifies the capability across the run, and persisted "
                'operation identity and worker-side recovery are built on it.'
            )
        inline = (
            self._stand_in_capability_ids
            if self._stand_in_capability_ids and not self._dispatches_wrapped_capability_operations_in_run(ctx)
            else frozenset[str]()
        )
        for capability_id, capability in run_capabilities.items():
            for bound_capability_id, operation_name in self._bound_capability_operations:
                if capability_id != bound_capability_id or capability_id in inline:
                    continue

                async def dispatch(
                    call_ctx: RunContext[object],
                    args: tuple[object, ...],
                    kwargs: dict[str, object],
                    _capability: AbstractCapability[Any] = capability,
                    _operation_name: str = operation_name,
                ) -> object:
                    # The caller's context, not the one this ran at run setup: a per-request hook
                    # dispatches with the step's own model, usage and messages.
                    return await self._invoke_capability_operation(
                        _capability, _operation_name, ctx=call_ctx, args=args, kwargs=kwargs
                    )

                operations[(capability_id, operation_name)] = dispatch

    async def _invoke_capability_operation(
        self,
        capability: AbstractCapability[Any],
        operation: str,
        *,
        ctx: RunContext[Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Dispatch through serialized context so per-run capability instances recover worker-side.

        Outside a durable container, calling the original operation preserves live context mutations
        without rebuilding resources solely to round-trip them through the durable projection. Inside
        a durable unit, such as a tool's, the operation runs inline too: the enclosing unit already
        records its result, and engines like AWS Lambda cannot nest one unit in another.
        """
        capability_id = capability.id
        if capability_id is None:
            raise RuntimeError('A durable operation capability must have an explicit `id`.')
        key = (capability_id, operation)
        declaration = self._capability_declarations[key]
        if not self.in_durable_context:
            return await bind_declaration_body(declaration, capability)(*args, **kwargs)
        if in_durable_unit():
            # The body runs as the capability, as it would in its own unit, so the events it emits
            # are its own rather than those of the capability whose tool called it. A wrapper standing in
            # for the declaring capability is the one named, as it would be inline: it carries the lower
            # of their authorities.
            args = tuple(_as_capability(value, capability) for value in args)
            kwargs = {key: _as_capability(value, capability) for key, value in kwargs.items()}
            return await bind_declaration_body(declaration, capability)(*args, **kwargs)

        args, kwargs = _project_request_context(args, kwargs)
        arguments = bind_arguments(declaration, ctx=ctx, args=args, kwargs=kwargs)
        model = ctx.model
        if not isinstance(model, Model):
            raise UserError('Durable capability operations require a non-realtime `Model` on `RunContext`.')
        model_id = ctx.model_id if ctx.model_id is not None else self._find_model_id(cast('Model[Any]', model))
        patched = await self._unit_usage_patched(ctx)
        usage_before = None if patched else copy.copy(ctx.usage)
        with unit_bodies_run_here() as run_here, unit_usage_objects() as usage_objects:
            result = cast(
                CapabilityOperationResult[Any],
                await self._bound_capability_operations[key](
                    CapabilityOperationParams(run_context=ctx, arguments=arguments, model_id=model_id)
                ),
            )
        await apply_unit_side_effects(ctx, result.side_effects, run_here=run_here)
        value = await self._operation_value(declaration, arguments, result.value, ctx)
        if not patched:
            # The path a run recorded before the patch takes, exactly as it did then: record the delta
            # only when nothing changed on this object while the unit ran.
            assert usage_before is not None
            usage_delta = ctx.usage - usage_before
            if not usage_delta.has_values() and not usage_delta.unmeasured_requests:
                _usage_attribution.record_usage(ctx.usage, result.usage_delta)
        elif self._should_record_operation_usage(result, usage_objects, ctx):
            # Recorded, not incremented: the operation accumulated this delta across the durable
            # boundary, where the activity's context can't reach the spans open back here. Recording it
            # also credits it to any unit still running on this object, so that unit leaves it out.
            _usage_attribution.record_usage(ctx.usage, result.usage_delta)
        return value

    def _should_record_operation_usage(
        self, result: CapabilityOperationResult[Any], usage_objects: dict[str, RunUsage], ctx: RunContext[Any]
    ) -> bool:
        """Whether the container records an operation result's usage delta into the outer run.

        Only when the delta carries values, the operation did not already write them to this run's
        live usage object, and its flow-run stamp matches this run.
        """
        if not (result.usage_delta.has_values() or result.usage_delta.unmeasured_requests):
            return False
        if self._ran_on_live_usage(
            usage_objects,
            result.side_effects.execution_id if result.side_effects is not None else None,
            ctx,
        ):
            return False
        return self._usage_stamp_matches(result.usage_flow_run_id)

    def _model_request_hook_result(self, result: Any, model: Model, history_watch: HookHistoryWatch | None) -> Any:
        """What a durable model request hook sends back across the boundary.

        The request context it returned, projected with what it did to the history's objects, which `history_watch`
        watched, or any other value, such as the response `after_model_request` returns, as it is.
        """
        if history_watch is None:
            return result
        projection = history_watch.result(result)
        if result.model is not model:
            projection.model_id = self._find_registered_model_id_for_hook(result.model)
        return projection

    async def _operation_value(
        self,
        declaration: CapabilityMethodDeclaration,
        arguments: dict[str, Any],
        value: Any,
        ctx: RunContext[AgentDepsT],
    ) -> Any:
        """The value a durable operation returned, with a request context it returned resolved back to its model."""
        parameter = declaration.model_request_parameter
        if parameter is None or not declaration.returns_model_request_context:
            return value
        projection = cast(ModelRequestContextProjection, value)
        inbound = cast(ModelRequestContextProjection, arguments[parameter])
        resolved_model = None
        if projection.model_id != inbound.model_id:
            resolved_model = await self._resolve_model_for_request(projection.model_id, ctx)
            registered, _ = self._registered_model_id(resolved_model)
            self._record_resolved_request_model(resolved_model, projection.model_id, registered=registered)
        return _ResolvedModelRequestContext(projection=projection, model=resolved_model)

    def _check_bindable(self) -> None:
        """Validate that the capability can be bound in the current context."""

    def _bind_to_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> None:
        """Bind engine-specific durable state. Default = wrap + index the agent's leaf toolsets.

        Sufficient for ad-hoc-primitive engines (Restate/Lambda/Absurd/Prefect): their durable
        units are created at call time. Pre-registration engines override to also register units
        up front (Temporal: worker activities) or decorate them by name (DBOS: `@DBOS.step`).
        """
        self._register_toolsets(agent)

    @classmethod
    def from_agent(cls, agent: AbstractAgent[Any, Any]) -> Self | None:
        """Return the bound instance of this durability capability on an agent, if any.

        [`for_agent`][pydantic_ai.capabilities.AbstractCapability.for_agent] returns a new bound
        copy and leaves the user's original capability reference pristine, so use this to retrieve
        the instance the agent actually runs with -- e.g. the `TemporalDurability` whose activities
        are registered with the worker. Walks the agent's capability chain and returns the single
        match or `None`, raising a `UserError` if multiple instances are attached.
        """
        return cls._find_in(agent.root_capability)

    @classmethod
    def from_run_context(cls, ctx: RunContext[Any]) -> Self | None:
        """Return the instance of this durability capability a run uses, if any, including one passed to the run."""
        root = ctx.root_capability
        return cls._find_in(root) if root is not None else None

    @classmethod
    def _find_in(cls, root: AbstractCapability[Any]) -> Self | None:
        """Return the instance of this durability capability in a capability tree, as `from_agent` does for an agent's."""
        found: list[Self] = []
        for capability in leaf_capabilities(root):
            while isinstance(capability, WrapperCapability):
                capability = capability.wrapped
            if isinstance(capability, cls):
                found.append(capability)
        if len(found) > 1:
            raise UserError(f'Multiple {cls.__name__} capabilities are attached to this agent; attach at most one.')
        return found[0] if found else None

    def _reject_runtime_toolsets(self, toolset: AbstractToolset[AgentDepsT]) -> None:
        """Reject executing toolsets added per-run inside a durable workflow or flow.

        Construction-time toolsets are registered with the durable engine when the
        capability is bound. Executing runtime additions would bypass that registration
        and could re-execute on recovery, while non-executing toolsets can pass through.
        Outside a durable context the capability remains transparent.
        """
        if not self.in_durable_context:
            return

        construction_leaves: set[int] = set()
        # `for_agent` always binds before a run.
        if self._agent is not None:  # pragma: no branch
            for agent_toolset in construction_toolsets(self._agent):
                agent_toolset.apply(lambda leaf: construction_leaves.add(id(leaf)))

        runtime_leaves: list[AbstractToolset[AgentDepsT]] = []

        def collect(leaf: AbstractToolset[AgentDepsT]) -> None:
            if id(leaf) in construction_leaves:
                return
            if isinstance(leaf, CapabilityOwnedToolset):
                # The run re-collects capability contributions in a fresh `CapabilityOwnedToolset`
                # whenever `for_run` changed the capability tree (e.g. a `DynamicCapability`
                # resolved, or a per-run capability was added). The wrapper itself is
                # non-executing packaging; the toolset it wraps is visited separately by this
                # same walk and judged on its own identity.
                return
            runtime_leaves.append(leaf)

        toolset.apply(collect)
        reject_unsupported_runtime_toolsets(
            runtime_leaves,
            unsupported_kinds=self.engine_spec.unsupported_runtime_toolset_kinds,
            engine=self.engine_name,
            tool_config_key=self.engine_spec.tool_config_key,
        )

    def _needs_registration(self, capability: AbstractCapability[AgentDepsT]) -> bool:
        """Whether a per-run capability needs durable units registered when the agent is built."""
        toolset = capability.get_toolset()
        # Durable operations are only registered at construction, so a wrapper's wrapped capability counts too.
        holders = leaf_capabilities(capability)
        for holder in holders[:]:
            while isinstance(holder, WrapperCapability):
                holder = holder.wrapped
                holders.append(holder)
        # A dynamic toolset is unknown until runtime; other leaves count only if known not to execute tools,
        # trusting wrapper toolsets to delegate as `_reject_runtime_toolsets` does. A per-run
        # `get_wrapper_toolset` wraps outside the durable wrapping, units rebuild the workspace from the agent's
        # own capabilities, and only the model ID crosses into the model request unit.
        return (
            callable(toolset)
            or (
                toolset is not None
                and any(
                    leaf._executes_tools  # pyright: ignore[reportPrivateUsage]
                    and not (
                        isinstance(leaf, FunctionToolset) and all_tools_opt_out(leaf, self.engine_spec.tool_config_key)
                    )
                    for leaf in _toolset_leaves(toolset)
                )
            )
            or any(collect_capability_operations(holder) for holder in holders)
            or capability._can_wrap_toolset
            or capability._has_get_workspace
            or capability.has_resolve_model_id
            or capability._can_supply_model
            or capability._can_wrap_model
        )

    def _validate_runtime_capabilities(
        self, ctx: RunContext[AgentDepsT], capabilities: Sequence[AbstractCapability[AgentDepsT]]
    ) -> None:
        """Reject per-run capabilities that need registering when the agent is built.

        With registered units that's any capability contributing an executing toolset (directly or through
        `get_wrapper_toolset`) or `@durable_operation` methods, supplying a workspace, or choosing or wrapping the
        model through `resolve_model_id`, `get_model` or `get_wrapper_model`.
        """
        if not self.in_durable_context:
            return
        prefix = (
            f'Capabilities added per-run inside a {self.engine_name} {self.durable_container_noun} are not supported'
        )
        if isinstance(self.get_durable_operation_backend(), RegisteredOperationBackend):
            # A durability capability added by the run validates the run's other additions.
            others = [capability for capability in capabilities if capability is not self]
            # A run capability replaces its agent-level namesake, so one sharing an `id` with the branch holding
            # this durability capability would drop durability from the run.
            assert self._agent is not None
            durable_ids = {
                leaf.id for leaf in leaf_capabilities(self._agent.root_capability) if _holds_durability(leaf)
            }
            if colliding := sorted({c.id for c in others if c.id is not None and c.id in durable_ids}):
                raise UserError(
                    f'Capabilities added per-run inside a {self.engine_name} {self.durable_container_noun} would '
                    f'replace the agent capability holding `{type(self).__name__}` under the same `id`: '
                    f'{", ".join(map(repr, colliding))}. Give them another `id`.'
                )
            if names := _type_names(
                capability
                for capability in others
                if not capability.durable_traits().safe_at_runtime and self._needs_registration(capability)
            ):
                raise UserError(
                    f'{prefix}: {names}. {self.engine_name} registers durable {self.durable_unit_plural} when a '
                    f'capability is bound to the agent, before the {self.durable_container_noun} starts. A '
                    f'capability added per-run therefore has no registered durable {self.durable_unit_plural} for '
                    'the toolsets it contributes or its own `@durable_operation` methods. A per-run capability that '
                    "wraps the run's toolsets (`get_wrapper_toolset`) is refused because its wrapper runs outside the "
                    'durable wrapping, and one that supplies a workspace (`get_workspace`) because units rebuild it '
                    "from the agent's own capabilities. One that chooses or wraps the model (`resolve_model_id`, "
                    '`get_model` or `get_wrapper_model`) is refused too, because only the model ID reaches the model '
                    f'request {self.durable_unit_noun}, so it would be bypassed there. Only capabilities that need '
                    'nothing registered (hooks, instructions, settings or non-executing toolsets) can be added '
                    f'per-run; attach the rest at agent construction time so `{type(self).__name__}.for_agent()` '
                    f'can register their durable {self.durable_unit_plural}.'
                )
        # Engines that create a unit per call accept per-run capabilities, but durable operations bind only when
        # the agent is built, so an unbound one would run in the workflow without being recorded.
        elif names := _type_names(
            capability for capability in capabilities if self._has_unbound_operations(capability)
        ):
            raise UserError(
                f'{prefix} when they have `@durable_operation` methods the agent did not bind: {names}. '
                f'Attach them at agent construction time so `{type(self).__name__}.for_agent()` binds their '
                f'operations to {self.engine_name} {self.durable_unit_plural}, or replace a capability the agent was '
                f'constructed with, keeping its `id` and implementation of each operation, '
                f'to dispatch through its bound operations.'
            )

    def _has_unbound_operations(self, capability: AbstractCapability[AgentDepsT]) -> bool:
        """Check the same declaring capability as binding and dispatch."""
        declaring = operation_capability(capability)
        operations = collect_capability_operations(declaring)
        if (capability_id := capability.id) is None:
            if operations and capability.durable_traits().operations_need_id:
                return True
        elif any(
            (bound := self._capability_declarations.get((capability_id, name))) is None
            or bound.function is not declaration.function
            for name, declaration in operations.items()
        ):
            return True
        # A renamed wrapper or one with operations of its own leaves its wrapped methods inline.
        while isinstance(declaring, WrapperCapability):
            declaring = declaring.wrapped
            if collect_capability_operations(declaring):
                return True
        return False

    def _validate_override_capabilities(self, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> None:
        """Validate what `override(capabilities=...)` keeps of the agent's own capabilities.

        `capabilities` are the leaves of the list's items taken unchanged from `effective_root_capability.capabilities`.
        A durability capability refuses a list that doesn't pass its bound copy through: dropping it would run
        the agent without durability, and reaching it any other way, as a copy you constructed or inside
        another capability, would bind it again and register this engine's durable units a second time.
        Checked wherever the override is entered, inside or outside a durable container, because DBOS and
        Prefect carry an override entered outside a workflow or flow into it.
        """
        for capability in capabilities:
            while isinstance(capability, WrapperCapability):
                capability = capability.wrapped
            if capability is self:
                return
        name = type(self).__name__
        raise UserError(
            "`override(capabilities=...)` replaces the agent's capabilities, so the list must keep, unchanged, "
            f'the item of `agent.effective_root_capability.capabilities` that holds the bound `{name}` the agent registered '
            f'its durable {self.durable_unit_plural} with. A `{name}` you construct, or the bound one inside '
            'another capability, would be bound again. Build the list from `agent.effective_root_capability.capabilities`, '
            'for example `agent.override(capabilities=[*agent.effective_root_capability.capabilities, extra])`.'
        )

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        # A `CancellationToken` is a same-process handle that cannot cross the durable execution
        # boundary, and firing it inside a workflow/flow would cancel the durable task out of band
        # — non-deterministic on replay. Reject it here unless the engine opts in, but only inside
        # the durable container, so a durable-capable agent used *outside* a workflow keeps
        # accepting tokens like a normal agent.
        # The token is attached to the run's controller during `Agent` setup, before this hook fires.
        # Read via `__dict__` so a restricted run-context subclass (e.g. `TemporalRunContext`) whose
        # `__getattribute__` rejects absent fields doesn't raise a misleading error instead.
        if self.engine_spec.accepts_cancellation_token or not self.in_durable_context:
            return
        cancellation = ctx.__dict__.get('_cancellation')
        if cancellation is not None and cancellation.has_token:
            raise cancellation_token_unsupported_error(self.engine_name)

    def _effective_event_stream_handler(self) -> EventStreamHandler[AgentDepsT] | None:
        """The handler in-boundary event delivery targets for the current run.

        Engines may override to consult per-run state -- e.g. DBOS honors the
        `event_stream_handler` recorded in a wrapper-era workflow's inputs, delivering
        it exactly the way the wrapper did so recovery replays the recorded step
        sequence.
        """
        return self._event_stream_handler

    def _model_stream_event_handler(self) -> EventStreamHandler[AgentDepsT] | None:
        """The handler that consumes the live model stream inside a model-request unit.

        Defaults to the run's event stream handler, which is the only handler most engines have.
        Temporal overrides it to wrap that handler in one that also publishes the live model events
        to a Workflow Stream topic: publishing has to happen inside the activity to reach the caller
        while the model is still streaming, whereas the run's workflow-side events are published from
        workflow code and must not go through this handler as well.
        """
        return self._effective_event_stream_handler()

    @property
    def has_wrap_run_event_stream(self) -> bool:
        return self._effective_event_stream_handler() is not None

    async def wrap_run_event_stream(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        stream: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterable[AgentStreamEvent]:
        event_stream_handler = self._effective_event_stream_handler()
        dispatch_events = False
        if event_stream_handler is not None and not self.in_durable_context:
            assert self._process_event_stream is not None
            stream = self._process_event_stream.wrap_run_event_stream(ctx, stream=stream)
        elif event_stream_handler is not None:
            dispatch_events = True

        if dispatch_events and self._batch_event_stream_dispatch:
            stream = self._batched_event_stream(ctx, stream)
            dispatch_events = False

        try:
            async for event in stream:
                # `ModelResponseStreamEvent`s were already delivered live to the handler inside the
                # model-request boundary; workflow-side they're the replay, so only `HandleResponseEvent`s
                # are dispatched to the handler here.
                if dispatch_events and not isinstance(event, MODEL_RESPONSE_STREAM_EVENT_TYPES):
                    await self._dispatch_event_stream_event(ctx, event)
                yield event
        finally:
            await aclose_if_supported(stream)

    @property
    def _batch_event_stream_dispatch(self) -> bool:
        """Whether this durable run dispatches workflow-side events in bursts, one durable unit per burst.

        A burst is the run of `FunctionToolCallEvent`s that became ready while the previous unit was in flight, so
        its boundaries follow task scheduling; every other event still gets a unit of its own. Only an engine whose
        workflow code replays with the same scheduling, such as Temporal's deterministic workflow event loop, may
        enable this: on any other engine a replay can form different bursts and so a different sequence of durable
        units. Every other engine dispatches one unit per event, in stream order.
        """
        return False

    def _batched_event_stream(
        self, ctx: RunContext[AgentDepsT], stream: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterator[AgentStreamEvent]:
        return _BatchedEventDispatch(partial(self._dispatch_event_stream_events, ctx), stream, ctx.run_id).events()

    @property
    @abstractmethod
    def in_durable_context(self) -> bool:
        """Whether execution is currently inside this engine's durable container (workflow or flow)."""

    def _durable_container_spec(self) -> DurabilityEngineSpec | None:
        return self.engine_spec if self.in_durable_context else None

    @property
    def in_durable_unit(self) -> bool:
        """Whether execution is currently inside a unit whose result this engine records, like a step or task.

        Engines whose units the user can also create around a tool, like a DBOS step or Prefect task,
        check for those too.
        """
        return in_durable_unit()

    def _register_toolsets(self, agent: AbstractAgent[AgentDepsT, Any]) -> None:
        """Wrap the agent's leaf toolsets in engine wrappers and index them by toolset `id`."""
        for toolset in agent.toolsets:
            toolset.visit_and_replace(self._wrap_and_register_leaf)
        self._wrapper_toolset_leaf_ids = (
            self._register_wrapper_toolset_leaves(agent) if self._records_wrapper_toolset_leaves else frozenset()
        )

    def _register_wrapper_toolset_leaves(self, agent: AbstractAgent[AgentDepsT, Any]) -> frozenset[str]:
        """Wrap and index the leaf toolsets the agent's capabilities add in `get_wrapper_toolset`, returning their `id`s.

        This capability is `innermost`, so the toolset its own `get_wrapper_toolset` swaps leaves in doesn't hold
        what an outer capability's wrapper adds; `_WrapperToolsetLeafRecorder` swaps those in after every wrapper
        applied, matching them by `id`, since the hook may build a new toolset each run. Each capability's hook is
        called once here, around an empty placeholder, to find them. A leaf without an `id`, of a kind this engine
        doesn't wrap, under an `id` one of the agent's own toolsets has, or under an `id` two different leaves share
        isn't registered, and keeps running in the durable container, as does every leaf when this capability is
        inside another capability, and the leaves of a capability in the `outermost` tier.
        """
        registered: set[str] = set()
        for ts_id, leaf in _wrapper_toolset_leaves(agent).items():
            if leaf is not None and (durable := self._wrap_leaf_toolset(leaf)) is not None:
                self._toolsets_by_id[ts_id] = durable
                registered.add(ts_id)
        return frozenset(registered)

    def _record_wrapper_toolset_leaves_in_run(self) -> bool:
        """Whether this run's calls to tools in leaves a capability's `get_wrapper_toolset` adds run in durable units.

        Asked inside the durable container, once the run assembles its toolset. An engine answers `False` for a
        container recorded while those tools ran in it, so it replays as recorded.
        """
        return True

    def _swap_wrapper_toolset_leaf(self, ts: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        ts_id = ts._explicit_id  # pyright: ignore[reportPrivateUsage]
        if ts_id is None or ts_id not in self._wrapper_toolset_leaf_ids:
            return ts
        registered = self._toolsets_by_id[ts_id]
        if not _same_wrapper_leaf(ts, registered.wrapped):
            # Only called inside the container: swapping would silently run the construction-time toolset's tools,
            # with whatever state they were built with, in place of this run's.
            raise UserError(
                f"A toolset a capability's `get_wrapper_toolset` added under the `id` {ts_id!r} isn't the one it "
                f"added when the agent was constructed. The `id` identifies which registered toolset's "
                f'{self.durable_unit_noun} a tool call is dispatched to inside the {self.durable_container_noun}, so '
                "this run would have called the construction-time toolset's tools instead. Under durable execution, "
                'a toolset a wrapper adds under an `id` must not change per run: rebuild a `FunctionToolset` with the '
                'same functions (or methods of the same object) and the same settings each time, or return a toolset '
                'the capability holds. Or give it no `id`.'
            )
        return registered

    def _wrap_and_register_leaf(self, ts: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        # Only an `id` chosen for the toolset names its durable units: one derived from a server URL could
        # change with the URL and strand in-flight workflows.
        ts_id = ts._explicit_id  # pyright: ignore[reportPrivateUsage]
        if ts_id is None and isinstance(ts, DynamicToolset):
            raise UserError(
                f"Toolsets that are 'leaves' (i.e. those that implement their own tool listing and calling) "
                f'need to have a unique `id` in order to be used with {self.engine_name}. '
                f"The ID will be used to identify the toolset's {self.durable_unit_plural} within the "
                f'{self.durable_container_noun}. Set the dynamic toolset ID with `DynamicToolset(id=...)`, '
                "or, when it is contributed by a capability, set the capability's `id` (for example, "
                "`DynamicCapability(..., id='user-tools')`). A capability function passed directly to "
                '`capabilities=` cannot carry an `id`; wrap it explicitly: '
                "`DynamicCapability(my_func, id='...')`."
            )
        if ts_id is not None and (existing := self._toolsets_by_id.get(ts_id)) is not None:
            if existing.wrapped is ts:
                # The same toolset instance can appear in more than one place in the tree;
                # reuse its wrapper so its durable units register exactly once.
                return existing
            # A distinct toolset under an already-registered `id` would silently replace it
            # in the registry and route both toolsets' calls to one wrapper.
            raise UserError(
                f'Two toolsets have the same `id` {ts_id!r}. Toolset `id`s must be unique among all '
                f"toolsets registered with the same agent, as they identify the toolset's "
                f'{self.durable_unit_plural} within the {self.durable_container_noun}.'
            )
        wrapped = self._wrap_leaf_toolset(ts)
        if wrapped is None:
            return ts
        if ts_id is None:
            raise UserError(
                f"Toolsets that are 'leaves' (i.e. those that implement their own tool listing and calling) "
                f'need to have a unique `id` in order to be used with {self.engine_name}. '
                f"The ID will be used to identify the toolset's {self.durable_unit_plural} within the "
                f'{self.durable_container_noun}. Set it on the toolset itself with '
                '`FunctionToolset(id=...)` or `MCPToolset(..., id=...)`, or, when the toolset is '
                "contributed by a capability, set the capability's `id` (for example, "
                "`WebSearch(local='duckduckgo', id='search')` or `MCP(url='...', id='...')`)."
            )
        self._toolsets_by_id[ts_id] = wrapped
        return wrapped

    @abstractmethod
    def get_durable_operation_backend(self) -> DurableOperationBackend[Any]:
        """Return the backend that dispatches this capability's durable operations."""

    def _typed_result_codec(self, result_type: object) -> _TypedResultCodec[Any]:
        """Build a typed result codec with the engine's serialization-failure mapping."""
        return _TypedResultCodec(partial(self._encode, result_type), partial(self.engine_spec.codec.load, result_type))

    def _encode(self, tp: Any, value: Any) -> Any:
        """Encode a durable-unit result, mapping deterministic serialization failures when configured."""
        try:
            return self.engine_spec.codec.dump(tp, value)
        except (PydanticSerializationError, TypeError) as exc:
            if mapper := self.engine_spec.serialization_failure:
                raise mapper(exc) from exc
            raise

    def _toolset_base_config(self, kind: ToolsetKind) -> Any:
        """Engine base config for a toolset kind's durable units (merged with per-tool config)."""
        return None

    def _toolset_operation_config(self, kind: ToolsetKind, toolset_id: str) -> Any:
        """Return the base config for one concrete toolset's operations."""
        return self._toolset_base_config(kind)

    def _durable_run_context(self, ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
        """Guard `ctx.enqueue()` and `ctx.cancel()` for user code that runs inside a durable unit (#6666)."""
        return guard_run_context(ctx, unit_noun=self.durable_unit_noun, container_noun=self.durable_container_noun)

    @contextmanager
    def _durable_run_context_scope(self, ctx: RunContext[AgentDepsT]) -> Generator[RunContext[AgentDepsT]]:
        """Guard `ctx.enqueue()` and install the guarded context as the ambient run context.

        A unit runs outside the run's own context, so the run's `user_id` is bound from the serialized run context: a
        run the unit starts (a tool, an event handler, a model request through a Gateway-backed model) inherits it.
        """
        guarded = self._durable_run_context(ctx)
        with set_current_run_context(guarded), _run_user.bind_user_id(ctx.user_id):
            yield guarded

    @asynccontextmanager
    async def _durable_model_scope(
        self, model_id: str | None, run_context: RunContext[AgentDepsT], *, serving: bool = False
    ) -> AsyncGenerator[tuple[Model, RunContext[AgentDepsT]]]:
        """Enter a model durable unit: guard the run context, then rebuild the request's model.

        Every model unit (request, streaming request, suspended-response cancellation) needs
        both halves, and the guard is not optional for any of them: the unit's recorded result is
        replayed on recovery or a cache hit without re-running its body, so a `ctx.enqueue()` from
        the model -- or from a `resolve_model_id` capability rebuilding it -- would be dropped.
        Models rebuilt inside the unit are owned and context-managed here; the agent's default and
        `models=` registry instances keep their existing external lifecycle owner. A unit that sends a model request
        passes `serving`, so the yielded model is wrapped by the capabilities'
        [`get_wrapper_model`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_model], as the core wraps it
        outside durable execution.
        Pairing the two here means a unit can't get its model without the guard, instead of each
        engine remembering to install it per unit (Temporal has its own chokepoint in
        `deserialize_run_context`, so it doesn't use this). The unit scope tells the model it serves one request, on
        every engine, so it doesn't open a connection to keep for the next unless an explicit outer
        model or agent scope owns that connection on the same event loop.
        """
        with (
            self._durable_run_context_scope(run_context) as ctx,
            self._request_policy_scope(ctx),
            durable_unit_scope(),
        ):
            model = await self._resolve_model_for_request(model_id, ctx)
            registered, _ = self._registered_model_id(model)
            async with managed_model_scope(model, owned=not registered) as active_model:
                ctx.model = active_model
                if isinstance(ctx, _RestrictedRunContext):
                    ctx._expose_field('model')  # pyright: ignore[reportPrivateUsage]
                # The workflow side applied the capabilities' model wrappers to its own copy of the model, which
                # doesn't send requests, so they're applied again to the model that does.
                root_capability = ctx.root_capability
                serving_model = (
                    root_capability.get_wrapper_model(active_model) if serving and root_capability is not None else None
                )
                if serving_model is None:
                    yield active_model, ctx
                    return
                # Entered around the request it sends, as the core enters it outside durable execution.
                async with serving_wrapper_scope(serving_model, active_model) as entered:
                    yield entered, ctx

    @contextmanager
    def _request_policy_scope(self, ctx: RunContext[AgentDepsT]) -> Generator[None]:
        """Give a model unit the instrumented request's policy when it runs outside the context that opened it.

        The `chat` span's policy is a context variable, so it reaches a unit that runs in the same process and
        context (DBOS, Prefect) by itself. A unit that doesn't (a Temporal activity) starts without one, and
        spans opened inside the model's request -- a decision model's `decide` -- would be dropped. There it is
        rebuilt from the agent's own instrumentation, the same resolution the run opened `chat` with, and tagged
        with the unit's current span, the engine's span for the unit in the request's trace. With no recording span
        to tag, nothing ties the unit to the request's trace, so none is installed and nothing is emitted.

        Content is exported only when the run that opened `chat` asked for it too: `ctx.trace_include_content`
        crossed the boundary with the run, while the agent's settings here are the worker's own resolution, which
        can differ, for example when the worker process instruments differently from the one that started the run.
        """
        if open_request_policy() is not None:
            yield
            return
        assert self._agent is not None, 'a model unit only runs for a bound agent'
        settings = agent_instrumentation_settings(self._agent)
        span = get_current_span()
        policy = (
            ContentPolicy(span, settings.include_content and ctx.trace_include_content, settings.tracer)
            if settings is not None and span.is_recording()
            else None
        )
        with request_policy_scope(policy):
            yield

    def _build_resolve_tool_config(self, base_config: Any) -> Callable[[ToolsetTool[Any] | None, str], ToolConfig]:
        """Build the per-tool config resolver from declarative fields (metadata key + polarity)."""
        metadata_key = self.engine_spec.tool_config_key

        def resolve(tool: ToolsetTool[Any] | None, tool_name: str) -> ToolConfig:
            if metadata_key is None:
                # An engine that declares no config key takes no per-tool config at all, so tool
                # metadata is not consulted. The one per-tool opt-out such an engine still honors is the
                # typed `ToolDefinition.durable` field, which `_runs_outside_durable_unit` checks before
                # this resolver runs. Collapsing `None` to `''` here would instead read the
                # empty-string key, letting `metadata={'': False}` opt a tool out of its durable
                # unit -- un-checkpointing the call and shifting the recorded unit sequence, which
                # is exactly what DBOS's "tool metadata is ignored" contract exists to prevent.
                return self._normalize_unit_config(base_config)

            config = resolve_tool_durable_config(
                tool,
                tool_name,
                {},
                metadata_key=metadata_key,
                config_type_label=f'{self.engine_name} durable config',
            )
            if config is False:
                # `fallback_config` is deliberately empty above, so `False` can only come from a
                # concrete tool: its engine metadata key, or its typed `durable=False` field.
                assert tool is not None
                return False
            if not config:
                return self._normalize_unit_config(base_config)
            combined: dict[str, Any] = {}
            if base_config:
                combined.update(base_config)
            combined.update(config)
            return self._normalize_unit_config(combined)

        return resolve

    def _durable_opts_out(self, tool: ToolsetTool[Any] | None) -> bool:
        """Whether the tool's `durable=False` is set and not overridden by the engine's own metadata key."""
        return tool is not None and opts_out_of_durable_unit(
            tool.tool_def.durable, tool.tool_def.metadata, engine_key=self.engine_spec.tool_config_key
        )

    def _runs_outside_durable_unit(self, tool: ToolsetTool[Any] | None, tool_name: str) -> bool:
        """Whether a function tool's `durable=False` runs it outside the durable unit.

        The field wins over the engine backend's per-tool config. Every engine built on this base applies the
        same rule to the function tools it wraps: only async ones can opt out. An engine that doesn't wrap
        function tools, such as DBOS, already runs them in workflow code and never reads the field for them.
        """
        if not self._durable_opts_out(tool):
            return False
        if not (isinstance(tool, FunctionToolsetTool) and tool.is_async):
            raise UserError(
                f'Tool {tool_name!r} has `durable=False`, but only async tools can run outside a '
                f"durable {self.durable_unit_noun}: a non-async tool runs in a thread, which some engines' workflow "
                'code cannot use. Make the tool function async instead.'
            )
        return True

    def _refuse_durable_opt_out(self, tool: ToolsetTool[Any] | None, tool_name: str) -> None:
        """Raise if an MCP or dynamic toolset tool asks to run outside its durable unit with `durable=False`."""
        if self._durable_opts_out(tool):
            raise UserError(
                f'Tool {tool_name!r} has `durable=False`, but only function tools can run outside a '
                f'durable {self.durable_unit_noun}: MCP and dynamic toolset tools may perform I/O. Remove the '
                'setting, or move the tool to a static `FunctionToolset`.'
            )

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        """Wait for external events with `external_event_waiter`, wait with `durable_sleep`, and force sequential tool execution when required by a sequence-keyed durable engine.

        Without a waiter from `external_event_waiter`, a wait for an external event is refused with a `UserError`,
        unless the code around the run already installed one with `external_event_scope`.
        """
        if not self.in_durable_context:
            return await handler()
        agent = self._agent
        # Register the container sleep when the engine has a durable timer, and also when it has none but no
        # sleeper is registered yet: an engine whose loop records plain sleeps (the default `durable_sleep` is a
        # plain sleep) must still record the wait, and a sleeper registered with `Agent.using_sleep` wins.
        has_timer = type(self).durable_sleep is not BaseDurabilityCapability.durable_sleep
        sleep_scope = set_agent_graph_sleep(partial(self._sleep_in_container, ctx.run_id), replace=has_timer)
        waiter = self.external_event_waiter()
        waiter_scope = (
            external_event_scope(waiter)
            if waiter is not None
            else _refuse_unsupported_external_events(self.engine_name)
        )
        scope = self._run_scope(ctx)
        try:
            with waiter_scope, sleep_scope:
                if not self.engine_spec.sequential_tools_in_durable_context or agent is None:
                    return await handler()
                with agent.parallel_tool_call_execution_mode('sequential'):
                    return await handler()
        finally:
            self._tool_call_executions.pop(scope, None)
            self._dispatched_tool_calls.pop(scope, None)
            self._unit_counts.pop(scope, None)
            self._undispatched_runs.discard(scope)

    def _run_scope(self, ctx: RunContext[AgentDepsT]) -> Hashable:
        """What tells this durable run apart from the others the capability runs, for its per-run state.

        The run ID, which an engine whose containers can each run a run with the same explicit ID qualifies with the
        container's.
        """
        return ctx.run_id

    async def dispatch_concurrent_unit(self, ctx: RunContext[AgentDepsT], key: str) -> UnitRunner | None:
        """Name the durable units of work that will run alongside other work of the run, at the point it's dispatched.

        On an engine that identifies each recorded unit by the order units start in, concurrent work could start its
        units in another order on recovery and read another unit's recorded result
        (https://github.com/pydantic/pydantic-ai/issues/14500). Such an engine scopes the units under `key`, which must
        name the work the same way on every execution of the run, and overrides `can_scope_concurrent_units`. Call
        this from the run's own code in the order the work is dispatched, before it starts, and run the work with the
        runner it returns, or as usual when it returns `None`, as it does here: where nothing needs a unit.
        """
        return None

    async def can_scope_concurrent_units(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether work run through `dispatch_concurrent_unit` keeps its own recorded results on recovery.

        Not on an engine that identifies recorded units by start order unless it overrides this along with
        `dispatch_concurrent_unit`. Where it can't, such as on AWS Lambda, work must not run alongside other work.
        """
        return not self.engine_spec.steps_identified_by_start_order

    def next_concurrent_unit_key(self, ctx: RunContext[AgentDepsT], kind: str) -> str:
        """A key for `dispatch_concurrent_unit` naming the next unit of `kind` in the run.

        Each call takes the next key for `kind`, so call it once per unit, from the run's own code, in dispatch order.
        """
        counts = self._unit_counts.setdefault(self._run_scope(ctx), Counter())
        index = counts[kind]
        counts[kind] += 1
        return _unit_key(kind, ctx.run_id, index)

    async def before_node_run(
        self, ctx: RunContext[AgentDepsT], *, node: AgentNode[AgentDepsT]
    ) -> AgentNode[AgentDepsT]:
        """Dispatch, in call order, each tool call of a response that runs alongside the response's other calls."""
        self._undispatched_runs.discard(self._run_scope(ctx))
        if not isinstance(node, CallToolsNode) or not self.in_durable_context:
            return node
        manager = ctx.tool_manager
        if manager is None or manager.tools is None:
            # A run resumed with deferred tool results gets here before its tools are prepared for the step, so
            # `prepare_tools` runs them one at a time instead.
            self._undispatched_runs.add(self._run_scope(ctx))
            return node
        if manager.get_parallel_execution_mode() == 'sequential' or not self.isolates_tool_calls(ctx):
            return node
        concurrent = [
            (call, tool_def)
            for call in node.model_response.tool_calls
            if (tool_def := manager.get_tool_def(call.tool_name)) is not None
            # An approval-required tool can be approved inline and run with the others.
            and tool_def.kind in ('function', 'unapproved')
            and not tool_def.sequential
        ]
        if len(concurrent) > 1:
            await self._dispatch_response_calls(ctx, concurrent)
        return node

    async def _dispatch_response_calls(
        self, ctx: RunContext[AgentDepsT], concurrent: list[tuple[ToolCallPart, ToolDefinition]]
    ) -> None:
        """Dispatch the calls of a response that run alongside each other, in call order.

        A tool that already has units of its own runs as it is. Each occurrence of a call ID gets a runner of its own.
        """
        occurrences: Counter[str] = Counter()
        runners = self._dispatched_tool_calls.setdefault(self._run_scope(ctx), {})
        for call, tool_def in concurrent:
            occurrences[call.tool_call_id] += 1
            dispatched = runners.setdefault((ctx.run_step, call.tool_call_id), deque())
            if self._has_own_units(tool_def) or len(dispatched) >= occurrences[call.tool_call_id]:
                continue
            if (runner := await self.dispatch_concurrent_unit(ctx, self._tool_call_key(ctx, call))) is not None:
                dispatched.append(runner)

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """Run tools that can't be dispatched as units one at a time where tool calls are isolated.

        That's every tool of a run resumed before its calls could be dispatched, and a `durable=False` tool, which
        runs in the run's own container.
        """
        if not self.in_durable_context or not self.isolates_tool_calls(ctx):
            return tool_defs
        resumed = self._run_scope(ctx) in self._undispatched_runs
        return [
            replace(tool_def, sequential=True) if resumed or tool_def.durable is False else tool_def
            for tool_def in tool_defs
        ]

    async def prepare_output_tools(
        self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        """Run output tools one at a time where tool calls are isolated: they aren't dispatched as units."""
        if not self.in_durable_context or not self.isolates_tool_calls(ctx):
            return tool_defs
        return [replace(tool_def, sequential=True) for tool_def in tool_defs]

    def isolates_tool_calls(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether the run dispatches tool calls that run alongside each other as units of their own.

        An engine that scopes units overrides this to opt in, in a durable context. Its run's concurrent function and
        approval-required tool calls are then dispatched as units; output tools, `durable=False` tools and the calls a
        tool makes itself, such as `CodeMode`'s, run one at a time. Here, they run as they always have.
        """
        return False

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Run a dispatched tool call with the runner it got.

        A call a tool of the same run makes itself, such as `CodeMode`'s, isn't dispatched as a unit and doesn't take a
        runner dispatched for a call of the response with the same ID; where the run isolates tool calls, such calls
        run one at a time. Another agent run started inside a tool isn't affected.
        """
        if ctx.run_id is not None and _executing_tool_call.get() == ctx.run_id:
            return await handler(args)
        dispatched = self._dispatched_tool_calls.get(self._run_scope(ctx), {}).get((ctx.run_step, call.tool_call_id))
        token = _executing_tool_call.set(ctx.run_id)
        try:
            with run_tool_calls_sequentially(ctx.run_id) if self.isolates_tool_calls(ctx) else nullcontext():
                if not dispatched:
                    return await handler(args)
                return await self._run_dispatched_tool_call(ctx, dispatched.popleft(), lambda: handler(args))
        finally:
            _executing_tool_call.reset(token)

    async def _run_dispatched_tool_call(
        self, ctx: RunContext[AgentDepsT], run: UnitRunner, body: Callable[[], Awaitable[Any]]
    ) -> Any:
        """Run a dispatched tool call's `body`, with `ctx` the call's own; an engine that records results wraps it."""
        return await run(body)

    def _has_own_units(self, tool_def: ToolDefinition) -> bool:
        """Whether the engine already scopes the units of the tool's calls to each call."""
        return False

    def _tool_call_key(self, ctx: RunContext[AgentDepsT], call: ToolCallPart) -> str:
        """The key naming the next execution of `call` for `dispatch_concurrent_unit`."""
        # A capability can execute a tool call more than once, and each execution gets its own key.
        executions = self._tool_call_executions.setdefault(self._run_scope(ctx), Counter())
        execution = executions[(ctx.run_step, call.tool_call_id)]
        executions[(ctx.run_step, call.tool_call_id)] += 1
        return _unit_key('tool', ctx.run_id, ctx.run_step, execution, call.tool_call_id)

    async def durable_sleep(self, seconds: float) -> None:
        """Wait `seconds` in the durable container, for a delay the agent graph makes during a run.

        The agent graph waits between polls of a model's server-side job, such as an OpenAI background response or a
        batch submitted by `BatchModelRequests`, which can take hours. Override this with the engine's durable timer,
        so that the wait holds no process, and a recovered run doesn't wait again through time that already passed.
        An engine whose timer suspends the container by raising lists that error in
        `DurabilityEngineSpec.control_flow_error_types`.

        It's only called in container code: in a durable unit's body, the wait is a plain `anyio.sleep`. On an engine
        that lists `control_flow_error_types`, so is a wait in a nested agent run that inherited it, such as one in a
        tool: that run's model requests aren't recorded, so a container woken from a suspension would make them again.
        A nested run with a durability capability of its own waits with that capability's `durable_sleep`.

        An engine without a durable timer doesn't override it, and its waits stay plain sleeps in the container's
        process: the process has to stay up for a wait, and a recovered run waits it again. The default implementation
        is that plain sleep.
        """
        await anyio.sleep(max(seconds, 0))  # workflow-nondeterminism-ok: the default without a durable timer

    def external_event_waiter(self) -> ExternalEventWaiter | None:
        """The waiter that records a run's waits for an external event, such as an approval or an answer, or `None`.

        [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event] waits through it in the
        durable container, as [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] does for a
        handler that takes a resume token. Override this to return the engine's
        [`ExternalEventWaiter`][pydantic_ai.external_events.ExternalEventWaiter], which records the wait and suspends
        the run until the token is resolved. `wrap_run` installs it for each run with
        [`external_event_scope`][pydantic_ai.external_events.external_event_scope], and
        [`RunDurability.waits_for_external_events`][pydantic_ai.tools.RunDurability.waits_for_external_events] reports
        whether it returns one. It's only called in container code, and may be called more than once per run, so
        build the waiter without side effects.

        The default `None` refuses the wait with a [`UserError`][pydantic_ai.exceptions.UserError]: a wait in process
        would not be recorded, so a replay would ask again and could get a different answer than the one the run
        already acted on.
        """
        return None

    async def _sleep_in_container(self, run_id: str | None, seconds: float) -> None:
        """The agent graph's sleep for the run `run_id`: `durable_sleep` in container code, a plain sleep in a unit.

        Another run that inherited this sleep, such as a nested agent run in a tool, waits with a plain sleep too if
        `durable_sleep` suspends the container: its model requests aren't recorded, so a container woken from the
        suspension would make them again, and suspend again.
        """
        current = get_current_run_context()
        other_run = current is not None and current.run_id != run_id
        if in_durable_unit() or (other_run and self.engine_spec.control_flow_error_types):
            await anyio.sleep(max(seconds, 0))  # workflow-nondeterminism-ok: not this run's container code
            return
        try:
            await self.durable_sleep(seconds)
        except self.engine_spec.control_flow_error_types as error:
            mark_run_suspended(error)
            raise

    def _normalize_unit_config(self, config: Any) -> Any:
        """Post-process a resolved config (e.g. Prefect/Temporal ensure non-retryable errors)."""
        return config

    def _unwrap_tool_result(self, payload: CallToolResult) -> Any:
        """Turn a recorded tool payload back into a value/exception (control-flow-as-values seam).

        `tool_call_result_upgrade_lenient` engines (Prefect cache, DBOS/Lambda recovery) also
        accept raw pre-value-wrapping recordings; strict journal engines assert the wire shape.
        """
        if self.engine_spec.tool_call_result_upgrade_lenient:
            return unwrap_recorded_tool_call_result(payload)
        return unwrap_tool_call_result(payload)

    async def _recorded_tool_result(
        self,
        payload: CallToolResult,
        ctx: RunContext[AgentDepsT],
        *,
        run_here: set[str],
        usage_objects: dict[str, RunUsage] | None = None,
    ) -> Any:
        """Apply what a tool call's unit enqueued, emitted and used to the run, then unwrap its recorded result.

        `run_here` holds the unit body executions that ran in this process during the call, whose events
        already reached the run live. `usage_objects` holds the `RunUsage` object each such body noted;
        a body that ran on this run's own object already counted its usage there.
        """
        effects = tool_call_side_effects(payload)
        await apply_unit_side_effects(ctx, effects, run_here=run_here)
        if (
            effects is not None
            and effects.usage is not None
            and not self._ran_on_live_usage(usage_objects, effects.execution_id, ctx)
            and self._usage_stamp_matches(effects.usage_flow_run_id)
            and await self._unit_usage_patched(ctx)
        ):
            # Not `record_usage`: like an in-process delegate's usage, it counts towards the run's totals without
            # being what this run's own span reports. Adjusting it credits any unit still running on this
            # object, so that unit leaves the applied change out of its own record. The next model request
            # checks the limits, as in a plain run.
            _usage_attribution.adjust_usage(ctx.usage, effects.usage)
        if (usage_delta := tool_call_usage_delta(payload)) is not None and self._rolls_up_child_workflow_usage():
            _usage_attribution.adjust_usage(ctx.usage, usage_delta)
            # Runs recorded before the unit-usage patch checked the limits here, as they arrive; patched runs
            # leave the check to the next model request, as in a plain run.
            if ctx.usage_limits is not None and not await self._unit_usage_patched(ctx):  # pragma: no branch
                ctx.usage_limits.check_tokens(ctx.usage)
                ctx.usage_limits.check_cost(ctx.usage, warn_if_cost_unavailable=False)
        return self._unwrap_tool_result(payload)

    def durable_traits(self) -> DurableTraits:
        return DurableTraits(replay_patches=(UNIT_USAGE_PATCH,))

    def _needs_replay_patch(self, ctx: RunContext[AgentDepsT], patch_id: str) -> bool:
        # Asked before `for_run`, so it must rest on the agent's bound configuration alone: bound operations,
        # construction toolsets this engine wraps in units, tool calls this engine dispatches as units, and
        # delegates running as child workflows, whose recorded usage merges into the run. A run that can need
        # none of that asks no marker and records no step for it.
        if patch_id != UNIT_USAGE_PATCH:
            return True
        if self._bound_capability_operations or self.isolates_tool_calls(ctx):
            return True
        agent = ctx.agent if ctx.agent is not None else self._agent
        if agent is None:
            return True
        key = self._child_workflow_key()
        if key is not None:
            selects_child_capability: list[bool] = []
            agent.root_capability.apply(
                lambda capability: selects_child_capability.append(capability_selects_child_workflow(capability, key))
            )
            if any(selects_child_capability):
                return True
        kinds = self._unit_usage_toolset_kinds(agent, key)
        if kinds is None:
            return True
        if (wrapper_kinds := self._wrapper_toolset_kinds(key)) is None:
            return True
        return bool((kinds | wrapper_kinds) & self.engine_spec.wrapped_toolset_kinds)

    def _wrapper_toolset_kinds(self, key: str | None) -> set[str] | None:
        """Kinds of leaves capabilities add via `get_wrapper_toolset`, or `None` when one selects a child workflow.

        Registered when the agent bound, before any run asks its replay patches. Empty on engines that do
        not record wrapper leaves: there their tools run inline, outside durable units, so no unit records
        usage for the patch to apply.
        """
        if not self._records_wrapper_toolset_leaves:
            return set()
        kinds: set[str] = set()
        for ts_id in self._wrapper_toolset_leaf_ids:
            leaf = self._toolsets_by_id[ts_id].wrapped
            if isinstance(leaf, FunctionToolset) and key is not None and toolset_selects_child_workflow(leaf, key):
                return None
            if (kind := _unit_usage_leaf_kind(leaf, key)) is not None:
                kinds.add(kind)
        return kinds

    def _unit_usage_toolset_kinds(self, agent: AbstractAgent[Any, Any], key: str | None) -> set[str] | None:
        """Construction-toolset kinds needing the patch, or `None` when a leaf runs as a child workflow."""
        kinds: set[str] = set()
        for toolset in construction_toolsets(agent):
            for leaf in _toolset_leaves(toolset):
                if isinstance(leaf, FunctionToolset) and key is not None and toolset_selects_child_workflow(leaf, key):
                    return None
                if (kind := _unit_usage_leaf_kind(leaf, key)) is not None:
                    kinds.add(kind)
        return kinds

    async def _unit_usage_patched(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether this run applies the usage its durable units recorded.

        The answer the run recorded at its start (see `durable_traits`): on engines whose probe records a
        step, asking again mid-run could race another step starting, so a run that never asked at its start
        takes the unpatched path. Engines whose probe records nothing may still ask.
        """
        if (stored := stored_replay_patched(ctx, UNIT_USAGE_PATCH)) is not None:
            return stored
        if self._may_reask_unit_usage_patch():
            return await replay_patched(ctx, UNIT_USAGE_PATCH)
        return False

    def _may_reask_unit_usage_patch(self) -> bool:
        """Whether asking the unit-usage patch again mid-run records nothing on this engine."""
        return False

    def _child_workflow_key(self) -> str | None:
        """The tool metadata key selecting this engine's child workflows, if it has them."""
        return None

    def _unit_includes_unrecorded(self, caller_ctx: RunContext[Any], durable_ctx: RunContext[Any]) -> bool:
        """Whether a unit on `durable_ctx` may claim the change to its usage that nobody recorded.

        Only when its usage is not the caller's live object: where the container collects unit usage
        objects and the unit's object is the caller's own, a neighbour's direct write would land in this
        unit's record. A unit on its own copy — another worker, or a rebuilt context — has no neighbour.
        """
        return not (unit_usage_scope_active() and durable_ctx.__dict__.get('usage') is caller_ctx.__dict__.get('usage'))

    def _ran_on_live_usage(
        self, usage_objects: dict[str, RunUsage] | None, execution_id: str | None, ctx: RunContext[Any]
    ) -> bool:
        """Whether the unit whose result is applied ran on this run's own `ctx.usage` object.

        `usage_objects` holds the object each unit body that ran here noted, by execution; a body on
        another worker or a replayed result noted nothing and so is never the live object.
        """
        if usage_objects is None:
            return False
        if execution_id is not None:
            return usage_objects.get(execution_id) is ctx.usage
        return any(usage is ctx.usage for usage in usage_objects.values())

    def _current_usage_flow_run_id(self) -> str | None:
        """The flow run whose cached units' recorded usage this run may apply, if one stamps it."""
        return None

    def _usage_stamp_matches(self, flow_run_id: str | None) -> bool:
        """Whether recorded usage stamped with `flow_run_id` was spent by this run's own flow run."""
        return flow_run_id is None or flow_run_id == self._current_usage_flow_run_id()

    async def _patched(self, patch_id: str) -> bool:
        """Whether this run takes the code path a change identified by `patch_id` introduced.

        For a change to what a run records, like a durable unit added or removed: a run the engine recorded before
        the change returns `False` and keeps its old path, so its replay finds its recorded results where it
        recorded them. A run that starts on code with the change, or that got past the point where this was first
        asked, returns `True`. The answer is deterministic on replay, and the engine records it as its own
        versioning does, so the first call for a `patch_id` must come at the same point of the run every time and
        not race other durable units.

        Called in workflow code only: capabilities ask through `pydantic_ai.durable_exec._patches.replay_patched`,
        which answers `True` anywhere else without calling this. Async because some engines, like DBOS, can only
        look up a recorded marker asynchronously from workflow code.

        Engines with no deterministic way to tell a run recorded before the change apart answer `True`.
        """
        return True

    def _rolls_up_child_workflow_usage(self) -> bool:
        """Whether the run adds the usage a tool call's child workflow recorded to its own.

        Engines with child workflows override this with their patch marker, so a history recorded before the
        roll-up replays without it.
        """
        # Only the engines with child workflows record a usage delta, and they override this.
        return False  # pragma: no cover

    @contextmanager
    def _tool_call_payload_errors(self, tool_name: str) -> Generator[None]:
        """Map engine-specific failures while dispatching a tool call."""
        yield

    @contextmanager
    def _tool_run_context_scope(self, ctx: RunContext[AgentDepsT]) -> Generator[RunContext[AgentDepsT]]:
        """Install the durable run-context policy used by common tool handlers."""
        with self._durable_run_context_scope(ctx) as durable_ctx, tool_function_scope():
            yield durable_ctx

    def _bind_validate_tool_arguments_operation(
        self,
        backend: DurableOperationBackend[Any],
        toolset: FunctionToolset[AgentDepsT] | DynamicToolset[AgentDepsT],
        kind: Literal['function', 'dynamic'],
    ) -> Any:
        """Bind the single shared tool-argument-validation declaration."""
        toolset_id = cast(str, toolset.id)
        parameter_transport: Any
        cache_identity: Any
        if kind == 'function':
            function_toolset = cast(FunctionToolset[AgentDepsT], toolset)
            parameter_transport = backend.parameter_transports.function_call(function_toolset)
            cache_identity = _FunctionCallToolCacheIdentity()
        else:
            dynamic_toolset = cast(DynamicToolset[AgentDepsT], toolset)
            parameter_transport = backend.parameter_transports.dynamic_call(dynamic_toolset)
            cache_identity = _DynamicCallToolCacheIdentity()

        async def handler(params: ToolsetCallToolParams | DynamicToolsetCallToolParams) -> CallToolResult:
            if isinstance(params, ToolsetCallToolParams):
                function_params = await backend.parameter_transports.prepare_function_call(
                    cast(FunctionToolset[AgentDepsT], toolset), params
                )
                assert function_params.tool is not None
                with self._tool_run_context_scope(function_params.ctx) as durable_ctx:
                    return await record_tool_call_result(
                        run_args_validator(function_params.tool, function_params.tool_args, durable_ctx)
                    )
            with self._tool_run_context_scope(params.ctx) as durable_ctx:
                return await record_tool_call_result(
                    validate_dynamic_tool_args(
                        cast(DynamicToolset[AgentDepsT], toolset),
                        params.name,
                        params.tool_args,
                        durable_ctx,
                        tool_def=params.tool_def,
                        discovered_fingerprint=params.discovered_fingerprint,
                    )
                )

        return backend.bind(
            DurableOperation(
                operation_id=ToolsetValidateToolArgumentsId(kind, toolset_id=toolset_id),
                handler=handler,
                parameter_transport=parameter_transport,
                cache_identity=cache_identity,
                result_codec=self._typed_result_codec(CallToolResult),
                config_role='tool',
                invocation_label=lambda params: params.name,
            )
        )

    def _mcp_discovery_registrations(
        self, get_tools: object, get_instructions: object | None
    ) -> list[Callable[..., Any]]:
        return [
            *self._bound_operation_registrations(get_tools),
            *(self._bound_operation_registrations(get_instructions) if get_instructions is not None else []),
        ]

    def _bound_operation_registrations(self, *operations: object) -> list[Callable[..., Any]]:
        """Return engine registrations contributed by bound operations, if any."""
        return []

    def _toolset_in_durable_context(self) -> bool:
        """Whether durable toolset operations should use their durable boundary."""
        return self.in_durable_context

    def _wrap_leaf_toolset(self, ts: AbstractToolset[AgentDepsT]) -> WrapperToolset[AgentDepsT] | None:
        """Base-owned dispatch: build the right `Durable*Toolset` for a leaf toolset kind.

        Consults `engine_spec.wrapped_toolset_kinds` (DBOS omits `'function'`) and
        `engine_spec.toolset_lifecycles`. The
        operation closures dispatch through the backend, so the codec + control-flow-value wrapping
        + upgrade-lenient decoding are all framework-owned; the engine only supplies the primitive.
        """
        if isinstance(ts, FunctionToolset):
            if 'function' not in self.engine_spec.wrapped_toolset_kinds:
                return None
            return self._build_function_toolset(ts)
        if isinstance(ts, DynamicToolset):
            if 'dynamic' not in self.engine_spec.wrapped_toolset_kinds:
                return None
            return self._build_dynamic_toolset(ts)
        try:
            from pydantic_ai.mcp import MCPToolset
        except ImportError:  # pragma: no cover
            return None
        if isinstance(ts, MCPToolset):
            if 'mcp' not in self.engine_spec.wrapped_toolset_kinds:
                return None
            return self._build_mcp_toolset(ts)
        return self._wrap_other_leaf_toolset(ts)

    def _wrap_other_leaf_toolset(self, ts: AbstractToolset[AgentDepsT]) -> WrapperToolset[AgentDepsT] | None:
        """Wrap an engine-specific leaf toolset not handled by the built-in kind dispatch."""
        return None

    def _build_function_toolset(self, toolset: FunctionToolset[AgentDepsT]) -> DurableFunctionToolset[AgentDepsT]:
        base_config = self._toolset_operation_config('function', cast(str, toolset.id))

        async def call_tool_handler(params: ToolsetCallToolParams) -> CallToolResult:
            params = await backend.parameter_transports.prepare_function_call(toolset, params)
            assert params.tool is not None
            with self._tool_run_context_scope(params.ctx) as durable_ctx:
                return await record_tool_call_result(
                    toolset.call_tool(params.name, params.tool_args, durable_ctx, params.tool),
                    durable_ctx.__dict__.get('usage'),
                    include_unrecorded=self._unit_includes_unrecorded(params.ctx, durable_ctx),
                )

        backend = self.get_durable_operation_backend()
        operation = DurableOperation(
            operation_id=ToolsetCallToolId('function', toolset_id=cast(str, toolset.id)),
            handler=call_tool_handler,
            parameter_transport=backend.parameter_transports.function_call(toolset),
            cache_identity=_FunctionCallToolCacheIdentity(),
            result_codec=self._typed_result_codec(CallToolResult),
            config_role='tool',
            invocation_label=lambda params: params.name,
        )
        call_tool = backend.bind(operation)
        validate_args = self._bind_validate_tool_arguments_operation(backend, toolset, 'function')

        def resolve_tool_config(tool: ToolsetTool[Any] | None, tool_name: str) -> ToolConfig:
            if self._runs_outside_durable_unit(tool, tool_name):
                return False
            return backend.config_for_tool(operation, tool=tool, tool_name=tool_name)

        def resolve_validation_config(tool: ToolsetTool[Any] | None, tool_name: str) -> ToolConfig:
            if self._runs_outside_durable_unit(tool, tool_name):
                return False
            return backend.config_for_tool(validate_args.operation, tool=tool, tool_name=tool_name)

        async def call_tool_operation(
            name: str,
            tool_args: dict[str, Any],
            *,
            ctx: RunContext[AgentDepsT],
            tool: ToolsetTool[AgentDepsT],
            config: Any,
        ) -> Any:
            tool_args = dump_function_call_args(backend.parameter_transports, toolset, tool, tool_args)
            with (
                self._tool_call_payload_errors(name),
                unit_bodies_run_here() as run_here,
                unit_usage_objects() as usage_objects,
            ):
                payload = await call_tool(
                    ToolsetCallToolParams(name, tool_args=tool_args, ctx=ctx, tool=tool), config=config
                )
            return await self._recorded_tool_result(payload, ctx, run_here=run_here, usage_objects=usage_objects)

        async def validate_args_operation(
            name: str,
            tool_args: dict[str, Any],
            *,
            ctx: RunContext[AgentDepsT],
            tool: ToolsetTool[AgentDepsT],
            config: Any,
        ) -> None:
            tool_args = dump_function_call_args(backend.parameter_transports, toolset, tool, tool_args)
            with self._tool_call_payload_errors(name), unit_bodies_run_here() as run_here:
                payload = await validate_args(
                    ToolsetCallToolParams(name, tool_args=tool_args, ctx=ctx, tool=tool), config=config
                )
            await self._recorded_tool_result(payload, ctx, run_here=run_here)

        return DurableFunctionToolset(
            toolset,
            in_durable_context=self._toolset_in_durable_context,
            call_tool_operation=call_tool_operation,
            validate_args_operation=validate_args_operation,
            resolve_tool_config=resolve_tool_config,
            resolve_validation_config=resolve_validation_config,
            lifecycle=self.engine_spec.toolset_lifecycles['function'],
            durable_registrations=self._bound_operation_registrations(call_tool, validate_args),
            durable_config=base_config,
            listing_in_durable_context=partial(self._function_tools_listing_in_durable_context, toolset),
        )

    def _function_tools_listing_in_durable_context(
        self, toolset: FunctionToolset[AgentDepsT]
    ) -> AbstractContextManager[None]:
        """The scope a wrapped `FunctionToolset` lists its tools in, inside the durable context."""
        return nullcontext()

    def _build_dynamic_toolset(self, toolset: DynamicToolset[AgentDepsT]) -> DurableDynamicToolset[AgentDepsT]:
        base_config = self._toolset_operation_config('dynamic', cast(str, toolset.id))

        async def get_tools_handler(params: ToolsetGetToolsParams) -> DynamicToolsResult:
            with self._tool_run_context_scope(params.ctx) as durable_ctx:
                return await get_dynamic_tools(toolset, durable_ctx)

        async def call_tool_handler(params: DynamicToolsetCallToolParams) -> CallToolResult:
            with self._tool_run_context_scope(params.ctx) as durable_ctx:
                return await record_tool_call_result(
                    call_dynamic_tool(
                        toolset,
                        params.name,
                        params.tool_args,
                        durable_ctx,
                        tool_def=params.tool_def,
                        discovered_fingerprint=params.discovered_fingerprint,
                    ),
                    durable_ctx.__dict__.get('usage'),
                    include_unrecorded=self._unit_includes_unrecorded(params.ctx, durable_ctx),
                )

        backend = self.get_durable_operation_backend()
        get_tools = backend.bind(
            DurableOperation(
                operation_id=ToolsetGetToolsId('dynamic', toolset_id=cast(str, toolset.id)),
                handler=get_tools_handler,
                parameter_transport=backend.parameter_transports.dynamic_get_tools(toolset),
                cache_identity=_GetToolsCacheIdentity(),
                result_codec=self._typed_result_codec(DynamicToolsResult),
                config_role='tool',
            )
        )
        call_operation = DurableOperation(
            operation_id=ToolsetCallToolId('dynamic', toolset_id=cast(str, toolset.id)),
            handler=call_tool_handler,
            parameter_transport=backend.parameter_transports.dynamic_call(toolset),
            cache_identity=_DynamicCallToolCacheIdentity(),
            result_codec=self._typed_result_codec(CallToolResult),
            config_role='tool',
            invocation_label=lambda params: params.name,
        )
        call_tool = backend.bind(call_operation)
        validate_args = self._bind_validate_tool_arguments_operation(backend, toolset, 'dynamic')

        def resolve_tool_config(tool: ToolsetTool[Any] | None, tool_name: str) -> ToolConfig:
            self._refuse_durable_opt_out(tool, tool_name)
            return backend.config_for_tool(call_operation, tool=tool, tool_name=tool_name)

        def resolve_validation_config(tool: ToolsetTool[Any] | None, tool_name: str) -> ToolConfig:
            self._refuse_durable_opt_out(tool, tool_name)
            return backend.config_for_tool(validate_args.operation, tool=tool, tool_name=tool_name)

        async def get_tools_operation(ctx: RunContext[AgentDepsT]) -> DynamicToolsResult:
            if not self.engine_spec.journal_discovery:
                return await get_dynamic_tools(toolset, ctx)

            return await get_tools(ToolsetGetToolsParams(ctx), config=base_config)

        async def call_tool_operation(
            name: str,
            tool_args: dict[str, Any],
            *,
            ctx: RunContext[AgentDepsT],
            tool: ToolsetTool[AgentDepsT],
            config: Any,
        ) -> Any:
            with (
                self._tool_call_payload_errors(name),
                unit_bodies_run_here() as run_here,
                unit_usage_objects() as usage_objects,
            ):
                payload = await call_tool(
                    DynamicToolsetCallToolParams(
                        name,
                        tool_args=tool_args,
                        ctx=ctx,
                        tool_def=tool.tool_def,
                        discovered_fingerprint=discovered_fingerprint_of(tool),
                    ),
                    config=config,
                )
            return await self._recorded_tool_result(payload, ctx, run_here=run_here, usage_objects=usage_objects)

        async def validate_args_operation(
            name: str,
            tool_args: dict[str, Any],
            *,
            ctx: RunContext[AgentDepsT],
            tool: ToolsetTool[AgentDepsT],
            config: Any,
        ) -> None:
            with self._tool_call_payload_errors(name), unit_bodies_run_here() as run_here:
                payload = await validate_args(
                    DynamicToolsetCallToolParams(
                        name,
                        tool_args=tool_args,
                        ctx=ctx,
                        tool_def=tool.tool_def,
                        discovered_fingerprint=discovered_fingerprint_of(tool),
                    ),
                    config=config,
                )
            await self._recorded_tool_result(payload, ctx, run_here=run_here)

        return DurableDynamicToolset(
            toolset,
            in_durable_context=self._toolset_in_durable_context,
            get_tools_operation=get_tools_operation,
            call_tool_operation=call_tool_operation,
            validate_args_operation=validate_args_operation,
            resolve_tool_config=resolve_tool_config,
            resolve_validation_config=resolve_validation_config,
            lifecycle=self.engine_spec.toolset_lifecycles['dynamic'],
            # Identity transports hand every unit the run's own `RunContext`, so the units reach a
            # toolset the run holds. Transports that carry the context in another form mean the
            # units run elsewhere and resolve their own.
            units_share_run_context=all(
                isinstance(operation.parameter_transport, IdentityParameterTransport)
                for operation in (get_tools.operation, call_operation)
            ),
            durable_registrations=self._bound_operation_registrations(get_tools, call_tool, validate_args),
            durable_config=base_config,
        )

    def _build_mcp_toolset(self, toolset: Any) -> DurableMCPToolset[AgentDepsT]:
        base_config = self._toolset_operation_config('mcp', cast(str, toolset.id))
        get_tools_registration_source: object | None = None

        if self.engine_spec.journal_discovery:
            get_tools = self._bind_mcp_get_tools_operation(toolset)
            get_tools_registration_source = get_tools

            async def get_tools_operation(ctx: RunContext[AgentDepsT]) -> dict[str, ToolDefinition]:
                return await get_tools(ToolsetGetToolsParams(ctx), config=base_config)

            registrations = self._bound_operation_registrations(get_tools)
        else:
            get_tools_operation = toolset.get_tools
            registrations = []

        return self._build_mcp_toolset_after_get_tools(
            toolset,
            base_config=base_config,
            get_tools_operation=get_tools_operation,
            get_tools=get_tools_registration_source,
            get_tools_registration=registrations,
        )

    def _bind_mcp_get_tools_operation(self, toolset: Any) -> Any:
        async def get_tools_handler(params: ToolsetGetToolsParams) -> dict[str, ToolDefinition]:
            with self._tool_run_context_scope(params.ctx) as durable_ctx:
                # Discovery is normally the first unit to need the server, so this is usually where
                # the session the run holds gets opened — inside a unit, where the engine retries a
                # failed connection — and it then stays open for the units that follow.
                async with toolset_for_unit(toolset, durable_ctx) as unit_toolset:
                    tools = await unit_toolset.get_tools(durable_ctx)
            return {name: tool.tool_def for name, tool in tools.items()}

        backend = self.get_durable_operation_backend()
        operation = DurableOperation(
            operation_id=ToolsetGetToolsId('mcp', toolset_id=cast(str, toolset.id)),
            handler=get_tools_handler,
            parameter_transport=backend.parameter_transports.get_tools(toolset),
            cache_identity=_GetToolsCacheIdentity(),
            result_codec=self._typed_result_codec(dict[str, ToolDefinition]),
            config_role='tool',
        )
        return backend.bind(operation)

    def _build_mcp_toolset_after_get_tools(
        self,
        toolset: Any,
        *,
        base_config: Any,
        get_tools_operation: Callable[[RunContext[AgentDepsT]], Awaitable[dict[str, ToolDefinition]]],
        get_tools: object | None,
        get_tools_registration: list[Callable[..., Any]],
    ) -> DurableMCPToolset[AgentDepsT]:
        get_instructions = (
            self._bind_mcp_get_instructions_operation(toolset) if self.engine_spec.journal_discovery else None
        )

        async def get_instructions_operation(ctx: RunContext[AgentDepsT]) -> Instructions:
            assert get_instructions is not None
            return await get_instructions(ToolsetGetToolsParams(ctx), config=base_config)

        return self._build_mcp_toolset_after_discovery(
            toolset,
            base_config=base_config,
            get_tools_operation=get_tools_operation,
            get_instructions_operation=get_instructions_operation,
            discovery_registrations=(
                self._mcp_discovery_registrations(get_tools, get_instructions) if get_tools_registration else []
            ),
        )

    def _bind_mcp_get_instructions_operation(self, toolset: Any) -> Any:
        async def get_instructions_handler(params: ToolsetGetToolsParams) -> Instructions:
            with self._durable_run_context_scope(params.ctx) as durable_ctx:
                # A server's instructions are captured during `__aenter__`, so it has to be
                # connected *inside* this unit: an engine whose lifecycle leaves entering to the
                # units would otherwise journal `None` and silently drop the instructions. Entry is
                # refcounted, so reusing the session the run holds — or one the wrapper already
                # entered (`enter-always`/`enter-outside-durable`) — costs nothing.
                async with toolset_for_unit(toolset, durable_ctx) as unit_toolset:
                    return await unit_toolset.get_instructions(durable_ctx)

        backend = self.get_durable_operation_backend()
        operation = DurableOperation(
            operation_id=ToolsetGetInstructionsId(cast(str, toolset.id)),
            handler=get_instructions_handler,
            parameter_transport=backend.parameter_transports.get_instructions(toolset),
            cache_identity=_GetToolsCacheIdentity(),
            result_codec=self._typed_result_codec(Instructions),
            config_role='tool',
        )
        return backend.bind(operation)

    def _build_mcp_toolset_after_discovery(
        self,
        toolset: Any,
        *,
        base_config: Any,
        get_tools_operation: Callable[[RunContext[AgentDepsT]], Awaitable[dict[str, ToolDefinition]]],
        get_instructions_operation: Callable[[RunContext[AgentDepsT]], Awaitable[Instructions]],
        discovery_registrations: list[Callable[..., Any]],
    ) -> DurableMCPToolset[AgentDepsT]:
        async def call_tool_handler(params: ToolsetCallToolParams) -> CallToolResult:
            assert params.tool is not None
            with self._durable_run_context_scope(params.ctx) as durable_ctx:
                async with toolset_for_unit(toolset, durable_ctx) as unit_toolset:
                    return await record_tool_call_result(
                        unit_toolset.call_tool(params.name, params.tool_args, durable_ctx, params.tool),
                        durable_ctx.__dict__.get('usage'),
                        include_unrecorded=self._unit_includes_unrecorded(params.ctx, durable_ctx),
                    )

        backend = self.get_durable_operation_backend()
        call_operation = DurableOperation(
            operation_id=ToolsetCallToolId('mcp', toolset_id=cast(str, toolset.id)),
            handler=call_tool_handler,
            parameter_transport=backend.parameter_transports.mcp_call(toolset),
            cache_identity=_FunctionCallToolCacheIdentity(),
            result_codec=self._typed_result_codec(CallToolResult),
            config_role='tool',
            invocation_label=lambda params: params.name,
        )
        call_tool = backend.bind(call_operation)

        def resolve_tool_config(tool: ToolsetTool[Any] | None, tool_name: str) -> ToolConfig:
            if tool is not None and tool.tool_def.metadata is not None:
                metadata_key = self.engine_spec.tool_config_key or self.engine_name.lower()
                if tool.tool_def.metadata.get(metadata_key) is False:
                    raise UserError(
                        f'{self.engine_name} durable config for MCP tool {tool_name!r} has been explicitly '
                        'set to `False` (durable execution disabled), but MCP tools perform I/O and cannot '
                        f'run outside a durable {self.durable_unit_noun}. Remove the metadata so the call '
                        'stays durable.'
                    )
            self._refuse_durable_opt_out(tool, tool_name)
            return backend.config_for_tool(call_operation, tool=tool, tool_name=tool_name)

        async def call_tool_operation(
            name: str,
            tool_args: dict[str, Any],
            *,
            ctx: RunContext[AgentDepsT],
            tool: ToolsetTool[AgentDepsT],
            config: Any,
        ) -> Any:
            with (
                self._tool_call_payload_errors(name),
                unit_bodies_run_here() as run_here,
                unit_usage_objects() as usage_objects,
            ):
                payload = await call_tool(
                    ToolsetCallToolParams(name, tool_args=tool_args, ctx=ctx, tool=tool), config=config
                )
            return await self._recorded_tool_result(payload, ctx, run_here=run_here, usage_objects=usage_objects)

        return DurableMCPToolset(
            toolset,
            in_durable_context=self._toolset_in_durable_context,
            get_tools_operation=get_tools_operation if self.engine_spec.journal_discovery else None,
            get_instructions_operation=get_instructions_operation if self.engine_spec.journal_discovery else None,
            call_tool_operation=call_tool_operation,
            resolve_tool_config=resolve_tool_config,
            lifecycle=self.engine_spec.toolset_lifecycles['mcp'],
            durable_registrations=[*discovery_registrations, *self._bound_operation_registrations(call_tool)],
            durable_config=base_config,
        )

    async def wrap_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        """Base-owned: assemble a `DurableModel` from four segment executors when in-context.

        Each segment runs its model call through the durable operation backend; the model is
        rebuilt worker-side from `model_id` (`_resolve_model_for_request`). Identical for every
        callable engine -- the only per-engine input is the durable primitive + codec + naming.
        """
        if not self.in_durable_context:
            return await handler(request_context)

        async with AsyncExitStack() as model_scope:
            token = self._request_model_scope.set(model_scope)
            try:
                request_context.model = await self._build_durable_model(ctx, request_context)
                return await handler(request_context)
            finally:
                self._request_model_scope.reset(token)

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Validate the final request and repair durability after an outer hook swaps the model."""
        return await self._ensure_durable_model(ctx, request_context)

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Repair durability for each attempt: another attempt may be on a model a hook asked for.

        [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] swaps in the requested model
        as-is, so without this a fallback or retry attempt would call it inline in workflow code.
        """
        return await self._ensure_durable_model(ctx, request_context)

    async def _ensure_durable_model(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        if not self.in_durable_context:
            return request_context

        self._validate_model_request_parameters(request_context.model_request_parameters)
        model: Model | None = request_context.model
        while model is not None:
            if isinstance(model, DurableModel):
                return request_context
            model = model.wrapped if isinstance(model, WrapperModel) else None

        request_context.model = await self._build_durable_model(ctx, request_context)
        return request_context

    async def _build_durable_model(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> DurableModel:
        """Assemble the base-owned durable model used before and after the before-hook chain."""
        self._validate_model_request_parameters(request_context.model_request_parameters)
        resolved = self._resolved_request_model(request_context.model)
        owned = resolved is not None and not resolved.registered
        model_scope = self._request_model_scope.get()
        assert model_scope is not None
        active_model = await model_scope.enter_async_context(managed_model_scope(request_context.model, owned=owned))
        request_context.model = active_model
        model_id = self._model_id_for_request(ctx, request_context)
        model_name = request_context.model.model_name
        backend = self.get_durable_operation_backend()
        operations = self._bound_model_operations or self._bind_model_operations(
            backend, model_id=model_id, model_name=model_name
        )

        # A request's unit is given the history without what its model drops before a compaction part anyway, so the
        # recorded input doesn't keep growing with it (see `Model._durable_unit_messages`).
        async def request_segment(request: ModelRequestContext) -> ModelResponse:
            await _await_pending_event_dispatch(ctx.run_id)
            async with self._model_request_dispatch_scope(ctx, request.model):
                return await operations.request(
                    ModelRequestParams(
                        model_id,
                        messages=request.model._durable_unit_messages(request.messages, request.model_settings),  # pyright: ignore[reportPrivateUsage]
                        model_settings=request.model_settings,
                        model_request_parameters=request.model_request_parameters,
                        run_context=ctx,
                        attempt=request.attempt,
                    )
                )

        async def request_stream_segment(request: ModelRequestContext) -> StreamedModelRequestResult:
            await _await_pending_event_dispatch(ctx.run_id)
            async with self._model_request_dispatch_scope(ctx, request.model):
                return await operations.request_stream(
                    ModelRequestParams(
                        model_id,
                        messages=request.model._durable_unit_messages(request.messages, request.model_settings),  # pyright: ignore[reportPrivateUsage]
                        model_settings=request.model_settings,
                        model_request_parameters=request.model_request_parameters,
                        run_context=ctx,
                        attempt=request.attempt,
                    )
                )

        async def cancel_suspended_response_segment(response: ModelResponse) -> None:
            await operations.cancel_suspended_response(
                ModelCancelSuspendedResponseParams(model_id, response=response, run_context=ctx)
            )

        async def compact_messages_segment(
            compact_context: ModelRequestContext, instructions: str | None
        ) -> ModelResponse:
            return await operations.compact_messages(
                ModelCompactMessagesParams(
                    model_id,
                    request_context=compact_context,
                    instructions=instructions,
                    run_context=ctx,
                )
            )

        async def count_tokens_segment(count_context: ModelRequestContext) -> RequestUsage:
            if not self._counts_tokens_in_durable_unit():
                return await count_context.model.count_tokens(
                    count_context.messages, count_context.model_settings, count_context.model_request_parameters
                )
            counted = await operations.count_tokens(
                ModelRequestParams(
                    model_id,
                    messages=count_context.messages,
                    model_settings=count_context.model_settings,
                    model_request_parameters=count_context.model_request_parameters,
                    run_context=ctx,
                )
            )
            match counted.error:
                case ('NotImplementedError', message):
                    raise NotImplementedError(message)
                case ('UserError', message):
                    raise UserError(message)
                case None:
                    pass
            if counted.framework_metadata:
                request = next(
                    message for message in reversed(count_context.messages) if isinstance(message, ModelRequest)
                )
                request.metadata = {
                    **(request.metadata or {}),
                    _PYDANTIC_AI_METADATA_KEY: {**_framework_metadata(request), **counted.framework_metadata},
                }
            assert counted.usage is not None
            return counted.usage

        return DurableModel(
            request_context.model,
            request_segment=request_segment,
            request_stream_segment=request_stream_segment,
            compact_messages_segment=compact_messages_segment,
            cancel_suspended_response_segment=cancel_suspended_response_segment,
            count_tokens_segment=count_tokens_segment,
        )

    def _bind_model_operations(
        self, backend: DurableOperationBackend[Any], *, model_id: str | None, model_name: str
    ) -> _BoundModelOperations:
        request_operation = backend.bind(
            DurableOperation(
                operation_id=ModelRequestId(model_id, streaming=False, model_name=model_name),
                handler=self._model_request_operation,
                parameter_transport=backend.parameter_transports.model_request(ModelResponse),
                cache_identity=_ModelRequestCacheIdentity(),
                result_codec=self._typed_result_codec(ModelResponse),
                config_role='model',
            )
        )
        request_stream_operation = backend.bind(
            # The result type admits the `StreamedActivityResult` recorded before 2.60, which still replays.
            DurableOperation[ModelRequestParams, Any, StreamedModelRequestResult](
                operation_id=ModelRequestId(model_id, streaming=True, model_name=model_name),
                handler=self._model_request_stream_operation,
                parameter_transport=backend.parameter_transports.model_request(StreamedModelRequestResult),
                cache_identity=_ModelRequestCacheIdentity(),
                result_codec=self._typed_result_codec(StreamedModelRequestResult),
                config_role='model',
            )
        )
        compact_messages_operation = backend.bind(
            DurableOperation(
                operation_id=ModelCompactMessagesId(model_id, model_name=model_name),
                handler=self._compact_messages_operation,
                parameter_transport=backend.parameter_transports.compact_messages(),
                cache_identity=_CompactMessagesCacheIdentity(),
                result_codec=self._typed_result_codec(ModelResponse),
                config_role='model',
            )
        )
        cancel_suspended_response_operation = backend.bind(
            DurableOperation(
                operation_id=ModelCancelSuspendedResponseId(model_id, model_name=model_name),
                handler=self._cancel_suspended_response_operation,
                parameter_transport=backend.parameter_transports.cancel_suspended_response(),
                cache_identity=_CancelSuspendedResponseCacheIdentity(),
                result_codec=self._typed_result_codec(type(None)),
                config_role='model',
            )
        )

        count_tokens_operation = backend.bind(
            # A count takes the request's parameters, so an engine that carries requests to its units carries counts.
            DurableOperation(
                operation_id=ModelCountTokensId(model_id, model_name=model_name),
                handler=self._count_tokens_operation,
                parameter_transport=backend.parameter_transports.model_request(CountTokensResult),
                cache_identity=_ModelRequestCacheIdentity(),
                result_codec=self._typed_result_codec(CountTokensResult),
                config_role='model',
            )
        )

        return _BoundModelOperations(
            request_operation,
            request_stream_operation,
            compact_messages_operation,
            cancel_suspended_response_operation,
            count_tokens_operation,
        )

    @asynccontextmanager
    async def _model_request_dispatch_scope(self, ctx: RunContext[AgentDepsT], model: Model) -> AsyncGenerator[None]:
        """Entered on the workflow side around dispatching a model request's unit.

        An engine whose cache key is computed before its unit runs, like Prefect's, resolves the request's
        `resolve_model_settings` settings here, for the key and for the unit to read back.
        """
        yield

    async def _unit_request_settings(self, ctx: RunContext[AgentDepsT], model: Model) -> ModelSettings | None:
        """The settings capabilities add with `resolve_model_settings` to the request this unit sends."""
        return await resolve_request_settings(ctx, model)

    async def _model_request_operation(self, params: ModelRequestParams) -> ModelResponse:
        response: ModelResponse | None = None
        start = AttemptStart()
        try:
            async with self._durable_model_scope(params.model_id, params.run_context, serving=True) as (
                model,
                durable_ctx,
            ):
                # Added here, where the request is sent, so they're never part of the unit's recorded input.
                model_settings = merge_request_settings(
                    params.model_settings, await self._unit_request_settings(durable_ctx, model)
                )
                response = await model.request(params.messages, model_settings, params.model_request_parameters)
                mark_context_window(response, model.model_name, model.context_window)
        except BaseException as error:
            if isinstance(error, Exception):
                # Timed here, as a replay raises the recorded error without running the unit. An engine that runs a
                # failed unit again on recovery instead, like Prefect, times it again, as the request ran again.
                mark_attempt_timing(error, start)
            await self._withdraw_unreturned_response(params, response)
            raise
        self._stamp_response(response, params.messages)
        return response

    async def _model_request_stream_operation(
        self, params: ModelRequestParams
    ) -> ModelResponse | ResolvedOutputModeResult | TimedStreamResult:
        model: Model | None = None
        response: ModelResponse | None = None
        streamed: StreamedResponse | None = None
        produced_output = False
        start = AttemptStart()

        run_id = params.run_context.run_id
        origin = (
            None
            if run_id is None
            else ModelResponseOrigin(
                run_id=run_id,
                run_step=params.run_context.run_step,
                attempt=params.attempt,
                execution_attempt=self.get_durable_operation_backend().execution_attempt(),
            )
        )

        async def events(stream: StreamedResponse) -> AsyncIterator[ModelResponseStreamEvent]:
            nonlocal produced_output
            async for event in stream:
                produced_output = True
                yield event if origin is None else replace(event, origin=origin)

        try:
            async with self._durable_model_scope(params.model_id, params.run_context, serving=True) as (
                model,
                durable_ctx,
            ):
                model_settings = merge_request_settings(
                    params.model_settings, await self._unit_request_settings(durable_ctx, model)
                )
                async with open_durable_unit_stream(
                    model, params.messages, model_settings, params.model_request_parameters, durable_ctx
                ) as streamed:
                    await consume_event_stream(
                        run_context=durable_ctx,
                        stream=events(streamed),
                        handler=self._model_stream_event_handler(),
                    )
                    # Before the stream is closed, so the request is still withdrawn if closing it fails.
                    response = streamed.get()
                # Read again, for what closing the stream filled in.
                response = streamed.get()
                mark_context_window(response, model.model_name, model.context_window)
        except BaseException as error:
            if isinstance(error, Exception):
                # Timed here, as a replay raises the recorded error without running the unit.
                mark_attempt_timing(error, start)
            if response is None and streamed is not None:
                # The stream failed while it was consumed: its request may already have been submitted.
                with suppress(Exception):
                    response = streamed.get()
            await self._withdraw_unreturned_response(params, response)
            if produced_output and model is not None and streamed is not None and response is not None:
                output_mode = _resolved_output_mode(params, model, streamed)
                interrupted = self._settle_streamed_failure(error, response, params, output_mode)
                if interrupted is not None:
                    return interrupted
            raise
        self._stamp_response(response, params.messages)
        return self._completed_stream_result(params, model, streamed, response, start)

    def _completed_stream_result(
        self,
        params: ModelRequestParams,
        model: Model,
        streamed: StreamedResponse,
        response: ModelResponse,
        start: AttemptStart,
    ) -> ModelResponse | ResolvedOutputModeResult | TimedStreamResult:
        """What a completed streamed model request's unit that started at `start` hands the run.

        Its timing too on an engine that opts in with `_times_streamed_responses`.
        """
        if self._times_streamed_responses:
            return TimedStreamResult(
                response=response,
                timing=AttemptTiming.since(start),
                output_mode=_resolved_output_mode(params, model, streamed),
            )
        return _with_resolved_output_mode(params, model, streamed, response)

    def _settle_streamed_failure(
        self,
        error: BaseException,
        response: ModelResponse,
        params: ModelRequestParams,
        output_mode: StructuredOutputMode | None,
    ) -> ModelResponse | None:
        """Handle a stream that produced output before `error`: the interrupted response to return, or `None` to raise.

        `output_mode` is what `_resolved_output_mode` gave for the stream, which a failure carries to the run's replay.
        """
        if isinstance(error, Exception):
            # Its events may already have reached an event handler in the unit, so the run mustn't retry or fall back
            # from it as from a stream that failed to open, and should count the usage of what it produced.
            mark_streamed_before_failing(error, response)
            if output_mode is not None:
                mark_resolved_output_mode(error, output_mode)
        elif isinstance(error, asyncio.CancelledError) and response.parts and self._returns_cancelled_stream_output():
            # The run was cancelled, and waits for this result to record what the stream produced, as a stream
            # cancelled outside durable execution is recorded.
            response = replace(response, state='interrupted')
            self._stamp_response(response, params.messages)
            return response
        return None

    async def _withdraw_unreturned_response(self, params: ModelRequestParams, response: ModelResponse | None) -> None:
        """Withdraw a pending batch request whose unit failed after the request returned it, once it was sent.

        Exiting a capability's model wrapper can fail after the request returned, and the response then never reaches
        the run to be left for a later one or withdrawn, as the core does with a pending response a hook rejected. Like
        that withdrawal, it's best effort and shielded, so the unit's own error is the one raised.
        """
        if response is None or response.state != 'suspended':
            return
        with anyio.CancelScope(shield=True), suppress(Exception):
            async with self._durable_model_scope(params.model_id, params.run_context, serving=True) as (model, _):
                # Other models' suspended jobs are left running, as when the core can't settle them.
                if model._withdraws_rejected_suspended_response(response):  # pyright: ignore[reportPrivateUsage]
                    await model.cancel_suspended_response(response)

    async def _cancel_suspended_response_operation(self, params: ModelCancelSuspendedResponseParams) -> None:
        if params.run_context is None:
            await self._cancel_suspended_response_without_run_context(params.model_id, params.response)
            return
        async with self._durable_model_scope(params.model_id, params.run_context, serving=True) as (model, _):
            await model.cancel_suspended_response(params.response)

    async def _compact_messages_operation(self, params: ModelCompactMessagesParams) -> ModelResponse:
        async with self._durable_model_scope(params.model_id, params.run_context) as (model, _):
            params.request_context.model = model
            return await model.compact_messages(params.request_context, instructions=params.instructions)

    async def _count_tokens_operation(self, params: ModelRequestParams) -> CountTokensResult:
        request = next(message for message in reversed(params.messages) if isinstance(message, ModelRequest))
        before = dict(_framework_metadata(request))
        async with self._durable_model_scope(params.model_id, params.run_context, serving=True) as (model, _):
            try:
                usage = await model.count_tokens(
                    params.messages, params.model_settings, params.model_request_parameters
                )
            except NotImplementedError as error:
                # A provider that serves no token counting raises a `UserError` that is also a `NotImplementedError`:
                # it's recorded as the `UserError` it's documented as, so it fails the run instead of being retried.
                # Any other error with both bases is recorded as a `NotImplementedError`.
                if isinstance(error, _TokenCountingUnavailableError):
                    return CountTokensResult(error=('UserError', str(error)))
                return CountTokensResult(error=('NotImplementedError', str(error)))
            except UserError as error:
                # A subclass carries more than its message, so it fails the unit as the engine fails any error.
                if type(error) is not UserError:
                    raise
                return CountTokensResult(error=('UserError', str(error)))
        updates = {
            key: value
            for key, value in _framework_metadata(request).items()
            if key not in before or before[key] != value
        }
        return CountTokensResult(usage=usage, framework_metadata=updates)

    def _returns_cancelled_stream_output(self) -> bool:
        """Whether a model stream unit cancelled after it produced output returns that output, rather than failing.

        An engine answers `True` only for a cancellation the run requested, whose unit result the run waits for, and
        not for one that ends the unit to be retried, such as a worker shutting down. The unit then returns what the
        stream produced as an `'interrupted'` response.
        """
        return False

    def _counts_tokens_in_durable_unit(self) -> bool:
        """Whether a count ahead of a request runs in its own durable unit, rather than where the run runs.

        An engine answers `False` for a run it recorded while counts ran where the run runs, so the run replays as
        recorded.
        """
        return True

    async def _cancel_suspended_response_without_run_context(
        self, model_id: str | None, response: ModelResponse
    ) -> None:
        raise RuntimeError('Cancelling a suspended response requires a serialized run context')

    def _validate_model_request_parameters(self, model_request_parameters: ModelRequestParameters) -> None:
        """Validate engine-specific model request restrictions before durable dispatch."""

    def _stamp_response(self, response: ModelResponse, messages: list[Any]) -> None:
        """Stamp run provenance on a response before an engine persists/caches it. No-op default."""
        return None

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        """Replace leaf toolsets with their durable-wrapped versions."""
        self._reject_runtime_toolsets(toolset)
        if not self._toolsets_by_id:
            return None

        def swap(ts: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
            ts_id = ts._explicit_id  # pyright: ignore[reportPrivateUsage]
            if ts_id is None or (registered := self._toolsets_by_id.get(ts_id)) is None:
                return ts
            if registered.wrapped is not ts:
                # A toolset that arrived after binding (via `run(toolsets=...)`,
                # `override(toolsets=...)`, or a per-run capability) under an `id` that is already
                # registered would be replaced here by the wrapper around the *construction-time*
                # toolset, silently running that toolset's tools instead of its own. The
                # construction-time counterpart of this is caught in `_wrap_and_register_leaf`.
                #
                # Only inside a workflow, flow, or step. `get_wrapper_toolset` runs on every run,
                # and core toolsets carry no global uniqueness requirement, so raising outside a
                # durable context would stop a durability capability being transparent for ordinary
                # runs -- moving behavior on the plain-`Agent` surface to fix a durable-only defect.
                # Outside one there is no durable unit to dispatch to, so the toolset that actually
                # arrived is simply used as-is.
                if not self.in_durable_context:
                    return ts
                raise UserError(
                    f'A toolset added at run time has the same `id` {ts_id!r} as one the agent was '
                    f'constructed with. Toolset `id`s must be unique: the `id` identifies which registered '
                    f"toolset's {self.durable_unit_noun} a tool call is dispatched to inside the "
                    f'{self.durable_container_noun}, so this run would have called the construction-time '
                    "toolset's tools instead. Give the toolset a different `id`."
                )
            return registered

        return toolset.visit_and_replace(swap)

    def get_ordering(self) -> CapabilityOrdering:
        # Innermost: install durable dispatch before outer before-hooks may perform model I/O,
        # then run the final before-hook repair after every outer request rewrite. Inside `ModelFallback`,
        # which is innermost too, so the per-attempt repair sees the model `ModelFallback` moved to.
        return CapabilityOrdering(position='innermost', wrapped_by=(ModelFallback,))

    @classmethod
    def get_serialization_name(cls) -> str | None:
        # Not spec-loadable: the useful configuration (`models=` Model instances, `event_stream_handler`
        # callables, run-context classes, activity/step/task configs holding timedeltas and retry-policy
        # objects) is not spec-serializable, and a durable agent additionally has to be constructed in
        # worker-setup code for its durable units to be registered.
        return None

    async def _dispatch_event_stream_event(self, ctx: RunContext[AgentDepsT], event: AgentStreamEvent) -> None:
        """Base-owned compatibility path: deliver one workflow-side event inside a durable unit.

        Sufficient for SEQUENCE-keyed engines (Restate/Lambda/Absurd/DBOS/Temporal), where the
        durable unit's identity is its encounter order, so content-identical events map to distinct
        journal entries automatically. HASH-keyed engines (Prefect) key replay on input hash, so
        two identical events collide; those engines override this to inject a per-container sequence
        (#5477 requirement 4). That override is the one genuine behavioral difference the hash-keyed
        family forces.
        """
        await self._dispatch_event_stream_events(ctx, [event])

    async def _dispatch_event_stream_events(self, ctx: RunContext[AgentDepsT], events: list[AgentStreamEvent]) -> None:
        """Deliver a burst of workflow-side events inside one durable unit."""
        bound_operation = self._bound_event_operation or self._bind_event_operation(
            self.get_durable_operation_backend()
        )
        await bound_operation(event_stream_handler_params(events, ctx))

    def _bind_event_operation(
        self, backend: DurableOperationBackend[Any]
    ) -> BoundDurableOperation[EventStreamHandlerParams, Any, None]:
        operation = DurableOperation(
            operation_id=EventStreamHandlerId(),
            handler=self._event_stream_handler_operation,
            parameter_transport=backend.parameter_transports.event_stream_handler(),
            cache_identity=_EventStreamHandlerCacheIdentity(),
            result_codec=self._typed_result_codec(type(None)),
            config_role='event',
        )
        return backend.bind(operation)

    async def _event_stream_handler_operation(self, params: EventStreamHandlerParams) -> None:
        handler = self._effective_event_stream_handler()
        assert handler is not None
        with self._durable_run_context_scope(params.run_context) as durable_ctx:
            for event in handled_events(params):
                await handler(durable_ctx, self._single_event_stream(event))

    @staticmethod
    async def _single_event_stream(
        event: AgentStreamEvent,
    ) -> AsyncIterator[AgentStreamEvent]:
        yield event

    def _bind_models(self, agent: AbstractAgent[AgentDepsT, Any]) -> None:
        """Build the model registry on a bound copy from the agent's default model and `models=` extras.

        Called from `for_agent`. A concrete default -- a `Model` instance, or a string the user
        explicitly mapped to one via `models=` (so it *is* the default) -- is registered as
        `'default'` (that key is reserved), and a `models=` string is also kept under its raw
        string so run-time resolution of the default yields the same instance.

        A plain string default is deliberately *not* resolved here: constructing it eagerly could
        build the wrong provider -- with authentication/configuration side effects -- before a
        sibling [`ResolveModelId`][pydantic_ai.capabilities.ResolveModelId] gets to reinterpret it.
        Instead no `'default'` is registered; every request for the default carries the raw string
        and re-resolves through the capability chain (or `infer_model`) on the worker.

        An agent without a model of its own can still be bound when a capability can supply one, such as
        [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] or
        [`SelectModel`][pydantic_ai.capabilities.SelectModel]. Its requests then carry the model the agent
        resolves from that capability at run time, like a request a capability moves to another model does,
        so no `'default'` is registered.
        """
        agent_model = agent.model
        # Which model a capability supplies may only be known once every capability has bound, or at run
        # time, so only whether one can supply it is asked here.
        if agent_model is None and not agent.root_capability._can_supply_model:  # pyright: ignore[reportPrivateUsage]
            raise UserError(
                f'An agent needs to have a `model` in order to be used with {self.engine_name}, '
                'it cannot be set at agent run time.'
            )
        self._default_model_id = agent_model if isinstance(agent_model, str) else None
        default_model: Model | None
        if agent_model is None:
            default_model = None
        elif isinstance(agent_model, str):
            # Only a `models=` mapping resolves the string to a concrete default here; any other
            # string defers to run-time resolution (a sibling `ResolveModelId`, this capability's
            # registry, or `infer_model`) so it's built worker-side with the run's deps.
            default_model = self._extra_models.get(agent_model)
        else:
            default_model = agent_model

        self._models_by_id = {} if default_model is None else {'default': default_model}
        for model_id, model_instance in self._extra_models.items():
            if model_id == 'default':
                raise UserError("Model ID 'default' is reserved for the agent's primary model.")
            self._models_by_id[model_id] = model_instance

    async def resolve_model_id(
        self,
        ctx: ModelResolutionContext[AgentDepsT],
        *,
        model_id: KnownModelName | str,
    ) -> Model | None:
        """Map a model-name string to its `models=` registry instance, or `None` to defer.

        Registry hits resolve to the registered instance; anything else defers to the
        default `infer_model` flow, so a durable run can accept arbitrary
        `agent.run(model='openai:gpt-5.2')` values without pre-registering each one in
        `models=`. To customize how strings are built (e.g. a custom provider), add a
        [`ResolveModelId`][pydantic_ai.capabilities.ResolveModelId] capability -- its
        position relative to this one doesn't matter for non-registry strings.
        """
        return self._registered_models.get(model_id)

    def _model_id_for_request(self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext) -> str | None:
        """The cross-boundary identifier for this request's model.

        Prefer the original model-id string the request's model was resolved from
        ([`ModelRequestContext.model_id`][pydantic_ai.models.ModelRequestContext.model_id]) when the
        request still targets the model it was resolved to -- the run's, or the one a
        [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] named by a string, such as a
        `ModelFallback` candidate: it survives aliases that the resolved model's own
        `model_id` doesn't (the worker-side chain re-resolves the same string the caller wrote).
        Durability is the last writer in the before-chain, so it directly sees any outer model swap;
        a swap invalidates the provenance and falls back to `_find_model_id`.
        """
        provenance = request_context.model_id
        # A durable run always targets a regular `Model`, never a realtime model, so `ctx.model`
        # (typed as the wider `AbstractModel`) is a `Model` here; the guard narrows it for `unwrap_model`.
        run_model = ctx.model
        # Set when `provenance` is a `RetryModelRequest`'s string, to the model that string was resolved to.
        resolved_to = request_context._model_id_resolved_to  # pyright: ignore[reportPrivateUsage]
        if (
            provenance is not None
            and resolved_to is not None
            and self._still_targets(request_context.model, resolved_to)
        ):
            return provenance
        # A hook may move a retried attempt back to the run's model: the run's own string names it then.
        run_provenance = provenance if resolved_to is None else ctx.model_id
        if (
            run_provenance is not None
            and isinstance(run_model, Model)
            and any(
                self._still_targets(request_context.model, model)
                for model in (cast('Model[Any]', run_model), unwrap_model(cast('Model[Any]', run_model)))
            )
        ):
            return run_provenance
        resolved = self._resolved_request_model(request_context.model)
        if resolved is not None:
            return resolved.model_id
        return self._find_model_id(request_context.model)

    def _still_targets(self, model: Model, resolved_to: Model) -> bool:
        """Whether `model` is `resolved_to`, under wrappers none of which is registered in `models=`.

        A registered wrapper is a selection of its own, even around the same model, so it keeps its own ID.
        """
        candidate: Model | None = model
        while candidate is not None:
            if candidate is resolved_to:
                return True
            if self._registered_model_id(candidate)[0]:
                return False
            candidate = candidate.wrapped if isinstance(candidate, WrapperModel) else None
        return False

    def _record_resolved_request_model(self, model: Model, model_id: str | None, *, registered: bool) -> None:
        model_key = id(model)

        def discard(_model_ref: ReferenceType[Model]) -> None:
            self._resolved_request_models.pop(model_key, None)

        self._resolved_request_models[model_key] = _ResolvedRequestModel(ref(model, discard), model_id, registered)

    def _resolved_request_model(self, model: Model) -> _ResolvedRequestModel | None:
        resolved = self._resolved_request_models.get(id(model))
        if resolved is not None and resolved.model_ref() is model:
            return resolved
        return None

    def _find_model_id(self, model: Model) -> str | None:
        """Find the cross-boundary identifier for a registered `Model` instance.

        Returns `None` for the agent's default model (no extra info needed) or a registry key when
        an instance from `models=` is being used. The activity/step/task uses the result to look the
        same `Model` up on the other side via `_resolve_model_for_request`.

        `WrapperModel` layers are peeled off the request's model one at a time, matching
        registered instances as-is at each depth and preferring the shallowest match: a
        registered behavior-changing wrapper keeps its own ID -- even under further
        unregistered wrapping, e.g. an `InstrumentedModel` around it -- while an
        unregistered wrapper around the default still takes the default's fast path.
        The registered side is never unwrapped: a registered wrapper's identity holds at
        its registered depth, so its bare inner model doesn't inherit the wrapper's ID.

        An instance that matches nothing is rejected rather than round-tripped as its own
        `model_id`: a `Model` can't be serialized across the boundary, and rebuilding one from its
        `model_id` would build a *different* model -- the same model name on whatever provider the
        worker's environment implies -- so the request would quietly go to another endpoint with
        other credentials. Registering the instance in `models=`, or passing a model-name string
        that a [`ResolveModelId`][pydantic_ai.capabilities.ResolveModelId] capability builds
        worker-side, are the two ways to get a specific instance into a durable run.
        """
        candidate: Model | None = model
        while candidate is not None:
            registered, model_id = self._registered_model_id(candidate)
            if registered:
                return model_id
            candidate = candidate.wrapped if isinstance(candidate, WrapperModel) else None
        raise UserError(
            f'The model instance {model.model_id!r} was not registered with `{type(self).__name__}`, so it '
            f'cannot be used inside a {self.durable_container_noun}. A `Model` instance cannot be serialized '
            f'across the {self.durable_unit_noun} boundary, and rebuilding it from its `model_id` would build '
            'a different model — the same model name on the provider the worker environment implies — so the '
            f'request would go to another endpoint with other credentials. {self._model_rebuild_escape_hatches()}'
        )

    def _find_registered_model_id_for_hook(self, model: Model) -> str | None:
        registered, model_id = self._registered_model_id(model)
        if registered:
            return model_id
        raise UserError(
            'A durable `before_model_request` hook replaced `request_context.model` with the unregistered model '
            f'instance {model.model_id!r}. A live `Model` instance cannot be transported across the '
            f'{self.durable_unit_noun} boundary. Register it in `models=` on `{type(self).__name__}` and select '
            'that registered model by ID.'
        )

    def _registered_model_id(self, model: Model) -> tuple[bool, str | None]:
        for model_id, registered in self._registered_models.items():
            if registered is model:
                return True, None if model_id == 'default' else model_id
        return False, None

    async def _resolve_model_for_request(self, model_id: str | None, run_context: RunContext[AgentDepsT]) -> Model:
        """Rebuild the `Model` for a request inside the activity/step/task, deps-aware.

        Mirrors the workflow-side resolution in `Agent._resolve_model_selection`: run the agent's
        full `resolve_model_id` capability chain -- deps-aware user capabilities like
        `ResolveModelId` get first crack, and this capability's registry resolution
        acts as the durable backstop -- so a model whose provider depends on the run's
        deps is rebuilt with the *actual* deps on the worker rather than deps-blind.

        Only strings reach here: a `model_id` is `None`, a `models=` key, or a model-name string a
        caller wrote (or that a resolver resolved from), because `_find_model_id` rejects
        unregistered instances workflow-side.
        """
        if model_id is None:
            return self._models_by_id['default']
        agent = run_context.agent
        root_capability = run_context.root_capability
        # The boundary carries both.
        if agent is not None and root_capability is not None:  # pragma: no branch
            resolution_ctx = ModelResolutionContext(agent=agent, deps=run_context.deps)
            # Exceptions raised by user resolvers in the chain propagate unchanged;
            # only the `infer_model` backstop below gets the translated error.
            resolved = await root_capability.resolve_model_id(resolution_ctx, model_id=model_id)
            if resolved is not None:
                return resolved
        try:
            return infer_model(model_id)
        except (UserError, ValueError) as e:
            # The string a caller wrote (or a resolver resolved from) is not one `infer_model` can
            # build, and no capability in the chain claimed it — e.g. an alias that only a
            # `ResolveModelId` on the workflow side knows. Point at the escape hatches instead of
            # surfacing a bare 'Unknown model'.
            raise UserError(
                f'The model {model_id!r} could not be rebuilt on the {self.engine_name} worker: it is not '
                'a model name `infer_model` can build, and no `resolve_model_id` capability claimed it. '
                f'{self._model_rebuild_escape_hatches()}'
            ) from e

    def _model_rebuild_escape_hatches(self) -> str:
        """The two supported ways to use a specific `Model` instance in a durable run."""
        return (
            f'Register the instance in `models=` on `{type(self).__name__}` and reference it by key '
            '(or pass the registered instance), or pass a model-name string and build the instance '
            'from it with a `ResolveModelId` capability.'
        )


class _WrapperToolsetLeafRecorder(AbstractCapability[AgentDepsT]):
    """Swaps the leaf toolsets other capabilities' `get_wrapper_toolset` add for their durable wrappers.

    The durability capability is `innermost`, so it wraps the toolset before any other capability's wrapper adds to
    it. This companion is in the `outermost` tier, so its `get_wrapper_toolset` sees what the wrappers inside it
    added. It swaps only the leaves `_register_wrapper_toolset_leaves` registered, and only inside the durable
    container: outside one the run is an ordinary agent run.
    """

    def __init__(self, durability: BaseDurabilityCapability[AgentDepsT]) -> None:
        self._durability = durability

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        durability = self._durability
        if not durability.in_durable_context or not durability._record_wrapper_toolset_leaves_in_run():  # pyright: ignore[reportPrivateUsage]
            return None
        return toolset.visit_and_replace(durability._swap_wrapper_toolset_leaf)  # pyright: ignore[reportPrivateUsage]
