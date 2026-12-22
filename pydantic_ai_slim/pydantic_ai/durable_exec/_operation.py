from __future__ import annotations

from abc import abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, Protocol, TypeAlias, TypeVar, cast

from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets.abstract import ToolsetTool

from ._codec import IDENTITY_CODEC, JSON_CODEC, DurabilityCodec

if TYPE_CHECKING:
    from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, FunctionToolset

    from ._capability_operation import CapabilityMethodDeclaration, CapabilityOperationParams
    from ._workspace import WorkspaceCallParams

ParamsT = TypeVar('ParamsT')
WireT = TypeVar('WireT')
ResultT = TypeVar('ResultT')
ConfigT = TypeVar('ConfigT')
ParamsT_contra = TypeVar('ParamsT_contra', contravariant=True)
ConfigT_co = TypeVar('ConfigT_co', covariant=True)

ToolsetKind: TypeAlias = Literal['function', 'mcp', 'dynamic']
"""The leaf toolset categories an engine can configure and wrap.

Engine authors use this type for declarative lifecycle settings and per-tool configuration. See
[Building a durable execution backend](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
"""


@dataclass(frozen=True)
class ModelRequestId:
    """Identifies a model request operation in an engine's configuration resolver.

    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    model_id: str | None = None
    _: KW_ONLY
    streaming: bool = False
    model_name: str


@dataclass(frozen=True)
class ModelRequestParams:
    """Parameters of a model request or token-counting operation; `model_id` selects the registered model."""

    model_id: str | None = None
    _: KW_ONLY
    messages: list[ModelMessage]
    model_settings: ModelSettings | None
    model_request_parameters: ModelRequestParameters
    run_context: RunContext[Any]
    attempt: int = 1
    """The [`attempt`][pydantic_ai.models.ModelRequestContext.attempt] at the request step this request is.

    A streamed request's events record it in their [`origin`][pydantic_ai.messages.ModelResponseOrigin].
    """
    response_model_id: str | None = None
    """The `model_id` the run records on the response, for a streamed request's end event to carry the same one.

    Not part of the request, so it isn't part of any cache key. `None` for inputs recorded before it existed.
    """


@dataclass(frozen=True)
class ModelCancelSuspendedResponseId:
    """Identifies cancellation of a suspended model response for engine configuration.

    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    model_id: str | None = None
    _: KW_ONLY
    model_name: str


@dataclass(frozen=True)
class ModelCancelSuspendedResponseParams:
    """Parameters of an operation that cancels a suspended model response."""

    model_id: str | None = None
    _: KW_ONLY
    response: ModelResponse
    run_context: RunContext[Any] | None


@dataclass(frozen=True)
class ModelCompactMessagesId:
    """Identifies a durable message-compaction operation for engine configuration.

    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    model_id: str | None = None
    _: KW_ONLY
    model_name: str


@dataclass(frozen=True)
class ModelCompactMessagesParams:
    """Parameters of a message-compaction operation."""

    model_id: str | None = None
    _: KW_ONLY
    request_context: ModelRequestContext
    instructions: str | None
    run_context: RunContext[Any]


@dataclass(frozen=True)
class ModelCountTokensId:
    """Identifies a durable token-counting operation for engine configuration.

    The count that [`UsageLimits.count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request]
    runs ahead of a request takes the request's [`ModelRequestParams`][pydantic_ai.durable_exec.ModelRequestParams].
    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    model_id: str | None = None
    _: KW_ONLY
    model_name: str


@dataclass(frozen=True, kw_only=True)
class EventStreamHandlerId:
    """Identifies a durable event-stream handler invocation for engine configuration.

    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    pass


@dataclass(frozen=True)
class EventStreamHandlerParams:
    """Parameters of one event-stream handler invocation."""

    event: AgentStreamEvent
    _: KW_ONLY
    run_context: RunContext[Any]


@dataclass(frozen=True)
class _EventStreamHandlerBurst(EventStreamHandlerParams):
    """Several workflow-side events handled in one durable unit: `event` is the first, `rest` the ones after it.

    Only an engine that batches event-handler dispatch builds one, and only for two or more events, so a backend
    that dispatches one unit per event only ever sees `EventStreamHandlerParams`. See
    `BaseDurabilityCapability._batch_event_stream_dispatch`.
    """

    rest: tuple[AgentStreamEvent, ...] = field(default=(), kw_only=True)


def event_stream_handler_params(
    events: list[AgentStreamEvent], run_context: RunContext[Any]
) -> EventStreamHandlerParams:
    """The params for one handler unit over `events`: the public single-event params for one, a burst for more."""
    first, *rest = events
    if not rest:
        return EventStreamHandlerParams(first, run_context=run_context)
    return _EventStreamHandlerBurst(first, run_context=run_context, rest=tuple(rest))


def handled_events(params: EventStreamHandlerParams) -> list[AgentStreamEvent]:
    """The events one handler unit carries, in stream order."""
    if isinstance(params, _EventStreamHandlerBurst):
        return [params.event, *params.rest]
    return [params.event]


@dataclass(frozen=True)
class CapabilityOperationId:
    """Identifies an operation contributed by a capability.

    Engine configuration receives these operations through the same backend as built-in model and
    tool operations. See the
    [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    capability_id: str
    _: KW_ONLY
    operation: str


@dataclass(frozen=True)
class ToolsetGetToolsId:
    """Identifies durable tool discovery for a particular toolset.

    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    toolset_kind: ToolsetKind
    _: KW_ONLY
    toolset_id: str


@dataclass(frozen=True)
class ToolsetGetToolsParams:
    """Parameters of a tool-discovery or instruction operation."""

    ctx: RunContext[Any]
    _: KW_ONLY


@dataclass(frozen=True)
class ToolsetGetInstructionsId:
    """Identifies durable instruction discovery for an MCP toolset.

    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    toolset_id: str
    _: KW_ONLY


@dataclass(frozen=True)
class ToolsetValidateToolArgumentsId:
    """Identifies durable argument validation for a particular toolset.

    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    toolset_kind: ToolsetKind
    _: KW_ONLY
    toolset_id: str


@dataclass(frozen=True)
class ToolsetCallToolId:
    """Identifies durable tool execution for a particular toolset.

    See the [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    toolset_kind: ToolsetKind
    _: KW_ONLY
    toolset_id: str


@dataclass(frozen=True)
class ToolsetCallToolParams:
    """Parameters of a function or MCP tool call; `tool` is `None` when the call is rebuilt from its name worker-side."""

    name: str
    _: KW_ONLY
    tool_args: dict[str, Any]
    ctx: RunContext[Any]
    tool: ToolsetTool[Any] | None


@dataclass(frozen=True)
class DynamicToolsetCallToolParams:
    """Parameters of a dynamic toolset tool call; `tool_def` carries the definition resolved at dispatch."""

    name: str
    _: KW_ONLY
    tool_args: dict[str, Any]
    ctx: RunContext[Any]
    tool_def: ToolDefinition | None = None
    discovered_fingerprint: str | None = None
    """An opaque fingerprint of the definition the dynamic toolset itself returned when the run discovered the tool.

    The unit refuses the call when the tool it rebuilds doesn't match it. A custom transport passes it through to the
    unit unchanged and never builds one itself. A transport that doesn't carry it leaves the check out, as for
    payloads recorded before it existed.
    """


DurableOperationId: TypeAlias = (
    ModelRequestId
    | ModelCompactMessagesId
    | ModelCountTokensId
    | ModelCancelSuspendedResponseId
    | CapabilityOperationId
    | EventStreamHandlerId
    | ToolsetGetToolsId
    | ToolsetGetInstructionsId
    | ToolsetValidateToolArgumentsId
    | ToolsetCallToolId
)
"""The extensible union of operation identifiers passed to engine configuration.

The union can gain variants in minor releases, so matches need a default branch. See the
[durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
"""


class ParameterTransport(Generic[ParamsT, WireT], Protocol):
    """Serialize operation parameters for an engine boundary and rebuild them worker-side.

    The `runtime` passed to `load` is engine-side context needed while rebuilding parameters. For
    example, Temporal passes its durability capability so serialized run contexts can be restored.
    """

    @abstractmethod
    def dump(self, params: ParamsT) -> WireT: ...

    @abstractmethod
    def load(self, payload: WireT, *, runtime: object) -> ParamsT: ...


class CacheIdentity(Generic[ParamsT_contra], Protocol):
    """Project semantic parameters into opaque hash inputs for hash-keyed engines."""

    @abstractmethod
    def project(self, params: ParamsT_contra) -> tuple[object, ...]: ...


class ResultCodec(Generic[ResultT], Protocol):
    """Encode and decode an operation result across an engine boundary."""

    @abstractmethod
    def dump(self, value: ResultT) -> object: ...

    @abstractmethod
    def load(self, payload: object) -> ResultT: ...


OperationConfigRole: TypeAlias = Literal['model', 'event', 'tool', 'capability']
"""The coarse configuration bucket for an operation; its ID carries the fine-grained identity."""


class DurableOperationConfig(Generic[ConfigT_co], Protocol):
    """Resolve an engine's native config for an operation, implemented by [`RoleBasedOperationConfig`][pydantic_ai.durable_exec.RoleBasedOperationConfig].

    `for_tool` may return `False` to run a function or dynamic tool outside a durable unit.
    """

    @abstractmethod
    def base(self, role: OperationConfigRole, *, operation_id: DurableOperationId) -> ConfigT_co: ...

    @abstractmethod
    def for_tool(
        self,
        role: OperationConfigRole,
        *,
        operation_id: DurableOperationId,
        tool: object | None,
        tool_name: str,
    ) -> ConfigT_co | Literal[False]: ...


def resolve_tool_operation_config(
    config: DurableOperationConfig[ConfigT],
    operation: DurableOperation[ParamsT, WireT, ResultT],
    *,
    tool: object | None,
    tool_name: str,
) -> ConfigT | Literal[False]:
    """Resolve tool configuration shared by callable and registered backends."""
    return config.for_tool(
        operation.config_role,
        operation_id=operation.operation_id,
        tool=tool,
        tool_name=tool_name,
    )


@dataclass(frozen=True, kw_only=True)
class DurableOperation(Generic[ParamsT, WireT, ResultT]):
    """A complete semantic declaration that an engine backend can bind.

    Attributes:
        operation_id: Stable typed identity used for naming and configuration.
        handler: Semantic async operation body.
        parameter_transport: Codec between semantic parameters and engine wire parameters.
        cache_identity: Projection consulted by hash-keyed engines.
        result_codec: Codec for the handler result.
        config_role: Coarse configuration category for the operation.
        invocation_label: Optional per-call display or naming label.
    """

    operation_id: DurableOperationId
    handler: Callable[[ParamsT], Awaitable[ResultT]]
    parameter_transport: ParameterTransport[ParamsT, WireT]
    cache_identity: CacheIdentity[ParamsT]
    result_codec: ResultCodec[ResultT]
    config_role: OperationConfigRole
    invocation_label: Callable[[ParamsT], str] | None = None


class IdentityParameterTransport(ParameterTransport[ParamsT, ParamsT], Generic[ParamsT]):
    """Pass parameters through unchanged for engines that transport Python values themselves."""

    def dump(self, params: ParamsT) -> ParamsT:
        return params

    def load(self, payload: ParamsT, *, runtime: object) -> ParamsT:
        return payload


class NoCacheIdentity(CacheIdentity[ParamsT], Generic[ParamsT]):
    """Provide no semantic cache inputs for an operation."""

    def project(self, params: ParamsT) -> tuple[()]:
        return ()


class TypedResultCodec(ResultCodec[ResultT], Generic[ResultT]):
    """Encode and validate results using a declared runtime result type."""

    def __init__(self, result_type: object, *, mode: Literal['json', 'identity'] = 'json') -> None:
        self._result_type = result_type
        self._codec: DurabilityCodec = JSON_CODEC if mode == 'json' else IDENTITY_CODEC

    def dump(self, value: ResultT) -> object:
        return self._codec.dump(self._result_type, value)

    def load(self, payload: object) -> ResultT:
        return cast(ResultT, self._codec.load(self._result_type, payload))


class ParameterTransports:
    """The [`ParameterTransport`][pydantic_ai.durable_exec.ParameterTransport] each kind of durable operation uses.

    The defaults pass parameters through unchanged, which suits engines whose durable units run in
    the run's own process. An engine whose units run on another worker subclasses this, returning
    transports that dump each operation's parameters to its wire format and load them worker-side,
    and passes an instance to its backend. See
    [Durable units in another process](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/#durable-units-in-another-process).
    """

    # When a subclass overrides `prepare_function_call`, the shared dispatch dumps function tool
    # arguments whose schema takes a `Json` value or a secret before `function_call`'s transport
    # dumps them, with the `by_alias` that transport dumps them with. Pydantic AI's own engines set
    # these; see `_engine_support.dump_function_call_args`. Other subclasses get the defaults: a model
    # nested in such an argument dumps by alias, which `revalidate_function_call` always reads back,
    # as Pydantic validates by alias. `round_trip` is the engine's own choice, not a copy of its
    # transport's dump: it also dumps each argument whose schema has computed fields, without them,
    # keeping the fields a file item's caller set. An engine turns it on only where the change to
    # what it records can't break the replay of a run in flight.
    _function_args_by_alias: ClassVar[bool | None] = True
    _function_args_round_trip: ClassVar[bool] = False

    def model_request(self, result_type: object) -> ParameterTransport[ModelRequestParams, Any]:
        """Transport for model requests and the token counts ahead of them; `result_type` is the type the operation returns."""
        return IdentityParameterTransport()

    def compact_messages(self) -> ParameterTransport[ModelCompactMessagesParams, Any]:
        """Transport for message compaction."""
        return IdentityParameterTransport()

    def cancel_suspended_response(self) -> ParameterTransport[ModelCancelSuspendedResponseParams, Any]:
        """Transport for cancelling a suspended model response."""
        return IdentityParameterTransport()

    def event_stream_handler(self) -> ParameterTransport[EventStreamHandlerParams, Any]:
        """Transport for event-stream handler invocations."""
        return IdentityParameterTransport()

    def capability_operation(
        self, declaration: CapabilityMethodDeclaration
    ) -> ParameterTransport[CapabilityOperationParams, Any]:
        """Transport for one `@durable_operation` capability method."""
        return IdentityParameterTransport()

    def workspace_call(self) -> ParameterTransport[WorkspaceCallParams, Any]:
        """Transport for workspace calls."""
        return IdentityParameterTransport()

    def function_call(self, toolset: FunctionToolset[Any]) -> ParameterTransport[ToolsetCallToolParams, Any]:
        """Transport for function tool calls and argument validation in `toolset`."""
        return IdentityParameterTransport()

    async def prepare_function_call(
        self, toolset: FunctionToolset[Any], params: ToolsetCallToolParams
    ) -> ToolsetCallToolParams:
        """Prepare loaded function call parameters worker-side, before the tool's arguments are validated and it runs.

        The default returns `params` unchanged. Engines whose arguments crossed the boundary as
        JSON return [`revalidate_function_call`][pydantic_ai.durable_exec.revalidate_function_call]'s
        result, so the tool gets schema-validated Python values. Override it only to do that: when a
        subclass overrides it, the arguments `function_call`'s transport dumps carry each `Json` value
        as a JSON string and each `SecretStr`, `SecretBytes` or `Secret[T]` as its value, which only
        revalidation turns back into the values the tool takes. So an override returns
        `revalidate_function_call`'s result, or calls it first.
        """
        return params

    def mcp_call(self, toolset: AbstractToolset[Any]) -> ParameterTransport[ToolsetCallToolParams, Any]:
        """Transport for MCP tool calls in `toolset`."""
        return IdentityParameterTransport()

    def get_tools(self, toolset: AbstractToolset[Any]) -> ParameterTransport[ToolsetGetToolsParams, Any]:
        """Transport for MCP tool discovery in `toolset`."""
        return IdentityParameterTransport()

    def get_instructions(self, toolset: AbstractToolset[Any]) -> ParameterTransport[ToolsetGetToolsParams, Any]:
        """Transport for MCP instruction discovery in `toolset`."""
        return IdentityParameterTransport()

    def dynamic_get_tools(self, toolset: DynamicToolset[Any]) -> ParameterTransport[ToolsetGetToolsParams, Any]:
        """Transport for dynamic toolset resolution and tool discovery."""
        return IdentityParameterTransport()

    def dynamic_call(self, toolset: DynamicToolset[Any]) -> ParameterTransport[DynamicToolsetCallToolParams, Any]:
        """Transport for dynamic tool calls and argument validation in `toolset`."""
        return IdentityParameterTransport()
