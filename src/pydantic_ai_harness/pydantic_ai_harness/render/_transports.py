"""JSON parameter transports for Pydantic AI operations run as Render tasks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Generic, TypeVar

from pydantic import Field, TypeAdapter

from pydantic_ai._instrumentation import model_request_telemetry_url_ids
from pydantic_ai.durable_exec import DurabilityEngineSpec, ParameterTransports
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import AgentStreamEvent, InstructionPart, ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, FunctionToolset
from pydantic_ai.workspaces import WorkspaceRef

from ._compat import (
    CallToolResult,
    CapabilityMethodDeclaration,
    CapabilityOperationParams,
    DynamicToolsetCallToolParams,
    DynamicToolsResult,
    EventStreamHandlerParams,
    JSONObject,
    ModelCancelSuspendedResponseParams,
    ModelCompactMessagesParams,
    ModelRequestParams,
    RenderJSONTransport,
    RenderRunContextCodec,
    ToolsetCallToolParams,
    ToolsetGetToolsParams,
    WorkspaceCall,
    WorkspaceCallParams,
    WorkspaceCallResult,
    capability_operation_result_type,
    dump_json_object,
    function_tool_original_name,
    load_json_object,
    load_json_type,
    make_model_request_context,
    model_settings_from_json,
    model_settings_to_json,
    prepare_function_call_params,
    resolve_mcp_tool_for_definition,
    to_json_object,
)

Instructions = str | InstructionPart | Sequence[str | InstructionPart] | None

__all__ = (
    'RenderParameterTransports',
    'RenderCancelTransport',
    'RenderCapabilityOperationTransport',
    'RenderCompactMessagesTransport',
    'RenderDynamicCallTransport',
    'RenderEventStreamHandlerTransport',
    'RenderFunctionCallTransport',
    'RenderGetToolsTransport',
    'RenderMCPCallTransport',
    'RenderModelRequestTransport',
    'RenderWorkspaceCallTransport',
)

AgentDepsT = TypeVar('AgentDepsT')

# By alias, so nested models and pydantic dataclasses revalidate through the tool's alias-reading schema.
# This adapter sees no field types, so a `TypedDict` or stdlib dataclass outside a model still ships by Python name.
_FUNCTION_TOOL_ARGS = TypeAdapter(dict[str, object])


@dataclass(kw_only=True)
class _ContextPayload:
    run_context: JSONObject


@dataclass(kw_only=True)
class _CallToolPayload:
    name: str
    tool_args: JSONObject
    run_context: JSONObject
    tool_def: ToolDefinition | None = None
    original_name: str | None = None


@dataclass(kw_only=True)
class _DynamicCallToolPayload(_CallToolPayload):
    """A dynamic toolset's tool call, which also carries the fingerprint of the definition the run discovered.

    A class of its own, so the child task inputs of function and MCP tool calls stay what they were before it existed.
    """

    discovered_fingerprint: str | None = None
    """A fingerprint of the definition the dynamic toolset returned at discovery.

    It decodes as `None` from an input recorded before it existed, which skips the check.
    """


@dataclass(kw_only=True)
class _ModelRequestPayload:
    messages: list[ModelMessage]
    model_settings: JSONObject | None
    model_request_parameters: ModelRequestParameters
    telemetry_mcp_url_ids: set[str] | None = None
    telemetry_mcp_url_toolset_ids: set[str] | None = None
    telemetry_mcp_url_tool_names: set[str] | None = None
    telemetry_content_capability_ids: Annotated[set[str] | None, Field(exclude_if=lambda ids: not ids)] = None
    run_context: JSONObject
    model_id: str | None = None
    attempt: int = 1


@dataclass(kw_only=True)
class _CapabilityOperationPayload:
    arguments: JSONObject
    run_context: JSONObject
    model_id: str | None = None


@dataclass(kw_only=True)
class _CompactMessagesPayload:
    messages: list[ModelMessage]
    model_settings: JSONObject | None
    model_request_parameters: ModelRequestParameters
    telemetry_mcp_url_ids: set[str] | None = None
    telemetry_mcp_url_toolset_ids: set[str] | None = None
    telemetry_mcp_url_tool_names: set[str] | None = None
    telemetry_content_capability_ids: Annotated[set[str] | None, Field(exclude_if=lambda ids: not ids)] = None
    streaming: bool
    instructions: str | None
    run_context: JSONObject
    model_id: str | None = None


@dataclass(kw_only=True)
class _CancelPayload:
    response: ModelResponse
    model_id: str | None = None
    run_context: JSONObject | None = None


@dataclass(kw_only=True)
class _EventPayload:
    event: AgentStreamEvent
    run_context: JSONObject


class RenderFunctionCallTransport(Generic[AgentDepsT], RenderJSONTransport[ToolsetCallToolParams]):
    result_type = CallToolResult

    def __init__(self, context_codec: RenderRunContextCodec[AgentDepsT], toolset: FunctionToolset[AgentDepsT]) -> None:
        self._context_codec = context_codec
        self._toolset = toolset

    def dump(self, params: ToolsetCallToolParams) -> JSONObject:
        tool = params.tool
        if tool is None:  # pragma: no cover - core resolves tools before dispatch
            raise ValueError(f'Function tool {params.name!r} has no resolved definition.')
        payload = _CallToolPayload(
            name=params.name,
            tool_args=to_json_object(_FUNCTION_TOOL_ARGS.dump_python(params.tool_args, mode='json', by_alias=True)),
            run_context=self._context_codec.dump(params.ctx),
            tool_def=tool.tool_def,
            original_name=function_tool_original_name(tool),
        )
        return dump_json_object(_CallToolPayload, payload)

    def load(self, payload: JSONObject, *, runtime: object) -> ToolsetCallToolParams:
        del runtime
        decoded = load_json_type(_CallToolPayload, payload)
        ctx = self._context_codec.load(decoded.run_context)
        try:
            tool = (
                self._toolset.tool_for_tool_def(decoded.tool_def, ctx=ctx, original_name=decoded.original_name)
                if decoded.tool_def is not None
                else None
            )
        except KeyError as exc:
            raise UserError(
                f'Tool {decoded.name!r} not found in toolset {self._toolset.id!r}. '
                'Removing or renaming tools during an agent run is not supported with Render Workflows.'
            ) from exc
        return ToolsetCallToolParams(
            decoded.name,
            tool_args=load_json_object(decoded.tool_args),
            ctx=ctx,
            tool=tool,
        )


class RenderGetToolsTransport(Generic[AgentDepsT], RenderJSONTransport[ToolsetGetToolsParams]):
    def __init__(self, context_codec: RenderRunContextCodec[AgentDepsT], *, result_type: object) -> None:
        self._context_codec = context_codec
        self.result_type = result_type

    def dump(self, params: ToolsetGetToolsParams) -> JSONObject:
        return dump_json_object(_ContextPayload, _ContextPayload(run_context=self._context_codec.dump(params.ctx)))

    def load(self, payload: JSONObject, *, runtime: object) -> ToolsetGetToolsParams:
        del runtime
        decoded = load_json_type(_ContextPayload, payload)
        return ToolsetGetToolsParams(self._context_codec.load(decoded.run_context))


class RenderMCPCallTransport(Generic[AgentDepsT], RenderJSONTransport[ToolsetCallToolParams]):
    result_type = CallToolResult

    def __init__(
        self,
        context_codec: RenderRunContextCodec[AgentDepsT],
        toolset: AbstractToolset[AgentDepsT],
    ) -> None:
        self._context_codec = context_codec
        self._toolset = toolset

    def dump(self, params: ToolsetCallToolParams) -> JSONObject:
        tool = params.tool
        if tool is None:  # pragma: no cover - core resolves tools before dispatch
            raise ValueError(f'MCP tool {params.name!r} has no resolved definition.')
        payload = _CallToolPayload(
            name=params.name,
            tool_args=dump_json_object(dict[str, object], params.tool_args),
            run_context=self._context_codec.dump(params.ctx),
            tool_def=tool.tool_def,
        )
        return dump_json_object(_CallToolPayload, payload)

    def load(self, payload: JSONObject, *, runtime: object) -> ToolsetCallToolParams:
        del runtime
        decoded = load_json_type(_CallToolPayload, payload)
        ctx = self._context_codec.load(decoded.run_context)
        if decoded.tool_def is None:
            raise ValueError(f'MCP tool {decoded.name!r} has no serialized definition.')
        tool = resolve_mcp_tool_for_definition(self._toolset, decoded.tool_def, ctx=ctx)
        return ToolsetCallToolParams(
            decoded.name,
            tool_args=load_json_object(decoded.tool_args),
            ctx=ctx,
            tool=tool,
        )


class RenderDynamicCallTransport(Generic[AgentDepsT], RenderJSONTransport[DynamicToolsetCallToolParams]):
    result_type = CallToolResult

    def __init__(self, context_codec: RenderRunContextCodec[AgentDepsT]) -> None:
        self._context_codec = context_codec

    def dump(self, params: DynamicToolsetCallToolParams) -> JSONObject:
        payload = _DynamicCallToolPayload(
            name=params.name,
            tool_args=dump_json_object(dict[str, object], params.tool_args),
            run_context=self._context_codec.dump(params.ctx),
            tool_def=params.tool_def,
            discovered_fingerprint=params.discovered_fingerprint,
        )
        return dump_json_object(_DynamicCallToolPayload, payload)

    def load(self, payload: JSONObject, *, runtime: object) -> DynamicToolsetCallToolParams:
        del runtime
        decoded = load_json_type(_DynamicCallToolPayload, payload)
        return DynamicToolsetCallToolParams(
            decoded.name,
            tool_args=load_json_object(decoded.tool_args),
            ctx=self._context_codec.load(decoded.run_context),
            tool_def=decoded.tool_def,
            discovered_fingerprint=decoded.discovered_fingerprint,
        )


class RenderCapabilityOperationTransport(Generic[AgentDepsT], RenderJSONTransport[CapabilityOperationParams]):
    def __init__(
        self,
        context_codec: RenderRunContextCodec[AgentDepsT],
        declaration: CapabilityMethodDeclaration,
    ) -> None:
        self._context_codec = context_codec
        self.result_type = capability_operation_result_type(declaration.result_type)

    def dump(self, params: CapabilityOperationParams) -> JSONObject:
        payload = _CapabilityOperationPayload(
            arguments=dump_json_object(dict[str, object], params.arguments),
            run_context=self._context_codec.dump(params.run_context),
            model_id=params.model_id,
        )
        return dump_json_object(_CapabilityOperationPayload, payload)

    def load(self, payload: JSONObject, *, runtime: object) -> CapabilityOperationParams:
        del runtime
        decoded = load_json_type(_CapabilityOperationPayload, payload)
        return CapabilityOperationParams(
            self._context_codec.load(decoded.run_context),
            arguments=load_json_object(decoded.arguments),
            model_id=decoded.model_id,
        )


def _restore_telemetry(
    parameters: ModelRequestParameters, payload: _ModelRequestPayload | _CompactMessagesPayload
) -> None:
    """Restore the trace-only ID provenance the provider request payload omits; telemetry reads it worker-side."""
    parameters._telemetry_mcp_url_ids = payload.telemetry_mcp_url_ids or set()  # pyright: ignore[reportPrivateUsage]
    parameters._telemetry_mcp_url_toolset_ids = payload.telemetry_mcp_url_toolset_ids or set()  # pyright: ignore[reportPrivateUsage]
    parameters._telemetry_mcp_url_tool_names = payload.telemetry_mcp_url_tool_names  # pyright: ignore[reportPrivateUsage]
    parameters._telemetry_content_capability_ids = payload.telemetry_content_capability_ids or set()  # pyright: ignore[reportPrivateUsage]


class RenderModelRequestTransport(Generic[AgentDepsT], RenderJSONTransport[ModelRequestParams]):
    def __init__(self, context_codec: RenderRunContextCodec[AgentDepsT], *, result_type: object) -> None:
        self._context_codec = context_codec
        self.result_type = result_type

    def dump(self, params: ModelRequestParams) -> JSONObject:
        parameters = params.model_request_parameters
        payload = _ModelRequestPayload(
            messages=params.messages,
            model_settings=model_settings_to_json(params.model_settings),
            model_request_parameters=parameters,
            telemetry_mcp_url_ids=model_request_telemetry_url_ids(parameters),
            telemetry_mcp_url_toolset_ids=parameters._telemetry_mcp_url_toolset_ids,  # pyright: ignore[reportPrivateUsage]
            telemetry_mcp_url_tool_names=parameters._telemetry_mcp_url_tool_names,  # pyright: ignore[reportPrivateUsage]
            telemetry_content_capability_ids=parameters._telemetry_content_capability_ids,  # pyright: ignore[reportPrivateUsage]
            run_context=self._context_codec.dump(params.run_context),
            model_id=params.model_id,
            attempt=params.attempt,
        )
        return dump_json_object(_ModelRequestPayload, payload)

    def load(self, payload: JSONObject, *, runtime: object) -> ModelRequestParams:
        del runtime
        decoded = load_json_type(_ModelRequestPayload, payload)
        _restore_telemetry(decoded.model_request_parameters, decoded)
        return ModelRequestParams(
            decoded.model_id,
            messages=decoded.messages,
            model_settings=model_settings_from_json(decoded.model_settings),
            model_request_parameters=decoded.model_request_parameters,
            run_context=self._context_codec.load(decoded.run_context),
            attempt=decoded.attempt,
        )


class RenderCompactMessagesTransport(Generic[AgentDepsT], RenderJSONTransport[ModelCompactMessagesParams]):
    result_type = ModelResponse

    def __init__(self, context_codec: RenderRunContextCodec[AgentDepsT]) -> None:
        self._context_codec = context_codec

    def dump(self, params: ModelCompactMessagesParams) -> JSONObject:
        request_context = params.request_context
        parameters = request_context.model_request_parameters
        payload = _CompactMessagesPayload(
            messages=request_context.messages,
            model_settings=model_settings_to_json(request_context.model_settings),
            model_request_parameters=parameters,
            telemetry_mcp_url_ids=model_request_telemetry_url_ids(parameters),
            telemetry_mcp_url_toolset_ids=parameters._telemetry_mcp_url_toolset_ids,  # pyright: ignore[reportPrivateUsage]
            telemetry_mcp_url_tool_names=parameters._telemetry_mcp_url_tool_names,  # pyright: ignore[reportPrivateUsage]
            telemetry_content_capability_ids=parameters._telemetry_content_capability_ids,  # pyright: ignore[reportPrivateUsage]
            streaming=request_context.streaming,
            instructions=params.instructions,
            run_context=self._context_codec.dump(params.run_context),
            model_id=params.model_id,
        )
        return dump_json_object(_CompactMessagesPayload, payload)

    def load(self, payload: JSONObject, *, runtime: object) -> ModelCompactMessagesParams:
        del runtime
        decoded = load_json_type(_CompactMessagesPayload, payload)
        _restore_telemetry(decoded.model_request_parameters, decoded)
        request_context = make_model_request_context(
            messages=decoded.messages,
            model_settings=model_settings_from_json(decoded.model_settings),
            model_request_parameters=decoded.model_request_parameters,
            model_id=decoded.model_id,
            streaming=decoded.streaming,
        )
        return ModelCompactMessagesParams(
            decoded.model_id,
            request_context=request_context,
            instructions=decoded.instructions,
            run_context=self._context_codec.load(decoded.run_context),
        )


class RenderCancelTransport(Generic[AgentDepsT], RenderJSONTransport[ModelCancelSuspendedResponseParams]):
    result_type = type(None)

    def __init__(self, context_codec: RenderRunContextCodec[AgentDepsT]) -> None:
        self._context_codec = context_codec

    def dump(self, params: ModelCancelSuspendedResponseParams) -> JSONObject:
        payload = _CancelPayload(
            response=params.response,
            model_id=params.model_id,
            run_context=self._context_codec.dump(params.run_context) if params.run_context is not None else None,
        )
        return dump_json_object(_CancelPayload, payload)

    def load(self, payload: JSONObject, *, runtime: object) -> ModelCancelSuspendedResponseParams:
        del runtime
        decoded = load_json_type(_CancelPayload, payload)
        ctx = self._context_codec.load(decoded.run_context) if decoded.run_context is not None else None
        return ModelCancelSuspendedResponseParams(decoded.model_id, response=decoded.response, run_context=ctx)


class RenderEventStreamHandlerTransport(Generic[AgentDepsT], RenderJSONTransport[EventStreamHandlerParams]):
    result_type = type(None)

    def __init__(self, context_codec: RenderRunContextCodec[AgentDepsT]) -> None:
        self._context_codec = context_codec

    def dump(self, params: EventStreamHandlerParams) -> JSONObject:
        payload = _EventPayload(event=params.event, run_context=self._context_codec.dump(params.run_context))
        return dump_json_object(_EventPayload, payload)

    def load(self, payload: JSONObject, *, runtime: object) -> EventStreamHandlerParams:
        del runtime
        decoded = load_json_type(_EventPayload, payload)
        return EventStreamHandlerParams(decoded.event, run_context=self._context_codec.load(decoded.run_context))


@dataclass(kw_only=True)
class _WorkspacePayload:
    call: WorkspaceCall
    ref: WorkspaceRef | None
    run_context: JSONObject


class RenderWorkspaceCallTransport(Generic[AgentDepsT], RenderJSONTransport[WorkspaceCallParams]):
    result_type = WorkspaceCallResult

    def __init__(self, context_codec: RenderRunContextCodec[AgentDepsT]) -> None:
        self._context_codec = context_codec

    def dump(self, params: WorkspaceCallParams) -> JSONObject:
        return dump_json_object(
            _WorkspacePayload,
            _WorkspacePayload(
                call=params.call, ref=params.ref, run_context=self._context_codec.dump(params.run_context)
            ),
        )

    def load(self, payload: JSONObject, *, runtime: object) -> WorkspaceCallParams:
        del runtime
        wire = load_json_type(_WorkspacePayload, payload)
        return WorkspaceCallParams(call=wire.call, ref=wire.ref, run_context=self._context_codec.load(wire.run_context))


class RenderParameterTransports(ParameterTransports):
    """Carry every operation's parameters into a Render child task as a JSON object."""

    # `RenderFunctionCallTransport` dumps the arguments by alias.
    _function_args_by_alias = True
    _function_args_round_trip = True

    def __init__(self, codec: Callable[[], RenderRunContextCodec[Any]], *, engine_spec: DurabilityEngineSpec) -> None:
        self._codec = codec
        self._engine_spec = engine_spec

    def model_request(self, result_type: object) -> RenderModelRequestTransport[Any]:
        return RenderModelRequestTransport(self._codec(), result_type=result_type)

    def compact_messages(self) -> RenderCompactMessagesTransport[Any]:
        return RenderCompactMessagesTransport(self._codec())

    def cancel_suspended_response(self) -> RenderCancelTransport[Any]:
        return RenderCancelTransport(self._codec())

    def event_stream_handler(self) -> RenderEventStreamHandlerTransport[Any]:
        return RenderEventStreamHandlerTransport(self._codec())

    def capability_operation(self, declaration: CapabilityMethodDeclaration) -> RenderCapabilityOperationTransport[Any]:
        return RenderCapabilityOperationTransport(self._codec(), declaration)

    def workspace_call(self) -> RenderWorkspaceCallTransport[Any]:
        return RenderWorkspaceCallTransport(self._codec())

    def function_call(self, toolset: FunctionToolset[Any]) -> RenderFunctionCallTransport[Any]:
        return RenderFunctionCallTransport(self._codec(), toolset)

    async def prepare_function_call(
        self, toolset: FunctionToolset[Any], params: ToolsetCallToolParams
    ) -> ToolsetCallToolParams:
        return await prepare_function_call_params(toolset, params, engine_spec=self._engine_spec)

    def mcp_call(self, toolset: AbstractToolset[Any]) -> RenderMCPCallTransport[Any]:
        return RenderMCPCallTransport(self._codec(), toolset)

    def get_tools(self, toolset: AbstractToolset[Any]) -> RenderGetToolsTransport[Any]:
        return RenderGetToolsTransport(self._codec(), result_type=dict[str, ToolDefinition])

    def get_instructions(self, toolset: AbstractToolset[Any]) -> RenderGetToolsTransport[Any]:
        return RenderGetToolsTransport(self._codec(), result_type=Instructions)

    def dynamic_get_tools(self, toolset: DynamicToolset[Any]) -> RenderGetToolsTransport[Any]:
        return RenderGetToolsTransport(self._codec(), result_type=DynamicToolsResult)

    def dynamic_call(self, toolset: DynamicToolset[Any]) -> RenderDynamicCallTransport[Any]:
        return RenderDynamicCallTransport(self._codec())
