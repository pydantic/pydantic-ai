from __future__ import annotations

from abc import abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Generic, Literal, Protocol, TypeVar, cast

from temporalio import activity, workflow
from temporalio.exceptions import ApplicationError, TemporalError
from temporalio.workflow import ActivityCancellationType, ActivityConfig

from pydantic_ai.durable_exec._operation import (
    CapabilityOperationId,
    DurableOperation,
    DurableOperationConfig,
    DurableOperationId,
    EventStreamHandlerId,
    EventStreamHandlerParams,
    ModelCancelSuspendedResponseId,
    ModelCompactMessagesId,
    ModelCountTokensId,
    ModelRequestId,
    OperationConfigRole,
    ParameterTransport,
    ParameterTransports,
    ToolsetCallToolId,
    ToolsetCallToolParams,
    ToolsetGetInstructionsId,
    ToolsetGetToolsId,
    ToolsetValidateToolArgumentsId,
    handled_events,
)
from pydantic_ai.durable_exec._operation_backend import BoundDurableOperation, RegisteredOperationBackend
from pydantic_ai.durable_exec._toolset import (
    FAILED_UNIT_SIDE_EFFECTS_KEY,
    CallToolResult,
    failed_unit_side_effects,
    record_child_workflow_usage,
)
from pydantic_ai.durable_exec._utils import ResolvedOutputModeResult
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models._streamed_before_failing import mark_streamed_before_failing

from ._activity_execution import CancelledResultHandler, execute_activity, execute_child_workflow
from ._model_errors import (
    model_errors_as_application_errors,
    rebuilt_model_errors,
    rebuilt_retry_requests,
    retry_requests_as_application_errors,
)
from ._operation_names import TemporalOperationNamer
from ._toolset import (
    ChildWorkflowOperationConfig,
    failed_unit_side_effects_as_details,
    heartbeating,
    is_non_retryable,
    model_response_payload_errors,
    non_retryable_subclasses_as_application_errors,
    with_failed_unit_side_effects,
)
from ._unknown import flatten_unknown

ParamsT = TypeVar('ParamsT')
WireT = TypeVar('WireT')
ResultT = TypeVar('ResultT')


registered_child_workflow_names: set[str] = set()
"""Child workflow types that a worker in this process was configured with, by name.

`worker_registrations` adds to it when a plugin configures a worker. It lives at module level, in a module the
workflow sandbox passes through, because the sandbox re-imports the user's workflow module and so runs calls on
re-created agents whose backends never saw the worker being configured.
"""

TemporalOperationConfigValue = ActivityConfig | ChildWorkflowOperationConfig

_STREAM_CANCEL_PARTIAL_PATCH = 'pydantic_ai:stream_cancel_partial'
"""`workflow.patched()` ID marking histories in which a cancelled model stream's activity hands over what it streamed.

Only a streamed model activity configured with `WAIT_CANCELLATION_COMPLETED` checks it, so a run with the default
`TRY_CANCEL` issues the commands it always did. With the marker, the run records the result the activity returns for
the cancellation; without it, the run waited for that result and discarded it.
"""


def _mark_streamed_before_cancelling(
    cancellation: BaseException, result: ModelResponse | ResolvedOutputModeResult
) -> None:
    """Mark a run's cancellation with the response its stream's activity returned for it.

    The activity of a model that answers through others, like a `FallbackModel`, returns the response with the output
    mode it resolved `'auto'` to, which the cancellation doesn't need: the run records the response without replaying
    it.
    """
    response = result.response if isinstance(result, ResolvedOutputModeResult) else result
    mark_streamed_before_failing(cancellation, response)


class TemporalParameterTransport(ParameterTransport[ParamsT, WireT], Protocol[ParamsT, WireT]):
    wire_type: object
    result_type: object
    returns_model_request_context: bool = False
    """Whether a capability operation's result holds the request context a model request hook returned."""

    @abstractmethod
    def dump(self, params: ParamsT) -> WireT: ...

    @abstractmethod
    def load(self, payload: WireT, *, runtime: object) -> ParamsT: ...


class _ModelParams(Protocol):
    model_id: str | None


class _EventParams(Protocol):
    event: Any


class TemporalOperationConfig(DurableOperationConfig[TemporalOperationConfigValue]):
    def __init__(
        self,
        *,
        model: ActivityConfig,
        event: ActivityConfig,
        tool: ActivityConfig,
        resolve_tool: Callable[[DurableOperationId, object | None, str], TemporalOperationConfigValue | Literal[False]],
    ) -> None:
        self._model = model
        self._event = event
        self._tool = tool
        self._resolve_tool = resolve_tool

    def base(self, role: OperationConfigRole, *, operation_id: DurableOperationId) -> ActivityConfig:
        if role == 'model':
            return self._model
        if role == 'event':
            return self._event
        return self._tool

    def for_tool(
        self,
        role: OperationConfigRole,
        *,
        operation_id: DurableOperationId,
        tool: object | None,
        tool_name: str,
    ) -> TemporalOperationConfigValue | Literal[False]:
        return self._resolve_tool(operation_id, tool, tool_name)


class TemporalBoundOperation(BoundDurableOperation[ParamsT, WireT, ResultT], Generic[ParamsT, WireT, ResultT]):
    def __init__(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        registration: Callable[..., Awaitable[ResultT]],
        child_workflow: tuple[type, str] | None = None,
        config: TemporalOperationConfigValue,
    ) -> None:
        self._operation = operation
        self.registration = registration
        self.child_workflow = child_workflow
        self._config = config

    @property
    def operation(self) -> DurableOperation[ParamsT, WireT, ResultT]:
        return self._operation

    async def __call__(self, params: ParamsT, *, config: object | None = None) -> ResultT:
        payload = self._operation.parameter_transport.dump(params)
        resolved_config = cast(TemporalOperationConfigValue, config or self._config)
        if 'child_workflow' in resolved_config:
            toolset_id = cast(Any, self._operation.operation_id).toolset_id
            # A replay re-issues what the original execution did, which already passed this check, and may run
            # where no worker was configured (e.g. a `Replayer` in a fresh process), so only new execution checks.
            if self.child_workflow is None or (
                not workflow.unsafe.is_replaying() and self.child_workflow[1] not in registered_child_workflow_names
            ):
                raise UserError(
                    f'Toolset {toolset_id!r} has a tool configured to run as a Temporal child workflow, but its '
                    'child workflow was not registered with the worker, because no tool in the toolset had '
                    '`child_workflow` metadata when the worker was configured, or because the worker was configured '
                    'with `AgentPlugin(agent, register_workflows=False)`. Set the metadata on the tool, or with '
                    'a `SetToolMetadata` capability, before creating the worker, and register the worker that runs '
                    'this workflow through `PydanticAIPlugin` or `AgentPlugin` without `register_workflows=False`.'
                )
            child_config = resolved_config['child_workflow'].copy()
            child_config.setdefault('id', f'{workflow.info().workflow_id}--{workflow.uuid4()}')
            transport = cast(TemporalParameterTransport[ParamsT, WireT], self._operation.parameter_transport)
            return await execute_child_workflow(
                cast(Any, self.child_workflow[0]).run,
                args=cast(Sequence[Any], payload),
                result_type=transport.result_type,
                **child_config,
            )
        activity_config = resolved_config.copy()
        operation_id = self._operation.operation_id
        model_name, activity_config['summary'] = self._summary(params)

        if isinstance(operation_id, ModelRequestId | ModelCompactMessagesId):
            on_cancelled_result: CancelledResultHandler | None = None
            if (
                isinstance(operation_id, ModelRequestId)
                and operation_id.streaming
                and activity_config.get('cancellation_type') == ActivityCancellationType.WAIT_CANCELLATION_COMPLETED
                and workflow.patched(_STREAM_CANCEL_PARTIAL_PATCH)
            ):
                # The stream's activity returns what it streamed when the run cancels it, which the run waits for and
                # records.
                on_cancelled_result = _mark_streamed_before_cancelling
            with rebuilt_model_errors(), model_response_payload_errors(model_name):
                return await execute_activity(
                    activity=self.registration,
                    args=cast(Sequence[Any], payload),
                    on_cancelled_result=on_cancelled_result,
                    **activity_config,
                )
        if isinstance(operation_id, ModelCancelSuspendedResponseId | ModelCountTokensId):
            with rebuilt_model_errors():
                return await execute_activity(
                    activity=self.registration, args=cast(Sequence[Any], payload), **activity_config
                )
        if isinstance(operation_id, CapabilityOperationId):
            with rebuilt_retry_requests():
                return await execute_activity(
                    activity=self.registration, args=cast(Sequence[Any], payload), **activity_config
                )
        if isinstance(operation_id, EventStreamHandlerId):
            _scale_timeouts(activity_config, len(handled_events(cast(EventStreamHandlerParams, params))))
        return await execute_activity(activity=self.registration, args=cast(Sequence[Any], payload), **activity_config)

    def _summary(self, params: ParamsT) -> tuple[str, str]:
        """The model name a model operation reports errors for (empty for other operations), and the activity's summary."""
        match self._operation.operation_id:
            case ModelRequestId(model_name=model_name, streaming=streaming):
                model_name = cast(_ModelParams, params).model_id or model_name
                suffix = ' (stream)' if streaming else ''
                return model_name, f'request model: {model_name}{suffix}'
            case ModelCancelSuspendedResponseId(model_name=model_name):
                model_name = cast(_ModelParams, params).model_id or model_name
                return model_name, f'cancel suspended response: {model_name}'
            case ModelCompactMessagesId(model_name=model_name):
                model_name = cast(_ModelParams, params).model_id or model_name
                return model_name, f'compact messages: {model_name}'
            case ModelCountTokensId(model_name=model_name):
                model_name = cast(_ModelParams, params).model_id or model_name
                return model_name, f'count tokens: {model_name}'
            case ToolsetCallToolId(toolset_id=toolset_id):
                return '', f'call tool: {toolset_id}:{cast(Any, params).name}'
            case ToolsetValidateToolArgumentsId(toolset_id=toolset_id):
                return '', f'validate tool args: {toolset_id}:{cast(Any, params).name}'
            case ToolsetGetToolsId(toolset_id=toolset_id):
                return '', f'get tools: {toolset_id}'
            case ToolsetGetInstructionsId(toolset_id=toolset_id):
                return '', f'get instructions: {toolset_id}'
            case CapabilityOperationId(capability_id=capability_id, operation=operation):
                return '', f'capability: {capability_id}.{operation}'
            case EventStreamHandlerId():
                events = handled_events(cast(EventStreamHandlerParams, params))
                if len(events) == 1:
                    return '', f'handle event: {cast(_EventParams, params).event.event_kind}'
                return '', f'handle events: {len(events)}'
            case _:
                # New operation ids use their stable activity name as the default summary. Their
                # parameter transport must implement `TemporalParameterTransport`, including
                # `wire_type` and `result_type`, so the payload converter can inspect the activity.
                return '', self.registration.__name__


class TemporalOperationBackend(RegisteredOperationBackend[TemporalOperationConfigValue]):
    """Own Temporal activity definitions while preserving their existing callables."""

    def __init__(
        self,
        *,
        agent_name: str,
        deps_type: type[Any],
        model_config: ActivityConfig,
        event_config: ActivityConfig,
        tool_config: ActivityConfig,
        resolve_tool_config: Callable[
            [DurableOperationId, object | None, str], TemporalOperationConfigValue | Literal[False]
        ],
        non_retryable_model_errors: tuple[type[ModelAPIError], ...] = (),
        runtime: object | None = None,
        parameter_transports: ParameterTransports | None = None,
    ) -> None:
        super().__init__(
            namer=TemporalOperationNamer(agent_name),
            config=TemporalOperationConfig(
                model=model_config, event=event_config, tool=tool_config, resolve_tool=resolve_tool_config
            ),
            parameter_transports=parameter_transports,
        )
        self._deps_type = deps_type
        self._non_retryable_model_errors = non_retryable_model_errors
        self._runtime = runtime
        # Every function toolset gets a child workflow definition, but a worker only registers the ones whose toolset
        # selects a child workflow when it's configured (see `worker_registrations`).
        self.child_workflow_toolsets: dict[type, tuple[str, str]] = {}
        """Each child workflow definition's toolset id and workflow name."""

    def execution_attempt(self) -> int:
        return activity.info().attempt if activity.in_activity() else 1

    def move_registration_to_end(self, registration: Callable[..., object]) -> None:
        self._registrations.remove(registration)
        self._registrations.append(registration)

    def register(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        name: str,
        config: TemporalOperationConfigValue,
    ) -> tuple[BoundDurableOperation[ParamsT, WireT, ResultT], Sequence[Callable[..., object]]]:
        transport = cast(TemporalParameterTransport[ParamsT, WireT], operation.parameter_transport)

        model_operation = isinstance(
            operation.operation_id,
            ModelRequestId | ModelCompactMessagesId | ModelCancelSuspendedResponseId | ModelCountTokensId,
        )
        capability_operation = isinstance(operation.operation_id, CapabilityOperationId)

        async def activity_handler(params: Any, deps: Any = None) -> ResultT:
            semantic_params = transport.load(cast(WireT, (params, deps)), runtime=self._runtime)
            async with heartbeating():
                with (
                    failed_unit_side_effects_as_details(),
                    non_retryable_subclasses_as_application_errors(
                        self._non_retryable_model_errors if model_operation else ()
                    ),
                ):
                    if model_operation:
                        with model_errors_as_application_errors(self._non_retryable_model_errors):
                            return await operation.handler(semantic_params)
                    if capability_operation:
                        with retry_requests_as_application_errors():
                            return flatten_unknown(
                                await operation.handler(semantic_params),
                                request_context_result=transport.returns_model_request_context,
                            )
                    return flatten_unknown(await operation.handler(semantic_params))

        # Existing operation transports retain their shipped wire dataclasses and activity
        # signatures. New operation ids ride this generic registration path and only need a
        # `TemporalParameterTransport` with `wire_type` and `result_type`.
        # Temporal's Pydantic payload converter deserializes `deps` by inspecting the
        # registered callable, so patch the exact function that the SDK will inspect.
        activity_handler.__annotations__ = {
            'params': transport.wire_type,
            'deps': self._deps_type | None,
            'return': transport.result_type,
        }
        registration = activity.defn(name=name)(activity_handler)
        child_workflow: tuple[type, str] | None = None
        registrations: list[Callable[..., object]] = [registration]
        operation_id = operation.operation_id
        if isinstance(operation_id, ToolsetCallToolId) and operation_id.toolset_kind == 'function':
            runtime = self._runtime

            async def run(self: object, params: Any, deps: Any = None) -> ResultT:
                if workflow.info().parent is None:
                    raise ApplicationError(
                        'Pydantic AI tool-call workflows must be started as child workflows.', non_retryable=True
                    )
                semantic_params = transport.load(cast(WireT, (params, deps)), runtime=runtime)
                call = cast(ToolsetCallToolParams, semantic_params)
                try:
                    result = cast(Awaitable[CallToolResult], operation.handler(semantic_params))
                    return cast(ResultT, flatten_unknown(await record_child_workflow_usage(call.ctx, result)))
                except TemporalError as e:
                    raise _carrying_failed_unit_side_effects(e) from e.__cause__
                except Exception as e:
                    raise _child_workflow_failure(e) from e

            # UTF-8 hex preserves the full operation name while using only Python identifier characters.
            encoded_name = name.encode().hex()
            class_name = f'_{encoded_name}__child_workflow'
            run.__qualname__ = f'{class_name}.run'
            run.__annotations__ = activity_handler.__annotations__
            child_workflow_name = f'{name}__child_workflow'
            child_workflow_registration = workflow.defn(name=child_workflow_name)(
                type(class_name, (), {'run': workflow.run(run)})
            )
            globals()[class_name] = child_workflow_registration
            child_workflow = (child_workflow_registration, child_workflow_name)
            self.child_workflow_toolsets[child_workflow_registration] = (operation_id.toolset_id, child_workflow_name)
            registrations.append(cast(Callable[..., object], child_workflow_registration))
        bound = TemporalBoundOperation(
            operation,
            registration=cast(Callable[..., Awaitable[ResultT]], registration),
            child_workflow=child_workflow,
            config=config,
        )
        return bound, tuple(registrations)


def _carrying_failed_unit_side_effects(error: TemporalError) -> TemporalError:
    """A tool's own `ApplicationError`, with what the tool enqueued and emitted as one more detail.

    It loses a detail of its own under that key (see `with_failed_unit_side_effects`).
    Any other error is returned as is.
    """
    if isinstance(error, ApplicationError) and (carried := with_failed_unit_side_effects(error)) is not None:
        return carried
    return error


def _child_workflow_failure(error: Exception) -> ApplicationError:
    """The error that fails a tool call's child workflow when the tool raised `error`.

    Like an exception in an activity, it fails the child workflow (subject to its retry policy) so the error reaches
    the parent's tool call, instead of failing the workflow task, which Temporal would retry forever. The retry policy
    names the non-retryable classes, but not their subclasses, which are marked here. A `FallbackExceptionGroup`'s
    members are matched against the retry policy by their class name, the type each would report here on its own.
    It carries what the tool enqueued and emitted before it raised, as an activity's does (see
    `with_failed_unit_side_effects`).
    """
    payload = failed_unit_side_effects(error)
    return ApplicationError(
        str(error),
        *(() if payload is None else ({FAILED_UNIT_SIDE_EFFECTS_KEY: payload},)),
        type=type(error).__name__,
        non_retryable=is_non_retryable(
            error, retry_policy=workflow.info().retry_policy, policy_type=lambda member: type(member).__name__
        ),
    )


def _scale_timeouts(config: ActivityConfig, events: int) -> None:
    """Give a burst's activity each event's timeout once per event, as the handler runs once per event in it."""
    for key in ('start_to_close_timeout', 'schedule_to_close_timeout'):
        if (timeout := config.get(key)) is not None:
            config[key] = timeout * events
