from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import cache
from typing import Any, Generic, Literal, Protocol, TypeVar, cast

# Re-exported from here, where `durable_exec` has always exposed them.
from .._run_context import durable_unit_scope as durable_unit_scope, in_durable_unit as in_durable_unit
from ._operation import (
    DurableOperation,
    DurableOperationConfig,
    DurableOperationId,
    DynamicToolsetCallToolParams,
    OperationConfigRole,
    ParameterTransports,
    ToolsetCallToolParams,
    resolve_tool_operation_config,
)
from ._operation_names import DurableOperationNamer, JournalOperationNamer

ParamsT = TypeVar('ParamsT')
WireT = TypeVar('WireT')
ResultT = TypeVar('ResultT')
ConfigT = TypeVar('ConfigT')
ParamsT_bound = TypeVar('ParamsT_bound')
WireT_bound = TypeVar('WireT_bound')
ResultT_bound = TypeVar('ResultT_bound')


class BoundDurableOperation(Generic[ParamsT_bound, WireT_bound, ResultT_bound], Protocol):
    """The caller a backend returns for one bound [`DurableOperation`][pydantic_ai.durable_exec.DurableOperation].

    Calling it runs the operation in a durable unit when the run is inside the engine's durable
    container, passing per-call `config` (such as a per-tool override) when there is one.
    """

    @property
    @abstractmethod
    def operation(self) -> DurableOperation[ParamsT_bound, WireT_bound, ResultT_bound]: ...

    @abstractmethod
    async def __call__(self, params: ParamsT_bound, *, config: object | None = None) -> ResultT_bound: ...

    # `config` remains engine-opaque because bound operations are stored across heterogeneous
    # engine implementations by `BaseDurabilityCapability`.


class DurableOperationBackend(ABC, Generic[ConfigT]):
    """Contract between `BaseDurabilityCapability` and an engine's durable primitive.

    Engine authors normally implement this by subclassing `CallableOperationBackend` or
    `RegisteredOperationBackend`. See
    [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    parameter_transports: ParameterTransports = ParameterTransports()
    """How each operation's parameters cross into a durable unit; unchanged unless the engine overrides it."""

    @abstractmethod
    def bind(
        self, operation: DurableOperation[ParamsT, WireT, ResultT]
    ) -> BoundDurableOperation[ParamsT, WireT, ResultT]: ...

    @abstractmethod
    def config_for_tool(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        tool: object | None,
        tool_name: str,
    ) -> ConfigT | Literal[False]: ...

    @abstractmethod
    def registrations(self) -> Sequence[Callable[..., object]]: ...

    def execution_attempt(self) -> int:
        """Which execution of the durable unit running now this is, called from inside the unit.

        It goes up each time the engine runs the unit again, for instance after a failure. An engine that counts the
        attempts or claims of a whole task, rather than of the unit, may skip numbers and start above `1`. A model
        unit's stream events record it as their origin's
        [`execution_attempt`][pydantic_ai.messages.ModelResponseOrigin.execution_attempt], so a consumer can drop the
        events of an earlier execution. Override it when the engine reports it; the default is `1`.
        """
        return 1


class _CallableBoundOperation(BoundDurableOperation[ParamsT, WireT, ResultT], Generic[ParamsT, WireT, ResultT]):
    def __init__(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        dispatch: Callable[[ParamsT, object | None], Awaitable[ResultT]],
    ) -> None:
        self._operation = operation
        self._dispatch = dispatch

    @property
    def operation(self) -> DurableOperation[ParamsT, WireT, ResultT]:
        return self._operation

    async def __call__(self, params: ParamsT, *, config: object | None = None) -> ResultT:
        return await self._dispatch(params, config)


class CallableOperationBackend(DurableOperationBackend[ConfigT]):
    """Base for engines that execute an async callback in a named durable unit.

    Subclasses implement `execute`; this base owns naming, configuration, cache identity, and
    result encoding. See the
    [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    def __init__(self, *, namer: DurableOperationNamer, config: DurableOperationConfig[ConfigT]) -> None:
        self._namer = namer
        self._config = config

    def bind(
        self, operation: DurableOperation[ParamsT, WireT, ResultT]
    ) -> BoundDurableOperation[ParamsT, WireT, ResultT]:
        async def dispatch(params: ParamsT, explicit_config: object | None) -> ResultT:
            label = operation.invocation_label(params) if operation.invocation_label is not None else None
            invocation_name = self._namer.invocation_name(operation.operation_id, label=label)
            # The bound protocol accepts engine-opaque explicit config because the capability
            # stores bound operations without carrying each backend's config parameter.
            resolved_config = (
                cast(ConfigT, explicit_config)
                if explicit_config is not None
                else self._config.base(operation.config_role, operation_id=operation.operation_id)
            )
            cache_key = operation.cache_identity.project(params)

            async def body() -> object:
                with durable_unit_scope():
                    return operation.result_codec.dump(await operation.handler(params))

            call = (
                params.ctx._tool_call  # pyright: ignore[reportPrivateUsage]
                if isinstance(params, ToolsetCallToolParams | DynamicToolsetCallToolParams)
                else None
            )
            payload = await self.execute(
                operation_id=operation.operation_id,
                name=invocation_name.operation_name,
                body=body,
                cache_key=cache_key,
                config=resolved_config,
                **(
                    {'args_as_sent': call.args_as_dict()}
                    if call is not None and _takes_args_as_sent(type(self))
                    else {}
                ),
            )
            return operation.result_codec.load(payload)

        return _CallableBoundOperation(operation, dispatch=dispatch)

    def config_for_tool(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        tool: object | None,
        tool_name: str,
    ) -> ConfigT | Literal[False]:
        return resolve_tool_operation_config(self._config, operation, tool=tool, tool_name=tool_name)

    def registrations(self) -> Sequence[Callable[..., object]]:
        return ()

    @abstractmethod
    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: ConfigT,
        args_as_sent: Mapping[str, Any] | None = None,
    ) -> object:
        """Execute `body` as one named durable unit.

        Args:
            operation_id: Typed identity of the semantic operation.
            name: Persisted durable unit name.
            body: Encoded semantic operation body.
            cache_key: Opaque hash inputs for engines that identify cached work by hash.
            config: Engine-specific durable unit configuration.
            args_as_sent: For a tool call, its arguments as the model or a dispatcher such as Code Mode sent them,
                before validation filled in defaults, so a journal engine can tell a replayed call that differs
                from the one it recorded. They can hold secrets, so store a digest of them, not the arguments. Passed only to an
                override that declares it.
        """
        ...


@cache
def _takes_args_as_sent(backend: type[CallableOperationBackend[Any]]) -> bool:
    """Whether `backend.execute` declares `args_as_sent`, which an override written before it existed doesn't."""
    return 'args_as_sent' in inspect.signature(backend.execute).parameters


class JournalCallableOperationBackend(CallableOperationBackend[ConfigT]):
    """Callable backend using the standard journal operation naming convention."""

    def __init__(
        self,
        *,
        agent_name: str,
        default_model_id: str | None = None,
        config: DurableOperationConfig[ConfigT],
    ) -> None:
        super().__init__(
            namer=JournalOperationNamer(agent_name, default_model_id=default_model_id or 'default'), config=config
        )


class RoleBasedOperationConfig(Generic[ConfigT]):
    """Resolve operation configuration from role defaults and an optional per-tool resolver."""

    def __init__(
        self,
        *,
        model: ConfigT,
        event: ConfigT,
        capability: ConfigT,
        tool: ConfigT,
        resolve_tool: Callable[[DurableOperationId, object | None, str], ConfigT | Literal[False]] | None = None,
    ) -> None:
        self._configs = {'model': model, 'event': event, 'capability': capability, 'tool': tool}
        self._resolve_tool = resolve_tool

    def base(self, role: OperationConfigRole, *, operation_id: DurableOperationId) -> ConfigT:
        if role == 'tool' and self._resolve_tool is not None:
            config = self._resolve_tool(operation_id, None, '')
            assert config is not False
            return config
        return self._configs[role]

    def for_tool(
        self,
        role: OperationConfigRole,
        *,
        operation_id: DurableOperationId,
        tool: object | None,
        tool_name: str,
    ) -> ConfigT | Literal[False]:
        assert role == 'tool'
        if self._resolve_tool is not None:
            return self._resolve_tool(operation_id, tool, tool_name)
        return self._configs['tool']


class RegisteredOperationBackend(DurableOperationBackend[ConfigT]):
    """Base for engines that register named SDK handlers while binding operations.

    Subclasses implement `register`; this base collects the returned worker registrations and
    owns naming and configuration. See
    [durable backend guide](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/).
    """

    def __init__(
        self,
        *,
        namer: DurableOperationNamer,
        config: DurableOperationConfig[ConfigT],
        parameter_transports: ParameterTransports | None = None,
    ) -> None:
        self._namer = namer
        self._config = config
        self._registrations: list[Callable[..., object]] = []
        if parameter_transports is not None:
            self.parameter_transports = parameter_transports

    def bind(
        self, operation: DurableOperation[ParamsT, WireT, ResultT]
    ) -> BoundDurableOperation[ParamsT, WireT, ResultT]:
        name = self._namer.operation_name(operation.operation_id)
        config = self._config.base(operation.config_role, operation_id=operation.operation_id)
        bound_operation, registrations = self.register(operation, name=name, config=config)
        self._registrations.extend(registrations)
        return bound_operation

    def config_for_tool(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        tool: object | None,
        tool_name: str,
    ) -> ConfigT | Literal[False]:
        return resolve_tool_operation_config(self._config, operation, tool=tool, tool_name=tool_name)

    def registrations(self) -> Sequence[Callable[..., object]]:
        return self._registrations

    @abstractmethod
    def register(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        name: str,
        config: ConfigT,
    ) -> tuple[BoundDurableOperation[ParamsT, WireT, ResultT], Sequence[Callable[..., object]]]: ...
