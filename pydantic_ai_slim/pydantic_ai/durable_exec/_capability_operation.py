from __future__ import annotations

import copy
import inspect
import warnings
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from dataclasses import KW_ONLY, dataclass, field, fields, replace
from functools import partial, update_wrapper, wraps
from itertools import accumulate
from typing import (
    TYPE_CHECKING,
    Any,
    ForwardRef,
    Generic,
    ParamSpec,
    Self,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)
from weakref import WeakKeyDictionary

from typing_extensions import TypeAliasType, is_protocol
from typing_inspection import typing_objects
from typing_inspection.introspection import is_union_origin

from pydantic_ai._enqueue import RecordedSideEffects
from pydantic_ai._function_schema import (
    FunctionSchema,
    extract_return_schema_type,
    find_typed_parameter,
    function_schema,
    validate_schema_signature,
)
from pydantic_ai._run_context import get_current_run_context
from pydantic_ai._utils import is_call_ctx, unwrap_annotated
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities.abstract import AbstractCapability, leaf_capabilities
from pydantic_ai.capabilities.wrapper import WrapperCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequestPart, ModelResponsePart
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import GenerateToolJsonSchema, RunContext
from pydantic_ai.usage import RunUsage

from ._operation import CacheIdentity
from ._operation_backend import BoundDurableOperation

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

ResultT = TypeVar('ResultT')
P = ParamSpec('P')
A = TypeVar('A', bound=Awaitable[Any])

_SYNC_NEVER_DURABLE_HOOKS = frozenset({'get_toolset', 'get_wrapper_toolset', 'get_wrapper_model'})
"""Sync hooks marked so collection can report why they cannot be durable.

The decorator still attaches a marker to these sync hooks so binding raises the specific
never-durable error instead of the generic sync-method error.
"""
_WRAP_NEVER_DURABLE_HOOKS = (
    'wrap_run',
    'wrap_node_run',
    'wrap_model_request',
    'wrap_tool_validate',
    'wrap_tool_execute',
    'wrap_output_validate',
    'wrap_output_process',
)
_NEVER_DURABLE_HOOKS = {
    **{
        name: f'`{name}` receives a handler callable, which cannot cross a durable boundary.'
        for name in _WRAP_NEVER_DURABLE_HOOKS
    },
    'wrap_run_event_stream': '`wrap_run_event_stream` receives a live stream and cannot be a durable operation.',
    'get_toolset': '`get_toolset` returns a live toolset and cannot be a durable operation.',
    'get_wrapper_toolset': '`get_wrapper_toolset` returns a live toolset and cannot be a durable operation.',
    'get_wrapper_model': '`get_wrapper_model` returns a live model and cannot be a durable operation.',
    'get_workspace': '`get_workspace` returns a live workspace backend and cannot be a durable operation.',
}


@dataclass(frozen=True)
class CapabilityOperationParams:
    """Parameters of a decorated capability operation: its bound arguments and the run context."""

    run_context: RunContext[Any]
    _: KW_ONLY
    arguments: dict[str, Any]
    model_id: str | None = None
    history_processed: bool = False  # TODO(v3): remove history_processed
    """Deprecated, to be removed in v3: it has no effect.

    Every capability's `process_history` runs before the whole `before_model_request` chain, so no operation needs
    to know whether the history was already processed.
    """

    def __post_init__(self) -> None:
        if self.history_processed:
            # `stacklevel=3` points the warning at the `CapabilityOperationParams(...)` call:
            # caller → generated `__init__` → `__post_init__` → `warn`.
            warnings.warn(
                '`CapabilityOperationParams.history_processed` is deprecated and has no effect: every '
                "capability's `process_history` runs before the whole `before_model_request` chain.",
                PydanticAIDeprecationWarning,
                stacklevel=3,
            )


_HISTORY_PROCESSED_KEY = '_history_processed'


def without_history_processed(serialized_run_context: dict[str, Any]) -> dict[str, Any]:
    """The serialized run context without the `history_processed` flag a 2.82.0 container carried in it.

    The flag has no effect anymore, so an operation dispatched by a 2.82.0 container runs as any other, and as in
    2.82.0 the flag never reaches the run context's `deserialize_run_context`, which a subclass may override.
    """
    if _HISTORY_PROCESSED_KEY not in serialized_run_context:
        return serialized_run_context
    return {key: value for key, value in serialized_run_context.items() if key != _HISTORY_PROCESSED_KEY}


@dataclass(frozen=True)
class CapabilityOperationResult(Generic[ResultT]):
    value: ResultT
    _: KW_ONLY
    usage_delta: RunUsage
    side_effects: RecordedSideEffects = field(default=None, compare=False)


def capability_operation_result_type(result_type: object) -> type[CapabilityOperationResult[Any]]:
    """Build `CapabilityOperationResult[ResultT]` for the operation's declared result type.

    Codecs use the parametrized wrapper to validate both the operation value and its usage delta
    when serializing and reconstructing `CapabilityOperationResult[ResultT]` across a durable boundary.
    """
    return cast(type[CapabilityOperationResult[Any]], cast(Any, CapabilityOperationResult)[result_type])


@dataclass
class ModelRequestContextProjection:
    """Serializable projection of a model request context for a durable boundary.

    `ModelRequestContext` carries a live `Model`, which cannot cross a durable boundary. This
    projection carries the serializable request state plus the registered `model_id`, then rebuilds
    or updates the live context on the other side.
    """

    messages: list[ModelMessage]
    _: KW_ONLY
    model_settings: dict[str, Any] | None
    model_request_parameters: ModelRequestParameters
    model_id: str | None
    streaming: bool
    attempt: int = 1
    """Which attempt at the request step this is, which a durable `prepare_model_request`, `after_model_request` or
    `on_model_request_error` hook reads as it would in-process."""

    @classmethod
    def from_context(cls, context: ModelRequestContext) -> Self:
        return cls(
            messages=context.messages,
            model_settings=cast(dict[str, Any] | None, context.model_settings),
            model_request_parameters=context.model_request_parameters,
            model_id=context.model_id,
            streaming=context.streaming,
            attempt=context.attempt,
        )

    def build_context(self, model: Model) -> ModelRequestContext:
        """Build the worker-side live model request context from this projection."""
        context = ModelRequestContext(
            model=model,
            messages=self.messages,
            model_settings=cast(ModelSettings | None, self.model_settings),
            model_request_parameters=self.model_request_parameters,
        )
        context.model_id = self.model_id
        context.streaming = self.streaming
        context.attempt = self.attempt
        return context

    def apply(self, context: ModelRequestContext, model: Model | None = None) -> None:
        if model is not None:
            context.model = model
        context.messages = self.messages
        context.model_settings = cast(ModelSettings | None, self.model_settings)
        context.model_request_parameters = self.model_request_parameters
        context.model_id = self.model_id
        context.streaming = self.streaming
        context.attempt = self.attempt


_Part = ModelRequestPart | ModelResponsePart


@dataclass
class _ObjectSource:
    """Which object a message or part a durable hook returned is.

    The one at `index` among the objects the hook was given, followed by those it returned before this one.
    """

    index: int
    _: KW_ONLY
    changed: list[str] = field(default_factory=list[str])
    """The fields the hook changed on that object in place, which the returned copy carries."""


@dataclass
class _HistoryObjects:
    """The messages a model request hook is given, and their parts, as they are before it runs."""

    messages: list[ModelMessage]
    parts: list[_Part]

    @classmethod
    def of(cls, messages: Iterable[ModelMessage]) -> _HistoryObjects:
        messages = list(messages)
        return cls(messages, [part for message in messages for part in message.parts])


class _RecordedAppends(list[ModelMessage]):
    """The `ModelRequestContext.messages` a durable hook gets, which records what it adds with `append`, `extend` or `+=`.

    In a `before_model_request` chain those messages are added to history as well (see `HistoryMirroringMessages`),
    which the workflow side does with what this records.
    """

    def __init__(self, messages: Iterable[ModelMessage], appended: list[ModelMessage]):
        super().__init__(messages)
        self._appended = appended

    def append(self, message: ModelMessage) -> None:
        super().append(message)
        self._appended.append(message)

    def extend(self, messages: Iterable[ModelMessage]) -> None:
        messages = list(messages)
        super().extend(messages)
        self._appended.extend(messages)

    def __iadd__(self, messages: Iterable[ModelMessage]) -> Self:
        self.extend(messages)
        return self


def _changed_fields(value: DataclassInstance, before: DataclassInstance, *, skip: str | None = None) -> list[str]:
    return [f.name for f in fields(value) if f.name != skip and getattr(value, f.name) != getattr(before, f.name)]


class HookHistoryWatch:
    """Inside a durable unit, what a model request hook does to the messages and parts it's given.

    A plain run keeps a hook's history changes through object identity: the request holds the history's own messages
    and parts, so a change made to them in place is a change to history, and `before_model_request` appends are added
    to history too. In the unit the hook gets copies, so this records which given object each returned message and
    part is, what the hook changed on it, and what it appended, for `_ModelRequestContextResult` to carry back.
    """

    def __init__(self, context: ModelRequestContext):
        self._given = _HistoryObjects.of(context.messages)
        # Compared with what the hook returns, to tell which fields it changed in place.
        self._before = _HistoryObjects.of(copy.deepcopy(self._given.messages))
        self._appended: list[ModelMessage] = []
        context.messages = _RecordedAppends(context.messages, self._appended)

    def result(self, context: ModelRequestContext) -> _ModelRequestContextResult:
        """The projection of the request context the hook returned, with where its messages and parts came from."""
        given = self._given
        returned = [*context.messages, *self._appended]
        # Positions by `id()`, which stays unique while every object here is alive; an object seen twice keeps the first.
        message_positions: dict[int, int] = {}
        for position, message in enumerate(given.messages):
            message_positions.setdefault(id(message), position)
        part_positions: dict[int, int] = {}
        for position, part in enumerate(given.parts):
            part_positions.setdefault(id(part), position)
        # From the snapshot: the hook may have changed the given messages' parts in place.
        part_starts = list(accumulate((len(message.parts) for message in self._before.messages), initial=0))

        message_sources: list[_ObjectSource | None] = []
        part_sources: list[list[_ObjectSource | None] | None] = []
        next_part = len(given.parts)
        for offset, message in enumerate(returned):
            message_source = self._source(message, message_positions, self._before.messages, skip='parts')
            message_positions.setdefault(id(message), len(given.messages) + offset)
            message_sources.append(message_source)
            sources: list[_ObjectSource | None] = []
            for part in message.parts:
                sources.append(self._source(part, part_positions, self._before.parts))
                part_positions.setdefault(id(part), next_part)
                next_part += 1
            # A given message that kept the parts it had, unchanged, doesn't list them: most of the history.
            kept_parts = (
                message_source is not None
                and (index := message_source.index) < len(given.messages)
                and [source.index if source is not None else None for source in sources]
                == list(range(part_starts[index], part_starts[index + 1]))
                and not any(source is not None and source.changed for source in sources)
            )
            part_sources.append(None if kept_parts else sources)

        return replace(
            _ModelRequestContextResult.from_context(context),
            # A plain list: the recording one can't be unpickled, as engines like DBOS journal results.
            messages=list(context.messages),
            message_sources=message_sources,
            part_sources=part_sources,
            appended_messages=list(self._appended),
        )

    @staticmethod
    def _source(
        value: DataclassInstance,
        positions: dict[int, int],
        before: Sequence[DataclassInstance],
        *,
        skip: str | None = None,
    ) -> _ObjectSource | None:
        index = positions.get(id(value))
        if index is None:
            return None
        # An object first seen among the returned ones had its changes carried where it was first seen.
        changed = _changed_fields(value, before[index], skip=skip) if index < len(before) else []
        return _ObjectSource(index, changed=changed)


@dataclass
class _ModelRequestContextResult(ModelRequestContextProjection):
    """The request context a durable model request hook returned, with what it did to the history's objects.

    The hook ran on copies, so `apply` puts the history's own messages and parts back where the hook kept them,
    with the changes it made to them in place, and adds what it appended to history through the live list, so
    history holds what it would after a plain run. The fields default to `None`, so a result recorded before they
    existed still loads, and is applied as it was then.
    """

    message_sources: list[_ObjectSource | None] | None = None
    """Per returned message, then per appended one, the given or earlier returned message it is, if any."""
    part_sources: list[list[_ObjectSource | None] | None] | None = None
    """Per message in `message_sources`, the source of each of its parts, or `None` when it kept the parts it had."""
    appended_messages: list[ModelMessage] | None = None
    """What the hook added to `request_context.messages` with `append`, `extend` or `+=`."""

    def apply_to_history(
        self, context: ModelRequestContext, given: _HistoryObjects, model: Model | None = None
    ) -> None:
        """Apply the returned context to `context`, whose messages were `given` before the hook ran."""
        live = context.messages
        self.apply(context, model)
        if self.message_sources is None or self.part_sources is None:
            return
        returned = [*self.messages, *(self.appended_messages or [])]
        messages = list(given.messages)
        parts = list(given.parts)
        rebuilt: list[ModelMessage] = []
        for copied, source, part_sources in zip(returned, self.message_sources, self.part_sources, strict=True):
            message = copied if source is None else _carry(messages[source.index], copied, source)
            if part_sources is None:
                parts.extend(message.parts)
            else:
                _keep_parts(message, copied, part_sources, parts)
            messages.append(message)
            rebuilt.append(message)
        context.messages = rebuilt[: len(self.messages)]
        if appended := rebuilt[len(self.messages) :]:
            # In a `before_model_request` chain this is the mirroring list, which adds them to history.
            live.extend(appended)


def _keep_parts(
    message: ModelMessage, copied: ModelMessage, sources: list[_ObjectSource | None], parts: list[_Part]
) -> None:
    """Give `message` the parts of `copied`, with the live part objects in `parts` where `sources` names them.

    Each kept part is added to `parts` as it is kept, as a later part of the same message can be the same object.
    """
    kept: list[_Part] = []
    for part, source in zip(copied.parts, sources, strict=True):
        kept.append(part if source is None else _carry(parts[source.index], part, source))
        parts.append(kept[-1])
    if len(kept) != len(message.parts) or any(part is not current for part, current in zip(kept, message.parts)):
        # The parts of `copied`, a message of the same kind as `message`.
        message.parts = cast(Any, kept)


_CarriedT = TypeVar('_CarriedT')


def _carry(live: _CarriedT, copied: object, source: _ObjectSource) -> _CarriedT:
    """`live`, with the fields the hook changed on its copy set from `copied`."""
    for name in source.changed:
        setattr(live, name, getattr(copied, name))
    return live


@dataclass(frozen=True)
class _ResolvedModelRequestContext:
    projection: ModelRequestContextProjection
    _: KW_ONLY
    model: Model | None = None

    def apply(self, context: ModelRequestContext, given: _HistoryObjects) -> None:
        """Apply the returned request context to the live `context`, whose messages were `given` before the hook ran."""
        if isinstance(self.projection, _ModelRequestContextResult):
            self.projection.apply_to_history(context, given, self.model)
        else:
            # Recorded by an engine that pickles results (DBOS) before hooks returned `_ModelRequestContextResult`.
            self.projection.apply(context, self.model)


@dataclass(frozen=True)
class CapabilityMethodDeclaration:
    """A capability method marked with `@durable_operation`, as collected for binding."""

    name: str
    _: KW_ONLY
    function: Callable[..., Awaitable[Any]]
    signature: inspect.Signature
    schema: FunctionSchema
    result_type: object
    ctx_parameter: str | None
    model_request_parameter: str | None = None

    @property
    def model_request_hook(self) -> bool:
        return self.model_request_parameter is not None

    @property
    def returns_model_request_context(self) -> bool:
        """Whether the operation returns the request context it takes.

        As `before_model_request` does, rather than a value of its own, as `after_model_request` does with its response.
        """
        return self.result_type is _ModelRequestContextResult


class CapabilityCacheIdentity(CacheIdentity[CapabilityOperationParams]):
    """Project the model, validated arguments, and run context into the cache identity.

    Hash-keyed engines consult this projection, while sequence-keyed engines ignore it. The model
    separates registered targets, the arguments identify the input, and the run context contributes
    durable run and step identity where the engine's cache policy supports it.
    """

    def project(self, params: CapabilityOperationParams) -> tuple[object, ...]:
        # Prefect reads the trailing RunContext to scope replay counters to their owning run.
        return (params.model_id, params.arguments, params.run_context)


@dataclass(frozen=True)
class _DurableOperationMarker:
    name: str
    _: KW_ONLY
    function: Callable[..., Awaitable[Any]]
    base_hook: bool = False


Marker = _DurableOperationMarker
_MARKER_ATTRIBUTE = '__pydantic_ai_durable_operation__'


def get_durable_operation_marker(obj: object) -> Marker | None:
    """Return the durable-operation marker attached to `obj`, if present."""
    return cast(Marker | None, getattr(obj, _MARKER_ATTRIBUTE, None))


def set_durable_operation_marker(obj: object, marker: Marker) -> None:
    """Attach a durable-operation `marker` to `obj`."""
    setattr(obj, _MARKER_ATTRIBUTE, marker)


def _validate_operation_name(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError(f'`durable_operation` name must be a string, got {type(name).__name__}')
    if not name:
        raise ValueError('`durable_operation` name must not be empty')
    return name


def durable_operation_dispatch(
    ctx: RunContext[Any], capability: AbstractCapability[Any], name: str
) -> Callable[[RunContext[Any], tuple[Any, ...], dict[str, Any]], Awaitable[Any]] | None:
    """The dispatcher the run installed for a capability's `@durable_operation(name)`, or `None` when it runs inline.

    The one place that reads the run's dispatchers, so a caller that needs to know in advance whether
    an operation leaves the workflow asks the same question `durable_operation` does.
    """
    operations = ctx._durable_operations  # pyright: ignore[reportPrivateUsage]
    capability_id = capability.id
    if operations is None or capability_id is None:
        return None
    dispatcher = operations.get((capability_id, name))
    if dispatcher is None:
        return None
    # The dispatcher runs the capability the run registered under this `id`, or the agent's capability
    # it was built from. Another instance sharing the `id`, such as one held in a registered
    # capability's field, runs inline as itself, like a nested capability with an `id` of its own.
    run_capabilities = ctx._run_capabilities_by_id or {}  # pyright: ignore[reportPrivateUsage]
    # Compared by identity: capabilities are dataclasses, so an equal copy of the registered one would compare equal.
    registered = run_capabilities.get(capability_id)
    if registered is not None and _stands_for(registered, capability):
        return dispatcher
    agent = ctx.agent
    if agent is not None and any(_stands_for(leaf, capability) for leaf in leaf_capabilities(agent.root_capability)):
        return dispatcher
    return None


def _stands_for(registered: AbstractCapability[Any], capability: AbstractCapability[Any]) -> bool:
    """Whether `registered` is `capability`, or a wrapper standing in for it."""
    return registered is capability or (
        isinstance(registered, WrapperCapability) and operation_capability(registered) is capability
    )


def operation_capability(capability: AbstractCapability[Any]) -> AbstractCapability[Any]:
    """The capability that declares the durable operations `capability` binds and dispatches under its `id`.

    A `WrapperCapability` sharing the `id` of the capability it wraps, as it does by default, is what the capability
    tree registers in that capability's place, so the operations bound under the `id` are the wrapped capability's.
    """
    # The rule is per wrapper, not per hook. An operation dispatches where the wrapped capability's decorated method
    # is called, so a wrapper's override of a hook runs in container code either way, and the wrapped hook dispatches
    # only if the override delegates to it, like `super()` does. A wrapper that declares durable operations of its
    # own keeps its place as the bound capability, as before: binding both under the one `id` could collide, so the
    # wrapped capability's operations then run inline, inside the wrapper's own units. Dispatching them too is
    # https://github.com/pydantic/pydantic-ai/issues/17048.
    while (
        isinstance(capability, WrapperCapability)
        and capability.id is not None
        and capability.wrapped.id == capability.id
        and not _declares_durable_operations(type(capability))
    ):
        capability = capability.wrapped
    return capability


_DECLARES_DURABLE_OPERATIONS: WeakKeyDictionary[type[AbstractCapability[Any]], bool] = WeakKeyDictionary()
"""Per capability class, whether it declares durable operations: asked on every dispatch through a wrapper."""


def _declares_durable_operations(cls: type[AbstractCapability[Any]]) -> bool:
    """Whether `collect_capability_operations` would find any operation on an instance of `cls`."""
    declares = _DECLARES_DURABLE_OPERATIONS.get(cls)
    if declares is None:
        declares = bool(_overridden_base_hooks(cls)) or next(_marked_members(cls), None) is not None
        _DECLARES_DURABLE_OPERATIONS[cls] = declares
    return declares


def dispatches_as_durable_operation(function: Callable[..., object]) -> bool:
    """Whether `function` is a capability's `@durable_operation` method, bound or bound through one `functools.partial`, that the current run dispatches as its own durable unit."""
    target: object = function
    bound_args: tuple[object, ...] = ()
    if isinstance(target, partial):
        partial_function = cast('partial[object]', target)
        target = partial_function.func
        bound_args = (*partial_function.args, *partial_function.keywords.values())
    capability: AbstractCapability[Any] | None = getattr(target, '__self__', None)
    marker = get_durable_operation_marker(target)
    if marker is None or not isinstance(capability, AbstractCapability):
        return False
    # As `_call_durable_operation` finds it: an explicit run context argument, else the ambient one.
    ctx: RunContext[Any] | None = get_current_run_context()
    for value in bound_args:
        if isinstance(value, RunContext):
            ctx = cast(RunContext[Any], value)
            break
    return ctx is not None and durable_operation_dispatch(ctx, capability, marker.name) is not None


def durable_operation(name: str) -> Callable[[Callable[P, A]], Callable[P, A]]:
    """Declare an async capability method as a durable operation.

    The method keeps its original signature. During a run with a durability capability, calls
    dispatch through that engine's activity, step, or task. Without durability, calls await the
    original method directly. The required `name` becomes part of persisted durable-unit names
    within the capability's required stable `id`, so it must essentially never change. The Python
    method itself can be renamed freely as long as `name` stays the same.

    ```python
    from pydantic_ai.capabilities import AbstractCapability, durable_operation
    from pydantic_ai.tools import RunContext


    class Audit(AbstractCapability):
        id = 'audit'

        @durable_operation(name='record')
        async def record(self, ctx: RunContext, message: str) -> bool:
            return bool(message)
    ```

    Args:
        name: The stable operation name. This can be passed positionally or by keyword.

    Returns:
        The marked method with its parameter and return types preserved.

    Raises:
        TypeError: If used without an explicit name or if the decorated method is synchronous.
        ValueError: If `name` is empty.
    """
    if callable(name):
        raise TypeError(
            '`durable_operation` requires an explicit operation name because it becomes persisted compatibility data '
            "and must not change when the function is renamed. Use `@durable_operation(name='operation_name')`."
        )
    name = _validate_operation_name(name)

    def decorate(target: Callable[P, A]) -> Callable[P, A]:
        if not inspect.iscoroutinefunction(target):
            if target.__name__ in _SYNC_NEVER_DURABLE_HOOKS:
                set_durable_operation_marker(
                    target,
                    Marker(
                        name=name,
                        function=cast(Callable[..., Awaitable[Any]], target),
                    ),
                )
                return target
            raise TypeError('`durable_operation` can only decorate async methods')
        marker = Marker(name=name, function=cast(Callable[..., Awaitable[Any]], target))

        @wraps(target)
        async def decorated(self: AbstractCapability[Any], *args: Any, **kwargs: Any) -> Any:
            return await _call_durable_operation(marker, self, args, kwargs)

        set_durable_operation_marker(decorated, marker)
        return cast(Callable[P, A], decorated)

    return decorate


async def _call_durable_operation(
    marker: Marker, capability: AbstractCapability[Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Call a `@durable_operation` method through the run's dispatcher, or inline when it has none."""
    target = marker.function
    # Bind the call so context parameters are visible regardless of calling style.
    bound = inspect.signature(target).bind(capability, *args, **kwargs)

    # Find the explicit or ambient run context that selects durable dispatch.
    ctx: RunContext[Any] | None = get_current_run_context()
    for value in bound.arguments.values():
        if isinstance(value, RunContext):
            ctx = cast(RunContext[Any], value)
            break
    if ctx is None:
        # Agent runs and durable scopes set the ambient context. Calls outside either scope
        # deliberately pass through to the undecorated method.
        return await target(capability, *args, **kwargs)

    request_context = next(
        (value for value in bound.arguments.values() if isinstance(value, ModelRequestContext)), None
    )
    given: _HistoryObjects | None = None

    # The run installs one dispatcher per bound operation on every context it builds. A
    # context without them was never prepared by a run (or was rebuilt worker-side, past
    # the boundary already), so the call belongs inline.
    dispatcher = durable_operation_dispatch(ctx, capability, marker.name)
    if dispatcher is None:
        result = await target.__get__(capability, type(capability))(*args, **kwargs)
    else:
        if request_context is not None:
            # Taken before dispatch: an engine that passes objects through lets the operation change them in place.
            given = _HistoryObjects.of(request_context.messages)
        result = await dispatcher(
            ctx,
            cast(tuple[object, ...], args),
            cast(dict[str, object], kwargs),
        )

    # Apply worker-side model-request mutations back to the live context.
    if request_context is not None and given is not None and isinstance(result, _ResolvedModelRequestContext):
        result.apply(request_context, given)
        return request_context
    return result


def base_hook_durable_operation(
    name: str,
) -> Callable[[Callable[..., Awaitable[ResultT]]], Callable[..., Awaitable[ResultT]]]:
    """Mark a base hook so every override inherits durable execution automatically."""
    name = _validate_operation_name(name)

    def decorate(function: Callable[..., Awaitable[ResultT]]) -> Callable[..., Awaitable[ResultT]]:
        set_durable_operation_marker(
            function,
            Marker(
                name=name,
                function=cast(Callable[..., Awaitable[Any]], function),
                base_hook=True,
            ),
        )
        return function

    return decorate


def collect_capability_operations(
    capability: AbstractCapability[Any],
) -> dict[str, CapabilityMethodDeclaration]:
    """Collect durable declarations with a two-phase MRO scan.

    The first phase finds overridden base hooks marked durable. The second finds directly marked
    methods, validates never-durable hooks and duplicate names, then builds typed declarations.
    """
    handlers = _overridden_base_hooks(type(capability))
    handlers.update(_marked_methods(capability, base_hooks=handlers))
    return {
        operation_name: _declaration(capability, operation_name, handler)
        for operation_name, handler in handlers.items()
    }


def _overridden_base_hooks(cls: type[AbstractCapability[Any]]) -> dict[str, Callable[..., Awaitable[Any]]]:
    """The overrides of base hooks marked durable, by operation name."""
    handlers: dict[str, Callable[..., Awaitable[Any]]] = {}
    for base in cls.__mro__[1:]:
        for method_name, base_member in vars(base).items():
            marker = get_durable_operation_marker(base_member)
            if marker is None or not marker.base_hook:
                continue
            member = getattr(cls, method_name)
            if member is not base_member:
                handlers[marker.name] = cast(Callable[..., Awaitable[Any]], member)
    return handlers


def _marked_members(cls: type[AbstractCapability[Any]]) -> Iterator[tuple[str, object, Marker]]:
    """The members of `cls` marked durable themselves, with their markers: not a durable base hook's own definition."""
    for method_name, member in inspect.getmembers(cls):
        marker = get_durable_operation_marker(member)
        if marker is not None and not (marker.base_hook and member is marker.function):
            yield method_name, member, marker


def _marked_methods(
    capability: AbstractCapability[Any], *, base_hooks: dict[str, Callable[..., Awaitable[Any]]]
) -> dict[str, Callable[..., Awaitable[Any]]]:
    """The methods marked directly, by operation name, rejecting never-durable hooks and names already taken."""
    handlers: dict[str, Callable[..., Awaitable[Any]]] = {}
    for method_name, member, marker in _marked_members(type(capability)):
        if reason := _NEVER_DURABLE_HOOKS.get(method_name):
            raise UserError(reason)
        if marker.name in base_hooks or marker.name in handlers:
            raise UserError(
                f'Duplicate durable operation name {marker.name!r} on capability {capability.id!r}. '
                'Use `@durable_operation(name=...)` or change the hook key.'
            )
        handlers[marker.name] = cast(Callable[..., Awaitable[Any]], member)
    return handlers


def _accepts_model_request_context_return(annotation: object, seen_aliases: frozenset[int] = frozenset()) -> bool:
    """Whether a declared return annotation admits the `ModelRequestContext` the operation returns.

    An alias that cannot be resolved to concrete types (a string value, an unresolvable name, a cycle, or a bare
    type parameter) admits it: only a return type that provably excludes the context is rejected.
    """
    annotation = unwrap_annotated(annotation)
    if annotation is Any or annotation is object:
        return True
    if isinstance(annotation, (str, ForwardRef, TypeVar)):
        return True
    if typing_objects.is_newtype(annotation):
        return _accepts_model_request_context_return(annotation.__supertype__, seen_aliases)
    origin: object = get_origin(annotation) or annotation
    if typing_objects.is_typealiastype(origin):
        value = _resolve_alias(origin, seen_aliases)
        return value is None or _accepts_model_request_context_return(value, seen_aliases | {id(origin)})
    if is_union_origin(origin):
        return any(_accepts_model_request_context_return(arg, seen_aliases) for arg in get_args(annotation))
    return _origin_admits_model_request_context(origin)


def _resolve_alias(alias: TypeAliasType, seen_aliases: frozenset[int]) -> object | None:
    """The value of a type alias, or `None` when it is circular or its value cannot be read."""
    if id(alias) in seen_aliases:
        return None
    try:
        return alias.__value__
    except Exception:
        return None


def _origin_admits_model_request_context(origin: object) -> bool:
    # A protocol's structural members can't be checked against the context, so it admits it, like the other
    # annotations `_accepts_model_request_context_return` cannot decide.
    if not isinstance(origin, type):
        return False
    origin_type: type[object] = origin
    return issubclass(origin_type, ModelRequestContext) or is_protocol(origin_type)


def _declaration(
    capability: AbstractCapability[Any], operation_name: str, handler: Callable[..., Awaitable[Any]]
) -> CapabilityMethodDeclaration:
    """The typed declaration of the operation `handler` implements."""
    original = get_durable_operation_marker(handler)
    function = original.function if original is not None else handler
    bound = function.__get__(capability, type(capability))
    signature = inspect.signature(bound)
    type_hints = get_type_hints(bound, include_extras=True)
    ctx_parameter = find_typed_parameter(
        function, type_hints, is_call_ctx, 'RunContext', callable_kind='Durable operation'
    )
    model_request_parameter = find_typed_parameter(
        function,
        type_hints,
        lambda annotation: annotation is ModelRequestContext,
        'ModelRequestContext',
        callable_kind='Durable operation',
    )
    validate_schema_signature(function, signature, type_hints, ctx_parameter)
    if (
        model_request_parameter is not None
        and signature.parameters[model_request_parameter].kind is inspect.Parameter.VAR_POSITIONAL
    ):
        raise UserError('ModelRequestContext cannot be used as a variadic positional parameter (`*args`)')
    # An override of a built-in hook returns what that hook returns, whatever its own annotation says: the response,
    # for `after_model_request`. A custom operation declares its own return: normally the request context itself.
    hook_return_hint = _hook_return_hint(capability, handler) if model_request_parameter is not None else None
    declared_return = type_hints.get('return')
    if (
        model_request_parameter is not None
        and hook_return_hint is None
        and declared_return is not None
        and not _accepts_model_request_context_return(declared_return)
    ):
        raise UserError(
            f'Durable operation {operation_name!r} takes a `ModelRequestContext`, so it must return one, but its '
            f'return is annotated as {declared_return!r}. Return the request context, modified in place or copied '
            'with `dataclasses.replace()`, and annotate the return as `ModelRequestContext`. To return another '
            'value, take the fields the operation needs, such as `messages`, instead of the whole '
            '`ModelRequestContext`.'
        )
    returns_model_request_context = model_request_parameter is not None and (
        hook_return_hint is None or hook_return_hint is ModelRequestContext
    )
    replacements: dict[str, object] = {}
    if model_request_parameter is not None:
        replacements[model_request_parameter] = ModelRequestContextProjection
    if returns_model_request_context:
        replacements['return'] = ModelRequestContextProjection
    schema = _capability_operation_schema(
        bound, signature, ctx_parameter, type_hints, annotation_replacements=replacements
    )
    result_type = (
        _ModelRequestContextResult
        if returns_model_request_context
        else extract_return_schema_type(hook_return_hint or type_hints.get('return'), bound)
    )
    return CapabilityMethodDeclaration(
        name=operation_name,
        function=function,
        signature=signature,
        schema=schema,
        result_type=result_type,
        ctx_parameter=ctx_parameter,
        model_request_parameter=model_request_parameter,
    )


def _hook_return_hint(capability: AbstractCapability[Any], handler: Callable[..., Any]) -> object:
    """What an override of a built-in model request hook returns, as the hook declares it, or `None` for another method.

    The override's own annotation may be missing, `Any` or a union, but the hook still returns what it always does: the
    request context from `before_model_request`, the response from `after_model_request`. The hook is found by the
    attribute the override is set as, which is the hook's name however the function itself was named.
    """
    for name, hook in vars(AbstractCapability).items():
        if inspect.isfunction(hook) and getattr(type(capability), name, None) is handler:
            return get_type_hints(hook, localns={'ModelRequestContext': ModelRequestContext}).get('return')
    return None


def _capability_operation_schema(
    function: Callable[..., Awaitable[Any]],
    signature: inspect.Signature,
    ctx_parameter: str | None,
    type_hints: dict[str, Any],
    *,
    annotation_replacements: dict[str, Any],
) -> FunctionSchema:
    # Only the validator is used, so field descriptions would go unread. Reading attribute docstrings is also slow on
    # Python < 3.13, where Pydantic re-parses a dataclass's whole module for each one
    # (https://github.com/pydantic/pydantic/issues/14309), and the `ModelRequestContextProjection` schema reaches every
    # message type. The arguments are the run's own values, not the model's, so their files keep `force_download`.
    if ctx_parameter is None and not annotation_replacements:
        return function_schema(
            function, GenerateToolJsonSchema, attribute_docstrings=False, resets_file_url_force_download=False
        )

    schema_target = _schema_target(function)
    schema_target.__annotations__ = {
        name: annotation_replacements.get(name, annotation)
        for name, annotation in type_hints.items()
        if name != ctx_parameter
    }
    schema_signature = signature.replace(
        parameters=[p for p in signature.parameters.values() if p.name != ctx_parameter]
    )
    cast(Any, schema_target).__signature__ = schema_signature

    annotations = schema_target.__annotations__
    parameters = schema_signature.parameters.values()
    cache_key = (
        (
            function.__module__,
            function.__qualname__,
            function.__doc__,
            tuple(annotations.items()),
            tuple((p.name, p.kind) for p in parameters),
        )
        if annotation_replacements
        and annotations.keys() <= annotation_replacements.keys()
        and all(p.name in annotation_replacements and p.default is p.empty for p in parameters)
        else None
    )
    if cache_key is not None and (cached := _FRAMEWORK_TYPED_SCHEMAS.get(cache_key)) is not None:
        return replace(cached, function=schema_target)
    schema = function_schema(
        schema_target,
        GenerateToolJsonSchema,
        takes_ctx=False,
        attribute_docstrings=False,
        resets_file_url_force_download=False,
    )
    if cache_key is not None:
        _FRAMEWORK_TYPED_SCHEMAS[cache_key] = schema
    return schema


_FRAMEWORK_TYPED_SCHEMAS: dict[tuple[Any, ...], FunctionSchema] = {}
"""Schemas of operations whose arguments are all framework-typed, such as a durable `before_model_request`.

Generating the `ModelRequestContextProjection` schema, which covers every message type, is most of
the cost of building an agent with such an operation, and Temporal's workflow sandbox re-imports the
workflow module on every run, so a module-level agent would rebuild it each time. The key holds only
the method's names, docstring and parameter shapes plus framework types that the sandbox passes
through, so a re-imported module hits the same entry, and no user-defined type is ever part of a key.
"""


def _schema_target(function: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Create a metadata-preserving callable whose signature can be adapted for schema generation."""

    async def target(**kwargs: Any) -> Any:  # pragma: no cover
        return kwargs

    return update_wrapper(target, function)


def bind_arguments(
    declaration: CapabilityMethodDeclaration,
    *,
    ctx: RunContext[Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    bound = declaration.signature.bind(*args, **kwargs)
    bound.apply_defaults()
    arguments = dict(bound.arguments)
    if declaration.ctx_parameter is not None:
        arguments.pop(declaration.ctx_parameter)
    for name, parameter in declaration.signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            arguments.update(arguments.pop(name))
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            arguments[name] = list(arguments[name])
    return cast(dict[str, Any], declaration.schema.validator.validate_python(arguments))


def bind_declaration_body(
    declaration: CapabilityMethodDeclaration, capability: AbstractCapability[Any]
) -> Callable[..., Awaitable[Any]]:
    """Bind the operation body the run's capability actually implements.

    The declaration was collected from the class the engine bound at construction, but a `for_run`
    replacement may be a specialized subclass, and its override is the implementation the run asked
    for. A decorated override is reached through its marker, which carries the undecorated target so
    binding it doesn't re-enter dispatch; an override of a `base_hook_durable_operation` hook carries
    no marker of its own and is bound as it stands. A replacement that doesn't carry the method at
    all falls back to the declared one, which is also what the lookup's default resolves to.
    """
    # A wrapper standing in for the declaring capability runs the declaring capability's body.
    capability = operation_capability(capability)
    member = getattr(type(capability), declaration.function.__name__, declaration.function)
    marker = get_durable_operation_marker(member)
    function = marker.function if marker is not None else member
    return function.__get__(capability, type(capability))


async def call_declaration(
    declaration: CapabilityMethodDeclaration,
    capability: AbstractCapability[Any],
    *,
    params: CapabilityOperationParams,
    model_request_context: ModelRequestContext | None = None,
) -> Any:
    bound = bind_declaration_body(declaration, capability)
    # The operation body runs as the capability, so name it on the context the way the hook chain
    # does: a context that crossed a durable boundary was rebuilt without the emitting capability,
    # and `RunContext.emit` resolves a `CapabilityEvent`'s owner through it.
    run_context = replace(params.run_context, _capability=capability)
    arguments = dict(params.arguments)
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for name, parameter in declaration.signature.parameters.items():
        if name == declaration.ctx_parameter:
            _add_argument(args, kwargs, name, run_context, keyword=parameter.kind is inspect.Parameter.KEYWORD_ONLY)
            continue
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            kwargs.update(arguments)
            continue
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            args.extend(arguments.pop(name))
            continue
        if name == declaration.model_request_parameter:
            if model_request_context is None:
                raise AssertionError(
                    'A model-request durable declaration was called without its model scope. '
                    'This is an internal Pydantic AI bug; please report it.'
                )
            value = model_request_context
        else:
            value = arguments.pop(name)

        _add_argument(
            args,
            kwargs,
            name,
            value,
            keyword=parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD),
        )
    return await bound(*args, **kwargs)


def _add_argument(args: list[Any], kwargs: dict[str, Any], name: str, value: Any, *, keyword: bool) -> None:
    """Pass `value` for the parameter `name`: by keyword, or positionally after the arguments already in `args`."""
    if keyword:
        kwargs[name] = value
    else:
        args.append(value)


async def recover_capability(ctx: RunContext[Any], *, capability_id: str) -> AbstractCapability[Any]:
    run_capabilities = ctx._run_capabilities_by_id or {}  # pyright: ignore[reportPrivateUsage]
    # The registered capability, a wrapper standing in for the declaring one included: the operation runs as it, as it
    # would inline, while `bind_declaration_body` runs the declaring capability's body.
    if capability := run_capabilities.get(capability_id):
        return capability
    agent = ctx.agent
    if agent is None:
        raise RuntimeError('A durable capability operation requires the worker agent on `RunContext`.')
    matches = [cap for cap in leaf_capabilities(agent.root_capability) if cap.id == capability_id]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one bound capability with id {capability_id!r}, found {len(matches)}.')
    capability = matches[0]
    if type(capability).for_run is AbstractCapability.for_run:
        return capability
    return await capability._for_run_keeping_authority(ctx)  # pyright: ignore[reportPrivateUsage]


CapabilityBoundOperation = BoundDurableOperation[CapabilityOperationParams, Any, Any]
