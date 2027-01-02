"""State a capability declares for each run, held by the run rather than by the capability instance."""

from __future__ import annotations

import itertools
import json
import time
import warnings
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, partial
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Self,
    TypeAlias,
    TypeGuard,
    get_origin,
    get_type_hints,
    overload,
)

from pydantic import PydanticSchemaGenerationError, PydanticUndefinedAnnotation, TypeAdapter, ValidationError
from typing_extensions import TypedDict, TypeVar

from ._utils import is_classvar_annotation, is_list, is_str_dict, own_annotations
from ._warnings import PydanticAIDeprecationWarning
from .exceptions import ApprovalRequired, CallDeferred, ModelRetry, RunCancelled, ToolFailed, UserError

if TYPE_CHECKING:
    from .capabilities.abstract import AbstractCapability
    from .tools import RunContext

__all__ = ('CapabilityState', 'CapabilityStateScope', 'CapabilityStateToolAccess', 'CapabilityStateValues')

StateT = TypeVar('StateT')

CapabilityStateScope: TypeAlias = Literal['run', 'activation']
"""How long a capability's [`CapabilityState`][pydantic_ai.capabilities.CapabilityState] lasts.

- `'run'`: until the run ends. It survives the capability being deactivated and activated again.
- `'activation'`: until the capability is deactivated, after its
  [`on_deactivate`][pydantic_ai.capabilities.AbstractCapability.on_deactivate] returns. Activating it again starts
  from a fresh value.

A `'conversation'` scope is planned: see https://github.com/pydantic/pydantic-ai/issues/17858.
"""

CapabilityStateToolAccess: TypeAlias = Literal['refuse', 'copy']
"""What a tool call, and code inside a durable unit, gets of a capability's
[`CapabilityState`][pydantic_ai.capabilities.CapabilityState].

Capability hooks run in the run's own code, which under durable execution is the durable container (a Temporal
workflow, a DBOS workflow, a Prefect flow), and read and change the run's value. Every engine rebuilds that value on
recovery by running the container's code again, so state that only hooks touch works the same in either mode. The
hooks of a tool call that a tool makes itself, through `ctx.tool_manager`, are the exception: see
[`CapabilityState`][pydantic_ai.capabilities.CapabilityState]. The mode decides what code inside a durable unit, such
as a tool, gets:

- `'refuse'`: reading the state inside a durable unit raises a [`UserError`][pydantic_ai.exceptions.UserError],
  because a change made there would be lost when the engine replays the unit's recorded result. Outside durable
  execution, a tool reads and changes the run's value.
- `'copy'`: each tool call, durable or not, works on its own copy of the value, taken when the call starts.
  What it changes is written back when the call returns or raises an outcome the run goes on from:
  [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], [`ToolFailed`][pydantic_ai.exceptions.ToolFailed],
  [`CallDeferred`][pydantic_ai.exceptions.CallDeferred], [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired],
  a cancellation or a validation error. A call that raises any other exception drops what it changed. Under durable
  execution the copy crosses into the durable unit and the change comes back in the unit's recorded result, so a
  replay or recovery writes back the same change; a unit that fails has no result to carry one, hence the rule. With
  `DBOSDurability`, when a recovery reuses the recorded result of a tool that is itself a `@DBOS.step`, the tool's
  change is there only if it ran in parallel with other calls in a run with a workspace. When a recovery reuses the
  result of such a parallel call, a change made in `before_tool_execute` or `after_tool_execute` around it isn't
  there.
  Code the call starts that outlives it, such as a task the tool doesn't await, raises a
  [`UserError`][pydantic_ai.exceptions.UserError] if it reads the state after the call has written its change back.
  The value must be serializable by Pydantic. Two capabilities of the same class that both hold such state need
  distinct `id`s, with or without durable execution: instances without an `id` aren't combined, and a tool call
  raises a [`UserError`][pydantic_ai.exceptions.UserError] if it can't tell their values apart. Two calls running at
  the same time that change the same state raise:
  see [`CapabilityState`][pydantic_ai.capabilities.CapabilityState]. A tool that changes such state should be
  `sequential`, unless each parallel call writes its own state.
"""


class CapabilityState(Generic[StateT]):
    """State a capability keeps for each run, declared on the capability class.

    The value lives on the run, not on the capability instance, so concurrent runs of one agent never share it, and
    the capability doesn't need a [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] copy to hold it.
    Declare it as a `ClassVar`, so it's never a dataclass field, a constructor parameter or part of an agent spec,
    and read it by calling the attribute with the run context: the first read in a run creates the value with
    `factory`. To update state, mutate the returned object in place. There's no setter: for a counter,
    put an `int` field on a mutable dataclass rather than declaring `CapabilityState(int)`.

    ```python {test="skip" lint="skip"}
    @dataclass
    class CallBudget(AbstractCapability[Any]):
        max_calls: int = 10  # configuration: a field

        @dataclass
        class Counts:  # state: lives on the run
            calls: int = 0

        counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts)

        async def after_tool_execute(self, ctx, *, call, tool_def, args, result):
            self.counts(ctx).calls += 1
            return result
    ```

    `for_run` itself shouldn't read or change the state, which emits a `PydanticAIDeprecationWarning` and will raise a
    [`UserError`][pydantic_ai.exceptions.UserError] in the next major version: the run holds a value for each
    capability instance, and can copy the instance `for_run` returns, so a value set there wouldn't follow the copy
    the hooks run on. Set it up in [`before_run`][pydantic_ai.capabilities.AbstractCapability.before_run],
    [`on_activate`][pydantic_ai.capabilities.AbstractCapability.on_activate] or another hook instead. A task
    `for_run` starts, such as a background worker, counts as `for_run` for as long as it runs, because it copies the
    context it was started in: start one that uses state from a hook instead.

    State that only capability hooks read and change works under every durable execution engine as it is, because
    the hooks run in the durable container, which the engine replays. For state a tool reads or changes, pass
    `tool_access='copy'`: each tool call then works on its own copy, which under durable execution crosses into the
    durable unit and comes back in its recorded result. With the default, `tool_access='refuse'`, reading the state
    inside a durable unit raises instead. Either way, a durable unit that isn't a tool call or a capability durable
    operation, such as a model request's, where an `event_stream_handler` runs, can't read the state: its result
    doesn't carry changes back.

    A tool call that a tool makes itself, through `ctx.tool_manager`, runs inside the outer call: its hooks read and
    change `tool_access='copy'` state on the outer call's copy. When the outer call runs in a durable unit in the run's
    own process, such as a DBOS step or a Prefect task, they read and change `tool_access='refuse'` state on the run's
    value, and that change isn't recorded in the unit's result: a replay that returns the result without running the
    unit doesn't make it again.

    With `tool_access='copy'`, a change conflicts when a tool call or durable unit changes a state that something
    else changed after the call started: another call running at the same time, or a hook. The call started from
    the value before that other change, so writing its value back would lose the other change, and with parallel
    calls which change was kept would depend on which call finished last. So the call raises a
    [`UserError`][pydantic_ai.exceptions.UserError] when it finishes instead. Calls that only read the state, that
    change different states, or that run one after the other never conflict.

    Conflicts are judged on the whole value of a state, not field by field: a change is any difference in its value,
    compared after Pydantic serializes and loads it, so a set whose items are listed in another order is the same
    value. So parallel calls that change two different fields of one value, or append to the same list,
    conflict too. Give values that change independently their own `CapabilityState`, or make the tool `sequential`.
    """

    factory: Callable[[], StateT]
    """Creates the value the first time a run reads it, and again after an `'activation'`-scoped value was dropped."""

    scope: CapabilityStateScope
    """How long the value lasts. See [`CapabilityStateScope`][pydantic_ai.capabilities.CapabilityStateScope]."""

    tool_access: CapabilityStateToolAccess
    """What a tool call and code inside a durable unit get.

    See [`CapabilityStateToolAccess`][pydantic_ai.capabilities.CapabilityStateToolAccess].
    """

    def __init__(
        self,
        factory: Callable[[], StateT],
        /,
        *,
        scope: CapabilityStateScope = 'run',
        tool_access: CapabilityStateToolAccess = 'refuse',
    ) -> None:
        """Declare state created by `factory`, a function or class called with no arguments.

        Args:
            factory: Creates a fresh value. Return a mutable object for state you update in place.
                Setup that needs the run context or I/O goes in
                [`on_activate`][pydantic_ai.capabilities.AbstractCapability.on_activate] instead. With
                `tool_access='copy'`, it must be a class (such as a dataclass or `list[str]`) or a function with a
                return annotation, of a type Pydantic can serialize, and it should return equal values each time it's
                called.
            scope: How long the value lasts: `'run'` (the default) or `'activation'`. Keep limits and anything else
                that must not reset when the model unloads and reloads the capability at `'run'`.
            tool_access: `'refuse'` (the default) or `'copy'`, which a tool that reads or changes the state needs.
                See [`CapabilityStateToolAccess`][pydantic_ai.capabilities.CapabilityStateToolAccess].
        """
        self.factory = factory
        self.scope = scope
        self.tool_access = tool_access
        self._label = 'CapabilityState'
        self._adapter: TypeAdapter[StateT] | None = _copy_adapter(factory) if tool_access == 'copy' else None

    def __set_name__(self, owner: type[Any], name: str) -> None:
        annotation = own_annotations(owner).get(name)
        if annotation is not None and not is_classvar_annotation(annotation):
            raise UserError(
                f'`{owner.__name__}.{name}` must be declared as `ClassVar[CapabilityState[...]]`: state lives on the '
                'run, and configuration goes in fields.'
            )
        self._label = f'{owner.__name__}.{name}'

    @overload
    def __get__(self, instance: None, owner: type[Any]) -> Self: ...

    @overload
    def __get__(self, instance: AbstractCapability[Any], owner: type[Any]) -> Callable[[RunContext[Any]], StateT]: ...

    def __get__(
        self, instance: AbstractCapability[Any] | None, owner: type[Any]
    ) -> Self | Callable[[RunContext[Any]], StateT]:
        if instance is None:
            return self
        return partial(self._get, instance)

    def _get(self, capability: AbstractCapability[Any], ctx: RunContext[Any]) -> StateT:
        store = ctx._run_state  # pyright: ignore[reportPrivateUsage]
        if store is None:
            raise UserError(
                f'`{self._label}` requires capability state. Use the context a hook or tool receives, or call '
                '`with_capability_state()` on a hand-built `RunContext` for testing.'
            )
        if _FOR_RUN_STORE.get() is store:
            # TODO(v3): raise a UserError instead of warning.
            warnings.warn(
                f"`{self._label}` shouldn't be used in `for_run`. Capability state lives on the run, held for each "
                'capability instance, and the run can copy the instance `for_run` returns, such as when it merges '
                "capabilities with the same `id`, so the copy the hooks run on wouldn't see it. Set up state in "
                '`before_run`, `on_activate` or another hook, and keep values `for_run` computes as fields on the '
                'instance it returns. This will raise a `UserError` in the next major version.',
                PydanticAIDeprecationWarning,
                stacklevel=2,
            )
        return store.get(capability, self)

    def _dump(self, value: StateT) -> Any:
        """`value` as JSON-compatible Python, to copy and carry across a durable boundary.

        The items of each set are sorted, so the same value dumps the same in every process.
        """
        assert self._adapter is not None, "only `tool_access='copy'` state is serialized"
        return _sorted_sets(self._adapter.dump_python(value, mode='json'), value)

    def _load(self, data: Any) -> StateT:
        """A new value from what `_dump` returned."""
        assert self._adapter is not None, "only `tool_access='copy'` state is serialized"
        return self._adapter.validate_python(data)

    def _same_value(self, data: Any, other: Any) -> bool:
        """Whether two values `_dump` returned are equal.

        Compared as loaded values, not as dumps: the same value can dump differently, such as a set nested in another
        set, whose items `_dump` can't sort, or a set recorded by a process that didn't sort them.
        """
        return data == other or self._load(data) == self._load(other)

    def __repr__(self) -> str:
        return f'CapabilityState({self._label}, scope={self.scope!r}, tool_access={self.tool_access!r})'


def _copy_adapter(factory: Callable[[], Any]) -> TypeAdapter[Any]:
    """The adapter that serializes the values `factory` creates, or `UserError` if Pydantic can't."""
    if isinstance(factory, type) or get_origin(factory) is not None:
        # A class, or a parameterized generic such as `list[str]`, which is called to create the value.
        value_type: Any = factory
    else:
        try:
            value_type = get_type_hints(factory).get('return')
        except (NameError, TypeError):
            value_type = None
        if value_type is None:
            raise UserError(
                "`CapabilityState(..., tool_access='copy')` needs a factory that's a class, or a function with a "
                'return annotation Python can resolve, so the value can be serialized.'
            )
    try:
        return TypeAdapter(value_type)
    except (PydanticSchemaGenerationError, PydanticUndefinedAnnotation) as error:
        raise UserError(
            f"`CapabilityState(..., tool_access='copy')` needs a value Pydantic can serialize, and {value_type!r} "
            f"isn't one: {error}"
        ) from error


def _sorted_sets(data: Any, value: Any) -> Any:
    """`data`, `value` dumped in JSON mode, with the items of each set sorted.

    Pydantic dumps a `set` or `frozenset` in iteration order, which for strings depends on `PYTHONHASHSEED`, so the same
    value would dump differently in another process, and a Prefect cache key holding it would differ between a run and
    its retry on another worker. Walking `value` alongside its dump tells which lists in `data` hold a set: a mapping's
    items and a dataclass's or model's fields are dumped under their keys and names. The items of a set nested in
    another set, under a key that isn't a string, or in a field dumped under an alias, aren't sorted: they can't be
    matched to the value they came from.
    """
    if _is_set(value) and is_list(data):
        return sorted(data, key=partial(json.dumps, sort_keys=True))
    if is_str_dict(data):
        if _is_mapping(value):
            return {key: _sorted_sets(item, value.get(key)) for key, item in data.items()}
        # A dataclass or model, whose fields are dumped under their names.
        return {key: _sorted_sets(item, getattr(value, key, None)) for key, item in data.items()}
    if _is_list_or_tuple(value) and is_list(data) and len(value) == len(data):
        return [_sorted_sets(item, item_value) for item, item_value in zip(data, value, strict=True)]
    return data


def _is_set(value: Any) -> TypeGuard[set[Any] | frozenset[Any]]:
    """Whether `value` is a set, which Pydantic dumps to a list in iteration order."""
    return isinstance(value, set | frozenset)


def _is_mapping(value: Any) -> TypeGuard[Mapping[Any, Any]]:
    """Whether `value` is a mapping, whose items are dumped under their keys."""
    return isinstance(value, Mapping)


def _is_list_or_tuple(value: Any) -> TypeGuard[list[Any] | tuple[Any, ...]]:
    """Whether `value` is a list or a tuple, which dump to a list in JSON mode."""
    return isinstance(value, list | tuple)


def state_key(capability: AbstractCapability[Any], state: CapabilityState[Any]) -> str:
    """The name a `tool_access='copy'` value has across a durable boundary: the capability's `id` and the state."""
    label = state._label  # pyright: ignore[reportPrivateUsage]
    return label if capability.id is None else f'{capability.id}:{label}'


@cache
def _copy_states(capability_type: type[Any]) -> tuple[CapabilityState[Any], ...]:
    """The `tool_access='copy'` states a capability class declares, including inherited ones."""
    states: dict[int, CapabilityState[Any]] = {}
    for klass in capability_type.__mro__:
        for value in vars(klass).values():
            if isinstance(value, CapabilityState) and value.tool_access == 'copy':
                states.setdefault(id(value), value)  # pyright: ignore[reportUnknownArgumentType]
    return tuple(states.values())


def _conflict_error(state: CapabilityState[Any]) -> UserError:
    return UserError(
        f'`{state._label}` was changed by a tool call or durable unit, and while it ran, by another call running at '  # pyright: ignore[reportPrivateUsage]
        'the same time or by a hook. The call started from the value before the other change, so writing its value '
        'back would lose that change. Change the state from one call at a time, for example by making the tool '
        '`sequential`, or give values that change independently their own `CapabilityState`.'
    )


def _ambiguous_error(capability: AbstractCapability[Any], state: CapabilityState[Any]) -> UserError:
    name = type(capability).__name__
    return UserError(
        f"More than one `{name}` in this run holds `{state._label}` with `tool_access='copy'`, which a tool call or "  # pyright: ignore[reportPrivateUsage]
        f"durable unit finds by the capability's `id`: construct each with a distinct `id`, such as "
        f"`{name}(id='...')`."
    )


@dataclass
class CapabilityStateWrite:
    """A change a durable unit made to `tool_access='copy'` state, carried in the unit's recorded result."""

    base: Any
    """The serialized value the unit started from: the run takes the change only if its value still equals it."""

    value: Any
    """The serialized value the unit left."""


class _Copy:
    """A call's or unit's copy of one state: the serialized value it started from, and its value now."""

    def __init__(self, capability: AbstractCapability[Any], state: CapabilityState[Any], base: Any, value: Any) -> None:
        self.capability = capability
        # An instance attribute, not a class-level field: a type checker treats a class-level `CapabilityState` as the
        # descriptor it is, so reading it from an instance would go through `CapabilityState.__get__`.
        self.state = state
        self.base = base
        self.value = value


class StateCopies:
    """The copies of `tool_access='copy'` state that one tool call or durable unit body works on.

    Each is made the first time it's read, from `snapshot`: the serialized values when the call or unit started, by
    `state_key`. A state the snapshot doesn't hold starts from its factory.

    `key` names a capability's state, `state_key` by default: the run's own store names a `for_run` copy's state by the
    instance it was made from (see `CapabilityStateValues._key`).

    With `one_capability_per_key`, two capabilities whose state has the same key raise `UserError`. Only the run's own
    store can check that: inside a durable unit, the instance a tool holds and the one a hook gets can differ, and the
    container finds an ambiguous key when it writes the change back.
    """

    def __init__(
        self,
        snapshot: Mapping[str, Any],
        *,
        key: Callable[[AbstractCapability[Any], CapabilityState[Any]], str] = state_key,
        one_capability_per_key: bool = False,
    ) -> None:
        self._snapshot = snapshot
        self._copies: dict[str, _Copy] = {}
        self._key = key
        self._one_capability_per_key = one_capability_per_key

    def get(self, capability: AbstractCapability[Any], state: CapabilityState[StateT]) -> StateT:
        return self._copy(capability, state).value

    def set(self, capability: AbstractCapability[Any], state: CapabilityState[StateT], value: StateT) -> None:
        self._copy(capability, state).value = value

    def view(self) -> dict[str, Any]:
        """The serialized values as this call or unit sees them now, for a durable unit it starts."""
        return {**self._snapshot, **{key: copy.state._dump(copy.value) for key, copy in self._copies.items()}}  # pyright: ignore[reportPrivateUsage]

    def changes(self) -> Iterator[tuple[str, _Copy, Any]]:
        """Each copy whose value differs from the one it started from, with its key and its serialized value."""
        for key, copy in self._copies.items():
            value = copy.state._dump(copy.value)  # pyright: ignore[reportPrivateUsage]
            if not copy.state._same_value(value, copy.base):  # pyright: ignore[reportPrivateUsage]
                yield key, copy, value

    def _copy(self, capability: AbstractCapability[Any], state: CapabilityState[Any]) -> _Copy:
        key = self._key(capability, state)
        if (copy := self._copies.get(key)) is None:
            if key in self._snapshot:
                base = self._snapshot[key]
                value = state._load(base)  # pyright: ignore[reportPrivateUsage]
            else:
                value = state.factory()
                base = state._dump(value)  # pyright: ignore[reportPrivateUsage]
            copy = self._copies[key] = _Copy(capability, state, base, value)
        elif self._one_capability_per_key and copy.capability is not capability:
            raise _ambiguous_error(capability, state)
        return copy


TOOL_CALL_OUTCOMES: tuple[type[Exception], ...] = (
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    ToolFailed,
    RunCancelled,
    ValidationError,
)
"""The exceptions a tool call ends with as an outcome the run goes on from, whose state changes are written back.

A durable unit records these in its result rather than failing (see `wrap_tool_call_result`), so the change it made
comes back with them. Any other exception fails the unit, which leaves no result to carry a change, so a call outside
durable execution drops its changes on one too.
"""


@dataclass
class _ToolCallScope:
    store: CapabilityStateValues
    copies: StateCopies
    # Set once the call has finished and written its changes back, for code the call started that outlives it.
    closed: bool = False


_TOOL_CALL_SCOPE: ContextVar[_ToolCallScope | None] = ContextVar('pydantic_ai.capability_state_scope', default=None)


class _MergedWrite(TypedDict):
    """One write back to a run's value. A plain `dict` at runtime."""

    time_ns: int
    """When the call wrote."""
    order: int
    """The write's place among the writes of its process."""
    base: object
    """The serialized value the call started from."""
    value: object
    """The serialized value the call wrote."""


MergedState: TypeAlias = dict[str, _MergedWrite]
"""What a tool call wrote back to the run's values, by state key.

Built-in types only, so a recording that holds it loads in a version that doesn't read it.
"""


_MERGE_ORDER = itertools.count()
"""Orders the writes of one process that the clock stamps with the same time."""


@dataclass
class _MergeLog:
    """What `CapabilityStateValues.logging_merges` is collecting."""

    store: CapabilityStateValues
    merged: MergedState
    root_capability: AbstractCapability[Any]


_MERGE_LOG: ContextVar[_MergeLog | None] = ContextVar('pydantic_ai.capability_state_merge_log', default=None)


_FOR_RUN_STORE: ContextVar[CapabilityStateValues | None] = ContextVar(
    'pydantic_ai.capability_state_for_run', default=None
)


@contextmanager
def refusing_state_in_for_run(store: CapabilityStateValues | None) -> Generator[None]:
    """Warn when the `for_run` that runs inside this block uses `CapabilityState` of `store`, the run's values.

    The run holds a value for each capability instance, and can copy the instance `for_run` returns: `combine` merging
    capabilities with the same `id`, or `with_authority` lowering one. A value `for_run` set wouldn't follow the copy
    the hooks run on, and one it read could be a value the hooks never see. Keyed by the store, so a run `for_run`
    starts, with values of its own, reads them as usual.
    """
    # Restored with `set` rather than `reset`, as `tool_call_scope` does.
    previous = _FOR_RUN_STORE.get()
    _FOR_RUN_STORE.set(store)
    try:
        yield
    finally:
        _FOR_RUN_STORE.set(previous)


@contextmanager
def outside_for_run() -> Generator[None]:
    """Let code a `for_run` calls that isn't the capability's own, such as a `DynamicCapability` factory, use state.

    A factory runs from `for_run` on a per-step capability's first step, and from the graph on every later step, so
    warning inside `for_run` only would warn on the first step alone. The capabilities it returns get their own
    `for_run`, which warns as usual.
    """
    previous = _FOR_RUN_STORE.get()
    _FOR_RUN_STORE.set(None)
    try:
        yield
    finally:
        _FOR_RUN_STORE.set(previous)


@contextmanager
def outside_tool_call_scope() -> Generator[None]:
    """Run capability hooks a tool call fires, such as the `on_activate` of a `load_capability` call, on the run's values.

    Hooks read and change the run's values, not a tool call's copies: a copy is written back even when the call
    fails, so a failed load's `on_activate` would otherwise leave its `scope='activation'` value to the next load.
    """
    previous = _TOOL_CALL_SCOPE.get()
    _TOOL_CALL_SCOPE.set(None)
    try:
        yield
    finally:
        _TOOL_CALL_SCOPE.set(previous)


def _with_wrapped(leaves: list[AbstractCapability[Any]]) -> list[AbstractCapability[Any]]:
    """`leaves`, and what the wrappers among them wrap: a wrapper stands in the run's tree for the leaf it wraps."""
    from .capabilities.wrapper import WrapperCapability

    found = list(leaves)
    for leaf in leaves:
        while isinstance(leaf, WrapperCapability):
            leaf = leaf.wrapped
            found.append(leaf)
    return found


class CapabilityStateValues:
    """One run's [`CapabilityState`][pydantic_ai.capabilities.CapabilityState] values, by capability.

    Shared by reference with every `RunContext` of the run. A capability's `for_run` copy and the instance it was made
    from share one set of values, so a toolset built on the instance the agent was constructed with reads the state
    of the run's copy. Inside `tool_call_scope`, `tool_access='copy'` state reads and writes the call's own copies.
    """

    def __init__(self) -> None:
        # Each entry keeps the instance it's keyed by alive, so its `id` can't be reused during the run.
        self._handles: dict[int, tuple[AbstractCapability[Any], AbstractCapability[Any]]] = {}
        # The values are of the type each `CapabilityState` declares, which a mapping of mixed types can't express.
        self._values: dict[int, tuple[AbstractCapability[Any], dict[CapabilityState[Any], Any]]] = {}
        # The distinct `for_run` copies each source instance resolved to that are still in the run's tree.
        self._live_copies: dict[int, dict[int, AbstractCapability[Any]]] = {}
        # The (capability, state) pairs a durable unit's change replaces without a conflict check: see `last_writer_wins`.
        self._last_writer_wins: set[tuple[int, int]] = set()
        # Each retired copy, with the copy that took over its `scope='run'` values.
        self._successors: dict[int, tuple[AbstractCapability[Any], AbstractCapability[Any]]] = {}
        # Each `for_run` copy, with the instance it was made from, which names its `tool_access='copy'` values.
        self._namers: dict[int, tuple[AbstractCapability[Any], AbstractCapability[Any]]] = {}
        # What calls that didn't run again had written back, held until `apply_held_merges`.
        self._held_merges: list[MergedState] = []
        self._closed = False

    def get(self, capability: AbstractCapability[Any], state: CapabilityState[StateT]) -> StateT:
        """The value of `state` for `capability` in this run, created on first read."""
        self._check_open(state)
        if (copies := self._scope_copies(state)) is not None:
            return copies.get(self._owner(capability, state), state)
        return self._get(self._owner(capability, state), state)

    def set(self, capability: AbstractCapability[Any], state: CapabilityState[StateT], value: StateT) -> None:
        """Replace the value of `state` for `capability` in this run."""
        self._check_open(state)
        if (copies := self._scope_copies(state)) is not None:
            copies.set(self._owner(capability, state), state, value)
        else:
            self._set(self._owner(capability, state), state, value)

    def snapshot(self) -> dict[str, Any]:
        """The serialized `tool_access='copy'` values by `state_key`, for a durable unit or tool call to start from.

        Code that outlives the tool call it started in, such as a task the tool didn't await, gets the run's values:
        the call has written its copies back, so the run's values hold its changes.
        """
        if (scope := _TOOL_CALL_SCOPE.get()) is not None and scope.store is self and not scope.closed:
            return scope.copies.view()
        return self._snapshot()

    def last_writer_wins(self, capability: AbstractCapability[Any], state: CapabilityState[Any]) -> None:
        """Let the change a call makes to `state` for `capability` replace the value even if something else changed it.

        For a capability that keeps scheduling its tool calls at the same time, as a run a durable engine recorded
        before it made them sequential must, and that took the last write instead of a conflict before it kept its
        state here. Private: it's no part of `CapabilityState`.
        """
        self._last_writer_wins.add((id(self._handle(capability)), id(state)))

    def apply_writes(
        self, root_capability: AbstractCapability[Any], writes: Mapping[str, CapabilityStateWrite]
    ) -> None:
        """Write back what a durable unit changed, or raise `UserError` for a change that conflicts with another."""
        for key, write in writes.items():
            capability, state = self._resolve(root_capability, key)
            self._merge(capability, state, write.base, state._load(write.value))  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def logging_merges(self, root_capability: AbstractCapability[Any]) -> Generator[MergedState]:
        """Collect what tool calls inside this block write back to the run's values, for `hold_merges`.

        For a tool call whose recorded result a durable engine returns on recovery without running it again, while the
        run that gets it starts from values the call never changed. A write is collected only when its key resolves,
        among `root_capability`'s capabilities, to the capability the call changed, which is the one a replay writes to.
        """
        merged: MergedState = {}
        previous = _MERGE_LOG.get()
        _MERGE_LOG.set(_MergeLog(self, merged, root_capability))
        try:
            yield merged
        finally:
            _MERGE_LOG.set(previous)

    def hold_merges(self, merged: MergedState) -> None:
        """Hold what `logging_merges` collected from a call that isn't running again, for `apply_held_merges`.

        Held rather than applied as each result arrives, so a call running alongside, whose result wasn't recorded,
        starts from the same values whichever finishes first.
        """
        self._held_merges.append(merged)

    def apply_held_merges(self, root_capability: AbstractCapability[Any], *, run_ended: bool = False) -> None:
        """Make the held writes, in the order they were first made, leaving alone state written since.

        Unlike `apply_writes`, this never raises: a state that a call running again has already changed keeps that
        call's value, and one whose capability isn't found among the run's stays unchanged.
        """
        if (scope := _TOOL_CALL_SCOPE.get()) is not None and scope.store is self:
            return  # A call reads and writes its own copies: the writes wait for the run's code.
        held, self._held_merges = self._held_merges, []
        history: dict[str, list[_MergedWrite]] = {}
        for merged in held:
            for key, write in merged.items():
                history.setdefault(key, []).append(write)
        for key, writes in history.items():
            try:
                capability, state = self._resolve(root_capability, key, through_wrappers=True)
            except UserError:
                continue  # Such as a capability only a tool holds, which the run doesn't list.
            if run_ended and state.scope == 'activation':
                continue  # Deactivating the capabilities dropped it.
            self._replay(capability, state, writes)

    def _replay(
        self, capability: AbstractCapability[Any], state: CapabilityState[Any], writes: list[_MergedWrite]
    ) -> None:
        """Make `writes` to one state in the order they were first made, skipping those made over another value."""
        start = value = state._dump(self.get(capability, state))  # pyright: ignore[reportPrivateUsage]
        # A clock that jumps back between two parallel calls may drop the later write.
        for write in sorted(writes, key=lambda write: (write['time_ns'], write['order'])):
            base, written = write['base'], write['value']
            # A write from `start` again means its call never saw the writes before it, such as after two crashes.
            if state._same_value(base, value) or state._same_value(base, start):  # pyright: ignore[reportPrivateUsage]
                value = written
        if not state._same_value(value, start):  # pyright: ignore[reportPrivateUsage]
            self.set(capability, state, state._load(value))  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def tool_call_scope(self) -> Generator[None]:
        """Give the tool call that runs inside this scope its own copies of `tool_access='copy'` state.

        What the call changed is written back when it returns or raises one of `TOOL_CALL_OUTCOMES`, such as
        `ModelRetry`, or `UserError` is raised if another call changed the same state since this one started. A call
        that raises any other exception drops its changes, as a durable unit that fails does.
        """
        copies = StateCopies(self.snapshot(), key=self._key, one_capability_per_key=True)
        # Restored with `set` rather than `reset`, as `recording_unit_side_effects` does: a Temporal workflow torn
        # down while the call is suspended closes it in another `Context`.
        previous = _TOOL_CALL_SCOPE.get()
        scope = _ToolCallScope(self, copies)
        _TOOL_CALL_SCOPE.set(scope)
        try:
            yield
        except TOOL_CALL_OUTCOMES:
            _TOOL_CALL_SCOPE.set(previous)
            scope.closed = True
            self._merge_copies(copies)
            raise
        finally:
            _TOOL_CALL_SCOPE.set(previous)
            scope.closed = True
        self._merge_copies(copies)

    def alias(self, source: AbstractCapability[Any], resolved: AbstractCapability[Any]) -> None:
        """Record that `for_run` resolved `source` to `resolved` for this run, so both read the same values."""
        if source is resolved:
            return
        handle = self._handle(resolved)
        previous = self._handles.get(id(source))
        live_copies = self._live_copies.setdefault(id(source), {})
        if previous is not None and previous[1] is not handle and id(previous[1]) not in live_copies:
            # A copy retired on an earlier step, such as one a per-step capability dropped for a step.
            self._succeed(previous[1], handle)
        self._handles[id(source)] = (source, handle)
        # `for_run`'s result is aliased before the instance it was called on, which a tool holds, so that one names it.
        self._namers[id(handle)] = (handle, source)
        live_copies[id(handle)] = handle
        # State read before the copy existed, such as by `get_workspace`, which runs before `for_run`, moves to it.
        if (moved := self._values.pop(id(source), None)) is not None:
            _, values = self._values.setdefault(id(handle), (handle, {}))
            values.update(moved[1])

    def retire(self, capability: AbstractCapability[Any]) -> None:
        """Record that `capability` and what it wraps left the run's tree, such as when a per-step capability is replaced."""
        from .capabilities.combined import CombinedCapability
        from .capabilities.wrapper import WrapperCapability

        pending = [capability]
        while pending:
            node = pending.pop()
            for source_id, copies in self._live_copies.items():
                if copies.pop(id(node), None) is not None and self._handles[source_id][1] is not node:
                    # A per-step capability that copied its source again on this step, before retiring this copy.
                    self._succeed(node, self._handles[source_id][1])
            if isinstance(node, CombinedCapability):
                pending.extend(node.capabilities)
            elif isinstance(node, WrapperCapability):
                pending.append(node.wrapped)

    def drop(self, capability: AbstractCapability[Any], scope: CapabilityStateScope) -> None:
        """Drop `capability`'s values of `scope`, so the next read creates them again."""
        handle = self._handle(capability)
        if (entry := self._values.get(id(handle))) is not None:
            values = entry[1]
            for state in [state for state in values if state.scope == scope]:
                del values[state]
            if not values:
                # A retired copy left holding nothing must not stay an owner of its `state_key`s.
                del self._values[id(handle)]

    def close(self) -> None:
        """Drop every value at the end of the run, and refuse reads from then on."""
        self._closed = True
        self._values.clear()
        self._handles.clear()
        self._successors.clear()
        self._namers.clear()

    def _succeed(self, retired: AbstractCapability[Any], successor: AbstractCapability[Any]) -> None:
        """Move `retired`'s `scope='run'` values to `successor`, the copy that replaced it, and read them there from now on.

        `scope='run'` state outlasts a deactivation, and a retired owner left holding it would hold a second value under
        the same `state_key`. Its `scope='activation'` values stay, for its own `on_deactivate` to release before `drop`
        removes them, so the successor's activation starts fresh.
        """
        self._successors.pop(id(successor), None)
        self._successors[id(retired)] = (retired, successor)
        if (entry := self._values.get(id(retired))) is None:
            return
        values = entry[1]
        moved = {state: values.pop(state) for state in [state for state in values if state.scope == 'run']}
        if not values:
            del self._values[id(retired)]
        _, successor_values = self._values.setdefault(id(successor), (successor, {}))
        successor_values.update(moved)

    def _owner(self, capability: AbstractCapability[Any], state: CapabilityState[Any]) -> AbstractCapability[Any]:
        """The capability whose values hold `capability`'s value of `state`."""
        owner = self._handle(capability)
        if state.scope == 'run':
            # A retired copy's hooks, such as its `on_deactivate`, read the run's value the copy after it carries on.
            while (successor := self._successors.get(id(owner))) is not None:
                owner = successor[1]
        return owner

    def _get(self, capability: AbstractCapability[Any], state: CapabilityState[StateT]) -> StateT:
        _, values = self._values.setdefault(id(capability), (capability, {}))
        if state in values:
            return values[state]
        # Sync tools run on their own threads, so two can create the value at once: `setdefault` is atomic, so both
        # get the one stored first, rather than the second replacing the value the first call already holds.
        return values.setdefault(state, state.factory())

    def _set(self, capability: AbstractCapability[Any], state: CapabilityState[StateT], value: StateT) -> None:
        _, values = self._values.setdefault(id(capability), (capability, {}))
        values[state] = value

    def _snapshot(self) -> dict[str, Any]:
        snapshot: dict[str, Any] = {}
        owners: dict[str, AbstractCapability[Any]] = {}
        for capability, values in self._values.values():
            for state, value in values.items():
                if state.tool_access != 'copy':
                    continue
                key = self._key(capability, state)
                if (owner := owners.setdefault(key, capability)) is not capability:
                    raise _ambiguous_error(owner, state)
                snapshot[key] = state._dump(value)  # pyright: ignore[reportPrivateUsage]
        return snapshot

    def _merge(
        self, capability: AbstractCapability[Any], state: CapabilityState[StateT], base: Any, value: StateT
    ) -> None:
        replaces = (id(self._handle(capability)), id(state)) in self._last_writer_wins
        if not replaces and not state._same_value(state._dump(self.get(capability, state)), base):  # pyright: ignore[reportPrivateUsage]
            raise _conflict_error(state)
        self.set(capability, state, value)

    def _merge_copies(self, copies: StateCopies) -> None:
        log = _MERGE_LOG.get()
        for key, copy, value in copies.changes():
            self._merge(copy.capability, copy.state, copy.base, copy.value)
            # A call made by another call writes to that call's copies, which its own write back covers.
            if log is not None and log.store is self and self._open_scope() is None:
                if self._replays_to(log.root_capability, key, copy):
                    log.merged[key] = {
                        'time_ns': time.time_ns(),
                        'order': next(_MERGE_ORDER),
                        'base': copy.base,
                        'value': value,
                    }

    def _replays_to(self, root_capability: AbstractCapability[Any], key: str, copy: _Copy) -> bool:
        """Whether a replayed write under `key` reaches the value `copy` was written back to."""
        try:
            capability, state = self._resolve(root_capability, key, through_wrappers=True)
        except UserError:
            return False
        return self._owner(capability, state) is self._owner(copy.capability, copy.state)

    def _resolve(
        self, root_capability: AbstractCapability[Any], key: str, *, through_wrappers: bool = False
    ) -> tuple[AbstractCapability[Any], CapabilityState[Any]]:
        """The capability and state a durable unit named `key`, among this run's capabilities."""
        from .capabilities.abstract import leaf_capabilities

        capabilities = [capability for capability, _ in self._values.values()]
        leaves = leaf_capabilities(root_capability)
        if through_wrappers:
            leaves = _with_wrapped(leaves)
        capabilities.extend(self._handle(capability) for capability in leaves)
        # The current copy of each instance `for_run` made one of, which can be a container the run's tree doesn't list.
        capabilities.extend(
            handle for handle, source in self._namers.values() if self._handles[id(source)][1] is handle
        )
        matches: dict[tuple[int, int], tuple[AbstractCapability[Any], CapabilityState[Any]]] = {}
        for capability in capabilities:
            for state in self._declared_copy_states(capability):
                if self._key(capability, state) == key:
                    matches[id(capability), id(state)] = (capability, state)
        if len(matches) > 1:
            raise _ambiguous_error(*next(iter(matches.values())))
        if not matches:
            raise UserError(
                f'A durable unit changed capability state {key!r}, but no capability of this run declares it: the '
                "worker that ran the unit must be built with the same capabilities, and `id`s, as the run's agent."
            )
        return next(iter(matches.values()))

    def _key(self, capability: AbstractCapability[Any], state: CapabilityState[Any]) -> str:
        """The `state_key` of `capability`'s value of `state`, named by the instance a `for_run` copy was made from.

        A tool holds that instance, and inside a durable unit, where the run's copies aren't known, reads the value by
        its `id`: the copy can have another `id`, or be a container, such as a `CombinedCapability`, that doesn't
        declare the state.
        """
        if (entry := self._namers.get(id(capability))) is not None and state in _copy_states(type(entry[1])):
            return state_key(entry[1], state)
        return state_key(capability, state)

    def _declared_copy_states(self, capability: AbstractCapability[Any]) -> tuple[CapabilityState[Any], ...]:
        """The `tool_access='copy'` states `capability` holds: its own, and those of the instance it was made from."""
        states = _copy_states(type(capability))
        if (entry := self._namers.get(id(capability))) is not None:
            states += tuple(state for state in _copy_states(type(entry[1])) if state not in states)
        return states

    def _scope_copies(self, state: CapabilityState[Any]) -> StateCopies | None:
        if state.tool_access == 'copy' and (scope := self._open_scope()) is not None:
            return scope.copies
        return None

    def _open_scope(self) -> _ToolCallScope | None:
        """The scope of the tool call of this run that the current code runs in, if any.

        Raises `UserError` once the call has finished, rather than letting code it started, such as a task it didn't
        await, change copies the call has already written back.
        """
        if (scope := _TOOL_CALL_SCOPE.get()) is None or scope.store is not self:
            return None
        if scope.closed:
            raise UserError(
                "Capability state with `tool_access='copy'` was used by code that outlived the tool call it started "
                'in, such as a task the tool started without awaiting it. The call has already written its changes '
                'back, so a change made now would be lost: await the task before the tool returns.'
            )
        return scope

    def _check_open(self, state: CapabilityState[Any]) -> None:
        if self._closed:
            raise UserError(
                f'`{state._label}` is only available during an agent run, and this run has ended.'  # pyright: ignore[reportPrivateUsage]
            )

    def _handle(self, capability: AbstractCapability[Any]) -> AbstractCapability[Any]:
        if len(self._live_copies.get(id(capability), ())) > 1:
            raise UserError(
                f'`{type(capability).__name__}` is registered more than once in this run, and `for_run` made a copy for '
                "each, so its `CapabilityState` can't tell which one the original instance means: read it through "
                "the copy's own `ctx` hooks, or register the instance once."
            )
        entry = self._handles.get(id(capability))
        return capability if entry is None else entry[1]
