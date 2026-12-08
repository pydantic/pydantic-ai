"""State a capability declares for each run, held by the run rather than by the capability instance."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, Generic, Literal, Self, TypeAlias, overload

from typing_extensions import TypeVar

from ._utils import own_annotations
from .exceptions import UserError

if TYPE_CHECKING:
    from .capabilities.abstract import AbstractCapability
    from .tools import RunContext

__all__ = ('CapabilityState', 'CapabilityStateScope', 'CapabilityStateStore')

StateT = TypeVar('StateT')

CapabilityStateScope: TypeAlias = Literal['run', 'activation']
"""How long a capability's [`CapabilityState`][pydantic_ai.capabilities.CapabilityState] lasts.

- `'run'`: until the run ends. It survives the capability being deactivated and activated again.
- `'activation'`: until the capability is deactivated, after its
  [`on_deactivate`][pydantic_ai.capabilities.AbstractCapability.on_deactivate] returns. Activating it again starts
  from a fresh value.
"""


class CapabilityState(Generic[StateT]):
    """State a capability keeps for each run, declared on the capability class.

    The value lives on the run, not on the capability instance, so concurrent runs of one agent never share it, and
    the capability doesn't need a [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] copy to hold it.
    Declare it as a `ClassVar`, so it's never a dataclass field, a constructor parameter or part of an agent spec,
    and read it by calling the attribute with the run context: the first read in a run creates the value with
    `factory`.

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

    The value can't be read inside a durable unit, such as a Temporal activity, DBOS step or Prefect task: read it
    in a capability hook, which runs in the workflow, and pass what the unit needs as an argument.
    """

    factory: Callable[[], StateT]
    """Creates the value the first time a run reads it, and again after an `'activation'`-scoped value was dropped."""

    scope: CapabilityStateScope
    """How long the value lasts. See [`CapabilityStateScope`][pydantic_ai.capabilities.CapabilityStateScope]."""

    def __init__(self, factory: Callable[[], StateT], /, *, scope: CapabilityStateScope = 'run') -> None:
        """Declare state created by `factory`, a function or class called with no arguments.

        Args:
            factory: Creates the value. Setup that needs the run context or I/O goes in
                [`on_activate`][pydantic_ai.capabilities.AbstractCapability.on_activate] instead.
            scope: How long the value lasts: `'run'` (the default) or `'activation'`. Keep limits and anything else
                that must not reset when the model unloads and reloads the capability at `'run'`.
        """
        self.factory = factory
        self.scope = scope
        self._label = 'CapabilityState'

    def __set_name__(self, owner: type[Any], name: str) -> None:
        annotation = own_annotations(owner).get(name)
        # A string under `from __future__ import annotations`, otherwise a `typing.ClassVar` or a forward reference to
        # one: each spells `ClassVar` when printed. Without `ClassVar`, `@dataclass` and Pydantic would make the state a
        # field, and so configuration.
        if annotation is not None and 'ClassVar' not in str(annotation):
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
                f'`{self._label}` is only available during an agent run: read it with the `RunContext` a hook or tool '
                'of the run receives.'
            )
        return store.get(capability, self)

    def __repr__(self) -> str:
        return f'CapabilityState({self._label}, scope={self.scope!r})'


class CapabilityStateStore:
    """One run's [`CapabilityState`][pydantic_ai.capabilities.CapabilityState] values, by capability.

    Shared by reference with every `RunContext` of the run. A capability's `for_run` copy and the instance it was made
    from share one set of values, so a toolset built on the instance the agent was constructed with reads the state
    of the run's copy.
    """

    def __init__(self) -> None:
        # Each entry keeps the instance it's keyed by alive, so its `id` can't be reused during the run.
        self._handles: dict[int, tuple[AbstractCapability[Any], AbstractCapability[Any]]] = {}
        # The values are of the type each `CapabilityState` declares, which a mapping of mixed types can't express.
        self._values: dict[int, tuple[AbstractCapability[Any], dict[CapabilityState[Any], Any]]] = {}
        self._closed = False

    def get(self, capability: AbstractCapability[Any], state: CapabilityState[StateT]) -> StateT:
        """The value of `state` for `capability` in this run, created on first read."""
        if self._closed:
            raise UserError(
                f'`{state._label}` is only available during an agent run, and this run has ended.'  # pyright: ignore[reportPrivateUsage]
            )
        handle = self._handle(capability)
        _, values = self._values.setdefault(id(handle), (handle, {}))
        if state not in values:
            values[state] = state.factory()
        return values[state]

    def alias(self, source: AbstractCapability[Any], resolved: AbstractCapability[Any]) -> None:
        """Record that `for_run` resolved `source` to `resolved` for this run, so both read the same values."""
        if source is resolved:
            return
        handle = self._handle(resolved)
        self._handles[id(source)] = (source, handle)
        # State read in `for_run`, before the copy existed, moves to it.
        if (moved := self._values.pop(id(source), None)) is not None:
            _, values = self._values.setdefault(id(handle), (handle, {}))
            values.update(moved[1])

    def drop(self, capability: AbstractCapability[Any], scope: CapabilityStateScope) -> None:
        """Drop `capability`'s values of `scope`, so the next read creates them again."""
        if (entry := self._values.get(id(self._handle(capability)))) is not None:
            values = entry[1]
            for state in [state for state in values if state.scope == scope]:
                del values[state]

    def close(self) -> None:
        """Drop every value at the end of the run, and refuse reads from then on."""
        self._closed = True
        self._values.clear()
        self._handles.clear()

    def _handle(self, capability: AbstractCapability[Any]) -> AbstractCapability[Any]:
        entry = self._handles.get(id(capability))
        return capability if entry is None else entry[1]
