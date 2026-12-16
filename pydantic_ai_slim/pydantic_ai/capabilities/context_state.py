from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal, Protocol, TypeAlias, TypeVar, cast, overload

from pydantic_ai import _utils
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority, StructuredContent
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability, _state_context, _StateSource  # pyright: ignore[reportPrivateUsage]

StateFunc: TypeAlias = Callable[[RunContext[AgentDepsT]], Any] | Callable[[], Any]
"""A function `@agent.state` registers: it may or may not take [`RunContext`][pydantic_ai.tools.RunContext], may or may
not be async, and returns the current value, as [`ContextState.value`][pydantic_ai.capabilities.ContextState.value]
does."""

StateFuncT = TypeVar('StateFuncT', bound=StateFunc[Any])

_StateDepsT = TypeVar('_StateDepsT')
_StateValueT = TypeVar('_StateValueT')


class StateDecorator(Protocol[_StateDepsT]):
    """The decorator `@agent.state(...)` returns: it registers a [`StateFunc`][pydantic_ai.capabilities.context_state.StateFunc] and returns it with its own type."""

    @overload
    def __call__(
        self, func: Callable[[RunContext[_StateDepsT]], _StateValueT], /
    ) -> Callable[[RunContext[_StateDepsT]], _StateValueT]: ...

    @overload
    def __call__(self, func: Callable[[], _StateValueT], /) -> Callable[[], _StateValueT]: ...


@dataclass
class ContextState(AbstractCapability[AgentDepsT]):
    """State the model sees, computed from the run context, such as the state of the UI the user is looking at.

    The simplest way to state state, for code that isn't a capability: `value` is called before each model request with
    the [`RunContext`][pydantic_ai.tools.RunContext], and the framework records what changed under `key` as
    [`StatePart`][pydantic_ai.messages.StatePart]s, as [`get_state()`][pydantic_ai.capabilities.AbstractCapability.get_state]
    describes: a value that didn't change adds nothing to the history, a change to a JSON value goes out as a JSON Patch,
    and a `value` that returns `None` or something empty withdraws the key.

    ```python
    from dataclasses import dataclass, field

    from pydantic_ai import Agent
    from pydantic_ai.capabilities import ContextState


    @dataclass
    class Deps:
        cart: dict[str, int] = field(default_factory=dict[str, int])


    agent = Agent(
        'test',
        deps_type=Deps,
        capabilities=[ContextState(key='cart', value=lambda ctx: ctx.deps.cart, authority='user')],
    )
    result = agent.run_sync('What is in my cart?', deps=Deps(cart={'apple': 2}))
    print(result.output)
    #> success (no tool calls)
    ```

    One instance states one key: add one per key. Two with the same key state the same stream, and the later one wins.
    The [`@agent.state`][pydantic_ai.agent.Agent.state] decorator builds one from a function, with the function's name
    as the key.
    """

    key: str
    """The key the state is stated under, shown to the model as an attribute of the frame, such as `'ui_state'`."""

    _: KW_ONLY

    value: Callable[[RunContext[AgentDepsT]], Any]
    """Returns the current value from the run context: text, a [`StructuredContent`][pydantic_ai.messages.StructuredContent],
    or any value Pydantic can serialize to JSON, which is sent as compact JSON. It may be async.

    Under [durable execution](../durable_execution/overview.md) it runs in workflow code, and again on every replay, so
    it must be deterministic: read values from the run's `deps`, or fetch them through a
    [durable operation][pydantic_ai.capabilities.durable_operation], and don't read a clock, use randomness or do I/O
    directly.

    `None` and an empty string, mapping or sequence mean there's no state: nothing is sent, and a key that was stated is
    withdrawn.
    """

    # `field()` so it's required: the dataclass would otherwise take `AbstractCapability.authority` as its default.
    authority: Authority = field()
    """The [authority][pydantic_ai.messages.Authority] the state is stated with. Required: who the state comes from is
    the one thing the framework can't tell.

    Anything the user wrote or controls, such as their name (even one typed at sign-up) or the state of a UI, should be
    `'user'`: the model then reads it as data the application attached on the user's behalf, never as the
    application's own words. Use `'none'` for state a server or tool reported. At `'operator'` it goes out in the
    application's voice with system authority, as a mid-conversation system message where the model supports one and a
    `<system>` block in the user turn where it doesn't, so only use it for state your own code decides.
    """

    render: Callable[[Any], StructuredContent] | None = None
    """How to render the value as text, in place of compact JSON: a function from the value to a
    [`StructuredContent`][pydantic_ai.messages.StructuredContent], such as one with `format='xml'`, a `tag` or a `description`.

    A change to a value rendered this way is sent as a unified diff of its text rather than as a JSON Patch.
    """

    on_change: Literal['append', 'rewrite'] = 'append'
    """How the history keeps a changed value: see [`StatePart.on_change`][pydantic_ai.messages.StatePart.on_change]."""

    def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any] | None:
        value = self.value(ctx)
        if inspect.iscoroutine(value):
            value.close()
            raise UserError(
                f'The `ContextState` {self.key!r} has an async `value`, which only a run can await: '
                '`get_state()` can only call a sync one.'
            )
        return self._stated(value)

    async def _collect_state(self, ctx: RunContext[AgentDepsT]) -> list[_StateSource[AgentDepsT]]:
        if not self._states_now(ctx):
            return []
        state = await self._resolve(_state_context(ctx, self))
        return [_StateSource(self, state or {}, self._effective_authority)]

    async def _resolve(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any] | None:
        """What `get_state` returns, with an async `value` awaited."""
        return self._stated(await _utils.await_maybe(self.value(ctx)))

    def _stated(self, value: Any) -> Mapping[str, Any]:
        if value is None or (isinstance(value, str | Mapping | Sequence) and not value):
            # Stated with no value, rather than left out, so the withdrawal follows this capability's `on_change`.
            return {self.key: None}
        return {self.key: value if self.render is None else self.render(value)}

    @property
    def _state_on_change(self) -> Literal['append', 'rewrite']:
        return self.on_change

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # Not spec-serializable (takes a callable)


def add_state_function(
    states: dict[str, ContextState[AgentDepsT]], func: StateFunc[AgentDepsT], *, key: str | None, authority: Authority
) -> None:
    """Add the `ContextState` that `@agent.state` or `@capability.state` builds from `func` to `states`.

    It's added under `key`, or the function's name, and a `UserError` is raised if a function already states that key.
    """
    key = key if key is not None else func.__name__
    if key in states:
        raise UserError(
            f'A state function for the key {key!r} is already registered: give one of them another `key=`, '
            'or return both values from one function.'
        )
    # Told apart by signature, as instructions functions are: the types alone can't narrow the union.
    value: Callable[[RunContext[AgentDepsT]], Any]
    if inspect.signature(func).parameters:
        value = cast(Callable[[RunContext[AgentDepsT]], Any], func)
    else:
        without_ctx = cast(Callable[[], Any], func)

        def call_without_ctx(_: RunContext[AgentDepsT]) -> Any:
            return without_ctx()

        value = call_without_ctx
    states[key] = ContextState(key, value=value, authority=authority)
