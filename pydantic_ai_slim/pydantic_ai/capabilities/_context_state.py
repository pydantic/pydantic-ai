from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Any, Literal, Protocol, TypeAlias, TypeVar, cast, overload

from pydantic_ai import _utils
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    PendingMessagePlacement,
    StatePart,
    StructuredContent,
    _check_state_key,  # pyright: ignore[reportPrivateUsage]
    _held_text_origin,  # pyright: ignore[reportPrivateUsage]
    _lower_authority,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability, _state_context, _StateSource  # pyright: ignore[reportPrivateUsage]

StateFunc: TypeAlias = Callable[[RunContext[AgentDepsT]], Any] | Callable[[], Any]
"""A function `@agent.state` registers: it may or may not take [`RunContext`][pydantic_ai.tools.RunContext], may or may
not be async, and returns the current value of the state, computed from the run context."""

StateFuncT = TypeVar('StateFuncT', bound=StateFunc[Any])

_StateDepsT = TypeVar('_StateDepsT')
_StateValueT = TypeVar('_StateValueT')


class StateDecorator(Protocol[_StateDepsT]):
    """The decorator `@agent.state(...)` returns: it registers a `StateFunc` and returns it with its own type."""

    @overload
    def __call__(
        self, func: Callable[[RunContext[_StateDepsT]], _StateValueT], /
    ) -> Callable[[RunContext[_StateDepsT]], _StateValueT]: ...

    @overload
    def __call__(self, func: Callable[[], _StateValueT], /) -> Callable[[], _StateValueT]: ...


@dataclass
class ContextState(AbstractCapability[AgentDepsT]):
    """The state one function registered with `@agent.state` or `@capability.state` generates from the run context.

    `value` is called before each model request with the `RunContext`, and the framework records what changed under
    `key` as `StatePart`s, as `AbstractCapability.get_state()` describes. One instance states one key.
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

    `None` means there's no state: nothing is sent, and a key that was stated is withdrawn. An empty string, mapping or
    sequence is a value like any other, and is stated as it is, such as an empty cart as `{}`.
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

    description: str | None = None
    """What the value is, stored as each statement's `StatePart.description`, which the model is told."""

    render: Callable[[Any], StructuredContent] | None = None
    """How to render the value as text, in place of compact JSON: a function from the value to a
    [`StructuredContent`][pydantic_ai.messages.StructuredContent], such as one with `format='xml'`, a `tag` or a `description`.

    A change to a value rendered this way is sent as a unified diff of its text rather than as a JSON Patch.
    """

    on_change: Literal['append', 'rewrite'] = 'append'
    """How the history keeps a changed value: see [`StatePart.on_change`][pydantic_ai.messages.StatePart.on_change]."""

    placement: PendingMessagePlacement = 'before_prompt'
    """Where in its request a statement is recorded: see [`StatePart.placement`][pydantic_ai.messages.StatePart.placement]."""

    def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        value = self.value(ctx)
        if inspect.isawaitable(value):
            return self._stated_later(value)
        return self._stated(value)

    async def _collect_state(self, ctx: RunContext[AgentDepsT]) -> list[_StateSource[AgentDepsT]]:
        # Never gated by `_states_now`: `@agent.state` is its only builder, and it doesn't defer loading.
        state = await self._resolve(_state_context(ctx, self))
        return [_StateSource(self, state, self._effective_authority)]

    async def _resolve(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any]:
        """What `get_state` returns, with an async `value` awaited."""
        return await _utils.await_maybe(self.get_state(ctx))

    async def _stated_later(self, value: Awaitable[Any]) -> Mapping[str, Any]:
        return self._stated(await value)

    def _stated(self, value: Any) -> Mapping[str, Any]:
        if value is None:
            # Stated with no value, rather than left out, so the withdrawal follows this capability's `on_change`,
            # also when an override relays it through `get_state()`.
            if self._has_defaults:
                return {self.key: None}
            return {self.key: StatePart(content='', withdrawn=True, on_change=self.on_change, placement=self.placement)}
        stated = value if self.render is None else self.render(value)
        if self.description is None and self._has_defaults:
            return {self.key: stated}
        return {self.key: self._as_statement(stated)}

    @property
    def _has_defaults(self) -> bool:
        """Whether `on_change` and `placement` are a plain value's, so a value needs no `StatePart` to carry them."""
        return self.on_change == 'append' and self.placement == 'before_prompt'

    def _as_statement(self, value: Any) -> Any:
        """`value` as a statement with this function's `description`, `on_change` and `placement`, so a relay keeps them.

        A `StatePart` the function returns keeps its own `on_change` and `placement`, and a description of its own if it
        has one. A value holding a `BinaryContent` is left as it is, for recording to reject it before it's serialized.
        """
        from pydantic_ai._state_parts import holds_binary, statement_content

        if isinstance(value, StatePart):
            if value.description is not None or self.description is None:
                return value
            return replace(value, description=self.description)
        if holds_binary(value):
            return value
        content = statement_content(value)
        assert content is not None  # `None` withdraws the key, and is stated before this
        statement = StatePart(
            content=content, description=self.description, on_change=self.on_change, placement=self.placement
        )
        # Serializing a container drops where an `OperatorText` in it was read from, so the part takes the workspace's
        # source from the value itself when that lowers it: text read from a workspace never has more authority than the
        # workspace. One with the state's own authority leaves the statement as it was.
        authority = self._effective_authority
        origin = _held_text_origin(value)
        if origin is not None and _lower_authority(origin.authority, authority) != authority:
            statement = replace(statement, source=origin)
        return statement

    @property
    def _state_on_change(self) -> Literal['append', 'rewrite']:
        return self.on_change

    @property
    def _realtime_name(self) -> str:
        return f'`@agent.state` function for {self.key!r}'

    @property
    def _unnamed_id(self) -> str:
        # Named after its key, which only it states on its agent, so a note names the state it's from rather than a
        # name every `@agent.state` function shares. A key's characters are all ones a note can quote.
        return f':state:{self.key}'

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # Not spec-serializable (takes a callable)


def add_state_function(
    states: dict[str, ContextState[AgentDepsT]],
    func: StateFunc[AgentDepsT],
    *,
    key: str | None,
    authority: Authority,
    description: str | None,
    render: Callable[[Any], StructuredContent] | None,
    on_change: Literal['append', 'rewrite'],
    placement: PendingMessagePlacement,
) -> None:
    """Add the state capability that `@agent.state` or `@capability.state` builds from `func` to `states`.

    It's added under `key`, or the function's name. A `UserError` is raised if that isn't a valid key, or if a function
    already states it.
    """
    key = key if key is not None else func.__name__
    _check_state_key(key)
    if key in states:
        raise UserError(
            f'A state function for the key {key!r} is already registered: give one of them another `key=`, '
            'or return both values from one function.'
        )
    # Told apart by signature, as instructions functions are: the types alone can't narrow the union.
    value: Callable[[RunContext[AgentDepsT]], Any]
    if _utils.get_signature(func).parameters:
        value = cast(Callable[[RunContext[AgentDepsT]], Any], func)
    else:
        without_ctx = cast(Callable[[], Any], func)

        def call_without_ctx(_: RunContext[AgentDepsT]) -> Any:
            return without_ctx()

        value = call_without_ctx
    states[key] = ContextState(
        key,
        value=value,
        authority=authority,
        description=description,
        render=render,
        on_change=on_change,
        placement=placement,
    )
