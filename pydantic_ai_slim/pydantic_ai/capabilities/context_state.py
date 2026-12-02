from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import Any, Literal

from pydantic_ai.messages import Authority, StructuredContent
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability

_CONTEXT_STATE_DEFAULT_AUTHORITY: Authority = 'operator'
"""The default `ContextState.authority`.

Provisional (461 A): `'operator'` like every capability's default. The code that carries client state passes `'user'`
itself, as the AG-UI adapter will, and so does the documentation's client-state example. This is the one place to change
the default, and the `authority` field's docstring says what it is.
"""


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
    """

    key: str
    """The key the state is stated under, shown to the model as an attribute of the frame, such as `'ui_state'`."""

    _: KW_ONLY

    value: Callable[[RunContext[AgentDepsT]], Any]
    """Returns the current value from the run context: text, a [`StructuredContent`][pydantic_ai.messages.StructuredContent],
    or any value Pydantic can serialize to JSON, which is sent as compact JSON.

    `None` and an empty string, mapping or sequence mean there's no state: nothing is sent, and a key that was stated is
    withdrawn.
    """

    render: Callable[[Any], StructuredContent] | None = None
    """How to render the value as text, in place of compact JSON: a function from the value to a
    [`StructuredContent`][pydantic_ai.messages.StructuredContent], such as one with `format='xml'`, a `tag` or a `description`.

    A change to a value rendered this way is sent as a unified diff of its text rather than as a JSON Patch.
    """

    authority: Authority = _CONTEXT_STATE_DEFAULT_AUTHORITY
    """The [authority][pydantic_ai.messages.Authority] the state is stated with, `'operator'` unless you say otherwise.

    State that comes from the user's client, such as a UI's, should be `'user'`: the model then reads it as data the
    application attached on the user's behalf, never as the application's own words. Use `'none'` for state a server or
    tool reported. At `'operator'` it goes out as a mid-conversation system message, so only use it for state your own
    code produces.
    """

    on_change: Literal['append', 'rewrite'] = 'append'
    """How the history keeps a changed value: see [`StatePart.on_change`][pydantic_ai.messages.StatePart.on_change]."""

    def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any] | None:
        value = self.value(ctx)
        if value is None or (isinstance(value, str | Mapping | Sequence) and not value):
            return None
        return {self.key: value if self.render is None else self.render(value)}

    @property
    def _state_on_change(self) -> Literal['append', 'rewrite']:
        return self.on_change

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # Not spec-serializable (takes a callable)
