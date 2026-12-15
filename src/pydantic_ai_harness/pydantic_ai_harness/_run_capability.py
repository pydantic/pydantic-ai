"""Private helpers for finding a run's capabilities."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import AbstractToolset

CapabilityT = TypeVar('CapabilityT', bound=AbstractCapability[Any])


def find_run_capability(
    ctx: RunContext[Any], capability: CapabilityT, toolset: AbstractToolset[Any]
) -> CapabilityT | None:
    """The capability of `capability`'s type in `ctx.root_capability` whose toolset is `toolset`.

    A capability whose `for_run` copy shares the toolset it was constructed with uses this to reach
    the copy, and the state `for_run` resolved for the run. A durable worker's tree holds the
    construction-time capability instead. `None` when the context has no capability tree or the tree
    doesn't provide `toolset`.
    """
    found: CapabilityT | None = None

    def select(candidate: AbstractCapability[Any]) -> None:
        nonlocal found
        # A wrapper such as `prefix_tools()` may be visited in place of the capability it wraps.
        while isinstance(candidate, WrapperCapability):
            candidate = candidate.wrapped
        if isinstance(candidate, type(capability)) and candidate.get_toolset() is toolset:
            found = candidate

    if ctx.root_capability is not None:
        ctx.root_capability.apply(select)
    return found


def find_capabilities(ctx: RunContext[Any], cls: type[CapabilityT]) -> list[CapabilityT]:
    """The run's capabilities of type `cls`, unwrapped from any `WrapperCapability` chain."""
    try:
        capabilities = ctx.capabilities
    except UserError:
        # A durable-run context does not carry capabilities across the engine
        # boundary, so there is nothing to find inside a durable unit.
        return []
    found: list[CapabilityT] = []
    candidate: AbstractCapability[Any] | None
    for candidate in capabilities.values():
        while candidate is not None:
            if isinstance(candidate, cls):
                found.append(candidate)
                break
            candidate = candidate.wrapped if isinstance(candidate, WrapperCapability) else None
    return found
