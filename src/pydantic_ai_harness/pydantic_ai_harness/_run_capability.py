"""Private helpers for finding a run's capabilities."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.durable_exec import DurableRunContext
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
        candidate = unwrap(candidate)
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
    return [found for capability in capabilities.values() if isinstance(found := unwrap(capability), cls)]


def recording_ctx(ctx: RunContext[Any], capability: AbstractCapability[Any]) -> RunContext[Any]:
    """`ctx` as `capability`'s, so `ctx.instrumentation` records under its namespace and id.

    For a capability's tool that reaches the run through something that is not the capability itself, such as
    `Skills`' `read_skill_file` offered as a `Toolset` or a `MemoryToolset` registered directly. A durable unit's
    context already records without a capability.
    """
    if isinstance(ctx, DurableRunContext):
        return ctx
    return ctx._attributed_to(capability)  # pyright: ignore[reportPrivateUsage]


def unwrap(capability: AbstractCapability[Any]) -> AbstractCapability[Any]:
    """`capability` with any `WrapperCapability` chain around it removed."""
    while isinstance(capability, WrapperCapability):
        capability = capability.wrapped
    return capability
