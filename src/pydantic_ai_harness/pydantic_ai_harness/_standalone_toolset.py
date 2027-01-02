"""Recording spans for a harness capability when the context isn't its own."""

from __future__ import annotations

from typing import Any

from pydantic_ai._telemetry import _recording_capability  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.tools import AgentDepsT, RunContext


def recording_ctx(ctx: RunContext[AgentDepsT], stand_in: AbstractCapability[Any]) -> RunContext[AgentDepsT]:
    """`ctx` as a capability's whose namespace is `stand_in`'s, so `ctx.instrumentation` records with it.

    A toolset contributed by its own capability keeps that capability's context. One registered directly in
    `Agent(toolsets=[...])`, through another capability such as `Toolset(...)`, or called outside a run records for
    `stand_in`, a capability with the same `telemetry_namespace`. So does a capability's hook that another capability
    delegates to with its own context, for which `stand_in` is the capability itself. A durable unit's context
    records without a capability already.
    """
    if isinstance(ctx, DurableRunContext):
        return ctx
    capability_id = ctx._calling_capability_id()  # pyright: ignore[reportPrivateUsage]
    capability = ctx._capability or (ctx.capabilities.get(capability_id) if capability_id else None)  # pyright: ignore[reportPrivateUsage]
    if capability is not None and _recording_capability(capability).telemetry_namespace == stand_in.telemetry_namespace:
        return ctx
    return ctx._attributed_to(stand_in)  # pyright: ignore[reportPrivateUsage]
