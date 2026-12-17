"""Recording the spans of a harness toolset that is registered without its capability."""

from __future__ import annotations

from typing import Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.tools import AgentDepsT, RunContext


def recording_ctx(ctx: RunContext[AgentDepsT], stand_in: AbstractCapability[Any]) -> RunContext[AgentDepsT]:
    """`ctx` as a capability's, so `ctx.instrumentation` records with it.

    A toolset registered directly in `Agent(toolsets=[...])`, or called outside a run, has no owning capability, so its
    spans are recorded for `stand_in`, a capability with the same `telemetry_namespace`. A durable unit's context
    records without a capability already.
    """
    if isinstance(ctx, DurableRunContext) or ctx._calling_capability_id() is not None:  # pyright: ignore[reportPrivateUsage]
        return ctx
    return ctx._attributed_to(stand_in)  # pyright: ignore[reportPrivateUsage]
