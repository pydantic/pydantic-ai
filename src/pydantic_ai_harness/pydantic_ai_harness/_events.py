"""Whether a tool's capability events can reach the run's event stream."""

from __future__ import annotations

import sys

from pydantic_ai._enqueue import recorded_unit_side_effects
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext


def event_ctx(
    ctx: RunContext[AgentDepsT], capability: str, *, asks: bool = False, immediate: bool = False
) -> RunContext[AgentDepsT] | None:
    """`ctx`, or `None` where a tool's events cannot reach the run's event stream.

    Inside a durable unit whose result carries the tool's events, such as a Temporal activity for
    a tool call, the events are recorded there and reach the run when the unit completes, and again
    on every replay. A Render child task carries them back to the run too. Elsewhere in a durable
    unit, and for an event dispatched `immediate`ly (such as `AskUserRequestedEvent`, whose
    listeners must run before `emit` returns, which a recorded result can't wait for), it's `None`.
    A tool given `None` then works as it does outside a run: it emits nothing. A tool that `asks`
    listeners before a change raises `UserError` there instead, as no listener could answer;
    durable engines run such tools inline.

    Raises `UserError` naming `capability` when the tool came from a bare toolset: core refuses
    its capability events, and skipping them would let a write go ahead that a listener (an
    approval gate, say) was meant to be asked about.
    """
    if isinstance(ctx, DurableRunContext):
        return _durable_event_ctx(ctx, capability, asks=asks, immediate=immediate)
    tools = ctx.tool_manager.tools if ctx.tool_manager is not None else None
    if ctx.tool_name is not None and tools is not None and ctx._capability is None:  # pyright: ignore[reportPrivateUsage]
        # The test core's `emit` applies: the running tool must be stamped with one of this run's
        # capabilities. A bare toolset's tools are not. Like core, look the tool up under the name
        # the tool manager dispatched it by, which differs from `tool_name` under `PrefixTools`.
        name = ctx._dispatched_tool_name or ctx.tool_name  # pyright: ignore[reportPrivateUsage]
        tool = tools.get(name)
        if tool is None or tool.tool_def.capability_id not in ctx.capabilities:
            raise UserError(
                f'The {name!r} tool emits capability events, which Pydantic AI accepts only from '
                f'tools a capability contributes. Pass `capabilities=[{capability}()]` rather than its '
                'toolset in `toolsets=`.'
            )
    return ctx


def _durable_event_ctx(
    ctx: DurableRunContext[AgentDepsT], capability: str, *, asks: bool, immediate: bool
) -> RunContext[AgentDepsT] | None:
    """`event_ctx` inside a durable unit."""
    if asks:
        raise UserError(
            f"{capability}'s {ctx.tool_name!r} tool cannot ask listeners about a change from inside a "
            "durable unit. Keep the tool's default `metadata`, which runs it inline in the durable workflow."
        )
    render = sys.modules.get('pydantic_ai_harness.render._compat')
    if render is not None and isinstance(ctx, render.RenderRunContext):
        return ctx
    return ctx if not immediate and recorded_unit_side_effects() is not None else None
