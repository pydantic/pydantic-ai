"""Instrumentation for the `Agent`s that a capability runs on its own behalf."""

from __future__ import annotations

from copy import copy
from functools import cache
from typing import TYPE_CHECKING, Any

from pydantic_ai.tools import RunContext

from .abstract import AbstractCapability
from .egress import Egress
from .instrumentation import Instrumentation

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurableRunContext
    from pydantic_ai.models.instrumented import InstrumentationSettings


def parent_instrumentation(ctx: RunContext[Any]) -> list[AbstractCapability[Any]]:
    """The `capabilities` for an internal agent (a judge, summarizer or router) run on behalf of the run `ctx` belongs to.

    The internal agent's model calls are traced under the parent run's instrumentation and content setting, nothing
    more: the same tracer and `include_content` as the parent, and no spans at all when the parent isn't instrumented.
    When the parent excludes binary content (`include_binary_content=False`), or uses or names an MCP server whose
    identity its traces mask, the internal agent records no content at all, since its prompt holds the parent's
    transcript as text. An agent run's instrumentation comes from its own
    `Instrumentation` capability, `instrument=` or `Agent.instrument_all`, never from the parent's, so an internal agent
    passes this to `Agent(capabilities=...)` or `run(capabilities=...)`.

    An uninstrumented parent gets settings that record nothing rather than none at all: an agent run without
    instrumentation settings shows Pydantic AI's first-run banner, which would then describe the internal agent
    instead of the agent the user wrote. A durable engine's worker doesn't carry the run's capabilities, so
    there the internal agent follows the worker agent's own instrumentation, recording content
    only if the run allowed it too: `ctx.trace_include_content`, which counts as `False` when the context doesn't
    carry it. A worker without instrumentation records nothing.
    """
    # Imported here: `durable_exec` imports `pydantic_ai`, which imports this package.
    from pydantic_ai.durable_exec._run_context import DurableRunContext

    if isinstance(ctx, DurableRunContext):
        return _worker_instrumentation(ctx)
    if (settings := run_instrumentation(ctx)) is not None:
        return [Instrumentation(settings=_narrowed(settings, settings.include_content and not _names_mcp_servers(ctx)))]
    return [Instrumentation(settings=_uninstrumented())]


def parent_egress(ctx: RunContext[Any]) -> list[AbstractCapability[Any]]:
    """The `capabilities` that carry the egress route of the run `ctx` belongs to into an agent the framework built for it.

    A generated sub-agent, an advisor, a judge or another internal agent is a run of its own, whose `ctx.network` its
    own capabilities configure. Passing these at that boundary carries the parent's proxy across it explicitly, rather
    than inferring it from whichever run is active on the call stack. The child's own `Egress` may name the same proxy;
    a different one raises [`UserError`][pydantic_ai.exceptions.UserError]. An agent the application supplies is its
    own, and doesn't get these.
    """
    proxy = ctx.network.proxy
    return [] if proxy is None else [Egress(proxy, id=None)]


def run_instrumentation(ctx: RunContext[Any]) -> InstrumentationSettings | None:
    """The settings of the `Instrumentation` that instruments the run: the last one in application order.

    Walks the run's resolved capabilities, so one a capability function returned or a `WrapperCapability` holds counts.
    """
    from .wrapper import WrapperCapability

    found: InstrumentationSettings | None = None

    def select(capability: AbstractCapability[Any]) -> None:
        nonlocal found
        while isinstance(capability, WrapperCapability):
            capability = capability.wrapped
        if isinstance(capability, Instrumentation):
            found = capability.settings

    if ctx.root_capability is not None:
        ctx.root_capability.apply(select)
    return found


@cache
def _uninstrumented() -> InstrumentationSettings:
    from opentelemetry.metrics import NoOpMeterProvider
    from opentelemetry.trace import NoOpTracerProvider

    from pydantic_ai.models.instrumented import InstrumentationSettings

    return InstrumentationSettings(tracer_provider=NoOpTracerProvider(), meter_provider=NoOpMeterProvider())


def _worker_instrumentation(ctx: DurableRunContext[Any]) -> list[AbstractCapability[Any]]:
    """The worker's own instrumentation for an internal agent, with content only if the run allowed it.

    Resolved from the worker's agent the way the rest of a durable unit resolves it: an `Instrumentation`
    capability on the agent, then `agent.instrument`, then `Agent.instrument_all()`.
    """
    from pydantic_ai.agent import Agent
    from pydantic_ai.durable_exec._utils import agent_instrumentation_settings
    from pydantic_ai.models.instrumented import InstrumentationSettings

    if ctx.agent is not None:
        worker = agent_instrumentation_settings(ctx.agent)
    else:
        default = Agent._instrument_default  # pyright: ignore[reportPrivateUsage]
        worker = InstrumentationSettings() if default is True else default or None
    if worker is None:
        return [Instrumentation(settings=_uninstrumented())]
    # A durable context that doesn't carry `trace_include_content` reads it as `False`.
    return [Instrumentation(settings=_narrowed(worker, worker.include_content and ctx.trace_include_content))]


def _names_mcp_servers(ctx: RunContext[Any]) -> bool:
    """Whether the parent run uses an MCP server identity derived from its URL, or its messages name an MCP server.

    The parent's traces mask those identities, but an internal agent's prompt holds the parent's transcript as text,
    where its telemetry can't find them to mask, so the internal agent records no content instead. A durable unit
    doesn't carry the run's capabilities or messages to check, so its internal agents follow `trace_include_content`.
    """
    from pydantic_ai._instrumentation import mcp_telemetry_history_ids, mcp_telemetry_url_ids

    toolset = ctx.tool_manager.toolset if ctx.tool_manager is not None else None
    return bool(mcp_telemetry_url_ids(ctx.capabilities.values(), toolset)) or bool(
        mcp_telemetry_history_ids(ctx.messages, frozenset())
    )


def _narrowed(settings: InstrumentationSettings, include_content: bool) -> InstrumentationSettings:
    """`settings` with `include_content`, turned off as well when binary content is excluded.

    An internal agent's prompt holds the parent's transcript as text, so binary data a tool returned inside a
    structure is base64 text in it, which `include_binary_content=False` can't tell apart from other text.
    """
    include_content = include_content and settings.include_binary_content
    if include_content == settings.include_content:
        return settings
    # A shallow copy: the tracer and meters are shared, and `include_content` is read at use time.
    narrowed = copy(settings)
    narrowed.include_content = include_content
    return narrowed
