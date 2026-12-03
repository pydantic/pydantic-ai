"""Instrumentation for the `Agent`s that a capability runs on its own behalf."""

from __future__ import annotations

from copy import copy
from functools import cache
from typing import TYPE_CHECKING, Any

from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import RunContext

from .abstract import AbstractCapability
from .instrumentation import Instrumentation

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurableRunContext
    from pydantic_ai.models.instrumented import InstrumentationSettings


def parent_instrumentation(ctx: RunContext[Any]) -> list[AbstractCapability[Any]]:
    """The `capabilities` for an internal agent (a judge, summarizer or router) run on behalf of the run `ctx` belongs to.

    The internal agent's model calls are traced under the parent run's instrumentation and content setting,
    nothing more and nothing less: the same tracer and `include_content` as the parent, and no spans at all when
    the parent isn't instrumented. An agent run's instrumentation comes from its own `Instrumentation` capability, `instrument=`
    or `Agent.instrument_all`, never from the parent's, so an internal agent passes this to
    `Agent(capabilities=...)` or `run(capabilities=...)`.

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
    for capability in ctx.capabilities.values():
        if isinstance(capability, Instrumentation):
            return [Instrumentation(settings=capability.settings)]
    return [Instrumentation(settings=_uninstrumented())]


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
    try:
        run_include_content = ctx.trace_include_content
    except UserError:  # a custom serializer that doesn't carry the field
        run_include_content = False
    # A shallow copy: the tracer and meters are shared, and `include_content` is read at use time.
    settings = copy(worker)
    settings.include_content = worker.include_content and run_include_content
    return [Instrumentation(settings=settings)]
