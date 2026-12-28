"""The instrumentation of an internal summarizer agent, whose prompt holds the parent's transcript or tool output."""

from __future__ import annotations

from typing import Any

from opentelemetry.metrics import NoOpMeter
from opentelemetry.trace import NoOpTracer

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities._internal_agent import parent_instrumentation, run_instrumentation
from pydantic_ai.durable_exec._run_context import DurableRunContext
from pydantic_ai.tools import RunContext


def summarizer_instrumentation(ctx: RunContext[Any]) -> list[AbstractCapability[Any]]:
    """The `capabilities` that trace a summarizer under the instrumentation of the run it summarizes for.

    A run with instrumentation of its own, or a durable unit, gets `parent_instrumentation`: its tracer and
    `include_content`, so a run that records no content keeps the summarized text out of the summarizer's spans too.
    Anything else, such as `Agent.compact_history`, which compacts outside an instrumented run, adds nothing, and the
    summarizer follows the process-wide instrumentation as before.
    """
    if isinstance(ctx, DurableRunContext) or run_instrumentation(ctx) is not None:
        return parent_instrumentation(ctx)
    return []


def reports_usage(ctx: RunContext[Any]) -> bool:
    """Whether the run `ctx` belongs to reports its usage itself, on spans or as metrics."""
    settings = run_instrumentation(ctx)
    return settings is not None and not (
        isinstance(settings.tracer, NoOpTracer) and isinstance(settings.meter, NoOpMeter)
    )
