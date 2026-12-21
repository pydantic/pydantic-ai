"""Per-turn status meter for `Freehand`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import InstructionCapabilityPart, ModelMessage, ModelRequest, OperatorSource, OperatorText
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.compaction._context_window import resolve_context_window
from pydantic_ai_harness.compaction._shared import estimate_context_tokens

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

__all__ = (
    'FreehandMeterPart',
    '_TurnMeter',
    'format_meter_line',
)


@dataclass(kw_only=True)
class FreehandMeterPart(InstructionCapabilityPart, namespace='freehand', name='meter'):
    """The request-scoped status meter `Freehand` enqueues on each turn. Find meters in history by this type."""


def _elapsed_minutes(messages: Sequence[ModelMessage]) -> float:
    """Deterministic elapsed time in minutes from message timestamps, replay-safe under durable execution."""
    timestamps: list[datetime] = [message.timestamp for message in messages if message.timestamp is not None]
    if len(timestamps) < 2:
        return 0.0
    elapsed_s = max((timestamps[-1] - timestamps[0]).total_seconds(), 0.0)
    return elapsed_s / 60.0


def format_meter_line(
    ctx: RunContext[AgentDepsT],
    request_context: ModelRequestContext,
    *,
    context_window: int | None = None,
) -> str:
    """Format a compact one-line status meter for the current request."""
    used = estimate_context_tokens(
        list(request_context.messages),
        model_request_parameters=request_context.model_request_parameters,
    )
    window = context_window if context_window is not None else resolve_context_window(request_context.model)
    if window is not None:
        pct = min(round(used * 100 / window), 999)
        context_part = f'context {used:,} / {window:,} tokens ({pct}%)'
    else:
        context_part = f'context {used:,} tokens'

    usage = ctx.usage
    totals_part = f'total in {usage.input_tokens:,} (cached {usage.cache_read_tokens:,}) out {usage.output_tokens:,}'
    parts = [f'turn {ctx.run_step}', context_part, totals_part]
    if usage.cost is not None:
        parts.append(f'${usage.cost:.2f}')
    parts.append(f'{_elapsed_minutes(request_context.messages):.1f} min')
    return ' | '.join(parts)


@dataclass
class _TurnMeter(AbstractCapability[AgentDepsT]):
    """Enqueue a request-scoped `FreehandMeterPart` before each model request."""

    _: KW_ONLY
    context_window: int | None = None

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        if not request_context.messages or not isinstance(request_context.messages[-1], ModelRequest):
            return request_context  # pragma: no cover
        line = format_meter_line(ctx, request_context, context_window=self.context_window)
        ctx.enqueue(
            FreehandMeterPart(
                content=OperatorText(line),
                source=OperatorSource(),
                scope='request',
            )
        )
        return request_context
