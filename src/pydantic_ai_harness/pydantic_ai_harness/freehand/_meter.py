"""Per-turn status meter for `Freehand`."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import InstructionCapabilityPart, ModelRequest, OperatorSource, OperatorText
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.compaction import estimate_context_tokens, resolve_context_window

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

__all__ = (
    'FreehandMeterPart',
    '_TurnMeter',
)


@dataclass(kw_only=True)
class FreehandMeterPart(InstructionCapabilityPart, namespace='freehand', name='meter'):
    """The request-scoped status meter `Freehand` enqueues on each turn. Find meters in history by this type."""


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
        used = estimate_context_tokens(
            list(request_context.messages),
            model_request_parameters=request_context.model_request_parameters,
        )
        window = (
            self.context_window if self.context_window is not None else resolve_context_window(request_context.model)
        )
        if window is not None:
            pct = min(round(used * 100 / window), 999)
            context_part = f'context {used:,} / {window:,} tokens ({pct}%)'
        else:
            context_part = f'context {used:,} tokens'

        usage = ctx.usage
        totals_part = (
            f'total in {usage.input_tokens:,} (cached {usage.cache_read_tokens:,}) out {usage.output_tokens:,}'
        )
        parts = [f'turn {ctx.run_step}', context_part, totals_part]
        if usage.cost is not None:
            parts.append(f'${usage.cost:.2f}')
        timestamps = [message.timestamp for message in request_context.messages if message.timestamp is not None]
        elapsed_min = max((timestamps[-1] - timestamps[0]).total_seconds(), 0.0) / 60.0 if len(timestamps) >= 2 else 0.0
        parts.append(f'{elapsed_min:.1f} min')
        ctx.enqueue(
            FreehandMeterPart(
                content=OperatorText(' | '.join(parts)),
                source=OperatorSource(),
                scope='request',
            )
        )
        return request_context
