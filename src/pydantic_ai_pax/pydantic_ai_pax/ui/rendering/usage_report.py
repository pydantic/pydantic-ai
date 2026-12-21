"""Session tokens and cost, derived from retained messages plus recorded auxiliary requests.

Prices come from core, which runs genai-prices on every response it produces and stores the result
in `ModelResponse.usage.cost` (`None` when the model or provider has no price data). Following
core's `RunUsage` convention, sums skip unpriced responses and stay `None` only when nothing could
be priced. Auxiliary requests (compaction summaries, background session naming, etc.) are recorded
per conversation beside the saved history so the history the model sees stays unchanged.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from rich.console import Console
from rich.table import Table

from pydantic_ai.messages import (
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelSettingsDeltaPart,
    RetryFeedbackPart,
    SystemPromptPart,
    ToolAvailabilityDeltaPart,
    ToolReturnPart,
)
from pydantic_ai.usage import RunUsage
from pydantic_ai_pax.runtime.auxiliary_usage import AuxiliaryUsage, response_unpriced
from pydantic_ai_pax.ui.rendering import theme

_UNKNOWN_COST = 'unknown'


@dataclass(kw_only=True)
class SessionUsage:
    """One `RunUsage` per turn, auxiliary usage by source, and their combined total; `unpriced` names unpriced models."""

    turns: list[RunUsage]
    total: RunUsage
    unpriced: tuple[str, ...]
    auxiliary: list[AuxiliaryUsage] = field(default_factory=list[AuxiliaryUsage])


_CONTINUATION_PARTS = (ToolReturnPart, RetryFeedbackPart)
_COMPACTION_BOOKKEEPING_PARTS = (
    CompactionPart,
    CapabilityLoadDeltaPart,
    ToolAvailabilityDeltaPart,
    ModelSettingsDeltaPart,
    InstructionDeltaPart,
    InstructionBaselinePart,
)


def _is_compaction_bookkeeping(part: ModelRequestPart) -> bool:
    return isinstance(part, _COMPACTION_BOOKKEEPING_PARTS) or (
        isinstance(part, CapabilityPart) and part.compaction_survival is not None
    )


def starts_turn(request: ModelRequest) -> bool:
    """Whether `request` starts a turn: no tool return or retry, and not purely compaction/core bookkeeping."""
    if any(isinstance(part, _CONTINUATION_PARTS) for part in request.parts):
        return False
    if any(_is_compaction_bookkeeping(part) for part in request.parts) and all(
        isinstance(part, SystemPromptPart) or _is_compaction_bookkeeping(part) for part in request.parts
    ):
        return False
    return True


def session_usage(
    messages: Sequence[ModelMessage],
    *,
    auxiliary: Sequence[AuxiliaryUsage] = (),
) -> SessionUsage:
    """Group responses into turns and combine them with recorded `auxiliary` usage by source.

    A prompt cancelled before any response leaves only its request behind; such turns are dropped.
    """
    turns: list[RunUsage] = []
    unpriced: dict[str, None] = {}
    for message in messages:
        if isinstance(message, ModelRequest):
            if starts_turn(message):
                turns.append(RunUsage())
            continue
        if not turns:
            turns.append(RunUsage())
        turns[-1].incr(message.usage)
        turns[-1].requests += 1
        for model_name in response_unpriced(message):
            unpriced.setdefault(model_name, None)
    turns = [turn for turn in turns if turn.requests]
    auxiliary_list = list(auxiliary)
    for entry in auxiliary_list:
        unpriced.update(dict.fromkeys(entry.unpriced))
    total = RunUsage()
    for usage in (*turns, *(entry.usage for entry in auxiliary_list)):
        total.incr(usage)
    return SessionUsage(turns=turns, total=total, unpriced=tuple(unpriced), auxiliary=auxiliary_list)


def format_cost(cost: Decimal) -> str:
    """Compact dollars, `$0.0123`; a nonzero amount that rounds away is shown as `<$0.0001` rather than zero."""
    if 0 < cost < Decimal('0.0001'):
        return '<$0.0001'
    return f'${cost:.4f}'


def _requests(count: int) -> str:
    return f'{count:,} request' + ('' if count == 1 else 's')


def _cost(cost: Decimal | None) -> str:
    return _UNKNOWN_COST if cost is None else format_cost(cost)


def cost_line(usage: SessionUsage) -> str:
    """The `/cost` line: total cost and tokens, auxiliary sources labeled, and unpriced models named once."""
    if not usage.turns and not usage.auxiliary:
        return 'No usage yet.'
    total = usage.total
    label = (
        'Retained history and auxiliary cost'
        if usage.turns and usage.auxiliary
        else 'Retained history cost'
        if usage.turns
        else 'Auxiliary cost'
    )
    line = (
        f'{label} {_cost(total.cost)}: {total.input_tokens + total.output_tokens:,} tokens'
        f' ({total.input_tokens:,} in, {total.output_tokens:,} out) over {_requests(total.requests)}'
    )
    if usage.auxiliary:
        sources = '; '.join(
            f'{entry.source} {_requests(entry.usage.requests)}, {_cost(entry.usage.cost)}' for entry in usage.auxiliary
        )
        line += f' ({sources})'
    if usage.unpriced:
        line += f'. No price data for {", ".join(usage.unpriced)}; those responses are not counted in costs.'
    if total.unmeasured_requests:
        responses = f'{total.unmeasured_requests:,} response' + ('' if total.unmeasured_requests == 1 else 's')
        line += f'. Token and cost totals are lower bounds because {responses} omitted usage information.'
    return line


def usage_table(usage: SessionUsage) -> Table:
    """Per-turn rows, auxiliary source rows, and a totals row. Cache columns appear only when cache was used."""
    cached = bool(usage.total.cache_read_tokens or usage.total.cache_write_tokens)
    table = Table(header_style=theme.color(theme.ACCENT), border_style=theme.color(theme.MUTED))
    for name in ('Turn', 'Requests', 'Input', *(('Cache read', 'Cache write') if cached else ()), 'Output', 'Cost'):
        table.add_column(name, justify='right')
    for index, turn in enumerate(usage.turns, start=1):
        table.add_row(str(index), *_cells(turn, cached=cached))
    if usage.auxiliary:
        if usage.turns:
            table.add_section()
        for entry in usage.auxiliary:
            table.add_row(entry.source, *_cells(entry.usage, cached=cached))
    table.add_section()
    table.add_row('Total', *_cells(usage.total, cached=cached), style=theme.color(theme.ACCENT))
    return table


def _cells(usage: RunUsage, *, cached: bool) -> list[str]:
    cells = [f'{usage.requests:,}', f'{usage.input_tokens:,}']
    if cached:
        cells += [f'{usage.cache_read_tokens:,}', f'{usage.cache_write_tokens:,}']
    cells += [f'{usage.output_tokens:,}', _cost(usage.cost)]
    return cells


def usage_command(
    messages: Sequence[ModelMessage],
    *,
    console: Console,
    auxiliary: Sequence[AuxiliaryUsage] = (),
) -> str:
    """`/usage`: print the table, then return the cost line so the shell prints it underneath."""
    usage = session_usage(messages, auxiliary=auxiliary)
    if usage.turns or usage.auxiliary:
        console.print(usage_table(usage))
    return cost_line(usage)
