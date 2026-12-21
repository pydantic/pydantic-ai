"""Shared labels and collapsible transcript blocks for automatic and saved history compactions."""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from rich.console import Console
from rich.text import Text

from pydantic_ai.messages import CompactionEndEvent, CompactionPart, CompactionStartEvent
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import (
    EXPAND_HINT,
    ColorSystemName,
    color_system,
    render_to_ansi,
    terminal_text,
)

_REASON_LABELS: dict[str, str] = {
    'threshold': 'threshold',
    'cache_expiry': 'cache expiry',
    'manual': 'manual',
    'model_requested': 'model requested',
    'model_switch': 'model switch',
    'context_overflow': 'context overflow',
}

_HANDLER_LABELS: dict[str, str] = {
    'native': 'native',
    'summarizing': 'summary',
    'in_context': 'summary',
    'sliding_window': 'sliding window',
    'relevance': 'relevance',
    'reset': 'reset',
    'tiered': 'tiered',
    'fallback': 'fallback',
    'prune_tool_results': 'tool results pruned',
    'clear_tool_results': 'tool results cleared',
    'deduplicate_file_reads': 'file reads deduplicated',
    'clamp_oversized_messages': 'oversized messages clamped',
}

_MIN_HINT_WIDTH = len(EXPAND_HINT) + 20


class _RenderMarkdown(Protocol):
    def __call__(self, *, source: str, width: int, thinking: bool, colors: ColorSystemName | None) -> str: ...


def is_effective_compaction(part: CompactionPart) -> bool:
    """Whether `part` represents a compaction that took effect; one with neither summary nor encrypted content is a no-op."""
    return bool(part.encrypted_content) or part.has_content()


def compaction_reason_label(reason: str) -> str:
    """Human-readable label for a `CompactionReason`."""
    return _REASON_LABELS.get(reason) or terminal_text(reason, keep='')


def compaction_handler_label(handler: str) -> str:
    """Human-readable label for a `CompactionRecord.handler`."""
    return _HANDLER_LABELS.get(handler) or terminal_text(handler, keep='')


def compaction_start_label(event: CompactionStartEvent) -> str:
    """One-line notice shown while automatic compaction is running."""
    reason = compaction_reason_label(event.reason)
    return f'Compacting history ({reason})...' if reason else 'Compacting history...'


def compaction_end_label(event: CompactionEndEvent) -> str:
    """One-line marker shown once automatic compaction finishes."""
    record = event.record
    details = ', '.join(
        detail
        for detail in (compaction_handler_label(record.handler), compaction_reason_label(record.reason))
        if detail
    )
    base = f'Compacted {record.messages_before} messages down to {record.messages_after}'
    return f'{base} ({details})' if details else base


def compaction_part_label(part: CompactionPart) -> str:
    """One-line marker for a `CompactionPart` replayed from history or streamed directly by a provider."""
    if part.kind == 'truncation':
        return 'Compacted history (truncated)'
    if part.kind == 'opaque' or part.provider_name:
        provider = terminal_text(part.provider_name, keep='') if part.provider_name else ''
        return f'Compacted history (native, {provider})' if provider else 'Compacted history (native)'
    return 'Compacted history (summary)'


def compaction_summary(part: CompactionPart) -> str:
    """Readable summary text carried by `part`, or an empty string when opaque or absent."""
    return part.content.strip() if part.has_content() and part.content else ''


@dataclass
class _CompactionState:
    label: str
    summary: str = ''
    in_progress: bool = False


def _header_line(state: _CompactionState, *, width: int, interactive: bool, expanded: bool) -> Text:
    muted = theme.color(theme.MUTED)
    if state.in_progress:
        return Text.assemble(('○ ', muted), (state.label, muted))
    row = Text.assemble(('● ', theme.color(theme.ACCENT)), (state.label, muted))
    if interactive and not expanded and state.summary:
        suffix = f' · {EXPAND_HINT}'
        if row.cell_len + len(suffix) <= width:
            row.append(suffix, style=muted)
        elif width >= _MIN_HINT_WIDTH:
            row.truncate(width - len(suffix), overflow='ellipsis')
            row.append(suffix, style=muted)
    return row


def _render_compaction(
    *,
    source: str,
    width: int,
    state: _CompactionState,
    colors: ColorSystemName | None,
    interactive: bool,
    expanded: bool,
    render_markdown: _RenderMarkdown,
) -> str:
    del source
    header = _header_line(state, width=width, interactive=interactive, expanded=expanded)
    output = io.StringIO()

    def draw_header(console: Console) -> None:
        console.print(header, overflow='ellipsis', no_wrap=True)
        if not (expanded and state.summary):
            console.print()

    output.write(render_to_ansi(draw_header, width=width, colors=colors, height=24))
    if expanded and state.summary:
        output.write(render_markdown(source=state.summary, width=width, thinking=False, colors=colors))
        output.write('\n')
    return output.getvalue()


class CompactionNotice:
    """Manage in-progress and collapsible completed compaction markers in the terminal transcript."""

    def __init__(self) -> None:
        self._active: tuple[MarkdownBlock, _CompactionState, PromptSurface] | None = None

    def start(self, console: Console, *, label: str, render_markdown: _RenderMarkdown) -> None:
        """Show an in-progress compaction notice, replacing any earlier unfinished one."""
        self.cancel()
        state = _CompactionState(label=label, in_progress=True)
        surface = console.file
        if console.is_terminal and isinstance(surface, PromptSurface):
            colors = color_system(console)
            block = surface.markdown(
                render=partial(
                    _render_compaction,
                    state=state,
                    colors=colors,
                    interactive=True,
                    expanded=False,
                    render_markdown=render_markdown,
                ),
                width=console.width,
            )
            block.extend('\n')
            block.invalidate()
            self._active = (block, state, surface)
        else:
            console.print(_header_line(state, width=console.width, interactive=False, expanded=False))
            console.print()

    def finish(self, console: Console, *, label: str, summary: str, render_markdown: _RenderMarkdown) -> None:
        """Complete the active compaction notice, or add a standalone marker with an expandable summary."""
        surface = console.file
        if console.is_terminal and isinstance(surface, PromptSurface):
            colors = color_system(console)
            if self._active is not None and self._active[2] is surface:
                block, state, _ = self._active
                self._active = None
                state.label = label
                state.summary = summary
                state.in_progress = False
            else:
                self.cancel()
                state = _CompactionState(label=label, summary=summary, in_progress=False)
                block = surface.markdown(
                    render=partial(
                        _render_compaction,
                        state=state,
                        colors=colors,
                        interactive=True,
                        expanded=False,
                        render_markdown=render_markdown,
                    ),
                    width=console.width,
                )
                block.extend('\n')
            if summary:
                block.expanded = partial(
                    _render_compaction,
                    state=state,
                    colors=colors,
                    interactive=True,
                    expanded=True,
                    render_markdown=render_markdown,
                )
            block.invalidate(extra_chars=len(summary))
        else:
            self.cancel()
            state = _CompactionState(label=label, summary=summary, in_progress=False)
            console.print(_header_line(state, width=console.width, interactive=False, expanded=False))
            console.print()

    def cancel(self) -> None:
        """Clear an unfinished compaction notice if compaction was cancelled or declined."""
        if self._active is not None:
            self._active[0].clear()
            self._active = None
