"""Shared labels and collapsible transcript blocks for delivered background task reports."""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from rich.console import Console
from rich.text import Text

from pydantic_ai_harness.sub_agents import TaskOutputPart
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import (
    EXPAND_HINT,
    ColorSystemName,
    color_system,
    one_line,
    render_to_ansi,
    terminal_text,
)

_MIN_HINT_WIDTH = len(EXPAND_HINT) + 20


class _RenderMarkdown(Protocol):
    def __call__(self, *, source: str, width: int, thinking: bool, colors: ColorSystemName | None) -> str: ...


def task_report_agent(agent_name: str) -> str:
    """Display name of the sub-agent that produced a report."""
    return 'general-purpose' if agent_name == 'self' else terminal_text(agent_name, keep='')


def task_report_outcome(part: TaskOutputPart) -> str:
    """Normalized outcome label for a `TaskOutputPart`."""
    return 'done' if part.outcome in (None, 'ok') else terminal_text(part.outcome, keep='')


def task_report_label(part: TaskOutputPart) -> str:
    """Short header identifying the task and its outcome, shared by terminal and web UI."""
    agent = task_report_agent(part.agent_name)
    outcome = task_report_outcome(part)
    task_id = terminal_text(part.task_id[:8], keep='')
    return f'{agent} [{task_id}] · {outcome}'


def task_report_body(part: TaskOutputPart) -> str:
    """Trimmed full report body delivered to the model."""
    return part.content.strip()


@dataclass(frozen=True)
class _ReportState:
    agent: str
    task_id: str
    outcome: str
    preview: str
    body: str


def _dot_role(outcome: str) -> str:
    if outcome == 'done':
        return theme.SUCCESS
    if outcome == 'cancelled':
        return theme.WARNING
    return theme.ERROR


def _needs_expansion(state: _ReportState, *, width: int, base_len: int) -> bool:
    if not state.body:
        return False
    return '\n' in state.body or len(state.preview) < len(state.body) or base_len > width


def _header_line(state: _ReportState, *, width: int, interactive: bool, expanded: bool) -> Text:
    muted = theme.color(theme.MUTED)
    row = Text('● ', style=theme.color(_dot_role(state.outcome)), no_wrap=True, overflow='ellipsis')
    row.append(state.agent, style=theme.color(theme.ACCENT))
    row.append(f' [{state.task_id}] · {state.outcome}', style=muted)
    if state.preview and not expanded:
        row.append(f': {state.preview}', style=muted)
    if interactive and not expanded and _needs_expansion(state, width=width, base_len=row.cell_len):
        suffix = f' · {EXPAND_HINT}'
        if row.cell_len + len(suffix) <= width:
            row.append(suffix, style=muted)
        elif width >= _MIN_HINT_WIDTH:
            row.truncate(width - len(suffix), overflow='ellipsis')
            row.append(suffix, style=muted)
    return row


def _render_report(
    *,
    source: str,
    width: int,
    state: _ReportState,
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
        if not (expanded and state.body):
            console.print()

    output.write(render_to_ansi(draw_header, width=width, colors=colors, height=24))
    if expanded and state.body:
        output.write(render_markdown(source=state.body, width=width, thinking=False, colors=colors))
        output.write('\n')
    return output.getvalue()


def print_task_report(console: Console, part: TaskOutputPart, *, render_markdown: _RenderMarkdown) -> None:
    """Render a delivered `TaskOutputPart` as a collapsible block on `PromptSurface`, or a summary line otherwise."""
    body = task_report_body(part)
    state = _ReportState(
        agent=task_report_agent(part.agent_name),
        task_id=terminal_text(part.task_id[:8], keep=''),
        outcome=task_report_outcome(part),
        preview=one_line(body) if body else '',
        body=body,
    )
    surface = console.file
    if console.is_terminal and isinstance(surface, PromptSurface):
        colors = color_system(console)
        collapsed = partial(
            _render_report,
            state=state,
            colors=colors,
            interactive=True,
            expanded=False,
            render_markdown=render_markdown,
        )
        expanded = (
            partial(
                _render_report,
                state=state,
                colors=colors,
                interactive=True,
                expanded=True,
                render_markdown=render_markdown,
            )
            if body
            else None
        )
        block = surface.markdown(render=collapsed, width=console.width, expanded=expanded)
        if expanded is None:
            block.write(collapsed(source='\n', width=console.width))
            block.extend('\n')
        else:
            block.extend('\n')
            block.invalidate(extra_chars=len(body))
    else:
        console.print(_header_line(state, width=console.width, interactive=False, expanded=False))
        console.print()
