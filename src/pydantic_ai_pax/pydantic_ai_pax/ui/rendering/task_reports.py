"""Shared labels and collapsible transcript blocks for delivered background task reports."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from rich.console import Console
from rich.text import Text

from pydantic_ai_harness.sub_agents import TaskOutputPart
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock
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
class _Report:
    agent: str
    task_id: str
    outcome: str
    preview: str
    body: str

    @property
    def reason(self) -> str:
        return self.body.partition('\n')[0]

    @property
    def failure(self) -> tuple[str, str] | None:
        """What identical failures have in common, less a classified error's raw details; `None` for other reports."""
        if self.outcome in ('done', 'cancelled') or not self.body:
            return None
        return self.outcome, self.body.partition('\nDetails: ')[0]


def _dot_role(outcome: str) -> str:
    if outcome == 'done':
        return theme.SUCCESS
    if outcome == 'cancelled':
        return theme.WARNING
    return theme.ERROR


def _needs_expansion(reports: Sequence[_Report], *, width: int, base_len: int) -> bool:
    state = reports[0]
    if not state.body:
        return False
    return len(reports) > 1 or '\n' in state.body or len(state.preview) < len(state.body) or base_len > width


def _header_line(reports: Sequence[_Report], *, width: int, interactive: bool, expanded: bool) -> Text:
    state = reports[0]
    muted = theme.color(theme.MUTED)
    row = Text('● ', style=theme.color(_dot_role(state.outcome)), no_wrap=True, overflow='ellipsis')
    if len(reports) > 1:
        row.append(f'{len(reports)} sub-agents', style=theme.color(theme.ACCENT))
        row.append(f' · {state.outcome}: {one_line(state.reason)}', style=muted)
    else:
        row.append(state.agent, style=theme.color(theme.ACCENT))
        row.append(f' [{state.task_id}] · {state.outcome}', style=muted)
        if state.preview and not expanded:
            row.append(f': {state.preview}', style=muted)
    if interactive and not expanded and _needs_expansion(reports, width=width, base_len=row.cell_len):
        suffix = f' · {EXPAND_HINT}'
        if row.cell_len + len(suffix) <= width:
            row.append(suffix, style=muted)
        elif width >= _MIN_HINT_WIDTH:
            row.truncate(width - len(suffix), overflow='ellipsis')
            row.append(suffix, style=muted)
    return row


def _render_reports(
    *,
    source: str,
    width: int,
    reports: Sequence[_Report],
    colors: ColorSystemName | None,
    expanded: bool,
    render_markdown: _RenderMarkdown,
) -> str:
    del source
    output = io.StringIO()

    def draw_header(shown: Sequence[_Report]) -> None:
        header = _header_line(shown, width=width, interactive=True, expanded=expanded)
        output.write(
            render_to_ansi(
                lambda console: console.print(header, overflow='ellipsis', no_wrap=True),
                width=width,
                colors=colors,
                height=24,
            )
        )

    if len(reports) > 1 or not (expanded and reports[0].body):
        draw_header(reports)
        output.write('\n')
    if expanded:
        for report in reports:
            draw_header([report])
            output.write(render_markdown(source=report.body, width=width, thinking=False, colors=colors))
            output.write('\n')
    return output.getvalue()


class TaskReports:
    """Show delivered `TaskOutputPart`s, counting identical failures the model reads together in one row.

    Rows printed between two reports don't separate them: the row they share changes in place.
    """

    def __init__(self) -> None:
        self._open: dict[tuple[str, str], tuple[MarkdownBlock, list[_Report], PromptSurface]] = {}
        """The rows later reports can still join, by `_Report.failure`."""

    def close(self) -> None:
        """Give later reports a row of their own, as once the model replies to the ones shown."""
        self._open.clear()

    def print(self, console: Console, part: TaskOutputPart, *, render_markdown: _RenderMarkdown) -> None:
        """Show `part` as a collapsible block on `PromptSurface`, or a summary line otherwise."""
        body = task_report_body(part)
        report = _Report(
            agent=task_report_agent(part.agent_name),
            task_id=terminal_text(part.task_id[:8], keep=''),
            outcome=task_report_outcome(part),
            preview=one_line(body) if body else '',
            body=body,
        )
        surface = console.file
        if not (console.is_terminal and isinstance(surface, PromptSurface)):
            console.print(_header_line([report], width=console.width, interactive=False, expanded=False))
            console.print()
            return
        if report.failure is not None and (shared := self._open.get(report.failure)) is not None:
            block, reports, shown_on = shared
            if shown_on is surface and surface.transcript.is_unprinted(block):
                reports.append(report)
                block.invalidate(extra_chars=sum(len(shown.body) for shown in reports))
                # Growing can take the transcript past its limit, which drops its oldest rows.
                if surface.transcript.is_unprinted(block):
                    return
        reports = [report]
        render = partial(
            _render_reports, reports=reports, colors=color_system(console), render_markdown=render_markdown
        )
        block = surface.markdown(
            render=partial(render, expanded=False),
            width=console.width,
            expanded=partial(render, expanded=True) if body else None,
        )
        block.extend('\n')
        block.invalidate(extra_chars=len(body))
        if report.failure is not None:
            self._open[report.failure] = block, reports, surface
