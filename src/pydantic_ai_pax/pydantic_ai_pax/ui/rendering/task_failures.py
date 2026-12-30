"""One transcript row for the sub-agents of a fan-out that failed for the same reason."""

from __future__ import annotations

import time
from functools import partial

from rich.console import Console, RenderableType
from rich.text import Text

from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import EXPAND_HINT, ColorSystemName, color_system, render_to_ansi


class FailureGroup:
    """A failed sub-agent's row, which counts its siblings' identical failures in place.

    Only a `PromptSurface` can change a row it has shown; elsewhere `add` declines and each failure prints its own.
    """

    def __init__(self, *, row: str, reason: str, member: str) -> None:
        """`row` shows while the failure is alone, then `reason` with a count, and each `member` on Ctrl+O."""
        self.opened_at = time.time()
        self._row = row
        self._reason = reason
        self._members = [member]
        self._block: MarkdownBlock | None = None
        self._surface: PromptSurface | None = None
        self._colors: ColorSystemName | None = None

    def __rich__(self) -> Text:
        return self._text(expanded=False)

    def print_to(self, console: Console) -> None:
        """Print the row, as its own transcript block where it can change."""
        surface = console.file
        if not (console.is_terminal and isinstance(surface, PromptSurface)):
            console.print(self)
            return
        self._surface, self._colors = surface, color_system(console)
        self._block = surface.markdown(render=partial(self._render, expanded=False), width=console.width)
        self._block.extend('\n')
        self._block.invalidate()

    @property
    def can_change(self) -> bool:
        """Whether the row is shown where a change to it still shows."""
        return (
            self._block is not None and self._surface is not None and self._surface.transcript.is_unprinted(self._block)
        )

    def add(self, console: Console, member: str) -> bool:
        """Count another failure in the shown row; `False` when that row can no longer change."""
        if self._block is None or console.file is not self._surface or not self.can_change:
            return False
        self._members.append(member)
        self._block.expanded = partial(self._render, expanded=True)
        self._block.invalidate(extra_chars=sum(map(len, self._members)))
        # Growing can take the transcript past its limit, which drops its oldest rows.
        return self.can_change

    def _text(self, *, expanded: bool) -> Text:
        style = theme.color(theme.WARNING)
        if len(self._members) == 1:
            return Text(self._row, style=style)
        text = Text(f'● {len(self._members)} sub-agents failed: {self._reason} · /tasks to inspect', style=style)
        muted = theme.color(theme.MUTED)
        if not expanded:
            return text.append(f' · {EXPAND_HINT}', style=muted)
        for member in self._members:
            text.append(f'\n  └ {member}', style=muted)
        return text

    def _render(self, *, source: str, width: int, expanded: bool) -> str:
        del source
        return render_to_ansi(
            lambda console: console.print(self._text(expanded=expanded)), width=width, colors=self._colors, height=24
        )


def print_row(console: Console, row: RenderableType) -> None:
    """Print `row`, keeping a `FailureGroup` open to later failures."""
    if isinstance(row, FailureGroup):
        row.print_to(console)
    else:
        console.print(row)
