"""Transcript diffs whose added and removed lines fill their rows, for `display.diff_blocks`."""

from termflow.ansi.codes import RESET
from termflow.ansi.color import bg_color
from termflow.ansi.utils import visible, visible_length
from termflow.diff import DiffLine, DiffRenderer, DiffTheme
from termflow.syntax import Highlighter


class BlockDiffRenderer(DiffRenderer):
    """Pads added and removed lines in their colour to the end of their last `width`-wide row."""

    def __init__(self, *, width: int, highlighter: Highlighter | None, theme: DiffTheme) -> None:
        super().__init__(highlighter=highlighter, theme=theme)
        self.width = max(1, width)

    def render_line(self, line: DiffLine, language: str = 'text') -> str | None:
        rendered = super().render_line(line, language)
        if not rendered or line.kind not in ('add', 'remove'):
            return rendered
        fill = self.theme.addition if line.kind == 'add' else self.theme.deletion
        # The terminal moves a tab to the next 8-column stop; `visible_length` counts it as zero cells.
        width = visible_length(visible(rendered).expandtabs())
        return f'{rendered}{bg_color(fill)}{" " * (-width % self.width)}{RESET}'
