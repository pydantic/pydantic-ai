"""Panning fenced code sideways: which cells of each line show, the scrollbar under them, and the text they stand for.

The transcript keeps each code line whole. Only painting clips it, so copies, plugin selections, and what Pax
prints on exit read the full line.
"""

from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass

from rich.text import Text
from termflow.ansi.utils import visible_length
from wcwidth import iter_graphemes

from pydantic_ai_pax.ui.rendering import theme

CODE = '\ufdd4'
"""Marks a line of fenced code at its start, in a Markdown part's stream.

Model text cannot forge it: only a `MarkdownBlock` is read for it, `terminal_text` escapes this noncharacter,
and HTML entity decoding drops it.
"""
MIN_WIDTH = 8
"""The narrowest view that pans; a narrower one wraps, as its scrollbar would have no room to move."""
ELLIPSIS = '…'
_TRACK_START = 2
"""The track's first column, after the left arrow and a blank."""


class CodeText:
    """One code line and where its grapheme clusters sit in terminal cells."""

    def __init__(self, text: Text) -> None:
        """`text` must be safe to replay, with no tabs."""
        self.text = text
        self._starts = array('I', [0])
        """Each cluster's first character, then the line's length."""
        self._columns = array('I', [0])
        """Each cluster's first cell, then the line's width."""
        for cluster in iter_graphemes(text.plain):
            self._starts.append(self._starts[-1] + len(cluster))
            self._columns.append(self._columns[-1] + visible_length(cluster))
        self._painted: tuple[object, str] = ((), '')

    @property
    def cells(self) -> int:
        """The line's width."""
        return self._columns[-1]

    def at(self, column: int) -> int:
        """The first character of the cluster covering cell `column`, or the line's length past its end."""
        return self._starts[bisect_right(self._columns, column) - 1]

    def after(self, column: int) -> int:
        """The first character that starts at cell `column` or later."""
        return self._starts[min(bisect_left(self._columns, column), len(self._starts) - 1)]

    def clipped(self, *, offset: int, width: int) -> tuple[bool, bool]:
        """Whether text other than blanks is hidden left and right of the `width` cells from `offset`."""
        hidden = self._starts[bisect_right(self._columns, offset + width) - 1]
        return bool(self.text.plain[: self.after(offset)].strip()), bool(self.text.plain[hidden:].strip())

    def paint(self, *, offset: int, width: int, encode: Callable[[Text], str]) -> str:
        """The `width` cells from `offset` as ANSI, an ellipsis over the edge cells beyond which text is hidden.

        A double-width character an edge would split leaves a blank instead.
        """
        key = (offset, width, theme.render_key())
        if self._painted[0] != key:
            left, right = self.clipped(offset=offset, width=width)
            start, stop = offset + left, offset + width - right
            first = min(bisect_left(self._columns, start), len(self._columns) - 1)
            last = max(first, bisect_right(self._columns, stop) - 1)
            shown = encode(self.text[self._starts[first] : self._starts[last]])
            ellipsis = theme.paint(ELLIPSIS, role=theme.MUTED)
            row = (ellipsis if left else '') + ' ' * (self._columns[first] - start) + shown
            if right:
                row += ' ' * (stop - self._columns[last]) + ellipsis
            self._painted = (key, row)
        return self._painted[1]


@dataclass(frozen=True, kw_only=True)
class CodeRun:
    """The lines of one code block that is wider than the view, and its scrollbar below them."""

    top: int
    """The first line's row in its transcript item."""
    lines: tuple[CodeText, ...]
    width: int
    cells: int
    """The longest line's width, more than `width`."""
    offsets: dict[int, int]
    """The first visible cell of each block panned so far in this transcript item, kept across renders."""
    block: int
    """This block's key in `offsets`."""

    @property
    def limit(self) -> int:
        """The offset that shows the end of the longest line."""
        return self.cells - self.width

    @property
    def offset(self) -> int:
        """The first visible cell, within what this width leaves to pan."""
        return min(self.offsets.get(self.block, 0), self.limit)

    def scroll_to(self, offset: int) -> None:
        """Show the cells from `offset`, or as near as there are cells to show."""
        self.offsets[self.block] = max(0, min(offset, self.limit))

    def row(self, row: int) -> 'CodeRow | None':
        """The code or scrollbar on the transcript item's `row`, if it is one of this block's."""
        index = row - self.top
        if not 0 <= index <= len(self.lines):
            return None
        return CodeRow(run=self, line=self.lines[index] if index < len(self.lines) else None, offset=self.offset)

    @property
    def _track(self) -> int:
        return self.width - 2 * _TRACK_START

    @property
    def thumb(self) -> range:
        """The scrollbar columns the thumb covers; it always leaves the track a cell to move over."""
        size = min(self._track - 1, max(1, self._track * self.width // self.cells))
        start = _TRACK_START + round(self.offset * (self._track - size) / self.limit)
        return range(start, start + size)

    def drag_to(self, column: int) -> None:
        """Move the thumb's first cell to `column`, or to the end of the track nearest it."""
        free = self._track - len(self.thumb)
        self.scroll_to(round(max(0, min(column - _TRACK_START, free)) * self.limit / free))

    def arrow(self, column: int) -> int:
        """-1 on the left arrow or the blank beside it, 1 on the right one, and 0 on the track."""
        return (column >= self.width - _TRACK_START) - (column < _TRACK_START)

    def paint_bar(self) -> str:
        """The scrollbar as ANSI: the thumb and each arrow that has more to show stand out."""
        thumb, end = self.thumb, _TRACK_START + self._track
        left, right = (theme.ACCENT if more else theme.MUTED for more in (self.offset > 0, self.offset < self.limit))
        return ''.join(
            (
                theme.paint('← ', role=left),
                theme.paint('─' * (thumb.start - _TRACK_START), role=theme.MUTED),
                theme.paint('━' * len(thumb), role=theme.ACCENT),
                theme.paint('─' * (end - thumb.stop), role=theme.MUTED),
                theme.paint(' →', role=right),
            )
        )


@dataclass(frozen=True, kw_only=True)
class CodeRow:
    """One painted row of a `CodeRun`, at the offset it was painted with."""

    run: CodeRun
    line: CodeText | None
    """The code line, or `None` for the scrollbar."""
    offset: int

    def paint(self, *, encode: Callable[[Text], str]) -> str:
        """The row as ANSI."""
        if self.line is None:
            return self.run.paint_bar()
        return self.line.paint(offset=self.offset, width=self.run.width, encode=encode)

    def text(self, columns: range, *, before: Callable[[str], bool], after: Callable[[str], bool]) -> str:
        """The code under `columns`, going on past an edge they reach over the hidden characters `before` or `after` accept."""
        assert self.line is not None, 'a scrollbar stands for no code'
        plain, width = self.line.text.plain, self.run.width
        left, right = self.line.clipped(offset=self.offset, width=width)
        at_start, at_end = columns.start == 0, columns.stop == width
        start = self.line.at(self.offset + (1 if at_start and left else columns.start))
        stop = max(start, self.line.after(self.offset + (width - 1 if at_end and right else columns.stop)))
        while at_start and start > 0 and before(plain[start - 1]):
            start -= 1
        while at_end and stop < len(plain) and after(plain[stop]):
            stop += 1
        return plain[start:stop]
