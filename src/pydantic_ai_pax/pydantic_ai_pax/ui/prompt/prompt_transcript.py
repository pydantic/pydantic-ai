"""Bounded, styled transcript that the live panel paints, scrolls, and prints to scrollback on exit."""

import io
import re
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from itertools import groupby, islice
from threading import RLock
from typing import IO, Concatenate, ParamSpec, Protocol, TypeVar, cast

from rich.ansi import AnsiDecoder
from rich.color import ColorSystem
from rich.console import Console
from rich.style import Style
from rich.text import Text
from termflow.ansi.utils import visible_length

from pydantic_ai.messages import TextPart
from pydantic_ai_pax.ui.prompt.code_pan import CODE, MIN_WIDTH, CodeRow, CodeRun, CodeText
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.cells import cell_breaks
from pydantic_ai_pax.ui.rendering.recolor import recolor
from pydantic_ai_pax.ui.terminal_osc import scan_terminal_controls

# Rich does not recognize OSC commands and renders their payload as text.
_OSC = re.compile(r'\x1b\]([^\x07\x1b]*)(?:\x07|\x1b\\)')
_C1 = re.compile(r'[\x80-\x9f]')
_CONTROL_SEQUENCE = re.compile(
    rf'(?P<keep>\x1b\[[0-9:;]*m)|{_OSC.pattern}'
    # A sequence that something else cuts off: drop its start, so it cannot join what follows.
    r'|\x1b(?:\[[0-?]*[ -/]*|[ -/]*)(?=[^ -~])'
    # Any other complete CSI or escape sequence, and the start of a malformed OSC. A CSI or nF sequence still being
    # written matches nothing here, and `scan_terminal_controls` holds back an unfinished OSC.
    r'|\x1b(?:\[[0-?]*[ -/]*[@-~]|[ -/]+[0-~]|[0-Z\\-~])'
)
PREVIEW, DROP = '\ufdd2', '\ufdd3'
"""Marks in a Markdown part's stream: what follows `PREVIEW` shows until `DROP` removes it.

Model text cannot forge them: `terminal_text` escapes these noncharacters.
"""
_MARKS = re.compile(f'([{PREVIEW}{DROP}])')
_ESCAPE = re.compile(r'\x1b(?:\[[0-9:;?]*[a-zA-Z]|\][0-9]*;[^\x1b]*(?:\x1b\\|\x07)|[()][AB0-9])')
"""termflow's `ANSI_ESCAPE_RE`, also matching colon-separated SGR such as `\x1b[4:3m`."""
_CONSOLE = Console(file=io.StringIO(), force_terminal=True, color_system='truecolor')
"""Only decodes recorded styling into segments; it never writes to a terminal."""


def replay_osc(match: re.Match[str]) -> str:
    """Keep only hyperlink metadata, normalizing BEL for Rich's ANSI decoder."""
    payload = match[1]
    if payload.startswith('8;'):
        _, separator, url = payload[2:].partition(';')
        if separator and (not url or url.isprintable()):
            return f'\x1b]8;;{url}\x1b\\'
    return ''


def _strip_terminal_controls(text: str) -> str:
    """Drop terminal controls, keeping SGR styles and safe OSC 8 hyperlinks."""
    _, content, tail = scan_terminal_controls(text)
    # Drop control sequences first, so a C1 character can't join two halves.
    content = _CONTROL_SEQUENCE.sub(
        lambda match: match['keep'] or (replay_osc(osc) if (osc := _OSC.fullmatch(match[0])) else ''),
        content,
    )
    return _C1.sub('', content) + _C1.sub('', tail)


@dataclass(frozen=True, kw_only=True)
class TranscriptFrame:
    """Visible rows and the styling needed by the next streaming write."""

    rows: tuple[str, ...]
    continuation_style: str


def style_prefix(style: Style) -> str:
    """Render an SGR prefix without replaying hyperlinks or visible text."""
    return render_ansi(text=' ', style=style.update_link(None)).split(' ', 1)[0]


def render_ansi(*, text: str, style: Style) -> str:
    """Copy style attributes without Rich's color-system-specific ANSI cache."""
    fresh = Style(
        color=style.color,
        bgcolor=style.bgcolor,
        bold=style.bold,
        dim=style.dim,
        italic=style.italic,
        underline=style.underline,
        blink=style.blink,
        blink2=style.blink2,
        reverse=style.reverse,
        conceal=style.conceal,
        strike=style.strike,
        underline2=style.underline2,
        frame=style.frame,
        encircle=style.encircle,
        overline=style.overline,
        link=style.link,
    )
    return fresh.render(text, color_system=ColorSystem.TRUECOLOR)


JOINERS_AND_MARKS = '\u200c\u200d\u200e\u200f\u061c'
"""Zero-width non-joiner and joiner, and the direction marks LRM, RLM and ALM, which emoji and many scripts need.

The marks act only as one invisible strong character (Unicode's bidi algorithm, UAX #9 section 2.6), unlike the
embeddings, overrides and isolates (U+202A-202E, U+2066-2069), which reorder whole spans and stay unprintable.
"""


def _clean(line: Text) -> Text:
    """A copy safe to replay: control characters shown as `?`, tabs expanded, and `JOINERS_AND_MARKS` kept."""
    text = line.copy()
    keep = '\t' + JOINERS_AND_MARKS
    text.plain = ''.join(char if char.isprintable() or char in keep else '?' for char in text.plain)
    text.expand_tabs(8)
    return text


def encode(text: Text) -> str:
    """Only SGR and hyperlinks are replayed, never other controls."""
    return ''.join(
        render_ansi(text=segment.text, style=segment.style) if segment.style else segment.text
        for segment in text.render(_CONSOLE)
    )


def wrap(line: Text, *, width: int) -> tuple[str, ...]:
    """Split a styled line into rows of at most `width` cells, breaking only between grapheme clusters."""
    text = _clean(line)
    rows: list[str] = []
    for piece in text.divide(cell_breaks(text.plain, width)):
        if visible_length(piece.plain) > width:  # a lone cluster wider than the row; Rich may measure others apart
            piece.truncate(width, overflow='crop')
        rows.append(encode(piece))
    return tuple(rows)


class TranscriptOutput(io.StringIO):
    """Capture non-editor console output while forwarding it immediately."""

    def __init__(self, *, output: IO[str], transcript: 'TranscriptBuffer') -> None:
        """Retain the original destination without taking ownership of it."""
        super().__init__()
        self.output, self.transcript = output, transcript

    def write(self, text: str) -> int:
        """Record and forward a console chunk once; it is already in the terminal's own scrollback."""
        self.transcript.write(text)
        self.transcript.mark_printed()
        return self.output.write(text)

    def flush(self) -> None:
        """Leave console flushing behavior unchanged."""
        self.output.flush()

    def isatty(self) -> bool:
        """Preserve terminal detection during startup and plugin hooks."""
        return self.output.isatty()


def incomplete_escape_start(text: str) -> int:
    """Find trailing control data outside complete tokens, including OSC's ST."""
    end = 0
    for escape in _ESCAPE.finditer(text):
        end = escape.end()
    return text.find('\x1b', end)


def _escape_safe(text: str, cutoff: int) -> int:
    """Move `cutoff` past a complete escape it would split."""
    for escape in _ESCAPE.finditer(text):
        if escape.start() < cutoff < escape.end():
            return escape.end()
    return cutoff


class TranscriptDecoder(AnsiDecoder):
    """Keep OSC 8 state independent of SGR resets, as terminals do."""

    def decode_line(self, line: str) -> Text:
        """Decode styles without letting a colour reset close an active hyperlink."""
        text = Text()
        for index, chunk in enumerate(re.split(r'(\x1b\[[0-9:;]*m)', line.rsplit('\r', 1)[-1])):
            link = self.style.link
            text.append_text(super().decode_line(chunk))
            if index % 2 and self.style.link != link:
                # A new `Style` per span would cost each retained line hundreds of bytes.
                self.style = self.style.update_link(link)
        return text


class _Line:
    """One line and the theme that painted it, with rows cached for the last width and theme.

    `theme_name` is `None` for branding, which no theme recolours. `CODE` marks a line only in a `markdown` stream.
    """

    def __init__(self, text: Text, *, theme_name: str | None, markdown: bool = False) -> None:
        self.code = markdown and text.plain.startswith(CODE)
        """Whether this is a line of fenced code, which wraps between words or pans instead of wrapping by cell."""
        self.text = text[len(CODE) :] if self.code else text
        self.theme_name = theme_name
        self.drop_rows()

    @classmethod
    def rebind(cls, line: '_Line') -> '_Line':
        line.__class__ = cls
        # Lines retained before themes were recorded were painted in the theme of the reload.
        vars(line).setdefault('theme_name', theme.name())
        vars(line).setdefault('code', False)
        line.drop_rows()
        return line

    def drop_rows(self) -> None:
        self._rows: tuple[tuple[int, str], tuple[str, ...]] = ((0, ''), ())
        self._unwrapped: tuple[str, CodeText] | None = None

    release = drop_rows

    def _themed(self) -> Text:
        """The line in the current theme, translated role by role from the theme that painted it."""
        current = theme.name()
        if self.theme_name is None or current == self.theme_name:
            return self.text
        return recolor(self.text, source=self.theme_name, target=current)

    def rows(self, *, width: int) -> tuple[str, ...]:
        key = (width, theme.name())
        if self._rows[0] != key:
            text = self._themed()
            pieces = _clean(text).wrap(_CONSOLE, width) if self.code else [text]
            self._rows = (key, tuple(row for piece in pieces for row in wrap(piece, width=width)))
        return self._rows[1]

    def unwrapped(self) -> CodeText:
        """The unwrapped line in the current theme, for a code block that pans."""
        if self._unwrapped is None or self._unwrapped[0] != theme.name():
            self._unwrapped = (theme.name(), CodeText(_clean(self._themed())))
        return self._unwrapped[1]

    def continued(self, *, width: int) -> tuple[bool, ...]:
        """Per row at `width`, whether it wraps on from the row above rather than starting the line."""
        # Rows wrapped between words are separate lines: joining them would copy the blanks that pad them.
        return tuple(index > 0 and not self.code for index in range(len(self.rows(width=width))))

    def printed(self, *, width: int) -> str:
        return encode(_clean(self._themed())) + '\n'


class _Lines:
    """An unbounded ANSI stream decoded into styled lines, keeping an unfinished one.

    What follows `PREVIEW` goes to `preview`, shown after the lines until `DROP` discards it. A preview
    gets what the stream leaves of its limits and prunes only itself, so it never evicts the lines it follows.
    """

    def __init__(self, *, max_chars: int = 4_000_000, max_lines: int = 10_000) -> None:
        self.max_chars, self.max_lines = max_chars, max_lines
        self.chars = 0
        self.revision = 0
        self.lines: list[_Line] = []
        self.pending = ''
        self.pending_theme = theme.painted_in()
        """The theme the unfinished line started in, which its completion keeps."""
        self._decoder = TranscriptDecoder()
        self.preview: _Lines | None = None

    @classmethod
    def rebind(cls, stream: '_Lines') -> '_Lines':
        stream.__class__ = cls
        stream._decoder.__class__ = TranscriptDecoder
        vars(stream).setdefault('pending_theme', theme.name())
        if (preview := vars(stream).setdefault('preview', None)) is not None:
            cls.rebind(preview)
        for line in stream.lines:
            _Line.rebind(line)
        return stream

    def write(self, text: str) -> None:
        self.revision += 1
        for part in _MARKS.split(text):
            if part == PREVIEW:
                # The preview goes on from the unfinished line, as a reasoning heading's text does.
                self.preview = _Lines(
                    max_chars=max(1, self.max_chars - self.chars), max_lines=max(1, self.max_lines - len(self.lines))
                )
                self.preview.pending, self.preview.pending_theme = self.pending, self.pending_theme
                self.preview._decoder.style = self._decoder.style
            elif part == DROP:
                self.preview = None
            elif self.preview is None:
                self._write(part)
            else:
                self.preview._write(part)

    def _write(self, text: str) -> None:
        started = self.pending_theme if self.pending else theme.painted_in()
        self.pending = _strip_terminal_controls(self.pending + text)
        *done, pending = self.pending.split('\n')
        # A line shows only what follows its last carriage return, so a redraw replaces what it overwrites.
        self.pending = pending[pending.rfind('\r', 0, len(pending) - 1) + 1 :]
        for line in done:
            decoded = self._decoder.decode_line(line.removesuffix('\r'))[-self.max_chars :]
            self.lines.append(_Line(decoded, theme_name=started, markdown=True))
            self.chars += len(self.lines[-1].text)
            started = theme.painted_in()
        self.pending_theme = started
        self._prune()

    def _prune(self) -> None:
        if len(self.pending) > self.max_chars:
            cutoff = _escape_safe(self.pending, len(self.pending) - self.max_chars)
            self._decoder.decode_line(self.pending[:cutoff])
            self.pending = self.pending[cutoff:]
        while len(self.lines) > self.max_lines or self.chars + len(self.pending) > self.max_chars:
            self.chars -= len(self.lines.pop(0).text)

    def keep_preview(self) -> None:
        """Make a shown preview part of the stream, as nothing will replace it now."""
        if (preview := self.preview) is not None:
            self.preview = None
            self.revision += 1
            self.lines += preview.lines
            self.chars += preview.chars
            # The preview went on from the unfinished line, so its own unfinished line includes it.
            self.pending, self.pending_theme, self._decoder = preview.pending, preview.pending_theme, preview._decoder
            self._prune()

    def tail(self) -> Text:
        decoder = TranscriptDecoder()
        decoder.style = self._decoder.style
        complete = self.pending
        escape = incomplete_escape_start(complete)
        return decoder.decode_line(complete if escape < 0 else complete[:escape])

    def all(self) -> list[_Line]:
        if self.preview is not None:
            return [*self.lines, *self.preview.all()]
        if not self.pending:
            return self.lines
        return [*self.lines, _Line(self.tail(), theme_name=self.pending_theme, markdown=True)]


class Render(Protocol):
    """Render a whole Markdown part to ANSI at `width`, in the current theme."""

    def __call__(self, *, source: str, width: int) -> str: ...


_P = ParamSpec('_P')
_T = TypeVar('_T')


def _locked(method: 'Callable[Concatenate[MarkdownBlock, _P], _T]') -> 'Callable[Concatenate[MarkdownBlock, _P], _T]':
    """Change a block under its transcript's lock, so a paint on another thread never sees it half done."""

    @wraps(method)
    def locked(block: 'MarkdownBlock', *args: _P.args, **kwargs: _P.kwargs) -> _T:
        with block.lock:
            return method(block, *args, **kwargs)

    return locked


class MarkdownBlock(io.StringIO):
    """One assistant text or thinking part, kept as Markdown so a new width or theme renders it again.

    The stream writes its incrementally rendered ANSI here, which is shown while the width and theme
    still match, and until the part ends. After that the whole source renders again, once per width and
    theme. Rendering a part that is still streaming again per frame made each frame cost the whole part.
    A block with an `expanded` renderer, such as a tool's result row, renders with it instead while
    `details` is set, as Ctrl+O sets it.
    """

    def __init__(
        self,
        *,
        render: Render,
        width: int,
        max_chars: int,
        max_lines: int,
        streaming: bool = False,
        expanded: Render | None = None,
        lock: RLock,
    ) -> None:
        """Start empty; `streaming` is for a part still arriving, and `lock` is its transcript's."""
        super().__init__()
        self.lock = lock
        self.source: str | None = ''
        self._render = render
        self.expanded = expanded
        self.details = False
        self.part: TextPart | None = None
        """The assistant text part this block shows, set once the part ends."""
        self._key = (width, theme.name())
        self._stream = _Lines(max_chars=max_chars, max_lines=max_lines)
        self.changed: Callable[[], None] = _ignore
        """Called once the block grows, freezes or ends; its transcript sets it."""
        self.released: Callable[[], None] = _ignore
        """Called once `release` drops the rows, so a renderer can drop what it cached too."""
        self.streaming = streaming
        """Until `end`, the stream's own rows show at every width, wrapped again if it changed."""
        self._resized_while_streaming = False
        """Shown at another width or theme while streaming. Code fences take the console's width when they
        close, so the stream's rows may mix widths: the ended part renders again even at `_key`."""
        self._rows: tuple[object, tuple[str, ...]] = ((), ())
        self._continued: tuple[bool, ...] = ()
        """Per cached row, whether it wraps on from the row above."""
        self._runs: tuple[CodeRun, ...] = ()
        """The code blocks that pan in the cached rows."""
        self._offsets: dict[int, int] = {}
        """How far each code block is panned, by its place among this part's code blocks."""
        self._revision = 0
        self._extra_chars = 0

    @classmethod
    def rebind(cls, block: 'MarkdownBlock', *, lock: RLock) -> 'MarkdownBlock':
        block.__class__ = cls
        block.lock = lock
        block._stream = _Lines.rebind(block._stream)
        # Its old callback held the surface from before the reload.
        vars(block).pop('_changed', None)
        # A reload happens between turns, so a block from before it has ended.
        vars(block).setdefault('streaming', False)
        vars(block).setdefault('_resized_while_streaming', False)
        vars(block).setdefault('expanded', None)
        vars(block).setdefault('details', False)
        vars(block).setdefault('part', None)
        vars(block).setdefault('_revision', 0)
        vars(block).setdefault('_extra_chars', 0)
        vars(block).setdefault('released', _ignore)
        vars(block).setdefault('_offsets', {})
        # Blocks from before a reload have no wrap flags, so render their rows again.
        block.drop_rows()
        return block

    @_locked
    def extend(self, markdown: str) -> None:
        """Record source as it arrives, ahead of the smoothed rendering."""
        if self.source is not None:
            self.source += markdown
            if self.chars > self._stream.max_chars:
                self.freeze()
            self.changed()

    @property
    def lines(self) -> int:
        """Retained lines, for the transcript line limit; at least one, as the block takes a row."""
        return max(1, len(self._stream.lines))

    @property
    def chars(self) -> int:
        """Retained source plus visible output, for the transcript memory limit."""
        # A preview is left out: it lasts until its closing fence, and its own limits bound it.
        return len(self.source or '') + self._stream.chars + len(self._stream.pending) + self._extra_chars

    @_locked
    def write(self, text: str) -> int:
        """Receive the stream's rendered ANSI."""
        self._stream.write(text)
        if self.chars > self._stream.max_chars:
            self.freeze()
        self.changed()
        return len(text)

    def flush(self) -> None:
        """Painting is the panel's job."""

    @_locked
    def end(self) -> None:
        """The part is complete, so a new width or theme renders its whole source once."""
        self.streaming = False
        self.changed()

    @_locked
    def freeze(self) -> None:
        """Keep only what was shown, as an aborted stream never rendered the rest of its source."""
        self.source = None
        self.changed()

    @_locked
    def abort(self) -> None:
        """Freeze a cancelled part, keeping its preview: nothing will replace it now."""
        self._stream.keep_preview()
        self.freeze()

    @_locked
    def invalidate(self, *, extra_chars: int | None = None) -> None:
        """Mark a renderer-backed block dirty so the next frame renders it again without growing `source`."""
        if extra_chars is not None:
            base = self.chars - self._extra_chars
            # Charged beyond the transcript limit, the block would evict itself.
            self._extra_chars = max(0, min(extra_chars, self._stream.max_chars - base))
        self._revision += 1
        self.changed()

    @_locked
    def clear(self) -> None:
        """Drop this block's rows, e.g. when provisional text folds into a compact process block."""
        self.source = None
        self.part = None
        self._stream = _Lines(max_chars=self._stream.max_chars, max_lines=self._stream.max_lines)
        self.streaming = False
        self._resized_while_streaming = False
        self.expanded = None
        self._extra_chars = 0
        self.drop_rows()
        self.changed()

    def drop_rows(self) -> None:
        """Drop cached rows and wrap flags; the next read renders them again.

        An ended block's lines drop theirs too, while a streaming block's keep them so each frame wraps only new lines.
        """
        self._rows, self._continued, self._runs = ((), ()), (), ()
        if not self.streaming:
            for line in self._stream.lines:
                line.drop_rows()

    def release(self) -> None:
        """Drop cached rows and whatever the renderer cached for them, for the transcript's memory limits."""
        self.drop_rows()
        self.released()

    def _lines(self, *, width: int) -> list[_Line]:
        key = (width, theme.name())
        render = self.expanded if self.details and self.expanded is not None else self._render
        if self.streaming:
            self._resized_while_streaming |= key != self._key
            return self._stream.all()
        # A block that can expand or was invalidated renders from its source each time, as its state arrives after its row.
        unchanged = (
            key == self._key and not self._resized_while_streaming and self.expanded is None and self._revision == 0
        )
        if self.source is None or unchanged:
            return self._stream.all()
        rendered = _Lines(max_chars=self._stream.max_chars, max_lines=self._stream.max_lines)
        rendered.write(render(source=self.source, width=width))
        return rendered.all()

    def rows(self, *, width: int, pan: bool = False) -> tuple[str, ...]:
        """Rows at `width`; the cache follows theme, source, and `details`, not just width.

        With `pan`, a code block wider than `width` has one empty row for each line and one for its scrollbar.
        `code_row` paints them.
        """
        source = None if self.source is None else len(self.source)
        expanded = self.details and self.expanded is not None
        key = (width, theme.render_key(), source, self._stream.revision, self._revision, self.streaming, expanded, pan)
        if self._rows[0] != key:
            rows: list[str] = []
            continued: list[bool] = []
            runs: list[CodeRun] = []
            blocks = 0
            # A rule separates two code blocks, so each run of code lines is one block.
            for code, group in groupby(self._lines(width=width), key=lambda line: line.code):
                lines = list(group)
                blocks += code
                run = self._code_run(lines, top=len(rows), width=width, block=blocks) if code and pan else None
                if run is not None:
                    runs.append(run)
                    rows += [''] * (len(lines) + 1)
                    continued += [False] * (len(lines) + 1)
                    continue
                for line in lines:
                    rows += line.rows(width=width)
                    continued += line.continued(width=width)
            self._rows, self._continued, self._runs = (key, tuple(rows)), tuple(continued), tuple(runs)
        return self._rows[1]

    def _code_run(self, lines: Sequence[_Line], *, top: int, width: int, block: int) -> CodeRun | None:
        """The code block `lines` as one that pans, or `None` when it fits or `width` leaves its scrollbar no room."""
        if width < MIN_WIDTH:
            return None
        unwrapped = tuple(line.unwrapped() for line in lines)
        cells = max(line.cells for line in unwrapped)
        if cells <= width:
            return None
        return CodeRun(top=top, lines=unwrapped, width=width, cells=cells, offsets=self._offsets, block=block)

    def continued(self, *, width: int, pan: bool = False) -> tuple[bool, ...]:
        """Per row at `width`, whether it wraps on from the row above rather than starting a line."""
        self.rows(width=width, pan=pan)
        return self._continued

    def code_row(self, row: int, *, width: int) -> CodeRow | None:
        """The panned code or scrollbar on `row` of `rows(width=width, pan=True)`, or `None` for any other row."""
        self.rows(width=width, pan=True)
        return next((code for run in self._runs if (code := run.row(row)) is not None), None)

    def printed(self, *, width: int) -> str:
        return ''.join(line.printed(width=width) for line in self._lines(width=width))


_Item = _Line | MarkdownBlock


def _ignore() -> None:
    pass


def _size(item: _Item) -> tuple[int, int]:
    """Characters and lines `item` retains, for the transcript limits."""
    return (len(item.text), 1) if isinstance(item, _Line) else (item.chars, item.lines)


class TranscriptBuffer:
    """Retain recent output, never editor paint or terminal-control transactions.

    Items have stable ids, so the panel's scroll position survives new output. `clear` forgets
    every item, so neither the panel nor `printed` shows output from before it.
    """

    def __init__(self, *, max_lines: int = 10_000, max_chars: int = 4_000_000) -> None:
        """Bound both completed lines, counting those in Markdown parts, and an unterminated streaming line."""
        if max_lines < 1 or max_chars < 1:
            raise ValueError('Transcript limits must be positive.')
        self.max_lines = max_lines
        self.max_chars = max_chars
        self._items: deque[_Item] = deque()
        self._first = 0
        """The id of `_items[0]`; ids grow by one per item and are never reused."""
        self._printed = 0
        """Items before this id are already in the terminal's own scrollback."""
        self.details = False
        """Whether blocks with an expanded rendering show it; see `toggle_details`."""
        self.pan_code = False
        """Whether code wider than the view pans under a scrollbar rather than wrapping.

        The surface sets it for each frame: only the alternate screen gets the mouse reports that pan.
        """
        self._chars = 0
        self._lines = 0
        self._row_cache: OrderedDict[_Item, int] = OrderedDict()
        self._cached_rows = 0
        self._paint_depth = 0
        """Paint scopes in progress; nested scopes share the outermost paint's reads."""
        self._paint_reads: set[_Item] = set()
        """Items read since the outermost paint opened; not evicted until it closes."""
        self.changed: Callable[[], None] = _ignore
        """Asks for a frame once a Markdown part changes; the surface showing the transcript sets it."""
        self.lock = RLock()
        """Held by the surface's paints and writes and by every Markdown part's changes, which run on different threads."""
        self._pending = ''
        self._pending_theme = theme.painted_in()
        """The theme the unfinished line started in, which its completion keeps."""
        self._discard_until_newline = False
        self._decoder = TranscriptDecoder()

    @classmethod
    def rebind(cls, transcript: 'TranscriptBuffer') -> 'TranscriptBuffer':
        """Upgrade retained state in place when reload replaces its class definitions.

        The suspended `chat` coroutine and capture wrappers still reference this object.
        Pre-live transcripts stored styled Text lines, all already emitted to native
        scrollback. Rebinding live transcripts also refreshes nested class identities,
        so eviction does not mistake an old `_Line` for a Markdown block.
        """
        if '_items' not in vars(transcript):
            retained = cls(max_lines=transcript.max_lines, max_chars=transcript.max_chars)
            for line in cast(deque[Text], vars(transcript)['_lines']):
                retained._append(_Line(line, theme_name=theme.name()))
            retained._pending = transcript._pending
            retained._discard_until_newline = transcript._discard_until_newline
            retained._decoder.style = transcript._decoder.style
            retained.mark_printed()
            vars(transcript).clear()
            vars(transcript).update(vars(retained))
        transcript.__class__ = cls
        transcript._decoder.__class__ = TranscriptDecoder
        vars(transcript).setdefault('_pending_theme', theme.name())
        vars(transcript).setdefault('details', False)
        vars(transcript).setdefault('pan_code', False)
        vars(transcript).setdefault('changed', _ignore)
        vars(transcript).setdefault('lock', RLock())
        transcript._row_cache = OrderedDict()
        transcript._cached_rows = 0
        transcript._paint_depth = 0
        transcript._paint_reads = set()
        for index, item in enumerate(transcript._items):
            # StringIO is a stable dependency type across Pax reloads.
            if isinstance(item, io.StringIO):
                MarkdownBlock.rebind(item, lock=transcript.lock)
                item.changed = transcript._watch(item, item=transcript._first + index)
            else:
                _Line.rebind(item)
        sizes = [_size(item) for item in transcript._items]
        transcript._chars = sum(chars for chars, _ in sizes)
        transcript._lines = sum(lines for _, lines in sizes)
        transcript._count((0, 0))
        return transcript

    @property
    def end(self) -> int:
        """The id of the unfinished line, after every completed item."""
        return self._first + len(self._items)

    def _append(self, item: _Item) -> None:
        self._items.append(item)
        self._count(_size(item))

    def _count(self, size: tuple[int, int], sign: int = 1) -> None:
        self._chars += sign * size[0]
        self._lines += sign * size[1]
        while self._lines > self.max_lines or self._chars > self.max_chars:
            self._first += 1
            item = self._items.popleft()
            self._evict_cache(item, release=True)
            dropped = _size(item)
            self._chars -= dropped[0]
            self._lines -= dropped[1]

    def _cache_rows(self, item: _Item, count: int) -> None:
        self._cached_rows -= self._row_cache.pop(item, 0)
        if count > 0:
            self._row_cache[item] = count
            self._cached_rows += count
        if self._paint_depth:
            self._paint_reads.add(item)
            return
        # Keep the item just read even if it alone exceeds the budget (its source already
        # bounds its rows), so repeated paints don't re-render it; evict everything older.
        while self._cached_rows > self.max_lines and len(self._row_cache) > 1:
            evicted, evicted_count = self._row_cache.popitem(last=False)
            self._cached_rows -= evicted_count
            evicted.release()

    @contextmanager
    def painting(self) -> Generator[None]:
        """One paint: blocks it reads are not evicted until the outermost scope closes.

        Nested scopes share the outermost paint's reads, so a read inside `window()` or
        `joins()` still protects the block when `PromptSurface._paint` trims. Trimming
        runs when the depth returns to zero, and only drops blocks no paint read, so the
        visible blocks stay cached across the `rows()`/`continued()` pair and the next
        paint. Outside a paint, the last-read block alone may exceed the budget. Inside
        one, the blocks just read may: the panel is bounded by its height, so at most a
        frame's worth of oversized blocks is retained.
        """
        self._paint_depth += 1
        try:
            yield
        finally:
            self._paint_depth -= 1
            if self._paint_depth == 0:
                self._trim_paint_cache()

    def _trim_paint_cache(self) -> None:
        """Drop blocks no paint read until the budget holds or only just-read blocks remain."""
        for block in list(self._row_cache):
            if self._cached_rows <= self.max_lines:
                break
            if block in self._paint_reads:
                continue
            self._cached_rows -= self._row_cache.pop(block)
            block.release()
        self._paint_reads = set()

    def _evict_cache(self, item: _Item, *, release: bool = False) -> None:
        self._cached_rows -= self._row_cache.pop(item, 0)
        self._paint_reads.discard(item)
        if release:
            item.release()
        else:
            item.drop_rows()

    def _watch(self, block: MarkdownBlock, *, item: int) -> Callable[[], None]:
        """Keep the limits' counts current as the block with id `item` changes, then ask for a frame."""
        size = _size(block)

        def changed() -> None:
            nonlocal size
            if item >= self._first:
                self._evict_cache(block)
                self._count(size, -1)
                size = _size(block)
                self._count(size)
            self.changed()

        return changed

    def write(self, text: str) -> None:
        """Decode completed ANSI lines, retaining partial sequences between writes."""
        if self._discard_until_newline:
            _, separator, text = text.partition('\n')
            if not separator:
                return
            text = '\n' + text
            self._discard_until_newline = False
        started = self._pending_theme if self._pending else theme.painted_in()
        self._pending = _strip_terminal_controls(self._pending + text)
        lines = self._pending.split('\n')
        self._pending = lines.pop()
        for line in lines:
            # CRLF is a line ending, not a progress-line overwrite.
            decoded = self._decoder.decode_line(line.removesuffix('\r'))
            self._append(_Line(decoded[-self.max_chars :], theme_name=started))
            started = theme.painted_in()
        self._pending_theme = started
        if len(self._pending) > self.max_chars:
            self._trim_pending()

    def _trim_pending(self) -> None:
        """Drop the start of an unfinished line over `max_chars`, decoding it so its styling carries on."""
        cutoff = _escape_safe(self._pending, len(self._pending) - self.max_chars)
        # Keep an unfinished escape intact until the next write completes it.
        start = incomplete_escape_start(self._pending)
        if 0 <= start < cutoff:
            if len(self._pending) - start > 4096:
                # A malformed unclosed control must not defeat the replay
                # memory bound. Keep the visible prefix, omit through EOL.
                self._pending = self._pending[:start]
                self._discard_until_newline = True
                cutoff = max(0, len(self._pending) - self.max_chars)
            else:
                cutoff = start
        prefix, self._pending = self._pending[:cutoff], self._pending[cutoff:]
        self._decoder.decode_line(prefix)

    def markdown(
        self,
        *,
        render: Render,
        width: int,
        streaming: bool = False,
        expanded: Render | None = None,
    ) -> MarkdownBlock:
        """Start a Markdown part on its own row, after any unfinished line; see `MarkdownBlock` for `expanded`."""
        if self._pending:
            self.write('\n')
        block = MarkdownBlock(
            render=render,
            width=width,
            max_chars=self.max_chars,
            max_lines=self.max_lines,
            streaming=streaming,
            expanded=expanded,
            lock=self.lock,
        )
        block.details = self.details
        block.changed = self._watch(block, item=self.end)
        self._append(block)
        return block

    def part(self, item: int) -> TextPart | None:
        """The assistant text part `item` shows, if it shows a finished one."""
        if not self._first <= item < self.end:
            return None
        entry = self._items[item - self._first]
        return entry.part if isinstance(entry, MarkdownBlock) else None

    def parts(self) -> list[TextPart]:
        """The finished assistant text parts retained, oldest first."""
        parts = {id(part): part for item in self.ids() if (part := self.part(item)) is not None}
        return list(parts.values())

    def toggle_details(self) -> bool:
        """Switch every retained block, and those started later, between its expanded and usual rendering.

        Returns whether blocks now show their expanded rendering.
        """
        self.details = not self.details
        for item in self._items:
            if isinstance(item, MarkdownBlock):
                item.details = self.details
                if item.expanded is not None:
                    self._evict_cache(item)
        return self.details

    def printed_details(self) -> bool:
        """Whether a block with output to expand is already in the terminal's own scrollback."""
        printed = list(self._items)[: max(0, self._printed - self._first)]
        return any(
            isinstance(item, MarkdownBlock) and item.expanded is not None and bool(item.source) for item in printed
        )

    def clear(self, *, keep_current: bool = False) -> None:
        """Forget all retained output, as a fresh terminal has none; ids keep growing.

        `keep_current` keeps what a running turn is still writing: the unfinished line, or else a
        trailing Markdown part, so the rest of a streaming response still shows.
        """
        current = self._items[-1] if keep_current and self._items and not self._pending else None
        kept = current if isinstance(current, MarkdownBlock) else None
        for block in list(self._row_cache):
            if block is not kept:
                self._evict_cache(block)
        if kept is not None:
            self._paint_reads.discard(kept)
        self._first = self.end - (kept is not None)
        self._items.clear()
        self._chars = self._lines = 0
        if kept is not None:
            self._append(kept)
        if not keep_current:
            self._pending = ''
            self._discard_until_newline = False
            self._decoder = TranscriptDecoder()

    def mark_printed(self) -> None:
        """Everything completed so far reached the terminal directly, so `printed` skips it."""
        self._printed = self.end

    @contextmanager
    def capture(self, console: Console) -> Generator[None]:
        """Record startup/lifecycle output outside the live editor without duplication."""
        original = console.file
        console.file = TranscriptOutput(output=original, transcript=self)
        try:
            yield
        finally:
            console.file = original

    def ids(self) -> range:
        """Ids the panel may show, ending with the unfinished line."""
        return range(self._first, self.end + 1)

    def unprinted(self) -> range:
        """Ids not yet in the terminal's own scrollback, ending with the unfinished line."""
        return range(max(self._first, self._printed), self.end + 1)

    def is_unprinted(self, block: MarkdownBlock) -> bool:
        """Whether `block` is retained and not yet in the terminal's own scrollback, so a change to it shows."""
        with self.lock:
            return any(item is block for item in islice(self._items, max(0, self._printed - self._first), None))

    def rows(self, item: int, *, width: int) -> tuple[str, ...]:
        """One item's rows; the unfinished line always has one, the writer's position."""
        if item == self.end:
            return _Line(self._tail(), theme_name=self._pending_theme).rows(width=width)
        entry = self._items[item - self._first]
        rows = (
            entry.rows(width=width, pan=self.pan_code) if isinstance(entry, MarkdownBlock) else entry.rows(width=width)
        )
        self._cache_rows(entry, len(rows))
        return rows

    def continued(self, item: int, *, width: int) -> tuple[bool, ...]:
        """Per row of one item, whether it wraps on from the row above rather than starting a line."""
        if item == self.end:
            return _Line(self._tail(), theme_name=self._pending_theme).continued(width=width)
        entry = self._items[item - self._first]
        flags = (
            entry.continued(width=width, pan=self.pan_code)
            if isinstance(entry, MarkdownBlock)
            else entry.continued(width=width)
        )
        self._cache_rows(entry, len(flags))
        return flags

    def code_row(self, item: int, row: int, *, width: int) -> CodeRow | None:
        """The panned code or scrollbar on one of an item's rows, or `None` for any other row."""
        if not self.pan_code or item == self.end:
            return None
        entry = self._items[item - self._first]
        return entry.code_row(row, width=width) if isinstance(entry, MarkdownBlock) else None

    def _tail(self) -> Text:
        decoder = TranscriptDecoder()
        decoder.style = self._decoder.style
        complete = self._pending
        escape = incomplete_escape_start(complete)
        return decoder.decode_line(complete if escape < 0 else complete[:escape])

    def printed(self, *, width: int) -> str:
        """Completed output not yet in the terminal's scrollback, unwrapped, with links; marks it printed."""
        start = max(self._first, self._printed)
        text = ''.join(item.printed(width=width) for item in list(self._items)[start - self._first :])
        self.mark_printed()
        return text

    def frame(self, *, width: int, height: int) -> TranscriptFrame:
        """The last `height` rows, wrapped without performing any terminal IO."""
        limit = max(1, height)
        rows: list[str] = []
        with self.painting():
            for item in reversed(self.ids()):
                item_rows = self.rows(item, width=width)
                need = limit - len(rows)
                if len(item_rows) >= need:
                    rows.extend(reversed(item_rows[-need:]))
                    break
                rows.extend(reversed(item_rows))
        rows.reverse()
        decoder = TranscriptDecoder()
        decoder.style = self._decoder.style
        complete = self._pending
        escape = incomplete_escape_start(complete)
        decoder.decode_line(complete if escape < 0 else complete[:escape])
        return TranscriptFrame(rows=tuple(rows), continuation_style=style_prefix(decoder.style))
